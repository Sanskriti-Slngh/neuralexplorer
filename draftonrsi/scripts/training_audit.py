"""Training and dataset audit (CPU only, privileged experimenter analysis; no training, no GPU).

Covers the 24 base and 12 metatrain ARC-Mini generators of dataset v2 using upstream generator
code (pinned ARC-TGI) and stored episodes (base/train and metatrain/train partitions only).
No ARC-AGI-1/2 data is read. Writes runs_audit/audit.json and example renders.
"""
import inspect
import json
import random
import re
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from srsi_data import privileged, selection_v2 as C, tgi, viz  # noqa: E402
from srsi_data.loader import ARCData, V2_ROOT  # noqa: E402
from srsi_model.budget import CPUBudget  # noqa: E402
from srsi_model.data import episode_samples, sample_length, token_budget_batches  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "runs_audit"
N_EP, N_ALT = 60, 12


def keys_used(src):
    k = set(re.findall(r"taskvars\[\s*['\"](\w+)['\"]\s*\]", src))
    k |= set(re.findall(r"taskvars\.get\(\s*['\"](\w+)['\"]", src))
    return sorted(k)


def eq(a, b):
    a, b = np.asarray(a), np.asarray(b)
    return a.shape == b.shape and np.array_equal(a, b)


def colour_map_ok(demos, queries, targets):
    m = {}
    for a, b in demos:
        if a.shape != b.shape:
            return False
        for x, y in zip(a.ravel(), b.ravel()):
            if m.setdefault(int(x), int(y)) != int(y):
                return False
    for q, t in zip(queries, targets):
        if any(int(v) not in m for v in np.unique(q)):
            return False
        if not eq(np.vectorize(lambda v: m[int(v)])(q), t):
            return False
    return True


def summarise_values(vals):
    try:
        reps = [json.dumps(v, sort_keys=True) for v in vals]
    except TypeError:
        reps = [repr(v) for v in vals]
    c = Counter(reps)
    ex = [r[:60] for r, _ in c.most_common(4)]
    nums = [v for v in vals if isinstance(v, (int, float)) and not isinstance(v, bool)]
    rng = [min(nums), max(nums)] if len(nums) == len(vals) and nums else None
    return {"n_distinct": len(c), "examples": ex, "range": rng}


def audit_generator(role, gen_id, tags, d, meta_rows, targets):
    gen = tgi.load_generator(gen_id)
    src = inspect.getsource(gen.transform_input)
    used = keys_used(src)
    rows = sorted(meta_rows, key=lambda r: r["uid"])
    tv_stats = {}
    all_keys = sorted({k for r in rows for k in r["taskvars"]})
    for k in all_keys:
        tv_stats[k] = summarise_values([r["taskvars"].get(k) for r in rows]) | {"used_by_transform": k in used}
    rng = random.Random(f"audit|{gen_id}")
    sample = rng.sample(rows, min(N_EP, len(rows)))
    alt_pool = rng.sample(rows, min(N_ALT + N_EP, len(rows)))
    fam_only, param_free, verified, colour_vis = [], [], [], defaultdict(list)
    shape_q, shape_const, cmap = [], [], []
    for r in sample:
        tv, train, test = tgi.generate_raw(gen_id, r["seed"])
        stored = targets[r["uid"]]
        verified.append(all(eq(t, s) for (_, t), s in zip(test, stored)))
        q, t = test[0]
        # family + another episode's parameters (no demonstrations used at all)
        outs = []
        for a in [x for x in alt_pool if x["uid"] != r["uid"]][:N_ALT]:
            _, _, _ = None, None, None
            tv2 = tgi.generate_raw(gen_id, a["seed"])[0]
            try:
                with tgi.time_limit(0.5):
                    o = gen.transform_input(q.copy(), tv2)
                outs.append(eq(o, t))
            except Exception:
                outs.append(False)
        fam_only.append(float(np.mean(outs)) if outs else 0.0)
        param_free.append(all(outs) if outs else False)
        # visibility of colour-valued rule parameters
        q_cols = set(np.unique(q).tolist())
        din = set(np.unique(np.concatenate([a.ravel() for a, _ in train])).tolist())
        dout = set(np.unique(np.concatenate([b.ravel() for _, b in train])).tolist())
        for k in used:
            v = tv.get(k)
            if isinstance(v, (int, np.integer)) and 0 <= int(v) <= 9 and re.search(r"col|colou?r|fill|cell|object|frame|strip|interior|new", k):
                v = int(v)
                colour_vis[k].append("query_input" if v in q_cols else "demo_inputs" if v in din else "demo_outputs_only" if v in dout else "not_shown")
        shape_q.append(all(x.shape == y.shape for x, y in test))
        shape_const.append(len({b.shape for _, b in train} | {y.shape for _, y in test}) == 1)
        cmap.append(colour_map_ok(train, [x for x, _ in test], [y for _, y in test]))
    diff = [r["difficulty"] for r in rows]
    def pct(key):
        v = np.array([x[key] for x in diff], float)
        return [float(np.percentile(v, p)) for p in (10, 50, 90)] + [float(v.min()), float(v.max())]
    # instantiate the upstream rule text on one real episode
    tv0 = tgi.generate_raw(gen_id, sample[0]["seed"])[0]
    try:
        rule_in = gen._instantiate_templates(gen.input_reasoning_chain, tv0)
        rule_tr = gen._instantiate_templates(gen.transformation_reasoning_chain, tv0)
    except Exception as e:  # pragma: no cover
        rule_in, rule_tr = [f"(template error {e})"], []
    size_corr = np.corrcoef([x["visible_cells"] for x in diff], [x["n_objects_query"] for x in diff])[0, 1] if len(diff) > 2 else None
    return {"role": role, "gen_id": gen_id, "tags": list(tags), "n_episodes_partition": len(rows),
            "rule_input_text": rule_in, "rule_transformation_text": rule_tr,
            "transform_taskvars_used": used, "taskvars": tv_stats,
            "varying_rule_parameters": [k for k in used if tv_stats.get(k, {}).get("n_distinct", 1) > 1],
            "fixed_rule_parameters": [k for k in used if tv_stats.get(k, {}).get("n_distinct", 1) <= 1],
            "regeneration_verified": float(np.mean(verified)),
            "family_only_solvable_rate": float(np.mean(fam_only)),
            "parameter_free_episodes": float(np.mean(param_free)),
            "colour_parameter_visibility": {k: dict(Counter(v)) for k, v in colour_vis.items()},
            "output_shape_equals_query": float(np.mean(shape_q)), "all_shapes_identical_in_episode": float(np.mean(shape_const)),
            "colour_map_solves": float(np.mean(cmap)),
            "difficulty": {"max_side_p10_p50_p90_min_max": pct("max_side"), "visible_cells": pct("visible_cells"),
                           "n_objects_query": pct("n_objects_query"), "n_colors_visible": pct("n_colors_visible"),
                           "demo_change_frac": pct("demo_change_frac"),
                           "n_demo_hist": dict(Counter(int(x["n_demo"]) for x in diff)),
                           "corr_visible_cells_vs_objects": None if size_corr is None or np.isnan(size_corr) else float(size_corr)},
            "transform_source_lines": len(src.splitlines())}


def training_facts(d):
    cfg = json.loads((ROOT / "configs/task2b.json").read_text())
    log = json.loads((ROOT / "runs2b/train/log.json").read_text())
    split = json.loads((ROOT / cfg["split_file"]).read_text())
    meta = d.research_metadata("base")
    fam = {u: meta[u]["gen_id"].split("/")[-1] for u in split["train"]}
    eps = d.episodes("base", uids=split["train"])
    tg = d.training_targets("base", "train", uids=split["train"])
    samples = [s for e in eps for s in episode_samples(e, tg[e.uid])]
    per = defaultdict(lambda: {"episodes": 0, "samples": 0, "tokens": 0, "target_cells": 0})
    for e in eps:
        per[fam[e.uid]]["episodes"] += 1
    for s in samples:
        f = fam[s[0]]; per[f]["samples"] += 1; per[f]["tokens"] += sample_length(s, 10); per[f]["target_cells"] += s[4].size
    T = {k: sum(v[k] for v in per.values()) for k in ("samples", "tokens", "target_cells")}
    share = {f: {k: v[k] / T[k] for k in ("samples", "tokens", "target_cells")} | {"episodes": v["episodes"], "samples": v["samples"]}
             for f, v in sorted(per.items())}
    batches = token_budget_batches(samples, 10, cfg["max_tokens"], rng=random.Random(cfg["seed"]))
    nf = [len({fam[samples[i][0]] for i in b}) for b in batches]
    bs = [len(b) for b in batches]
    lens = [max(sample_length(samples[i], 10) for i in b) - min(sample_length(samples[i], 10) for i in b) for b in batches]
    return {"config": cfg, "summary": log["summary"], "meta": log["meta"],
            "per_family_share": share, "totals": T,
            "batching": {"n_batches_per_epoch": len(batches), "samples_per_batch_mean": float(np.mean(bs)),
                         "samples_per_batch_min_max": [int(min(bs)), int(max(bs))],
                         "distinct_families_per_batch_mean": float(np.mean(nf)), "single_family_batches": float(np.mean([x == 1 for x in nf])),
                         "within_batch_length_spread_tokens_mean": float(np.mean(lens))}}


def main():
    OUT.mkdir(exist_ok=True)
    with CPUBudget(OUT / "cpu_ledger.json", 900, "training_audit"):
        t0 = time.time()
        d = ARCData(V2_ROOT)
        res = {"generators": [], "training": None}
        for split in ("base", "metatrain"):
            meta = d.research_metadata(split)
            targets = privileged.load_targets(d, split, purpose="audit")
            byg = defaultdict(list)
            for r in meta.values():
                if r["partition"] == "train":
                    byg[r["gen_id"]].append(r)
            for g, tags in C.SPLITS[split][2]:
                res["generators"].append(audit_generator(split, g, tags, d, byg[g], targets))
                # one rendered example per generator (training partition)
                r = sorted(byg[g], key=lambda x: x["uid"])[3]
                e = d.episodes(split, uids=[r["uid"]])[0]
                ex = OUT / "examples"; ex.mkdir(exist_ok=True)
                viz.render_episode(e.demos, e.queries, targets[r["uid"]], ex / f"{split}__{g.split('/')[-1]}.png",
                                   f"{split} | {g.split('/')[-1]} | {', '.join(tags)}")
            del targets
        res["training"] = training_facts(d)
        res["wall_s"] = round(time.time() - t0, 1)
        (OUT / "audit.json").write_text(json.dumps(res, indent=1, default=str))
        for g in res["generators"]:
            print(f"{g['role'][:4]} {g['gen_id'].split('/')[-1][4:14]:10s} famonly={g['family_only_solvable_rate']:.2f} pfree={g['parameter_free_episodes']:.2f} "
                  f"vary={g['varying_rule_parameters']} fixed={g['fixed_rule_parameters']} vis={g['colour_parameter_visibility']} "
                  f"shapeQ={g['output_shape_equals_query']:.2f} cmap={g['colour_map_solves']:.2f} ver={g['regeneration_verified']:.2f}")
        print(json.dumps(res["training"]["batching"]), res["wall_s"])


if __name__ == "__main__":
    main()
