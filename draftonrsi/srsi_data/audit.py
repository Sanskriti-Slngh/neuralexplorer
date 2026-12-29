"""Leakage, shortcut and quality audit for srsi-arctgi-v1. No models are trained.

    .venv/bin/python -m srsi_data.audit --version v2 [--rebuild]

Writes reports/audit.json for v1, reports/v2/audit.json for v2 (+ figures).
The sealed split is unsealed only here, for fixed heuristics and rendering. The only code path that
unseals the transfer split is `shortcut_baselines`, which scores fixed, non-learned
heuristics; nothing here selects or tunes anything.
"""
from __future__ import annotations

import argparse
import json
import os
import re
import subprocess
import sys
import time
from collections import Counter, defaultdict
from multiprocessing import Pool
from pathlib import Path

import numpy as np

from srsi_data import config
from srsi_data import selection as S  # rebound to the requested version in main()
from srsi_data import tgi
from srsi_data import privileged
from srsi_data.evaluator import start_evaluator
from srsi_data.loader import ARCData, UNSEAL_PHRASE
from srsi_data.prepare import grid_hash, pair_hash

ROOT = Path(__file__).resolve().parent.parent
REP = ROOT / "reports"


def eq(a, b):
    a, b = np.asarray(a), np.asarray(b)
    return a.shape == b.shape and np.array_equal(a, b)


# ------------------------------------------------------------------ 1. reproducibility
def reproducibility(d: ARCData, rebuild: bool):
    out = {}
    # (a) regenerate stored episodes from their seeds in a fresh interpreter with another hash seed
    code = r"""
import sys, json, numpy as np
sys.path.insert(0, %r)
from srsi_data import tgi
from srsi_data import privileged
from srsi_data.evaluator import start_evaluator
from srsi_data.loader import ARCData, UNSEAL_PHRASE
d = ARCData(%r, verify=False)
bad = 0; n = 0
for split in d.splits:
    meta = d.research_metadata(split)
    eps = {e.uid: e for e in d.episodes(split)}
    tg = privileged.load_targets(d, split, unseal=UNSEAL_PHRASE, purpose="audit")
    byg = {}
    for u, m in meta.items(): byg.setdefault(m['gen_id'], []).append(u)
    for g, us in byg.items():
        for u in sorted(us)[:15]:
            m = meta[u]; _, tr, te = tgi.generate_raw(g, m['seed'])
            e = eps[u]; n += 1
            ok = len(tr) == len(e.demos) and all(np.array_equal(a, x) and np.array_equal(b, y) for (a, b), (x, y) in zip(tr, e.demos))
            ok &= all(np.array_equal(q, x) for (q, _), x in zip(te, e.queries))
            ok &= all(np.array_equal(t, y) for (_, t), y in zip(te, tg[u]))
            bad += not ok
print(json.dumps({'checked': n, 'mismatch': bad}))
""" % (str(ROOT), str(d.root))
    env = {**os.environ, "PYTHONHASHSEED": "987654"}
    r = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, env=env, cwd=ROOT)
    out["regenerate_from_seed"] = json.loads(r.stdout.strip().splitlines()[-1]) if r.returncode == 0 else {"error": r.stderr[-500:]}
    # (b) full rebuild into a scratch dir, compare array contents + jsonl text
    if rebuild:
        scratch = Path(os.environ.get("SRSI_SCRATCH", "/tmp")) / "srsi_rebuild"
        env2 = {**os.environ, "PYTHONHASHSEED": "13"}
        scratch = scratch.with_name(scratch.name + "_" + d.C.DATASET_VERSION)
        r = subprocess.run([sys.executable, "-m", "srsi_data.prepare", "--version", d.C.DATASET_VERSION, "--out", str(scratch)],
                           capture_output=True, text=True, env=env2, cwd=ROOT)
        if r.returncode != 0:
            out["full_rebuild"] = {"error": r.stderr[-500:]}
        else:
            diffs = []
            for p in sorted(d.root.rglob("*")):
                if not p.is_file() or p.name == "manifest.json":
                    continue
                q = scratch / p.relative_to(d.root)
                if p.suffix == ".npz":
                    a, b = np.load(p), np.load(q)
                    if set(a.files) != set(b.files) or any(not np.array_equal(a[k], b[k]) for k in a.files):
                        diffs.append(str(p.relative_to(d.root)))
                elif p.read_bytes() != q.read_bytes():
                    diffs.append(str(p.relative_to(d.root)))
            out["full_rebuild"] = {"files_compared": sum(1 for p in d.root.rglob("*") if p.is_file()) - 1,
                                   "differing": diffs}
    return out


# ------------------------------------------------------------------ 2. duplicates
def duplicates(d: ARCData, allt):
    ep_split = defaultdict(set); qpair = defaultdict(set); anypair = defaultdict(set); qin = defaultdict(set)
    within = Counter()
    for split in d.splits:
        seen = set()
        for e in d.episodes(split):
            t = allt[split][e.uid]
            pairs = [pair_hash(a, b) for a, b in e.demos] + [pair_hash(q, y) for q, y in zip(e.queries, t)]
            eh = "|".join(pairs)
            if eh in seen:
                within[split] += 1
            seen.add(eh); ep_split[eh].add(split)
            for q, y in zip(e.queries, t):
                qpair[pair_hash(q, y)].add(split); qin[grid_hash(q)].add(split)
            for h in pairs:
                anypair[h].add(split)
    return {"within_split_duplicate_episodes": dict(within),
            "cross_split_duplicate_episodes": sum(len(s) > 1 for s in ep_split.values()),
            "cross_split_shared_query_pairs": sum(len(s) > 1 for s in qpair.values()),
            "cross_split_shared_any_pair": sum(len(s) > 1 for s in anypair.values()),
            "cross_split_shared_query_inputs": sum(len(s) > 1 for s in qin.values())}


# ------------------------------------------------------------------ 3. semantic overlap
def rule_text(g):
    t = tgi.reasoning_templates(g)
    return " ".join(t["input"] + t["transformation"])


def tokens(s):
    s = re.sub(r"\{[^}]*\}", " ", s.lower())
    return [w for w in re.findall(r"[a-z]+", s) if len(w) > 2 and w not in STOP]


STOP = set("the and are with each that this from into for its all which then cell cells grid grids input output "
           "color colors colored copy copying constructed created same one two has have their them other only "
           "they there than being will can using used vars".split())


def semantic_overlap():
    gens = [(role, g) for role, _, _, g, _ in S.all_selected()]
    docs = [Counter(tokens(rule_text(g))) for _, g in gens]
    df = Counter(w for doc in docs for w in doc)
    N = len(docs)
    vecs = []
    for doc in docs:
        v = {w: c * np.log((1 + N) / (1 + df[w])) for w, c in doc.items()}
        n = np.sqrt(sum(x * x for x in v.values())) or 1.0
        vecs.append({w: x / n for w, x in v.items()})
    pairs = []
    for i in range(N):
        for j in range(i + 1, N):
            sim = sum(vecs[i][w] * vecs[j].get(w, 0.0) for w in vecs[i])
            pairs.append({"a": gens[i][1], "a_role": gens[i][0], "b": gens[j][1], "b_role": gens[j][0],
                          "tfidf_cosine": round(float(sim), 3)})
    pairs.sort(key=lambda p: -p["tfidf_cosine"])
    fam = defaultdict(list)
    for role, g in gens:
        fam[tgi.family_of(g)].append(role)
    return {"top_pairs": pairs[:15], "cross_role_pairs_over_0.25": [p for p in pairs if p["tfidf_cosine"] > 0.25 and p["a_role"] != p["b_role"]],
            "families_in_multiple_roles": {f: r for f, r in fam.items() if len(set(r)) > 1}}


# ------------------------------------------------------------------ 4/5. degeneracy + sizes + difficulty
def quality_and_stats(d: ARCData, allt):
    q, stats = {}, {}
    for split in d.splits:
        meta = d.research_metadata(split)
        c = Counter()
        sides, feats = [], defaultdict(list)
        per_gen = defaultdict(lambda: defaultdict(list))
        for e in d.episodes(split):
            t = allt[split][e.uid]
            grids = [g for p in e.demos for g in p] + list(e.queries) + list(t)
            c["episodes"] += 1
            c["invalid_values"] += any(g.min() < 0 or g.max() > 9 for g in grids)
            c["identity_episode"] += all(eq(a, b) for a, b in e.demos) and all(eq(x, y) for x, y in zip(e.queries, t))
            c["query_target_equals_input"] += any(eq(x, y) for x, y in zip(e.queries, t))
            c["target_single_colour"] += any(len(np.unique(y)) == 1 for y in t)
            c["target_equals_a_demo_output"] += any(eq(y, b) for y in t for _, b in e.demos)
            c["all_demo_outputs_identical"] += len(e.demos) > 1 and all(eq(e.demos[0][1], b) for _, b in e.demos)
            m = meta[e.uid]; f = m["difficulty"]
            sides.append(f["max_side"])
            for k in ("max_side", "visible_cells", "n_objects_query", "n_colors_visible", "n_demo", "n_query", "demo_change_frac"):
                feats[k].append(f[k]); per_gen[m["gen_id"]][k].append(f[k])
            feats["shape_change"].append(f["shape_change"])
        q[split] = dict(c)
        pct = lambda v: {p: float(np.percentile(v, p)) for p in (0, 10, 50, 90, 100)}
        stats[split] = {"category": d.manifest["splits"][split]["category"],
                        "n_generators": len(per_gen), "n_episodes": c["episodes"],
                        "partitions": d.manifest["splits"][split]["partitions"],
                        "max_side_hist": dict(sorted(Counter(sides).items())),
                        "visible_cells": pct(feats["visible_cells"]), "n_objects_query": pct(feats["n_objects_query"]),
                        "n_colors_visible": pct(feats["n_colors_visible"]),
                        "n_demo": dict(sorted(Counter(feats["n_demo"]).items())),
                        "n_query": dict(sorted(Counter(feats["n_query"]).items())),
                        "shape_change_frac": float(np.mean(feats["shape_change"])),
                        "per_generator": {g: {"max_side": [int(min(v["max_side"])), int(max(v["max_side"]))],
                                              "visible_cells_p10_p50_p90": [int(np.percentile(v["visible_cells"], p)) for p in (10, 50, 90)],
                                              "n_objects_query_p10_p50_p90": [int(np.percentile(v["n_objects_query"], p)) for p in (10, 50, 90)],
                                              "demo_change_frac_median": round(float(np.median(v["demo_change_frac"])), 3)}
                                          for g, v in per_gen.items()}}
    return q, stats


# ------------------------------------------------------------------ 6. inferability (ambiguity)
def _ambiguity_job(args):
    g, seeds, alt_seeds = args
    gen = tgi.load_generator(g)
    alts = []
    for s in alt_seeds:
        try:
            alts.append(tgi.generate_raw(g, s)[0])
        except Exception:
            pass
    amb = tested = 0
    for s in seeds:
        tv, tr, te = tgi.generate_raw(g, s)
        tested += 1
        for tv2 in alts:
            if repr(tv2) == repr(tv):
                continue
            try:
                with tgi.time_limit(0.5):
                    if not all(eq(gen.transform_input(a.copy(), tv2), b) for a, b in tr):
                        continue
                    if any(not eq(gen.transform_input(q.copy(), tv2), y) for q, y in te):
                        amb += 1
                        break
            except Exception:
                continue
    return g, {"tested": tested, "ambiguous": amb, "n_alternative_taskvars": len(alts)}


def inferability(d: ARCData, n_eps=30, n_alt=40):
    jobs = []
    for split in d.splits:
        meta = d.research_metadata(split)
        byg = defaultdict(list)
        for m in meta.values():
            byg[m["gen_id"]].append(m["seed"])
        for g, seeds in byg.items():
            seeds = sorted(seeds)
            jobs.append((g, seeds[:n_eps], seeds[n_eps:n_eps + n_alt]))
    with Pool(8) as pool:
        return dict(pool.map(_ambiguity_job, jobs))


# ------------------------------------------------------------------ 7. shortcut baselines
def colour_map_pred(e):
    m = {}
    for a, b in e.demos:
        if a.shape != b.shape:
            return None
        for x, y in zip(a.ravel(), b.ravel()):
            if m.setdefault(int(x), int(y)) != int(y):
                return None
    out = []
    for q in e.queries:
        if any(int(v) not in m for v in np.unique(q)):
            return None
        out.append(np.vectorize(lambda v: m[int(v)])(q).astype(np.int8))
    return out


def baselines_for(e):
    outs = [b for _, b in e.demos]
    common = Counter(grid_hash(b) for b in outs).most_common(1)[0][0]
    common_g = next(b for b in outs if grid_hash(b) == common)
    shape_same = all(a.shape == b.shape for a, b in e.demos)
    fill = Counter(np.concatenate([b.ravel() for b in outs]).tolist()).most_common(1)[0][0]
    preds = {
        "copy_query_input": list(e.queries),
        "copy_last_demo_output": [outs[-1]] * len(e.queries),
        "most_common_demo_output": [common_g] * len(e.queries),
        "constant_fill_mode_colour": [np.full(q.shape if shape_same else outs[-1].shape, fill, np.int8) for q in e.queries],
        "colour_map_from_demos": colour_map_pred(e),
    }
    return preds


def shortcut_baselines(d: ARCData, allt):
    res = {}
    # memorisation: target lookup by query input from the trainable partitions of every split
    memo = {}
    for split, part in S.TRAINABLE:
        tt = d.training_targets(split, part)
        for e in d.episodes(split, part):
            for q, y in zip(e.queries, tt[e.uid]):
                memo.setdefault(grid_hash(q), y)
    template = Counter()
    for split, part in S.TRAINABLE:
        for ys in d.training_targets(split, part).values():
            for y in ys:
                template[grid_hash(y)] += 1
    top_template = template.most_common(1)[0]
    for split in d.splits:
        meta = d.research_metadata(split)
        eval_parts = {"heldout_instances", "eval", "adapt", "update_val"}
        acc = defaultdict(lambda: defaultdict(list))
        for e in d.episodes(split):
            part = meta[e.uid]["partition"]
            if part not in eval_parts:
                continue
            g = meta[e.uid]["gen_id"]
            t = allt[split][e.uid]
            for name, p in baselines_for(e).items():
                ok = p is not None and all(eq(x, y) for x, y in zip(p, t))
                acc[g][name].append(ok)
            acc[g]["memorised_train_lookup"].append(all(grid_hash(q) in memo and eq(memo[grid_hash(q)], y) for q, y in zip(e.queries, t)))
            acc[g]["global_train_template"].append(all(grid_hash(y) == top_template[0] for y in t))
        res[split] = {g: {k: round(float(np.mean(v)), 4) for k, v in a.items()} | {"n": len(a["copy_query_input"])}
                      for g, a in acc.items()}
    flagged = [(s, g, k, v) for s, gg in res.items() for g, a in gg.items() for k, v in a.items() if k != "n" and v > 0.05]
    return {"exact_match_by_generator": res, "flagged_over_5pct": flagged,
            "top_train_template_count": top_template[1]}


# ------------------------------------------------------------------ 8. separation
def separation(d: ARCData):
    out = {}
    pub_keys = set()
    leaks = []
    gens = [g for _, _, _, g, _ in S.all_selected()]
    stems = [g.split("/")[-1] for g in gens] + [g.split("/")[-1][4:] for g in gens]
    for split in d.splits:
        z = np.load(d.root / "public" / f"{split}.npz", allow_pickle=False)
        pub_keys |= set(z.files)
        for k in z.files:
            if z[k].dtype.kind == "U":
                txt = " ".join(map(str, z[k][:5000]))
                if any(s in txt for s in stems):
                    leaks.append((split, k))
    forbidden = {"query_out", "target", "targets", "gen_id", "family", "seed", "taskvars", "difficulty"}
    out["public_keys"] = sorted(pub_keys)
    out["forbidden_keys_in_public"] = sorted(pub_keys & forbidden)
    out["generator_names_in_public_strings"] = leaks
    st = (d.root / "streams.json").read_text()
    out["generator_names_in_streams"] = [s for s in stems if s in st]
    from srsi_data.loader import Episode
    out["episode_fields"] = list(Episode.__dataclass_fields__)
    # guards
    checks = {}
    try:
        d.training_targets(S.LIFETIME_SPLITS[1], "eval"); checks["eval_targets_blocked"] = False
    except PermissionError:
        checks["eval_targets_blocked"] = True
    try:
        d.training_targets(S.PRETRAIN_SPLITS[0], "heldout_instances"); checks["heldout_targets_blocked"] = False
    except PermissionError:
        checks["heldout_targets_blocked"] = True
    try:
        start_evaluator(d.root, sorted(S.SEALED_SPLITS)[0]); checks["transfer_sealed"] = False
    except PermissionError:
        checks["transfer_sealed"] = True
    out["guards"] = checks
    # partition / family disjointness
    fams = defaultdict(set)
    for split in d.splits:
        for m in d.research_metadata(split).values():
            fams[m["family"]].add(split)
    out["families_in_multiple_splits"] = {f: sorted(s) for f, s in fams.items() if len(s) > 1}
    # streams: matched exposure, adapt/eval disjoint, eval never used as prefix
    sm = d.streams()["lifetimes"]
    sc = {"matched_exposure": True, "adapt_eval_disjoint": True, "lifetimes_disjoint": True, "prefix_from_trainable_families_only": True}
    allowed_prefix = set().union(*[set(d.uids(s, "lifetime_prefix")) for s in S.PRETRAIN_SPLITS])
    for split, lives in sm.items():
        used = set()
        for L in lives:
            b, i, ev = L["adapt"]["blocked"], L["adapt"]["interleaved"], L["eval"]
            uv = L.get("update_val", [])
            sc["matched_exposure"] &= sorted(b) == sorted(i)
            sc["adapt_eval_disjoint"] &= not (set(b) & set(ev)) and not (set(b) & set(uv)) and not (set(uv) & set(ev))
            cur = set(b) | set(ev) | set(uv)
            sc["lifetimes_disjoint"] &= not (cur & used)
            used |= cur
            sc["prefix_from_trainable_families_only"] &= set(L["prefix"]) <= allowed_prefix
    out["streams"] = sc
    # evaluator feedback modes (out-of-process; scores only via the control port after close())
    lt = S.LIFETIME_SPLITS[1]
    learner, control = start_evaluator(d.root, lt)
    modes = {}
    try:
        for part in ("adapt", "update_val", "eval"):
            us = d.uids(lt, part)
            if not us:
                continue
            e = d.episodes(lt, uids=[us[0]])[0]
            modes[part] = sorted(learner.submit(us[0], list(e.queries)))
        modes["learner_port_methods"] = sorted(m for m in dir(learner) if not m.startswith("_"))
        try:
            control.report(); modes["scores_before_close_blocked"] = False
        except PermissionError:
            modes["scores_before_close_blocked"] = True
    finally:
        control.shutdown()
    out["oracle_feedback"] = modes
    return out


def v2_subsets(d: ARCData):
    p = d.root / "eval_subsets.json"
    if not p.exists():
        return None
    z = json.loads(p.read_text())
    return {"counts_by_bin_category": z["counts_by_bin_category"],
            "matched_cross_category": {b: {"n_per_category": v["n_per_category"], "categories": sorted(v["uids"])}
                                       for b, v in z["matched_cross_category"].items()},
            "matched_within_split": {s: {b: {"n_per_family": v["n_per_family"], "n_families": len(v["uids"])}
                                         for b, v in bins.items()} for s, bins in z["matched_within_split_across_families"].items()},
            "transfer_classes": {g: {k: c[k] for k in ("split", "class", "primary_primitive", "shares_primary_with", "shares_secondary_tags")}
                                 for g, c in z["transfer_classes"].items()}}


# ------------------------------------------------------------------ figures
def figures(d: ARCData, stats):
    from srsi_data import viz
    import matplotlib.pyplot as plt
    figdir = REP / "figures"; figdir.mkdir(parents=True, exist_ok=True)
    # one representative episode per generator (from evaluation-free partitions only for training splits)
    for split in d.splits:
        meta = d.research_metadata(split)
        tg = privileged.load_targets(d, split, unseal=UNSEAL_PHRASE, purpose="audit")  # rendering only
        byg = defaultdict(list)
        for u, m in meta.items():
            byg[m["gen_id"]].append(u)
        for g, us in byg.items():
            us = sorted(us, key=lambda u: meta[u]["difficulty"]["visible_cells"])
            for tag, u in (("easy", us[len(us) // 10]), ("hard", us[(9 * len(us)) // 10])):
                e = d.episodes(split, uids=[u])[0]
                viz.render_episode(e.demos, e.queries, tg[u], figdir / f"{split}__{g.split('/')[-1]}__{tag}.png",
                                   f"{split} | {meta[u]['category']} | {g.split('/')[-1]} | {tag} (p10/p90 visible cells) | {meta[u]['primitive_tag']}")
    # size + difficulty distributions per category
    cats = defaultdict(list)
    for s_, (c_, _, _) in S.SPLITS.items():
        cats[c_].append(s_)
    fig, axes = plt.subplots(1, 3, figsize=(11, 3.0))
    colours = {"ARC-Mini": "#4C72B0", "ARC-AGI-1": "#DD8452", "ARC-AGI-2": "#55A868"}
    for cat, splits in cats.items():
        ms, vc, ob = [], [], []
        for s in splits:
            for m in d.research_metadata(s).values():
                f = m["difficulty"]; ms.append(f["max_side"]); vc.append(f["visible_cells"]); ob.append(f["n_objects_query"])
        axes[0].hist(ms, bins=np.arange(0.5, 31.5), histtype="step", lw=1.5, color=colours[cat], label=cat, density=True)
        axes[1].hist(np.log10(vc), bins=30, histtype="step", lw=1.5, color=colours[cat], density=True)
        axes[2].hist(np.clip(ob, 0, 40), bins=np.arange(-0.5, 41.5), histtype="step", lw=1.5, color=colours[cat], density=True)
    axes[0].set_xlabel("largest grid side in episode"); axes[1].set_xlabel("log10 model-visible cells per episode")
    axes[2].set_xlabel("objects in query input (clipped at 40)")
    for a in axes:
        a.set_ylabel("density"); a.spines[["top", "right"]].set_visible(False)
    axes[0].legend(frameon=False, fontsize=8)
    fig.tight_layout(); fig.savefig(figdir / "difficulty_distributions.png", dpi=130); plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--rebuild", action="store_true")
    ap.add_argument("--version", default="v2")
    ap.add_argument("--n-eps", type=int, default=30)
    ap.add_argument("--n-alt", type=int, default=40)
    args = ap.parse_args()
    t0, c0 = time.time(), time.process_time()
    global S, REP
    S = config.load(args.version)
    if S.DATASET_VERSION != "srsi-arctgi-v1":
        REP = ROOT / "reports" / "v2"
    REP.mkdir(parents=True, exist_ok=True)
    from srsi_data.loader import V1_ROOT, V2_ROOT
    d = ARCData(V1_ROOT if S.DATASET_VERSION == "srsi-arctgi-v1" else V2_ROOT)
    allt = {s: privileged.load_targets(d, s, unseal=UNSEAL_PHRASE, purpose="audit") for s in d.splits}  # audit only
    report = {"reproducibility": reproducibility(d, args.rebuild)}
    report["duplicates"] = duplicates(d, allt)
    report["semantic_overlap"] = semantic_overlap()
    report["quality"], report["stats"] = quality_and_stats(d, allt)
    report["inferability"] = inferability(d, args.n_eps, args.n_alt)
    report["shortcuts"] = shortcut_baselines(d, allt)
    report["separation"] = separation(d)
    report["matched_size_and_transfer_classes"] = v2_subsets(d)
    figures(d, report["stats"])
    report["compute"] = {"wall_s": round(time.time() - t0, 1), "main_process_cpu_s": round(time.process_time() - c0, 1)}
    (REP / "audit.json").write_text(json.dumps(report, indent=1, default=str))
    print(json.dumps({k: report[k] for k in ("reproducibility", "duplicates", "quality", "separation", "compute")}, indent=1, default=str))


if __name__ == "__main__":
    main()
