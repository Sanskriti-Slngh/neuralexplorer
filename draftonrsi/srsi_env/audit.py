"""Shortcut audit for srsi-env-p0-v1 on the ACCEPTED distribution (after all filters). CPU only.

Structural validity is checked on every split (dataset correctness). Every predictive baseline
(heuristics and the input-only classifier) is run on train and dev only: the sealed eval pool
is never scored by any predictor.
"""
from __future__ import annotations

import json
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

from srsi_data import privileged
from srsi_data.loader import ARCData
from srsi_env import identify
from srsi_env.ops import SP_FN, apply_word
from srsi_model.budget import CPUBudget

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data" / "env_p0_v1"
OUT = ROOT / "runs5a"


def eq(a, b):
    return a is not None and b is not None and a.shape == b.shape and np.array_equal(a, b)


def load(d, split):
    meta = d.research_metadata(split)
    tg = privileged.load_targets(d, split, unseal="final-transfer-evaluation", purpose="audit")
    eps = {e.uid: e for e in d.episodes(split)}
    return meta, tg, eps


def groups_of(meta):
    g = defaultdict(list)
    for u, m in meta.items():
        g[(m["split"], m["unit"])].append(u)
    return g


# ---------------------------------------------------------------- structural validity
def structural(d):
    out = {}
    hashes = defaultdict(set); qa = defaultdict(set); unit_split = defaultdict(set)
    ho = json.loads((DATA / "manifest.json").read_text())["generation"]["heldout_pairs"]
    ho = {k: {tuple(p) for p in v} for k, v in ho.items()}
    for split in d.splits:
        meta, tg, eps = load(d, split)
        G = groups_of(meta)
        c = Counter()
        for (_, unit), us in G.items():
            kind = meta[us[0]]["kind"]
            for u in us:
                unit_split[unit].add(split)
            if kind == "single":
                continue
            ms = [eps[u] for u in sorted(us, key=lambda u: meta[u]["member"])]
            same_in = all(len(m.demos) == len(ms[0].demos) and all(eq(a, b) for (a, _), (b, _) in zip(m.demos, ms[0].demos)) for m in ms)
            same_q = all(eq(m.queries[0], ms[0].queries[0]) for m in ms)
            ans = [tg[m.uid][0] for m in ms]
            distinct = len({(a.shape, a.tobytes()) for a in ans}) == len(ans)
            c[f"{kind}:groups"] += 1
            c[f"{kind}:identical_demo_inputs"] += same_in
            c[f"{kind}:identical_query"] += same_q
            c[f"{kind}:pairwise_distinct_answers"] += distinct
            if kind == "pairing":
                uo = [sorted((y.shape, y.tobytes()) for _, y in m.demos) for m in ms]
                c["pairing:identical_unordered_outputs"] += all(x == uo[0] for x in uo)
                c["pairing:different_ordered_pairing"] += any(not eq(y0, y1) for (_, y0), (_, y1) in zip(ms[0].demos, ms[1].demos))
        for u, e in eps.items():
            m = meta[u]
            h = tuple((a.shape, a.tobytes(), b.shape, b.tobytes()) for a, b in e.demos) + ((e.queries[0].shape, e.queries[0].tobytes()),)
            hashes[h].add(split)
            qa[(e.queries[0].shape, e.queries[0].tobytes(), tg[u][0].shape, tg[u][0].tobytes())].add(split)
            if m["recol"]:
                p = tuple(m["recol"])
                c["recol_episodes"] += 1
                if split == "train":
                    c["train_recol_uses_heldout_pair"] += p in ho["dev"] or p in ho["eval"]
                if split == "dev":
                    c["dev_uses_eval_heldout_pair"] += p in ho["eval"]
                if split == "eval":
                    c["eval_uses_dev_heldout_pair"] += p in ho["dev"]
                c[f"{split}:heldout_param_episodes"] += bool(m["heldout_param"])
        out[split] = dict(c)
    out["units_in_more_than_one_split"] = sum(len(s) > 1 for s in unit_split.values())
    out["episodes_in_more_than_one_split"] = sum(len(s) > 1 for s in hashes.values())
    out["query_answer_pairs_in_more_than_one_split"] = sum(len(s) > 1 for s in qa.values())
    return out


# ---------------------------------------------------------------- predictive baselines (train/dev only)
def colour_map_pred(e):
    m = {}
    for a, b in e.demos:
        if a.shape != b.shape:
            return None
        for x, y in zip(a.ravel(), b.ravel()):
            if m.setdefault(int(x), int(y)) != int(y):
                return None
    q = e.queries[0]
    if any(int(v) not in m for v in np.unique(q)):
        return None
    return np.vectorize(lambda v: m[int(v)])(q).astype(np.int8)


def dims_rule_a(e):
    if all(a.shape == b.shape for a, b in e.demos):
        return e.queries[0].shape
    return e.demos[-1][1].shape


def dims_rule_b(e):
    if all(a.shape == b.shape for a, b in e.demos):
        return e.queries[0].shape
    if all(b.shape == a.shape[::-1] for a, b in e.demos):
        return e.queries[0].shape[::-1]
    return e.demos[-1][1].shape


QUERY_ONLY = {"copy_query": lambda q: q, **{f"apply_{k}": f for k, f in SP_FN.items()}}


def features(e):
    """Demo-input-only (and query-input) features: no demo outputs."""
    def f(g):
        H, W = g.shape
        nz = g != 0
        rows = nz.any(1); cols = nz.any(0)
        return [H, W, float(H == W), len(np.unique(g[nz])), nz.mean(),
                float(rows[0]), float(rows[-1]), float(cols[0]), float(cols[-1]),
                rows.sum() / H, cols.sum() / W, float(nz[:, -1].any()), float(nz[:, 0].any())]
    D = np.array([f(a) for a, _ in e.demos]); Q = np.array(f(e.queries[0]))
    return np.concatenate([D.mean(0), D.min(0), D.max(0), Q, [len(e.demos)]])


def softmax_fit(X, y, k, iters=600, lr=0.5, l2=1e-3, seed=0):
    mu, sd = X.mean(0), X.std(0) + 1e-6
    Z = (X - mu) / sd
    W = np.zeros((Z.shape[1], k)); b = np.zeros(k)
    Y = np.eye(k)[y]
    for _ in range(iters):
        P = Z @ W + b; P -= P.max(1, keepdims=True); P = np.exp(P); P /= P.sum(1, keepdims=True)
        G = (P - Y) / len(Z)
        W -= lr * (Z.T @ G + l2 * W); b -= lr * G.sum(0)
    return lambda Xn: (((Xn - mu) / sd) @ W + b).argmax(1)


def boot_ci(x, n=2000, seed=0):
    rng = np.random.default_rng(seed); x = np.asarray(x, float)
    bs = x[rng.integers(0, len(x), (n, len(x)))].mean(1)
    return [float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))]


def derange(n, rng):
    while True:
        p = rng.permutation(n)
        if (p != np.arange(n)).all():
            return p


def predictive(d):
    res = {}
    data = {s: load(d, s) for s in ("train", "dev")}
    # input-only rule classifier: train on train singles, test on dev singles (6 op types)
    ops = ["R", "H", "V", "S", "C", "RECOL"]
    def xy(split):
        meta, tg, eps = data[split]
        us = [u for u, m in meta.items() if m["kind"] == "single"]
        return np.array([features(eps[u]) for u in us]), np.array([ops.index(meta[u]["op_type"]) for u in us])
    Xtr, ytr = xy("train"); Xdv, ydv = xy("dev")
    clf = softmax_fit(Xtr, ytr, len(ops))
    acc = (clf(Xdv) == ydv).astype(float)
    maj = np.bincount(ytr).argmax()
    res["input_only_rule_classifier_single"] = {"dev_accuracy": float(acc.mean()), "ci95": boot_ci(acc),
                                                "majority_class_rate_dev": float((ydv == maj).mean()), "chance_uniform": 1 / 6,
                                                "train_accuracy": float((clf(Xtr) == ytr).mean()), "n_dev": int(len(ydv)),
                                                "per_class_dev_accuracy": {ops[k]: float(acc[ydv == k].mean()) for k in range(6) if (ydv == k).any()}}
    # within groups: identical inputs -> the classifier gives every member the same op type
    for split in ("train", "dev"):
        meta, tg, eps = data[split]
        G = groups_of(meta)
        stats = defaultdict(Counter)
        for (_, unit), us in G.items():
            kind = meta[us[0]]["kind"]
            us = sorted(us, key=lambda u: meta[u]["member"])
            cat = kind if kind == "single" else f"{kind}:{meta[us[0]]['subkind'] or ''}".rstrip(":")
            # query-only predictors: per episode and complete-group accuracy
            for name, fn in QUERY_ONLY.items():
                ok = [eq(fn(eps[u].queries[0]), tg[u][0]) for u in us]
                stats[cat][f"query_only:{name}:episodes_correct"] += sum(ok)
                stats[cat][f"query_only:{name}:groups_complete"] += all(ok)
            if kind != "single":
                preds = clf(np.array([features(eps[u]) for u in us]))
                truth = [ops.index(meta[u]["op_type"]) for u in us]
                stats[cat]["input_only_classifier:groups_all_members_op_type_correct"] += all(p == t for p, t in zip(preds, truth))
                stats[cat]["input_only_classifier:identical_prediction_across_members"] += len(set(preds.tolist())) == 1
            for u in us:
                e = eps[u]; t = tg[u][0]
                stats[cat]["episodes"] += 1
                stats[cat]["copy_last_demo_output"] += eq(e.demos[-1][1], t)
                stats[cat]["copy_any_demo_output"] += any(eq(b, t) for _, b in e.demos)
                stats[cat]["colour_map_heuristic"] += eq(colour_map_pred(e), t)
                stats[cat]["dims_rule_a_query_or_last_output"] += dims_rule_a(e) == t.shape
                stats[cat]["dims_rule_b_with_transpose"] += dims_rule_b(e) == t.shape
                stats[cat]["output_shape_differs_from_query"] += t.shape != e.queries[0].shape
            stats[cat]["groups"] += 1
        res[f"{split}_by_category"] = {k: dict(v) for k, v in stats.items()}
    # unordered-demo and shuffled-pairing analyses on dev (all) + a train sample
    rng = np.random.default_rng(0)
    for split, frac in (("dev", 1.0), ("train", 0.15)):
        meta, tg, eps = data[split]
        uo, sh = defaultdict(Counter), defaultdict(Counter)
        us = sorted(meta)
        us = [u for u in us if rng.random() < frac]
        for u in us:
            m, e, t = meta[u], eps[u], tg[u][0]
            cat = m["kind"] if m["kind"] == "single" else f"{m['kind']}"
            r = identify.unordered_check([a for a, _ in e.demos], [b for _, b in e.demos], e.queries[0])
            ans = r["answers"]
            uo[cat]["n"] += 1
            if identify.UNDEF in ans:
                uo[cat]["ambiguous_or_undefined"] += 1
            elif len(ans) == 1:
                uo[cat]["unique_and_correct" if (t.shape, t.tobytes()) in ans else "unique_but_wrong"] += 1
            else:
                uo[cat]["multiple_answers"] += 1
            p = derange(len(e.demos), rng)
            sd = [(e.demos[i][0], e.demos[p[i]][1]) for i in range(len(e.demos))]
            rs = identify.check(sd, e.queries[0])
            a2 = rs["answers"]
            sh[cat]["n"] += 1
            if not a2:
                sh[cat]["no_consistent_program"] += 1
            elif identify.UNDEF in a2 or len(a2) > 1:
                sh[cat]["ambiguous"] += 1
            elif (t.shape, t.tobytes()) in a2:
                sh[cat]["unique_same_answer_(pairing_unnecessary)"] += 1
            else:
                sh[cat]["unique_different_answer"] += 1
        res[f"{split}_unordered_demo_predictor"] = {k: dict(v) for k, v in uo.items()}
        res[f"{split}_shuffled_pairings"] = {k: dict(v) for k, v in sh.items()}
    return res


def main():
    OUT.mkdir(exist_ok=True)
    with CPUBudget(OUT / "cpu_ledger.json", 900, "env_audit"):
        t0 = time.process_time()
        d = ARCData(DATA)
        out = {"structural_all_splits": structural(d), "predictive_train_dev": predictive(d),
               "note": "predictive baselines on train/dev only; eval pool never scored by any predictor"}
        out["cpu_s"] = round(time.process_time() - t0, 2)
        (OUT / "shortcut_audit.json").write_text(json.dumps(out, indent=1, default=float))
        print(json.dumps(out["structural_all_splits"], indent=1))
        print(json.dumps(out["predictive_train_dev"]["input_only_rule_classifier_single"], indent=1))
        for k in ("dev_unordered_demo_predictor", "dev_shuffled_pairings"):
            print(k, json.dumps(out["predictive_train_dev"][k]))
        print("cpu", out["cpu_s"])


if __name__ == "__main__":
    sys.exit(main())
