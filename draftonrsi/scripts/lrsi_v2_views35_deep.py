"""Read-only analysis of the recorded 35-view x 2-loop predictions (runs_lrsi/v2/eval_full/views35.jsonl); no model is run.
Primary baseline: the confidence-weighted (q-weighted) vote over all 35 views at loop 2.
1. Which transformations (D8 geometric class of each view; identity colours only for view 0) give correct minority answers,
   per family, especially cond_recolor, count_bar, select_crop, panel_mirror.
2. Whether a view's correctness is predictable from its D8 class across instances of the same family (2-fold by task), against
   a pooled all-family prior (deployable without the family label, which is research metadata and not available at inference).
3. Whether correct minority candidates are distinguishable using inference-time information only (votes, q statistics,
   stability, consistency of shape and colours with the visible demonstrations, distance to the winner, view diversity).
4. Whether disagreement, candidate diversity and confidence distributions predict when the vote fails.
Family labels are used only to group results."""
import json, sys
from collections import Counter, defaultdict
from pathlib import Path
import numpy as np
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / "scripts"))
import lrsi_v2_eval_full as E  # noqa: E402
import lrsi_v2_selection_analysis as S  # noqa: E402
from srsi_lrsi import v2 as V  # noqa: E402
from srsi_lrsi.fast_state import D8, augmentations, seed_of  # noqa: E402
from srsi_lrsi.sources import ARCMINI_ROOT  # noqa: E402

NV = 35
FOCUS = ["cond_recolor", "count_bar", "select_crop", "panel_mirror"]
W = {json.loads(l)["uid"]: json.loads(l) for l in (ROOT / "runs_lrsi/v2/eval_full/views35.jsonl").read_text().splitlines() if l.strip()}
meta = E.metadata(); fam = {u: meta[u]["family"] for u in W}
TASK = {t.uid: t for t in V.load_arcmini(ARCMINI_ROOT, "base_val")}
D8IDX = {tuple(x): i for i, x in enumerate(D8)}
sig = lambda x: 1 / (1 + np.exp(-x))


def parse(k):
    shp, digits = k.split(":"); h, w = map(int, shp.split("x"))
    return np.array([int(c) for c in digits], np.int8).reshape(h, w)


def expected_shape(t):
    """Output-shape rule inferred from the visible demonstrations only (None = no consistent rule)."""
    demos, x = t.pairs[:-1], t.pairs[-1][0]
    if all(a.shape == b.shape for a, b in demos):
        return x.shape
    outs = {b.shape for _, b in demos}
    if len(outs) == 1:
        return next(iter(outs))
    rat = {(b.shape[0] / a.shape[0], b.shape[1] / a.shape[1]) for a, b in demos}
    if len(rat) == 1:
        r = next(iter(rat)); return (round(x.shape[0] * r[0]), round(x.shape[1] * r[1]))
    return None


def allowed_colours(t):
    demos, x = t.pairs[:-1], t.pairs[-1][0]
    return set(np.unique(np.concatenate([b.ravel() for _, b in demos] + [x.ravel()])).tolist())


def task_views(u):
    augs = augmentations(NV, seed_of("v2-eval-views", u))
    return [D8IDX[(a[0], a[1])] for a in augs]


def cands(u):
    rec = W[u]; d8 = task_views(u); t = TASK[u]
    es, ac = expected_shape(t), allowed_colours(t)
    by = defaultdict(list)
    for v in range(NV):
        i = rec["pred"][1][v]
        if i >= 0:
            by[rec["grids"][i]].append(v)
    q1 = lambda v: rec["q"][0][v]; q2 = lambda v: rec["q"][1][v]
    g1 = lambda v: None if rec["pred"][0][v] < 0 else rec["grids"][rec["pred"][0][v]]
    out = []
    for g, vs in by.items():
        arr = parse(g)
        out.append({"grid": g, "correct": g == rec["target"], "views": vs, "count": len(vs), "qvote": float(sum(sig(q2(v)) for v in vs)),
                    "mean_q2": float(np.mean([q2(v) for v in vs])), "max_q2": float(max(q2(v) for v in vs)), "mean_q1": float(np.mean([q1(v) for v in vs])),
                    "stab12": float(np.mean([g1(v) == g for v in vs])), "identity_view": 0 in vs, "d8_classes": len({d8[v] for v in vs}),
                    "shape_ok": None if es is None else (arr.shape == tuple(es)), "colours_ok": set(np.unique(arr).tolist()) <= ac,
                    "n_colours": int(len(np.unique(arr)))})
    win = max(out, key=lambda c: c["qvote"]) if out else None
    for c in out:
        w = parse(win["grid"]); a = parse(c["grid"])
        c["hamming_to_winner"] = float((a != w).mean()) if a.shape == w.shape else 1.0
        c["is_winner"] = c is win
    return out, d8


C, VIEWD8 = {}, {}
for u in W:
    C[u], VIEWD8[u] = cands(u)
R = {"n_tasks": len(C)}
win_ok = {u: max(C[u], key=lambda c: c["qvote"])["correct"] if C[u] else False for u in C}
oracle = {u: any(c["correct"] for c in C[u]) for u in C}
minority = [u for u in C if oracle[u] and not win_ok[u]]
R["qvote_35"] = round(float(np.mean(list(win_ok.values()))), 4); R["oracle_35"] = round(float(np.mean(list(oracle.values()))), 4)
R["n_minority_correct_tasks"] = len(minority)
R["minority_by_family"] = dict(Counter(fam[u] for u in minority))

# 1. transformations producing correct answers
def view_correct(u):
    rec = W[u]
    return [rec["pred"][1][v] >= 0 and rec["grids"][rec["pred"][1][v]] == rec["target"] for v in range(NV)]
VC = {u: view_correct(u) for u in W}
trans = {}
for f in sorted(set(fam.values())):
    us = [u for u in W if fam[u] == f]
    rate = np.zeros(8); n = np.zeros(8)
    for u in us:
        for v in range(NV):
            rate[VIEWD8[u][v]] += VC[u][v]; n[VIEWD8[u][v]] += 1
    mus = [u for u in minority if fam[u] == f]
    minc = Counter(VIEWD8[u][v] for u in mus for v in range(NV) if VC[u][v])
    trans[f] = {"p_view_correct_by_d8": [round(float(r / max(1, k)), 3) for r, k in zip(rate, n)],
                "identity_view_correct_rate": round(float(np.mean([VC[u][0] for u in us])), 3),
                "n_minority_tasks": len(mus), "correct_views_in_minority_tasks_by_d8": [int(minc.get(i, 0)) for i in range(8)],
                "correct_views_per_minority_task": round(float(np.mean([sum(VC[u]) for u in mus])), 2) if mus else None}
R["d8_classes"] = [str(x) for x in D8]
R["transformations"] = trans

# 2. predictability across instances (2-fold by task), family prior vs pooled prior
rng = np.random.default_rng(20270103); fold = {u: int(rng.integers(2)) for u in sorted(W)}
def prior(us):
    r = np.zeros(8); n = np.zeros(8)
    for u in us:
        for v in range(NV):
            r[VIEWD8[u][v]] += VC[u][v]; n[VIEWD8[u][v]] += 1
    return (r + 1) / (n + 2)
pred = {}
for scope in ("family_prior", "pooled_prior"):
    aucs = defaultdict(list)
    for k in (0, 1):
        for f in sorted(set(fam.values())):
            tr = [u for u in W if fold[u] != k and (fam[u] == f or scope == "pooled_prior")]
            te = [u for u in W if fold[u] == k and fam[u] == f]
            p = prior(tr)
            for u in te:
                sc = [p[VIEWD8[u][v]] for v in range(NV)]
                a = S.auroc([s for s, c in zip(sc, VC[u]) if c], [s for s, c in zip(sc, VC[u]) if not c])
                if a is not None:
                    aucs[f].append(a)
    pred[scope] = {f: (round(float(np.mean(v)), 3), len(v)) for f, v in sorted(aucs.items())}
    pred[scope]["ALL"] = round(float(np.mean([a for v in aucs.values() for a in v])), 3)
R["view_correctness_predictability_within_task_auroc"] = pred

# 3. correct minority candidates vs other non-winning candidates (inference-only features)
FEAT = ["count", "qvote", "mean_q2", "max_q2", "mean_q1", "stab12", "d8_classes", "identity_view", "shape_ok", "colours_ok", "hamming_to_winner", "n_colours"]
feat_res = {}
for f_ in FEAT:
    aucs, beats_winner = [], []
    for u in minority:
        cor = [c for c in C[u] if c["correct"]]; oth = [c for c in C[u] if not c["correct"] and not c["is_winner"]]
        w = next(c for c in C[u] if c["is_winner"])
        val = lambda c: (-1 if c[f_] is None else float(c[f_]))
        a = S.auroc([val(c) for c in cor], [val(c) for c in oth])
        if a is not None:
            aucs.append(a)
        beats_winner.append(np.mean([val(c) > val(w) for c in cor]))
    feat_res[f_] = {"auroc_correct_minority_vs_other_nonwinners": round(float(np.mean(aucs)), 3) if aucs else None, "n": len(aucs),
                    "frac_correct_above_winner": round(float(np.mean(beats_winner)), 3)}
R["minority_candidate_features"] = feat_res
sh = [(c["shape_ok"], c["correct"]) for u in C for c in C[u] if c["shape_ok"] is not None]
R["shape_colour_rules"] = {"tasks_with_shape_rule": sum(1 for u in C if expected_shape(TASK[u]) is not None),
                           "p_correct_given_shape_ok": round(float(np.mean([y for s, y in sh if s])), 3),
                           "p_correct_given_shape_bad": round(float(np.mean([y for s, y in sh if not s])), 3),
                           "winner_shape_bad_in_minority_tasks": int(sum(1 for u in minority if next(c for c in C[u] if c["is_winner"])["shape_ok"] is False)),
                           "winner_colours_bad_in_minority_tasks": int(sum(1 for u in minority if not next(c for c in C[u] if c["is_winner"])["colours_ok"]))}

# 4. predicting vote failure (task level)
def tfeat(u):
    cs = C[u]; n = NV
    counts = sorted([c["count"] for c in cs], reverse=True) + [0]
    qv = sorted([c["qvote"] for c in cs], reverse=True) + [0]
    p = np.array([c["count"] for c in cs]) / max(1, sum(c["count"] for c in cs))
    allq = np.array(W[u]["q"][1])
    return {"n_candidates": len(cs), "winner_vote_share": counts[0] / n, "vote_margin": (counts[0] - counts[1]) / n, "qvote_margin": qv[0] - qv[1],
            "vote_entropy": float(-(p * np.log(p)).sum()) if len(p) else 0.0, "winner_mean_q": float(max(cs, key=lambda c: c["qvote"])["mean_q2"]),
            "frac_views_q_pos": float((allq > 0).mean()), "mean_q_all_views": float(allq.mean()), "n_invalid_views": int(sum(i < 0 for i in W[u]["pred"][1]))}
TF = {u: tfeat(u) for u in C if C[u]}
fail = {u: not win_ok[u] for u in TF}
fixable = {u: (not win_ok[u]) and oracle[u] for u in TF}
fr = {}
for k in next(iter(TF.values())):
    hi = lambda pick: S.auroc([TF[u][k] for u in TF if pick(u)], [TF[u][k] for u in TF if not pick(u)])
    fr[k] = {"auroc_predicts_vote_failure": round(hi(lambda u: fail[u]), 3),
             "auroc_fixable_failure_vs_correct": round(S.auroc([TF[u][k] for u in TF if fixable[u]], [TF[u][k] for u in TF if win_ok[u]]), 3),
             "auroc_fixable_vs_unfixable_failure": round(S.auroc([TF[u][k] for u in TF if fixable[u]], [TF[u][k] for u in TF if fail[u] and not fixable[u]]), 3)}
R["vote_failure_prediction"] = fr
R["task_counts"] = {"qvote_correct": int(sum(win_ok[u] for u in TF)), "fixable_failures": int(sum(fixable.values())),
                    "unfixable_failures": int(sum(fail[u] and not fixable[u] for u in TF))}
(ROOT / "runs_lrsi/v2/views35_deep.json").write_text(json.dumps(R, indent=1))
print(json.dumps({k: v for k, v in R.items() if k != "transformations"}, indent=1))
for f in FOCUS + [x for x in trans if x not in FOCUS]:
    print(f, trans[f])
