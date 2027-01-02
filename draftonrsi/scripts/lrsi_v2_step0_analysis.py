"""Step 0 analyses as preregistered (reports/LOOPED_RSI_V2_SELECTION_STUDY.md, step 0). Reads files only."""
import json, sys
from collections import Counter
from pathlib import Path
import numpy as np
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / "scripts"))
import lrsi_v2_selection_analysis as S  # noqa: E402

D = ROOT / "runs_lrsi" / "v2" / "eval_full"
A = {json.loads(l)["uid"]: json.loads(l) for l in (D / "phaseA.jsonl").read_text().splitlines() if l.strip()}
DC = {json.loads(l)["uid"]: json.loads(l) for l in (D / "demo_consistency.jsonl").read_text().splitlines() if l.strip()}
T = json.loads((D / "demo_consistency_timing.json").read_text())

def cands(u):
    rec = A[u]; cs = S.candidates(rec)
    ex, lo = DC[u]["dc_exact_per_view"], DC[u]["dc_loss_per_view"]
    for c in cs:
        vs = [v for v in range(S.VN) if rec["pred"][S.L - 1][v] >= 0 and rec["grids"][rec["pred"][S.L - 1][v]] == c["grid"]]
        c["dc_exact"] = float(np.mean([ex[v] for v in vs])); c["dc_exact_max"] = float(max(ex[v] for v in vs)); c["dc_exact_sum"] = float(sum(ex[v] for v in vs))
        c["neg_dc_loss"] = -float(np.mean([lo[v] for v in vs])); c["neg_dc_loss_max"] = -float(min(lo[v] for v in vs))
    return cs

C = {u: cands(u) for u in A}
mixed = [u for u in C if any(c["correct"] for c in C[u]) and any(not c["correct"] for c in C[u])]
def first_max(cs, key):
    best, bk = None, None
    for c in cs:
        k = key(c)
        if bk is None or k > bk: best, bk = c, k
    return best
RULES = {
    "R0_vote": lambda c: (c["count"],), "R3_qvote": lambda c: (c["qvote"],),
    "R8": lambda c: (c["qvote"] * (0.5 + c["dc_exact"]),), "R9": lambda c: (c["dc_exact"], c["qvote"]), "R10": lambda c: (c["qvote"], c["dc_exact"]),
    "R8L": lambda c: (c["qvote"] * np.exp(c["neg_dc_loss"]),), "R9L": lambda c: (c["neg_dc_loss"], c["qvote"]), "R10L": lambda c: (c["qvote"], c["neg_dc_loss"]),
    "DC_exact_only": lambda c: (c["dc_exact"],), "DC_loss_only": lambda c: (c["neg_dc_loss"],)}
# note: R8L (qvote x exp(-loss)) is the loss analogue of R8's multiplicative form; defined with the rules before results were read
out = {"n_tasks": len(C), "n_mixed": len(mixed), "compute": T}
def ok(u, r): return first_max(C[u], RULES[r])["correct"]
oracle = np.mean([any(c["correct"] for c in C[u]) for u in C]); vote = np.mean([ok(u, "R0_vote") for u in C])
for scope, us in (("mixed", mixed), ("all", list(C))):
    res = {}
    for f in ("dc_exact", "neg_dc_loss", "dc_exact_max", "neg_dc_loss_max", "qvote", "count"):
        per = [S.auroc([c[f] for c in C[u] if c["correct"]], [c[f] for c in C[u] if not c["correct"]]) for u in us]
        per = [p for p in per if p is not None]
        pooled = S.auroc([c[f] for u in us for c in C[u] if c["correct"]], [c[f] for u in us for c in C[u] if not c["correct"]])
        res[f] = {"within_task_auroc": round(float(np.mean(per)), 4) if per else None, "n_tasks_with_both": len(per), "pooled_auroc": round(pooled, 4)}
    out[f"features_{scope}"] = res
    rr = {}
    for r in RULES:
        acc = float(np.mean([ok(u, r) for u in us]))
        g0 = sum(1 for u in us if ok(u, r) and not ok(u, "R0_vote")); l0 = sum(1 for u in us if ok(u, "R0_vote") and not ok(u, r))
        g3 = sum(1 for u in us if ok(u, r) and not ok(u, "R3_qvote")); l3 = sum(1 for u in us if ok(u, "R3_qvote") and not ok(u, r))
        rr[r] = {"accuracy": round(acc, 4), "vs_vote": {"gained": g0, "lost_overturned": l0, "p": round(S.mcnemar(g0, l0), 4)},
                 "vs_R3": {"gained": g3, "lost": l3, "p": round(S.mcnemar(g3, l3), 4)}}
        if scope == "all":
            rr[r]["gap_recovered"] = round((acc - vote) / (oracle - vote), 3)
    out[f"rules_{scope}"] = rr
# 2a: pairs R3 orders wrongly (wrong candidate scored >= correct) -- does dc order them correctly?
pairs = [(cc, cw) for u in mixed for cc in C[u] if cc["correct"] for cw in C[u] if not cw["correct"] and cw["qvote"] >= cc["qvote"]]
out["pairs_misordered_by_R3"] = {"n": len(pairs), "dc_exact_orders_correctly": round(float(np.mean([cc["dc_exact"] > cw["dc_exact"] for cc, cw in pairs])), 4),
                                 "dc_exact_ties": round(float(np.mean([cc["dc_exact"] == cw["dc_exact"] for cc, cw in pairs])), 4),
                                 "neg_dc_loss_orders_correctly": round(float(np.mean([cc["neg_dc_loss"] > cw["neg_dc_loss"] for cc, cw in pairs])), 4)}
# 3: vote misses
miss = [u for u in C if any(c["correct"] for c in C[u]) and not ok(u, "R0_vote")]
def top_dc(u, f):
    cs = C[u]; m = max(c[f] for c in cs); cor = next(c for c in cs if c["correct"])
    return "strict_top" if cor[f] == m and sum(c[f] == m for c in cs) == 1 else ("tied_top" if cor[f] == m else "not_top")
out["vote_misses"] = {"n": len(miss), "correct_has_highest_dc_exact": dict(Counter(top_dc(u, "dc_exact") for u in miss)),
                      "correct_has_highest_neg_dc_loss": dict(Counter(top_dc(u, "neg_dc_loss") for u in miss)),
                      "picked_by": {r: int(sum(ok(u, r) for u in miss)) for r in ("R3_qvote", "R8", "R9", "R10", "R8L", "R9L", "R10L", "DC_exact_only", "DC_loss_only")}}
# 4: overturns of previously correct (vote-right) answers
right = [u for u in C if ok(u, "R0_vote")]
out["overturns_of_vote_correct"] = {"n_vote_correct": len(right), **{r: int(sum(not ok(u, r) for u in right)) for r in RULES if r != "R0_vote"}}
# 6: compute
s = T["s_per_task"]; per_view = (s["query_32x2"] - s["query_8x2"]) / 24
out["extra_compute"] = {"dc_seconds_per_task": s["demo_consistency_8x2"], "query_8x2_seconds": s["query_8x2"],
                        "ratio_to_query_pass": round(s["demo_consistency_8x2"] / s["query_8x2"], 2),
                        "marginal_seconds_per_extra_view": round(per_view, 4),
                        "equivalent_additional_views": round(s["demo_consistency_8x2"] / per_view, 1)}
(ROOT / "runs_lrsi" / "v2" / "selection_step0.json").write_text(json.dumps(out, indent=1))
print(json.dumps(out, indent=1))
