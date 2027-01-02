"""View-selection analysis (read-only; no model is run): the recorded predictions of experiments 1-3
(runs_lrsi/v2/eval_full/phaseA.jsonl, phaseB.jsonl). Main strategy: 8 views x 2 loops (the best equal-compute strategy; its
oracle-final minus vote gap is the ~9.8-point selection gap). Candidates = the distinct loop-2 answers of the 8 views.

Label-free candidate features (deployable at 8x2): vote count; mean and max q at loop 2 over the views giving it; q at loop 1;
confidence change q2 - q1; loop-1 -> loop-2 stability of its views; support over the 16 (view, loop<=2) predictions; whether the
identity view gives it. Reference-only (needs 8x16 compute): the fraction of loops 1..16 on which its views give it.
Rules are fixed in advance (R0-R7). Per-family rule choice is evaluated by 2-fold cross-validation over tasks (choose on one half,
score on the other), so no number here is selected on the data it reports.
"""
import json
import sys
from collections import Counter, defaultdict
from math import comb
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / "scripts"))
import lrsi_v2_eval_full as E  # noqa: E402

D = ROOT / "runs_lrsi" / "v2" / "eval_full"
VN, L = 8, 2


def sig(x):
    return 1.0 / (1.0 + np.exp(-np.asarray(x, float)))


def candidates(rec):
    """Distinct loop-L answers of the first VN views, with label-free features and the (analysis-only) correctness label."""
    tgt = rec["target"]
    g = lambda loop, v: None if rec["pred"][loop - 1][v] < 0 else rec["grids"][rec["pred"][loop - 1][v]]
    q = lambda loop, v: rec["q"][loop - 1][v]
    by = defaultdict(list)
    for v in range(VN):
        c = g(L, v)
        if c is not None:
            by[c].append(v)
    out = []
    for c, vs in by.items():
        support = sum(1 for v in range(VN) for loop in (1, 2) if g(loop, v) == c)
        longrun = np.mean([np.mean([g(k, v) == c for k in range(1, 17)]) for v in vs])
        out.append({"grid": c, "correct": c == tgt, "count": len(vs), "mean_q2": float(np.mean([q(2, v) for v in vs])),
                    "max_q2": float(max(q(2, v) for v in vs)), "mean_q1": float(np.mean([q(1, v) for v in vs])),
                    "dq": float(np.mean([q(2, v) - q(1, v) for v in vs])), "stab12": float(np.mean([g(1, v) == c for v in vs])),
                    "support": support, "identity": 0 in vs, "qvote": float(np.sum(sig([q(2, v) for v in vs]))),
                    "stabvote": float(sum(1 + (g(1, v) == c) for v in vs)), "longrun_ref": float(longrun)})
    return out


FEATURES = ["count", "mean_q2", "max_q2", "mean_q1", "dq", "stab12", "support", "qvote", "stabvote", "longrun_ref"]
RULES = {   # fixed before looking at results; each returns a sort key (higher = chosen); ties broken by view order (list order)
    "R0_vote": lambda c: (c["count"],),
    "R1_max_mean_q": lambda c: (c["mean_q2"],),
    "R2_max_max_q": lambda c: (c["max_q2"],),
    "R3_q_weighted_vote": lambda c: (c["qvote"],),
    "R4_support_loops12": lambda c: (c["support"],),
    "R5_vote_then_q": lambda c: (c["count"], c["mean_q2"]),
    "R6_stability_weighted_vote": lambda c: (c["stabvote"],),
    "R7_vote_if_repeated_else_q": None,   # special: vote if the top count >= 2, else the max-q candidate
}


def choose(cands, rule):
    if not cands:
        return None
    if rule == "R7_vote_if_repeated_else_q":
        top = max(c["count"] for c in cands)
        key = (lambda c: (c["count"], c["mean_q2"])) if top >= 2 else (lambda c: (c["mean_q2"],))
    else:
        key = RULES[rule]
    best, bk = None, None
    for c in cands:                                  # first maximum in view order (deterministic, like Counter.most_common)
        k = key(c)
        if bk is None or k > bk:
            best, bk = c, k
    return best


def auroc(pos, neg):
    if not pos or not neg:
        return None
    pos, neg = np.asarray(pos, float), np.asarray(neg, float)
    return float(((pos[:, None] > neg[None, :]).mean() + 0.5 * (pos[:, None] == neg[None, :]).mean()))


def mcnemar(g, l):
    n = g + l
    return 1.0 if n == 0 else min(1.0, 2 * sum(comb(n, k) for k in range(0, min(g, l) + 1)) / 2 ** n)


def main():
    meta = E.metadata()
    A = [json.loads(l) for l in (D / "phaseA.jsonl").read_text().splitlines() if l.strip()]
    C = {r["uid"]: candidates(r) for r in A}
    fam = {r["uid"]: meta[r["uid"]]["family"] for r in A}
    R = {"n_tasks": len(A), "strategy": f"{VN}x{L}"}
    oracle = np.mean([any(c["correct"] for c in C[u]) for u in C]); vote = np.mean([bool(choose(C[u], "R0_vote") and choose(C[u], "R0_vote")["correct"]) for u in C])
    R["oracle_final"], R["vote"], R["gap"] = round(float(oracle), 4), round(float(vote), 4), round(float(oracle - vote), 4)
    mixed = [u for u in C if any(c["correct"] for c in C[u]) and any(not c["correct"] for c in C[u])]
    R["n_mixed_tasks"] = len(mixed)
    R["n_tasks_by_type"] = {"all_candidates_wrong": sum(1 for u in C if not any(c["correct"] for c in C[u])),
                            "single_correct_candidate_only": sum(1 for u in C if len(C[u]) == 1 and C[u][0]["correct"]), "mixed": len(mixed)}
    # 1 + 3: within-task ranking of each feature on mixed tasks (pairwise correct-vs-wrong within the task, averaged over tasks)
    wt = {}
    for f in FEATURES:
        per = [auroc([c[f] for c in C[u] if c["correct"]], [c[f] for c in C[u] if not c["correct"]]) for u in mixed]
        top1 = np.mean([max(C[u], key=lambda c: c[f])["correct"] for u in mixed])
        wt[f] = {"within_task_auroc": round(float(np.mean([p for p in per if p is not None])), 4), "top1_on_mixed": round(float(top1), 4)}
    R["within_task_feature_ranking_mixed"] = wt
    pooled = {f: round(auroc([c[f] for u in C for c in C[u] if c["correct"]], [c[f] for u in C for c in C[u] if not c["correct"]]), 4) for f in FEATURES}
    R["pooled_candidate_auroc_all_tasks"] = pooled
    # 2: where does the correct candidate sit when the vote is wrong but some view is right
    miss = [u for u in C if any(c["correct"] for c in C[u]) and not choose(C[u], "R0_vote")["correct"]]
    pos = Counter()
    for u in miss:
        cs = sorted(C[u], key=lambda c: -c["count"]); cor = next(c for c in cs if c["correct"])
        top = cs[0]["count"]
        if cor["count"] == top:
            pos["tied_with_winner"] += 1
        elif cor["count"] == 1:
            pos["unique_answer"] += 1
        elif cor["count"] == sorted({c["count"] for c in cs}, reverse=True)[1]:
            pos["second_most_common"] += 1
        else:
            pos["minority_repeated"] += 1
    R["vote_misses"] = {"n": len(miss), "correct_candidate_position": dict(pos),
                        "winner_count_dist": dict(Counter(max(c["count"] for c in C[u]) for u in miss)),
                        "correct_count_dist": dict(Counter(next(c for c in C[u] if c["correct"])["count"] for u in miss))}
    # 5: fixed rules on all tasks, share of the gap recovered, paired vs the vote
    base = {u: choose(C[u], "R0_vote")["correct"] for u in C}
    rules = {}
    for r in RULES:
        ok = {u: bool(choose(C[u], r) and choose(C[u], r)["correct"]) for u in C}
        g = sum(1 for u in C if ok[u] and not base[u]); l = sum(1 for u in C if base[u] and not ok[u])
        acc = np.mean(list(ok.values()))
        rules[r] = {"accuracy": round(float(acc), 4), "gap_recovered": round(float((acc - vote) / (oracle - vote)), 3),
                    "vs_vote": {"gained": g, "lost": l, "p_mcnemar": round(mcnemar(g, l), 4)}}
    R["rules"] = rules
    # 4: per-family best rule (descriptive) and 2-fold cross-validated per-family choice (honest)
    fams = sorted(set(fam.values()))
    per_f = {}
    for f in fams:
        us = [u for u in C if fam[u] == f]
        per_f[f] = {r: round(float(np.mean([bool(choose(C[u], r) and choose(C[u], r)["correct"]) for u in us])), 4) for r in RULES}
        per_f[f]["oracle"] = round(float(np.mean([any(c["correct"] for c in C[u]) for u in us])), 4)
    R["per_family_rule_accuracy"] = per_f
    rng = np.random.default_rng(20270102)
    uids = sorted(C); folds = {u: int(b) for u, b in zip(uids, rng.integers(0, 2, len(uids)))}
    cv_ok = {}
    for k in (0, 1):
        for f in fams:
            train = [u for u in uids if fam[u] == f and folds[u] != k]; test = [u for u in uids if fam[u] == f and folds[u] == k]
            best = max(RULES, key=lambda r: (np.mean([bool(choose(C[u], r) and choose(C[u], r)["correct"]) for u in train]), r == "R0_vote"))
            for u in test:
                cv_ok[u] = bool(choose(C[u], best) and choose(C[u], best)["correct"])
    cva = np.mean(list(cv_ok.values()))
    g = sum(1 for u in C if cv_ok[u] and not base[u]); l = sum(1 for u in C if base[u] and not cv_ok[u])
    R["per_family_rule_choice_cv"] = {"accuracy": round(float(cva), 4), "gap_recovered": round(float((cva - vote) / (oracle - vote)), 3),
                                      "vs_vote": {"gained": g, "lost": l, "p_mcnemar": round(mcnemar(g, l), 4)},
                                      "note": "2-fold over tasks; the rule is chosen per family on one fold and scored on the other"}
    # 6: demonstration consistency (label-free) vs query correctness, from experiment 3 (identity view, before refinement)
    pb = D / "phaseB.jsonl"
    if pb.exists():
        B = [json.loads(l) for l in pb.read_text().splitlines() if l.strip()]
        dex = [np.mean([d["exact_halt"] for d in b["before"]["demos"]]) for b in B]
        dls = [np.mean([d["loss16"] for d in b["before"]["demos"]]) for b in B]
        qok = [b["before"]["query"]["exact_halt"] for b in B]; qq = [b["before"]["query"]["q_halt"] for b in B]
        allrep = [all(d["exact_halt"] for d in b["before"]["demos"]) for b in B]
        R["demo_consistency_identity_view"] = {
            "n_tasks": len(B), "note": "373 experiment-3 tasks (271 uncertain + 102 confident, so not a random sample); identity view only",
            "auroc_demo_exact_for_query_exact": round(auroc([x for x, y in zip(dex, qok) if y], [x for x, y in zip(dex, qok) if not y]), 4),
            "auroc_neg_demo_loss_for_query_exact": round(auroc([-x for x, y in zip(dls, qok) if y], [-x for x, y in zip(dls, qok) if not y]), 4),
            "auroc_q_for_query_exact_same_tasks": round(auroc([x for x, y in zip(qq, qok) if y], [x for x, y in zip(qq, qok) if not y]), 4),
            "p_query_exact_if_all_demos_reproduced": round(float(np.mean([y for y, a in zip(qok, allrep) if a])), 4) if any(allrep) else None,
            "p_query_exact_otherwise": round(float(np.mean([y for y, a in zip(qok, allrep) if not a])), 4),
            "n_all_demos_reproduced": int(sum(allrep))}
    (ROOT / "runs_lrsi" / "v2" / "selection_analysis.json").write_text(json.dumps(R, indent=1))
    print(json.dumps({k: R[k] for k in R if k not in ("per_family_rule_accuracy",)}, indent=1))


if __name__ == "__main__":
    main()
