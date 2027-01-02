"""Analysis of the 35-view control against the 8-view rules (reads files only)."""
import json, sys
from collections import Counter, defaultdict
from pathlib import Path
import numpy as np
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / "scripts"))
import lrsi_v2_eval_full as E  # noqa: E402
import lrsi_v2_selection_analysis as S  # noqa: E402
D = ROOT / "runs_lrsi/v2/eval_full"
W = {json.loads(l)["uid"]: json.loads(l) for l in (D / "views35.jsonl").read_text().splitlines() if l.strip()}
A = {json.loads(l)["uid"]: json.loads(l) for l in (D / "phaseA.jsonl").read_text().splitlines() if l.strip()}
DC = {json.loads(l)["uid"]: json.loads(l) for l in (D / "demo_consistency.jsonl").read_text().splitlines() if l.strip()}
meta = E.metadata(); fam = {u: meta[u]["family"] for u in W}
def sig(x): return 1 / (1 + np.exp(-x))
def pick(rec, nv, rule):
    by = {}
    for v in range(nv):
        i = rec["pred"][1][v]
        if i < 0: continue
        g = rec["grids"][i]; q = rec["q"][1][v]
        e = by.setdefault(g, [0, 0.0]); e[0] += 1; e[1] += sig(q)
    if not by: return None, False
    key = (lambda kv: kv[1][0]) if rule == "vote" else (lambda kv: kv[1][1])
    best = None
    for kv in by.items():
        if best is None or key(kv) > key(best): best = kv
    return best[0], any(g == rec["target"] for g in by)
res = {}; ok = defaultdict(dict)
for nv in (8, 16, 24, 35):
    for rule in ("vote", "qvote"):
        name = f"{nv}x2_{rule}"
        for u, rec in W.items():
            g, orc = pick(rec, nv, rule); ok[name][u] = (g == rec["target"]); ok[f"{nv}x2_oracle"][u] = orc
        res[name] = round(float(np.mean(list(ok[name].values()))), 4)
    res[f"{nv}x2_oracle"] = round(float(np.mean(list(ok[f"{nv}x2_oracle"].values()))), 4)
# consistency check: 8x2 vote from this run vs Phase A
ok["phaseA_8x2_vote"] = {u: S.choose(S.candidates(A[u]), "R0_vote")["correct"] for u in W}
# R8 (8 views + demonstration consistency), recomputed as in step 0
sys.argv = ["x"]
import lrsi_v2_step0_analysis as Z  # noqa: E402  (module computes C with dc features on import)
ok["8x2_R8_dc"] = {u: Z.first_max(Z.C[u], Z.RULES["R8"])["correct"] for u in W}
ok["8x2_R3"] = {u: Z.first_max(Z.C[u], Z.RULES["R3_qvote"])["correct"] for u in W}
def paired(a, b):
    g = sum(1 for u in W if ok[b][u] and not ok[a][u]); l = sum(1 for u in W if ok[a][u] and not ok[b][u])
    return {"gained": g, "lost": l, "p": round(S.mcnemar(g, l), 4)}
out = {"n_tasks": len(W), "accuracy": res,
       "check_8x2_vote_matches_phaseA": {"this_run": res["8x2_vote"], "phaseA": round(float(np.mean(list(ok["phaseA_8x2_vote"].values()))), 4),
                                         "disagreements": sum(ok["8x2_vote"][u] != ok["phaseA_8x2_vote"][u] for u in W)},
       "8x2_R3": round(float(np.mean(list(ok["8x2_R3"].values()))), 4), "8x2_R8_dc": round(float(np.mean(list(ok["8x2_R8_dc"].values()))), 4),
       "paired": {"35x2_vote_vs_8x2_vote": paired("8x2_vote", "35x2_vote"), "35x2_qvote_vs_8x2_R3": paired("8x2_R3", "35x2_qvote"),
                  "35x2_qvote_vs_8x2_R8_dc (matched compute)": paired("8x2_R8_dc", "35x2_qvote"),
                  "35x2_vote_vs_8x2_R8_dc (matched compute)": paired("8x2_R8_dc", "35x2_vote"),
                  "16x2_qvote_vs_8x2_R3": paired("8x2_R3", "16x2_qvote")}}
pf = {}
for f in sorted(set(fam.values())):
    us = [u for u in W if fam[u] == f]
    pf[f] = {k: round(float(np.mean([ok[k][u] for u in us])), 3) for k in ("8x2_vote", "8x2_R3", "8x2_R8_dc", "35x2_vote", "35x2_qvote", "35x2_oracle")}
out["per_family"] = pf
(ROOT / "runs_lrsi/v2/views35_analysis.json").write_text(json.dumps(out, indent=1))
print(json.dumps({k: v for k, v in out.items() if k != "per_family"}, indent=1))
for f, v in sorted(pf.items(), key=lambda kv: kv[1]["35x2_qvote"] - kv[1]["8x2_R3"], reverse=True): print(f, v)
