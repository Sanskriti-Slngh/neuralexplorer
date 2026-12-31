"""Pilot analysis (results/modelrsi/step5_pilot/PREREG.md, "What the pilot decides"). CPU only. Writes analysis.json.
  per arm and learner: sealed familiar and unfamiliar gains, practice gain, compute, full checks, verification efficiency
  variance: per-arm SD across learners, SD of paired differences for the preregistered contrasts, D2 single-candidate outcome SD
  power: main-run MDE (80% power, two-sided alpha .05, Holm over the 5 contrasts) for n learners; the n needed for MDE 0.03
No superiority claim: effect sizes with their uncertainty only."""
import json
import math
import os
import statistics as st
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from mrsi.ledger import rows  # noqa: E402

ROOT = os.path.join(os.path.dirname(__file__), "../../results/modelrsi/step5_pilot")
S5 = os.path.join(os.path.dirname(__file__), "../../results/modelrsi/step5")
CONTRASTS = [("G3", "R-only"), ("G3", "N-only"), ("G3", "B-hpo"), ("G4", "G3"), ("G2", "G1")]


def z(p):
    lo, hi = -10.0, 10.0
    for _ in range(100):
        m = (lo + hi) / 2
        lo, hi = (m, hi) if 0.5 * (1 + math.erf(m / math.sqrt(2))) < p else (lo, m)
    return (lo + hi) / 2


def mde(sd, n, m=len(CONTRASTS), alpha=0.05, power=0.8):
    """Normal approximation (the pilot is too small for a t-based figure to mean more)."""
    return (z(1 - alpha / (2 * m)) + z(power)) * sd / math.sqrt(n) if sd and n else None


def n_for(sd, target=0.03, m=len(CONTRASTS)):
    return math.ceil(((z(1 - 0.05 / (2 * m)) + z(0.8)) * sd / target) ** 2) if sd else None


def main():
    A = [r for r in rows(f"{ROOT}/arms.jsonl") if r.get("status") == "ok"]
    skipped = [r for r in rows(f"{ROOT}/arms.jsonl") if r.get("status") != "ok"]
    by = {}
    for r in A:
        by.setdefault(r["arm"], {})[r["learner"]] = r
    per = {a: {l: {"sealed_familiar": r["sealed_gain"]["gen_sealed"], "sealed_unfamiliar": r["sealed_gain"]["gen_unfamiliar"],
                   "practice_gain": sum(e.get("change", 0) for e in r["rounds"] if e.get("kept")), "spent_units": r["spent_units"],
                   "full_checks": r["full_checks"], "gpu_s": r["gpu_s"],
                   "sealed_gain_per_check": r["sealed_gain"]["gen_sealed"] / r["full_checks"] if r["full_checks"] else None,
                   "retention_change": r["sealed"]["gen_sealed"]["final"]["retention"] - r["sealed"]["gen_sealed"]["start"]["retention"],
                   "transfer_change": r["sealed"]["gen_sealed"]["final"]["transfer"] - r["sealed"]["gen_sealed"]["start"]["transfer"],
                   "final_changes": r["final_digest"] != r["start_digest"]} for l, r in ls.items()} for a, ls in by.items()}
    arm_sd = {a: (st.stdev([v["sealed_familiar"] for v in ls.values()]) if len(ls) > 1 else None) for a, ls in per.items()}
    contrasts = {}
    for a, b in CONTRASTS:
        common = sorted(set(per.get(a, {})) & set(per.get(b, {})))
        d = [per[a][l]["sealed_familiar"] - per[b][l]["sealed_familiar"] for l in common]
        contrasts[f"{a} - {b}"] = {"learners": common, "differences": d, "mean": st.mean(d) if d else None, "sd": st.stdev(d) if len(d) > 1 else None}
    d2 = [o["full_change"] for o in rows(f"{S5}/d2_outcomes.jsonl") if "full_change" in o]
    d2_sd = st.stdev(d2) if len(d2) > 1 else None
    sds = [c["sd"] for c in contrasts.values() if c["sd"]]
    pooled = math.sqrt(st.mean([s * s for s in sds])) if sds else None
    use = pooled if pooled else (math.sqrt(2) * d2_sd if d2_sd else None)            # paired SD; fallback: two independent D2-like draws
    out = {"per_arm": per, "not_run": skipped, "arm_sd_sealed": arm_sd, "contrasts": contrasts, "d2_single_candidate_sd": d2_sd,
           "paired_sd_used_for_power": use, "paired_sd_source": "pilot contrasts" if pooled else "D2 (sqrt 2 x single-candidate SD)",
           "mde_by_learners": {n: mde(use, n) for n in (8, 12, 16, 24, 32)}, "learners_for_mde_0.03": n_for(use),
           "gpu_s": sum(r["s"] for r in rows(f"{ROOT}/gpu_ledger.jsonl"))}
    json.dump(out, open(f"{ROOT}/analysis.json", "w"), indent=1, default=str)
    print(json.dumps({k: out[k] for k in ("arm_sd_sealed", "contrasts", "d2_single_candidate_sd", "paired_sd_used_for_power", "mde_by_learners",
                                           "learners_for_mde_0.03", "gpu_s")}, indent=1, default=str))


if __name__ == "__main__":
    main()
