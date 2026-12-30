"""Task 9D analysis (Amendment 1, section 8). Exploratory; three task-stream seeds; provisional vs certified reported separately."""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from srsi_meta.stats import hier_bootstrap  # noqa: E402

OUT = Path(__file__).resolve().parent.parent / "runs9d"
PRIMARY = [f"S_in_r{r}" for r in (1, 2, 3, 4)] + [f"U_r{r}" for r in (1, 2, 3, 4)]
HELDNEW = [f"S_heldnew_r{r}" for r in (1, 2, 3, 4)] + ["orig_out"]
C9_PRIMARY = PRIMARY


def cos(a, b):
    a, b = np.asarray(a, float), np.asarray(b, float)
    na, nb = np.linalg.norm(a), np.linalg.norm(b)
    return float(a @ b / (na * nb)) if na > 0 and nb > 0 else None


def rep_summary(r):
    return {k: float(np.mean(r[k])) for k in ("aulc", "k1", "k8", "k16", "retention")}


def paired(a, b):
    return float(np.mean(np.asarray(a) - np.asarray(b)))           # positive = b better (residual lower)


def arm_analysis(A):
    hist = A["history"]; g1 = hist[0]["report"]; rows = []; accepted = []
    prev_rep = g1; prev_vec = None
    for h in hist[1:]:
        o = h["out"]; rep = h["report"]
        sel = o["selected"]; svec = o.get("selected_vec")
        props = {k: {"norm": v["proposal_norm"], "cos_first_neg_grad": v["log"].get("cos_with_first_neg_grad")} for k, v in o["proposals"].items()}
        row = {"gen": h["gen"], "selected": sel, "decision": o.get("decision"), "shared_with_C": o.get("shared_with_C"),
               "head": h["head"], "n_candidates": o["n_candidates"], "grad_task_evals": o["grad_task_evals"],
               "curve_task_evals": o["curve_task_evals_selection"] + o["curve_task_evals_acceptance"], "retention_task_evals": o["retention_task_evals"],
               "cpu_s": {"proposals": o["cpu_s_proposals"], "selection": o.get("cpu_s_selection"), "generation_total": o["cpu_s"], "reporting": o.get("cpu_s_reporting", 0.0)},
               "proposals": props, "selection_aulc": o["selection_aulc"],
               "report": rep_summary(rep),
               "report_gain_vs_prev_head": {k: paired(prev_rep[k], rep[k]) for k in ("aulc", "k8", "k16", "retention")},
               "report_gain_vs_G1": {k: paired(g1[k], rep[k]) for k in ("aulc", "k8", "k16", "retention")}}
        if "provisional" in o:
            row["acceptance_set"] = o["provisional"]; row["certification"] = {"status": o["certification"]["status"], "certified": o["certification"]["certified"],
                                                                                "e_values": o["certification"]["summary"]["e_values"]}
        if sel != "no_change" and svec is not None and any(svec):
            row["cos_selected_vs_previous_selected"] = cos(svec, prev_vec) if prev_vec is not None else None
            prev_vec = svec
        if o.get("decision", "").startswith("accepted"):
            accepted.append({"gen": h["gen"], "acceptance_aulc_gain": o["provisional"]["aulc_gain"], "report_aulc_gain_at_acceptance": row["report_gain_vs_prev_head"]["aulc"]})
        rows.append(row); prev_rep = rep
    final = hist[-1]["report"]
    for a in accepted:                                                  # persistence: the accepted head's reporting gain at the end
        a["report_aulc_gain_vs_G1_at_end"] = paired(g1["aulc"], final["aulc"])
    return {"generations": rows, "accepted": accepted, "n_accepted": len(accepted), "final_report_vs_G1": {k: paired(g1[k], final[k]) for k in ("aulc", "k1", "k8", "k16", "retention")},
            "compute": {"grad_task_evals": sum(r["grad_task_evals"] for r in rows), "candidates": sum(r["n_candidates"] for r in rows),
                        "curve_task_evals": sum(r["curve_task_evals"] for r in rows), "retention_task_evals": sum(r["retention_task_evals"] for r in rows),
                        "cpu_s_proposals": sum(r["cpu_s"]["proposals"] for r in rows), "cpu_s_generation_total": sum(r["cpu_s"]["generation_total"] for r in rows),
                        "cpu_s_reporting": sum(r["cpu_s"]["reporting"] for r in rows), "shared_generations": sum(bool(r["shared_with_C"]) for r in rows)}}


def final_contrasts(F, seeds):
    if not F:
        return {}
    P = F["primary_9d"]
    def vec(key, sets, m):
        return np.concatenate([[x[m] for x in P[key][s]] for s in sets])
    out = {}
    for m in ("aulc", "k8", "k16", "k1"):
        out[m] = {}
        for arm in ("B", "C", "D"):
            keys = [f"{arm}_s{s}" for s in seeds if f"{arm}_s{s}" in P]
            if keys:
                out[m][f"{arm}_vs_A_primary"] = hier_bootstrap([vec("A", PRIMARY, m) - vec(k, PRIMARY, m) for k in keys])
                out[m][f"{arm}_vs_A_heldnew"] = hier_bootstrap([vec("A", HELDNEW, m) - vec(k, HELDNEW, m) for k in keys])
        for x, y in (("C", "D"), ("B", "D"), ("B", "C")):
            ks = [s for s in seeds if f"{x}_s{s}" in P and f"{y}_s{s}" in P]
            if ks:
                out[m][f"{y}_minus_{x}_primary(positive={y} better)"] = hier_bootstrap([vec(f"{x}_s{s}", PRIMARY, m) - vec(f"{y}_s{s}", PRIMARY, m) for s in ks])
    out["retention_k8_orig_in"] = {}
    for arm in ("B", "C", "D"):
        keys = [f"{arm}_s{s}" for s in seeds if f"{arm}_s{s}" in P]
        if keys:
            out["retention_k8_orig_in"][f"{arm}_vs_A"] = hier_bootstrap([vec("A", ["orig_in"], "k8") - vec(k, ["orig_in"], "k8") for k in keys])
    out["means"] = {k: {m: float(np.mean(vec(k, PRIMARY, m))) for m in ("aulc", "k1", "k8", "k16")} | {"heldnew_aulc": float(np.mean(vec(k, HELDNEW, "aulc"))),
                                                                                                            "orig_in_k8": float(np.mean(vec(k, ["orig_in"], "k8")))} for k in P}
    return out


def s3_analysis(S3):
    out = {}
    for sk, r in S3.items():
        ev = r["eval"]; s2 = r["c9_stage2_eval"]; s3 = r["c9_stage3_eval"]; A = r["c9_A_eval"]
        m = lambda e: float(np.mean(np.concatenate([e[s]["8"] for s in C9_PRIMARY])))
        own = ["U_r3", "U_r4"]; mo = lambda e: float(np.mean(np.concatenate([e[s]["8"] for s in own])))
        out[sk] = {"K8_primary": {"G1": m(A), "S3_only_from_G1": m(ev), "stages_1to2": m(s2), "stages_1to3": m(s3)},
                   "incremental_stage3_primary": {"from_G1": m(A) - m(ev), "after_stages_1_2": m(s2) - m(s3)},
                   "K8_own_cells_U_r3_r4": {"G1": mo(A), "S3_only": mo(ev), "stages_1to2": mo(s2), "stages_1to3": mo(s3)},
                   "incremental_stage3_own_cells": {"from_G1": mo(A) - mo(ev), "after_stages_1_2": mo(s2) - mo(s3)},
                   "K16_primary": {"S3_only": float(np.mean(np.concatenate([ev[s]["16"] for s in C9_PRIMARY]))),
                                   "stages_1to3": float(np.mean(np.concatenate([s3[s]["16"] for s in C9_PRIMARY]))),
                                   "G1": float(np.mean(np.concatenate([A[s]["16"] for s in C9_PRIMARY])))},
                   "projections": r["projections"]}
    if out:
        out["mean_over_seeds"] = {k: float(np.mean([v["incremental_stage3_primary"][k] for kk, v in out.items() if kk.startswith("s")])) for k in ("from_G1", "after_stages_1_2")}
    return out


def main():
    seeds = [s for s in (0, 1, 2) if (OUT / f"exp_s{s}.json").exists()]
    res = {"seeds": seeds, "exploratory": True, "arms": {}, "per_seed": {}}
    for s in seeds:
        R = json.loads((OUT / f"exp_s{s}.json").read_text())
        res["per_seed"][s] = {arm: arm_analysis(A) for arm, A in R["arms"].items()}
        res["per_seed"][s]["skipped"] = R.get("skipped", [])
        C, D = R["arms"].get("C"), R["arms"].get("D")
        if C and D:
            accC = [h["gen"] for h in C["history"][1:] if h["out"].get("decision", "").startswith("accepted")]
            accD = [h["gen"] for h in D["history"][1:] if h["out"].get("decision", "").startswith("accepted")]
            div = None
            for hc, hd in zip(C["history"][1:], D["history"][1:]):
                if not hd["out"].get("shared_with_C") and hc["out"]["selection_aulc"] != hd["out"]["selection_aulc"]:
                    div = hd["gen"]; break
            res["per_seed"][s]["recursion"] = {"C_accepted_gens": accC, "D_accepted_gens": accD,
                                              "recursion_initiated": bool(accD and any(not h["out"].get("shared_with_C") for h in D["history"][1:] if h["gen"] > accD[0])),
                                              "first_divergence_gen": div}
    F = json.loads((OUT / "final_eval.json").read_text()) if (OUT / "final_eval.json").exists() else None
    res["final_9d"] = final_contrasts(F, seeds)
    S3 = json.loads((OUT / "s3_control.json").read_text()) if (OUT / "s3_control.json").exists() else {}
    res["s3_control"] = s3_analysis(S3)
    sec = OUT / "secondary_9c.json"
    if sec.exists():
        Sx = json.loads(sec.read_text())
        res["secondary_9c"] = {"skipped": True, **Sx} if Sx.get("skipped") else {k: float(np.mean(np.concatenate([[x["aulc"] for x in Sx[k][s]] for s in C9_PRIMARY]))) for k in Sx}
    cal = json.loads((OUT / "calibration.json").read_text()); res["calibration"] = {"score": cal["score"], "frozen": cal["frozen_scale_mode"]}
    L = json.loads((OUT / "exp_ledger.json").read_text()); res["exp_cpu_used_s"] = round(sum(r["cpu_s"] for r in L["runs"]), 2)
    res["exp_ledger_runs"] = [{"name": r["name"], "cpu_s": r["cpu_s"], "status": r["status"]} for r in L["runs"]]
    (OUT / "analysis.json").write_text(json.dumps(res, indent=1, default=float))
    for s in seeds:
        print("seed", s, res["per_seed"][s].get("recursion"),
              {a: (v["n_accepted"], {k: round(x, 4) for k, x in v["final_report_vs_G1"].items()}) for a, v in res["per_seed"][s].items() if isinstance(v, dict) and "n_accepted" in v})


if __name__ == "__main__":
    main()
