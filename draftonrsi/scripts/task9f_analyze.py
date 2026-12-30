"""Task 9F analysis (TASK9F_DESIGN_PREREG.md, S1-S5). Exploratory; three task-stream seeds; provisional acceptance."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

import sys
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from srsi_meta.stats import hier_bootstrap  # noqa: E402

OUT = Path(__file__).resolve().parent.parent / "runs9f"
PRIMARY = [f"S_in_r{r}" for r in (1, 2, 3, 4)] + [f"U_r{r}" for r in (1, 2, 3, 4)]
HELDNEW = [f"S_heldnew_r{r}" for r in (1, 2, 3, 4)] + ["orig_out"]
IF = ("I0", "I1")
SEEDS = (0, 1, 2)


def jl(p):
    p = OUT / p
    return json.loads(p.read_text()) if p.exists() else None


def vec(F, key, sets, m):
    return np.concatenate([[x[m] for x in F[key][s]] for s in sets])


def cos(a, b):
    a, b = np.asarray(a), np.asarray(b); return float(a @ b / (np.linalg.norm(a) * np.linalg.norm(b)))


def main():
    res = {"exploratory": True, "interfaces": list(IF)}
    res["gd_calibration"] = {I: (lambda c: {"selected_lr": c["selected_lr"], "arm_G_lrs": c["arm_G_lrs"],
                                             "per_lr": {k: {"mean_gain": v["mean_gain"], "no_reversal": v["no_reversal"]} for k, v in c["per_lr"].items()}})(jl(f"calibrate_gd_{I}.json"))
                             for I in IF if jl(f"calibrate_gd_{I}.json")}
    res["headroom_pilots"] = {I: jl(f"headroom/pilot_{I}.json") for I in IF}
    F = jl("final_eval.json")
    if F:
        def gain(key, sets, m="aulc"):
            return vec(F, "A", sets, m) - vec(F, key, sets, m)                   # positive = better than G1
        def boot(keys, sets, m="aulc"):
            keys = [k for k in keys if k in F]
            return hier_bootstrap([gain(k, sets, m) for k in keys]) if keys else None
        fin = {}
        for I in IF:
            ext = [f"ext_{I}_s{s}" for s in SEEDS]
            fin[I] = {"external": {m: boot(ext, PRIMARY, m) for m in ("aulc", "k8", "k16", "k1")} | {"heldnew_aulc": boot(ext, HELDNEW), "retention_k8": boot(ext, ["orig_in"], "k8")}}
            ext_mean = fin[I]["external"]["aulc"]["mean"] if fin[I]["external"]["aulc"] else None
            for arm in ("B", "C", "D", "G"):
                keys = [f"{arm}_{I}_s{s}" for s in SEEDS]
                b = {m: boot(keys, PRIMARY, m) for m in ("aulc", "k8", "k16", "k1")} | {"heldnew_aulc": boot(keys, HELDNEW), "retention_k8": boot(keys, ["orig_in"], "k8")}
                if b["aulc"]:
                    b["fraction_of_external_recovered"] = b["aulc"]["mean"] / ext_mean if ext_mean else None
                    b["per_seed_aulc_gain"] = {s: float(gain(f"{arm}_{I}_s{s}", PRIMARY).mean()) for s in SEEDS if f"{arm}_{I}_s{s}" in F}
                fin[I][arm] = b
            ks = [s for s in SEEDS if f"C_{I}_s{s}" in F and f"D_{I}_s{s}" in F]
            fin[I]["D_minus_C"] = {m: hier_bootstrap([vec(F, f"C_{I}_s{s}", PRIMARY, m) - vec(F, f"D_{I}_s{s}", PRIMARY, m) for s in ks]) for m in ("aulc", "k8", "k16")} if ks else None
        ks = [s for s in SEEDS if f"C_I0_s{s}" in F and f"C_I1_s{s}" in F]
        res["capacity_C_I1_minus_C_I0"] = hier_bootstrap([vec(F, f"C_I0_s{s}", PRIMARY, "aulc") - vec(F, f"C_I1_s{s}", PRIMARY, "aulc") for s in ks]) if ks else None
        ks = [s for s in SEEDS if all(f"{a}_{I}_s{s}" in F for a in ("C", "D") for I in IF)]
        if ks:
            dd = [(vec(F, f"C_I1_s{s}", PRIMARY, "aulc") - vec(F, f"D_I1_s{s}", PRIMARY, "aulc")) - (vec(F, f"C_I0_s{s}", PRIMARY, "aulc") - vec(F, f"D_I0_s{s}", PRIMARY, "aulc")) for s in ks]
            res["hypothesis_(D-C)_I1_minus_(D-C)_I0"] = hier_bootstrap(dd)
        res["final"] = fin
        res["final_means"] = {k: {"aulc": float(vec(F, k, PRIMARY, "aulc").mean()), "k8": float(vec(F, k, PRIMARY, "k8").mean()), "k16": float(vec(F, k, PRIMARY, "k16").mean()),
                                  "orig_in_k8": float(vec(F, k, ["orig_in"], "k8").mean())} for k in F}
    runs = {}
    for I in IF:
        for s in SEEDS:
            R = jl(f"run_{I}_s{s}.json")
            if not R or "arms" not in R:
                runs[f"{I}_s{s}"] = {"skipped": True, **(R or {})}; continue
            out = {}
            for arm, A in R["arms"].items():
                H = A["history"]; acc = []; rows = []
                init = A.get("initial_report") or R["arms"].get("C", {}).get("initial_report")   # G1 on the same reporting tasks
                prev = init or H[0]["report"]
                for h in H:
                    o = h["out"]; rp = h["report"]
                    gprev = float(np.mean(np.array(prev["aulc"]) - np.array(rp["aulc"])))
                    row = {"gen": h["gen"], "selected": o["selected"], "decision": o.get("decision"), "shared": o.get("shared_with_C"),
                           "acceptance_aulc_gain": o.get("provisional", {}).get("aulc_gain"), "certified": o.get("certification", {}).get("certified"),
                           "report_gain_vs_prev": gprev, "report": {k: float(np.mean(rp[k])) for k in ("aulc", "k1", "k8", "k16", "retention")},
                           "n_candidates": o["n_candidates"], "grad_task_evals": o["grad_task_evals"], "cpu_s": o["cpu_s"]}
                    if init:
                        row["report_gain_vs_G1"] = {k: float(np.mean(np.array(init[k]) - np.array(rp[k]))) for k in ("aulc", "k8", "k16", "retention")}
                    if (o.get("decision") or "").startswith("accepted"):
                        acc.append({"gen": h["gen"], "replicated": bool(gprev > 0) == bool((o["provisional"]["aulc_gain"] or 0) > 0)})
                    rows.append(row); prev = rp
                out[arm] = {"generations": rows, "n_accepted": len(acc), "n_replicated": sum(a["replicated"] for a in acc), "n_certified": sum(bool(r["certified"]) for r in rows),
                            "grad_task_evals": sum(r["grad_task_evals"] for r in rows), "cpu_s_generations": sum(r["cpu_s"] for r in rows)}
            if "C" in R["arms"] and "D" in R["arms"]:
                hc, hd = R["arms"]["C"]["history"], R["arms"]["D"]["history"]
                num = next((b["gen"] for a, b in zip(hc, hd) if not b["out"].get("shared_with_C") and a["out"]["selection_aulc"] != b["out"]["selection_aulc"]), None)
                fun = next((b["gen"] for a, b in zip(hc, hd) if a["out"]["selected"] != b["out"]["selected"] or a["out"].get("decision") != b["out"].get("decision")), None)
                out["divergence"] = {"recursion_initiated": any((h["out"].get("decision") or "").startswith("accepted") for h in hd[:-1]),
                                     "first_numerical_divergence_gen": num, "first_functional_divergence_gen": fun}
            runs[f"{I}_s{s}"] = out
    res["runs"] = runs
    res["counts"] = {f"{I}_{arm}": {"accepted": sum(runs[f"{I}_s{s}"].get(arm, {}).get("n_accepted", 0) for s in SEEDS),
                                    "replicated": sum(runs[f"{I}_s{s}"].get(arm, {}).get("n_replicated", 0) for s in SEEDS),
                                    "certified": sum(runs[f"{I}_s{s}"].get(arm, {}).get("n_certified", 0) for s in SEEDS),
                                    "grad_task_evals": sum(runs[f"{I}_s{s}"].get(arm, {}).get("grad_task_evals", 0) for s in SEEDS),
                                    "cpu_s": sum(runs[f"{I}_s{s}"].get(arm, {}).get("cpu_s_generations", 0.0) for s in SEEDS)} for I in IF for arm in ("B", "C", "D", "G")}
    SE = jl("sensitivity.json")
    if SE:
        res["sensitivity_a"] = SE["a"]
        mx = {}
        for I, M in SE["b"].items():
            mx[I] = {}
            for o, cells in M.items():
                names = list(cells); X = [cells[u]["proposal_vec"] for u in names]
                mx[I][o] = {"cells": {u: {k: c[k] for k in ("aulc", "k8", "k16", "ret", "raw_norm", "cos_first_neg_grad")} | {"functional_achieved": c["functional_match"]["achieved"]} for u, c in cells.items()},
                            "pairwise_cos_mean": float(np.mean([cos(X[i], X[j]) for i in range(len(X)) for j in range(i + 1, len(X))])),
                            "pairwise_cos_min": float(np.min([cos(X[i], X[j]) for i in range(len(X)) for j in range(i + 1, len(X))]))}
        res["sensitivity_b_matrix"] = mx
    RC = jl("recur9f.json")
    if RC:
        res["recursive_potential"] = RC
    L = jl("exp_ledger.json"); res["exp_cpu_used_s"] = round(sum(r["cpu_s"] for r in L["runs"]), 2)
    res["exp_ledger"] = [{"name": r["name"], "cpu_s": r["cpu_s"], "status": r["status"]} for r in L["runs"]]
    (OUT / "analysis.json").write_text(json.dumps(res, indent=1, default=float))
    print(json.dumps({"counts": res["counts"], "hyp": res.get("hypothesis_(D-C)_I1_minus_(D-C)_I0"), "capacity": res.get("capacity_C_I1_minus_C_I0"),
                      "cpu": res["exp_cpu_used_s"]}, indent=1, default=float))


if __name__ == "__main__":
    main()
