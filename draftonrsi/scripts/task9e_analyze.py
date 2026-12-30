"""Task 9E analysis (TASK9E_PREREG.md, Q1-Q7). Exploratory. Writes runs9e/analysis.json."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

OUT = Path(__file__).resolve().parent.parent / "runs9e"
CELLS = [f"S_r{r}" for r in (1, 2, 3, 4)] + [f"U_r{r}" for r in (1, 2, 3, 4)]


def jl(name):
    p = OUT / name
    return json.loads(p.read_text()) if p.exists() else None


def family(u):
    if u == "G1":
        return "G1"
    if u.startswith("CTRL"):
        return u
    if u.startswith("9c"):
        parts = u.split("_")
        arm = "_".join(parts[3:5]) if parts[3] in ("C", "D") else parts[3]
        if "stage" in u:
            return f"9c_{arm}_{parts[-1]}"
        return f"9c_{arm}"
    return "9d_" + u.split("_")[-1]


def spearman(x, y):
    x, y = np.asarray(x, float), np.asarray(y, float)
    if len(x) < 3:
        return None
    rx, ry = np.argsort(np.argsort(x)), np.argsort(np.argsort(y))
    return float(np.corrcoef(rx, ry)[0, 1])


def cluster_boot(names, x, y, clusters, n=5000, seed=0):
    rng = np.random.default_rng(seed); cl = sorted(set(clusters)); idx = {c: [i for i, k in enumerate(clusters) if k == c] for c in cl}
    vals = []
    for _ in range(n):
        pick = rng.choice(len(cl), len(cl)); ii = [i for c in pick for i in idx[cl[c]]]
        r = spearman([x[i] for i in ii], [y[i] for i in ii])
        if r is not None and np.isfinite(r):
            vals.append(r)
    point = spearman(x, y)
    cm = {c: (np.mean([x[i] for i in idx[c]]), np.mean([y[i] for i in idx[c]])) for c in cl}
    return {"spearman": point, "cluster_boot_95": [float(np.quantile(vals, 0.025)), float(np.quantile(vals, 0.975))] if vals else None,
            "spearman_of_cluster_means": spearman([v[0] for v in cm.values()], [v[1] for v in cm.values()]), "n_checkpoints": len(x), "n_clusters": len(cl)}


def mean_ci_clusters(vals, clusters, n=5000, seed=0):
    rng = np.random.default_rng(seed); cl = sorted(set(clusters)); cm = np.array([np.mean([v for v, c in zip(vals, clusters) if c == k]) for k in cl])
    b = [cm[rng.choice(len(cm), len(cm))].mean() for _ in range(n)]
    return {"mean": float(cm.mean()), "ci95": [float(np.quantile(b, 0.025)), float(np.quantile(b, 0.975))], "n_clusters": len(cl)}


def kendall(a, b):
    n = len(a); c = d = 0
    for i in range(n):
        for j in range(i + 1, n):
            s = np.sign(a[i] - a[j]) * np.sign(b[i] - b[j]); c += s > 0; d += s < 0
    return float((c - d) / (n * (n - 1) / 2))


def main():
    V = jl("verify.json"); clusters = {k: v["cluster"] for k, v in V.items() if not k.startswith("_")}
    res = {"exploratory": True}
    M = jl("matrix.json")
    if M:
        objs = list(M["objects"])
        tab = {}; per_obj = {}
        for o in objs:
            C = M["objects"][o]["cells"]; per_obj[o] = {}
            g1m = C["G1"]["matched"]["aulc"] if "G1" in C else None
            for u, c in C.items():
                per_obj[o][u] = {"matched_aulc": c["matched"]["aulc"], "native_aulc": c.get("native", {}).get("aulc"),
                                 "matched_k16": c["matched"].get("k16"), "matched_ret": c["matched"].get("ret"),
                                 "native_k16": c.get("native", {}).get("k16"), "native_ret": c.get("native", {}).get("ret"),
                                 "raw_norm": c.get("raw_norm"), "cos_neg_grad": c.get("cos_with_first_neg_grad"),
                                 "matched_minus_G1_updater": (c["matched"]["aulc"] - g1m) if g1m is not None else None,
                                 "native_binds_radius": c.get("native_binds_radius"),
                                 "matched_gain_per_grad_eval": (c["matched"]["aulc"] / c["grad_task_evals"]) if c.get("grad_task_evals") else None,
                                 "native_gain_per_cpu_s": (c["native"]["aulc"] / c["cpu_s_proposal"]) if c.get("cpu_s_proposal") and "native" in c else None}
            # pairwise cosines between proposals (learned updaters and GD/AdamW)
            names = [u for u in C if "proposal_vec" in C[u]]; X = np.array([C[u]["proposal_vec"] for u in names])
            Xn = X / np.linalg.norm(X, axis=1, keepdims=True); cosm = Xn @ Xn.T
            learned = [i for i, u in enumerate(names) if not u.startswith("CTRL")]
            per_obj[o]["_pairwise_cos"] = {"mean_between_learned": float(np.mean([cosm[i, j] for i in learned for j in learned if i < j])),
                                           "min_between_learned": float(np.min([cosm[i, j] for i in learned for j in learned if i < j])),
                                           "learned_vs_GD_mean": float(np.mean([cosm[i, names.index("CTRL_GD")] for i in learned])),
                                           "learned_vs_AdamW_mean": float(np.mean([cosm[i, names.index("CTRL_AdamW")] for i in learned])),
                                           "G1_vs_learned_mean": float(np.mean([cosm[names.index("G1"), i] for i in learned if names[i] != "G1"]))}
        res["matrix_per_object"] = per_obj
        # family summaries (Q1, Q2): matched-norm AULC gain averaged over objects
        fam = {}
        for u in M["objects"][objs[0]]["cells"]:
            vals = [M["objects"][o]["cells"][u]["matched"]["aulc"] for o in objs if u in M["objects"][o]["cells"]]
            nat = [M["objects"][o]["cells"][u]["native"]["aulc"] for o in objs if u in M["objects"][o]["cells"] and "native" in M["objects"][o]["cells"][u]]
            fam.setdefault(family(u), []).append((u, float(np.mean(vals)), float(np.mean(nat)) if nat else None))
        B = {u: m for f in fam.values() for (u, m, _) in f}
        res["B_matched_mean_over_objects"] = B
        res["family_summary"] = {f: {"matched_aulc_gain_mean": float(np.mean([m for _, m, _ in v])), "native_aulc_gain_mean": float(np.mean([n for _, _, n in v if n is not None])) if any(n is not None for _, _, n in v) else None,
                                     "n_checkpoints": len(v)} for f, v in fam.items()}
        learned = [u for u in B if not u.startswith("CTRL")]
        res["Q1_improved_vs_G1_updater_matched"] = mean_ci_clusters([B[u] - B["G1"] for u in learned if u != "G1"], [clusters[u] for u in learned if u != "G1"])
        res["Q2_learned_vs_controls_matched"] = {c: mean_ci_clusters([B[u] - B[c] for u in learned], [clusters[u] for u in learned]) for c in ("CTRL_GD", "CTRL_AdamW", "CTRL_random")}
    SV = jl("solver.json"); RC = jl("recur.json")
    if SV and M:
        g1a = float(np.mean(SV["G1"]["aulc"]))
        A = {u: g1a - float(np.mean(SV[u]["aulc"])) for u in SV}
        res["A_solver_teaching_gain_vs_G1"] = A
        names = [u for u in A if u in res["B_matched_mean_over_objects"]]
        cl = [clusters[u] for u in names]
        res["Q3"] = {"A_vs_B": cluster_boot(names, [A[u] for u in names], [res["B_matched_mean_over_objects"][u] for u in names], cl)}
        if RC:
            n2 = [u for u in names if u in RC]; cl2 = [clusters[u] for u in n2]
            Cv = {u: RC[u]["C_aulc"] for u in n2}
            res["C_recursive_potential"] = Cv
            res["Q3"]["A_vs_C"] = cluster_boot(n2, [A[u] for u in n2], [Cv[u] for u in n2], cl2)
            res["Q3"]["B_vs_C"] = cluster_boot(n2, [res["B_matched_mean_over_objects"][u] for u in n2], [Cv[u] for u in n2], cl2)
            res["Q4_C_by_family"] = {}
            byf = {}
            for u in n2:
                byf.setdefault(family(u), []).append(u)
            for f, us in byf.items():
                res["Q4_C_by_family"][f] = mean_ci_clusters([Cv[u] for u in us], [clusters[u] for u in us]) | {"n": len(us)}
            res["Q4_C_all"] = mean_ci_clusters([Cv[u] for u in n2], cl2)
            res["Q4_C_positive_count"] = int(sum(v > 0 for v in Cv.values())); res["Q4_C_n"] = len(Cv)
    H = jl("headroom.json")
    if H:
        HC = H["cells"]; g1 = HC["G1"]
        def m(name, cell, k="aulc"):
            return float(np.mean(HC[name][cell][k]))
        avg = lambda names, cell, k="aulc": float(np.mean([m(n, cell, k) for n in names if n in HC]))
        ext_s = [f"9c_s{s}_t0_C_small" for s in (0, 1, 2)]; ext_f = [f"9c_s{s}_t0_C_full" for s in (0, 1, 2)]
        self_c = [f"9d_s{s}_C" for s in (0, 1, 2)]; self_b = [f"9d_s{s}_B" for s in (0, 1, 2)]
        rows = {}
        for cell in CELLS:
            G = m("G1", cell)
            rows[cell] = {"G1_aulc": G, "headroom_vs_C_small": G - avg(ext_s, cell), "headroom_vs_C_full": G - avg(ext_f, cell),
                          "self_mod_9d_C_gain": G - avg(self_c, cell), "self_mod_9d_D_s2_gain": G - m("9d_s2_D", cell), "adamw_9d_B_gain": G - avg(self_b, cell),
                          "G1_k8": m("G1", cell, "k8"), "headroom_k8_vs_C_small": m("G1", cell, "k8") - avg(ext_s, cell, "k8"),
                          "self_mod_9d_C_gain_k8": m("G1", cell, "k8") - avg(self_c, cell, "k8")}
            hs = rows[cell]["headroom_vs_C_small"]
            rows[cell]["fraction_recovered_9d_C_of_C_small"] = rows[cell]["self_mod_9d_C_gain"] / hs if abs(hs) > 1e-6 else None
            hf = rows[cell]["headroom_vs_C_full"]
            rows[cell]["fraction_recovered_9d_C_of_C_full"] = rows[cell]["self_mod_9d_C_gain"] / hf if abs(hf) > 1e-6 else None
        tot = lambda key: float(np.mean([rows[c][key] for c in CELLS]))
        res["Q5_headroom"] = {"per_cell": rows,
                              "overall": {"headroom_vs_C_small": tot("headroom_vs_C_small"), "headroom_vs_C_full": tot("headroom_vs_C_full"),
                                          "self_mod_9d_C_gain": tot("self_mod_9d_C_gain"), "self_mod_9d_D_s2_gain": tot("self_mod_9d_D_s2_gain"),
                                          "adamw_9d_B_gain": tot("adamw_9d_B_gain"),
                                          "fraction_recovered_overall_of_C_small": tot("self_mod_9d_C_gain") / tot("headroom_vs_C_small"),
                                          "fraction_recovered_overall_of_C_full": tot("self_mod_9d_C_gain") / tot("headroom_vs_C_full"),
                                          "fraction_adamw_B_of_C_small": tot("adamw_9d_B_gain") / tot("headroom_vs_C_small")},
                              "recovered_vs_headroom_spearman_over_cells": spearman([rows[c]["headroom_vs_C_small"] for c in CELLS], [rows[c]["self_mod_9d_C_gain"] for c in CELLS]),
                              "by_rank": {r: {k: float(np.mean([rows[f"{s}_r{r}"][k] for s in ("S", "U")])) for k in ("headroom_vs_C_small", "self_mod_9d_C_gain", "adamw_9d_B_gain")} for r in (1, 2, 3, 4)},
                              "retention": {n: float(np.mean(HC[n]["_ret"])) for n in HC}}
    SE = jl("sensitivity.json")
    if SE:
        res["Q6_sensitivity"] = {k: v for k, v in SE.items() if k != "slot0_share"}
        sh = SE["slot0_share"]; res["Q6_slot0_share_summary"] = {"mean": float(np.mean([v["slot0_share_of_sq_change"] for v in sh.values()])),
                                                                 "max": float(np.max([v["slot0_share_of_sq_change"] for v in sh.values()])),
                                                                 "by_checkpoint": sh}
    LA = jl("lookahead.json")
    if LA:
        C = LA["candidates"]; names = list(C)
        imm = [C[u]["immediate_sel"] for u in names]; la = [C[u]["lookahead_sel"] for u in names]
        ti = names[int(np.argmax(imm))]; tl = names[int(np.argmax(la))]
        res["Q7_lookahead"] = {"kendall_tau_immediate_vs_lookahead": kendall(imm, la), "top1_immediate": ti, "top1_lookahead": tl,
                               "top1_immediate_rep": {k: C[ti][k] for k in ("rep_immediate", "rep_after_self_update", "rep_subsequent_improvement")},
                               "top1_lookahead_rep": {k: C[tl][k] for k in ("rep_immediate", "rep_after_self_update", "rep_subsequent_improvement")},
                               "subsequent_improvement_vs_immediate_spearman": spearman([C[u]["immediate_sel"] for u in names], [C[u]["rep_subsequent_improvement"] for u in names]),
                               "candidates": C}
    L = jl("cpu_ledger.json"); res["cpu_used_s"] = round(sum(r["cpu_s"] for r in L["runs"]), 2)
    (OUT / "analysis.json").write_text(json.dumps(res, indent=1, default=float))
    print(json.dumps({k: res.get(k) for k in ("Q1_improved_vs_G1_updater_matched", "Q2_learned_vs_controls_matched", "Q3", "Q4_C_all", "Q7_lookahead")}, indent=1, default=float)[:4000])


if __name__ == "__main__":
    main()
