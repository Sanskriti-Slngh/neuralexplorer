"""Task 10 preregistered analysis (TASK10_PREREG.md section 5, Amendments 1-3).

Gains are G1-style: positive = better (lower clipped residual). Hierarchical bootstrap over seeds, then tasks / episodes
(10,000 resamples). One-sided 95 % lower bounds; bootstrap p = fraction of resampled means <= the null value. Holm over the
primary family {A1-Q, A1-C, B1, C1, C2}. The three capabilities get INDEPENDENT verdicts; none overrides another.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

N_BOOT = 10_000


def hboot(per_seed, null=0.0, n=N_BOOT, seed=0):
    """per_seed: list of 1-D arrays (one per seed). Returns mean, one-sided 95 % lower bound, bootstrap p for H0: mean <= null."""
    vals = [np.asarray(v, float) for v in per_seed if len(v)]
    if not vals:
        return {"mean": None, "lower95": None, "p": None, "n_seeds": 0}
    rng = np.random.default_rng(seed); S = len(vals); st = np.empty(n)
    for b in range(n):
        st[b] = np.mean([vals[s][rng.integers(0, len(vals[s]), len(vals[s]))].mean() for s in rng.integers(0, S, S)])
    return {"mean": float(np.mean([v.mean() for v in vals])), "lower95": float(np.quantile(st, 0.05)), "upper95": float(np.quantile(st, 0.95)),
            "p": float(np.mean(st <= null)), "n_seeds": S, "n_units": [len(v) for v in vals]}


def holm(pvals, alpha=0.05):
    ps = {k: v for k, v in pvals.items() if v is not None}
    order = sorted(ps, key=ps.get); out, m, prev = {}, len(ps), True
    for i, k in enumerate(order):
        rej = prev and ps[k] <= alpha / (m - i); out[k] = bool(rej); prev = rej
    for k in pvals:
        out.setdefault(k, False)
    return out


def _heads(final, prefix):
    """{seed: head result} for lifetime heads named <prefix>_s<seed>."""
    out = {}
    for k, r in final.items():
        if k.startswith(prefix + "_s") and k[len(prefix) + 2:].isdigit():
            out[int(k[len(prefix) + 2:])] = r
    return out


def gain_vs(final, a_heads, ref, key, metric="aulc"):
    """Per seed: per-task (ref - arm) residual differences = arm's gain over a fixed reference head (G1, G1_LS, ...)."""
    R = final[ref][key]
    return [np.array(R[metric]) - np.array(h[key][metric]) if metric != "retention" else np.array(final[ref][key]) - np.array(h[key])
            for _, h in sorted(a_heads.items())]


def paired_arms(a_heads, b_heads, key, metric="aulc"):
    """Per shared seed: per-task (b - a) differences = a's gain over b (same final tasks)."""
    out = []
    for s in sorted(set(a_heads) & set(b_heads)):
        A, B = a_heads[s][key], b_heads[s][key]
        out.append(np.array(B) - np.array(A) if metric == "retention" else np.array(B[metric]) - np.array(A[metric]))
    return out


def a1(final, view):
    E, B = _heads(final, "O_E"), _heads(final, "O_B")
    main = hboot(paired_arms(E, B, f"in_family|{view}"))
    k16 = hboot(paired_arms(E, B, f"in_family|{view}", "k16"), null=-0.005)
    ret = hboot(paired_arms(E, B, f"retention|{view}", "retention"), null=-0.01)
    ok = main["lower95"] is not None and main["lower95"] > 0 and k16["lower95"] > -0.005 and ret["lower95"] > -0.01
    return {"aulc": main, "k16_noninferiority": k16, "retention_noninferiority": ret, "pass_uncorrected": bool(ok), "p": main["p"] if ok else 1.0}


def discovery(final):
    out = {}
    for name in sorted({k.rsplit("_s", 1)[0] for k in final if "_s" in k and k.split("_s")[-1].isdigit() and k.startswith(("O_", "OLS_"))}):
        H = _heads(final, name); ref = "G1_LS" if name.startswith("OLS_") else "G1"
        row = {}
        for view in ("Q", "C"):
            key = f"in_family|{view}"
            row[view] = {"vs_" + ref: hboot(gain_vs(final, H, ref, key)),
                         "vs_G1_LS": hboot(gain_vs(final, H, "G1_LS", key)) if "G1_LS" in final else None,
                         "noninferior_to_G1_LS_0.005": None}
            if "G1_LS" in final:
                r = hboot(gain_vs(final, H, "G1_LS", key), null=-0.005); row[view]["noninferior_to_G1_LS_0.005"] = r
            xs = [k for k in final if k.startswith(f"G1_X{view}_s")]
            if xs:
                xg = float(np.mean([np.mean(np.array(final["G1"][key]["aulc"]) - np.array(final[x][key]["aulc"])) for x in xs]))
                ag = row[view]["vs_" + ref]["mean"]
                row[view]["fraction_of_external_config_ceiling"] = (ag / xg) if (xg and ag is not None and ref == "G1") else None
            for sub in ("held_out_subspaces", "R3", "R1"):
                row[view][f"generalisation_{sub}"] = hboot(gain_vs(final, H, ref, f"{sub}|{view}"))
            row[view]["retention_gain"] = hboot(gain_vs(final, H, ref, f"retention|{view}", "retention"))
        row["fe_per_step_realised_mean"] = float(np.mean([h["fe_per_step_realised"] for h in H.values()])) if H else None
        out[name] = row
    return out


def ablations(final):
    E = _heads(final, "O_E"); out = {}
    eg = hboot(gain_vs(final, E, "G1", "in_family|Q"))
    for ed in ("weights", "learning", "execution", "tools", "workspace"):
        Hm = _heads(final, f"O_E_minus_{ed}")
        if not Hm:
            continue
        red = hboot(paired_arms(E, Hm, "in_family|Q"))                         # E's gain over the ablation
        meaningful = eg["mean"] is not None and red["mean"] is not None and eg["mean"] > 0 and red["mean"] >= 0.25 * eg["mean"] and red["lower95"] > 0
        out[ed] = {"E_gain_over_ablation": red, "E_gain_over_G1": eg, "contributes_meaningfully": bool(meaningful)}
    return out


def recursion(out_dir, seeds=range(5)):
    C1, C2a, C2b, C2c, rows = [], [], [], [], {}
    for s in seeds:
        m = json.loads((Path(out_dir) / f"Fmeasure_s{s}.json").read_text()) if (Path(out_dir) / f"Fmeasure_s{s}.json").exists() else None
        if not m:
            continue
        g = {k: np.array(v) for k, v in m.items()}
        C1.append(g["F1@8"] - g["F0@8"]); C2a.append(g["F1@4"] - g["init"]); C2b.append(g["F1@8"] - g["F1@4"])
        C2c.append((g["F1@8"] - g["F1@4"]) - (g["F0@8"] - g["F0@4"]))
        rows[s] = {k: float(v.mean()) for k, v in g.items()}
        rows[s]["c1"] = float(C1[-1].mean())
    c1 = hboot(C1); a, b, c = hboot(C2a), hboot(C2b), hboot(C2c)
    c2_pass = all(x["lower95"] is not None and x["lower95"] > 0 for x in (a, b, c))
    per_seed_pass = [s for s in rows if rows[s]["c1"] > 0 and rows[s]["F1@8"] > rows[s]["F1@4"] > rows[s]["init"]]
    return {"C1": {**c1, "pass_uncorrected": bool(c1["lower95"] is not None and c1["lower95"] > 0)},
            "C2": {"F1_4_minus_0": a, "F1_8_minus_4": b, "difference_in_differences": c, "pass_uncorrected": bool(c2_pass),
                   "p": max(x["p"] for x in (a, b, c)) if c2_pass else 1.0},
            "per_seed": rows, "certification_seeds": sorted(per_seed_pass)}


def replication(out_dir, seeds=range(5)):
    acc, rep = 0, 0
    for s in seeds:
        p = Path(out_dir) / "lifetimes" / f"F1_s{s}" / "F.json"
        if p.exists():
            for row in json.loads(p.read_text())["decisions"]:
                if row.get("decision", {}).get("accept"):
                    acc += 1; rep += int(row.get("replication", {}).get("replicated", False))
    return {"accepted_meta_modifications": acc, "replicated": rep, "replication_rate": (rep / acc) if acc else None}


def main(out_dir, params):
    out_dir = Path(out_dir)
    final = json.loads((out_dir / "final.json").read_text()) if (out_dir / "final.json").exists() else {}
    g2 = json.loads((out_dir / "gate2.json").read_text())
    res = {"A1-Q": a1(final, "Q") if final else None, "A1-C": a1(final, "C") if final else None,
           "B1": {k: g2["B1"][k] for k in ("B1_pass", "comparisons", "learned_mean_realised", "controls_mean_realised", "oracle_mean_realised",
                                             "accuracy_vs_oracle", "binomial_p_vs_1_6", "confusion_fault_to_choice", "best_fixed_modification")},
           "discovery": discovery(final) if final else None, "A2_ablations": ablations(final) if final else None}
    rec = recursion(out_dir); res.update({"C1": rec["C1"], "C2": rec["C2"], "recursion_per_seed": rec["per_seed"], "replication": replication(out_dir)})
    res["certification_seeds"] = rec["certification_seeds"][:3]
    pvals = {"A1-Q": res["A1-Q"]["p"] if res["A1-Q"] else None, "A1-C": res["A1-C"]["p"] if res["A1-C"] else None,
             "B1": 0.0 if g2["B1"]["B1_pass"] else 1.0, "C1": rec["C1"]["p"] if rec["C1"]["pass_uncorrected"] else 1.0, "C2": rec["C2"]["p"]}
    res["holm"] = holm(pvals); res["holm_pvalues"] = pvals
    # independent capability verdicts (Amendment 3 section 3)
    E = (res["discovery"] or {}).get("O_E", {})
    eq = E.get("Q", {}).get("vs_G1", {}); ls = E.get("Q", {}).get("vs_G1_LS") or {}
    disc = bool(eq.get("lower95") is not None and eq["lower95"] > 0)
    g2b = json.loads((out_dir / "gate2b.json").read_text()) if (out_dir / "gate2b.json").exists() else None
    res["B1prime"] = {k: g2b[k] for k in ("B1prime_pass", "best_fixed_strategy", "lambda_cv", "training_balance")} if g2b else None
    if g2b:
        res["B1prime"]["main"] = {k: g2b["main"][k] for k in ("comparisons", "learned_mean", "controls_mean", "reported_mean", "oracle_mean", "accuracy_vs_oracle", "binomial_p_vs_1_6")}
    recursion_run = any((out_dir / f"Fmeasure_s{s}.json").exists() for s in range(5))
    res["holm_discovery_family"] = holm({"A1-Q": pvals["A1-Q"], "A1-C": pvals["A1-C"]})
    res["capabilities"] = {
        "autonomous_discovery": {"demonstrated": disc, "E_gain_over_G1_Q": eq, "E_vs_G1_plus_line_search_Q": ls,
                                 "beyond_line_search": bool(ls.get("lower95") is not None and ls["lower95"] > 0),
                                 "note": "discovering line search and stopping there is discovery only, not recursion"},
        "context_dependent_adaptation": {"B1_original": bool(g2["B1"]["B1_pass"]), "B1prime_redesigned": bool(g2b["B1prime_pass"]) if g2b else None,
                                         "note": "B1 failed and stands; B1' is a separate, redesigned test (held-out severities / instances)"},
        "recursive_self_improvement": ({"provisional": bool(res["holm"]["C1"] and res["holm"]["C2"]), "replication": res["replication"], "certified": None}
                                       if recursion_run else {"status": "not run (not authorised)"}) | {
                                       "note": "modifying the selector without better subsequent discovery is not recursive improvement"}}
    (out_dir / "analysis.json").write_text(json.dumps(res, indent=1, default=float))
    print(json.dumps({"holm": res["holm"], "capabilities": {k: {kk: vv for kk, vv in v.items() if kk in ("demonstrated", "provisional")} for k, v in res["capabilities"].items()}}, indent=1))
    return res
