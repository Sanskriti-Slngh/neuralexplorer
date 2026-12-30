"""Task 9G analysis of Tests A-C (reads runs9g/*.json only; no new model evaluations). Writes runs9g/analysis.json.

Gains are G1 - X on clipped AULC / K-step losses, so POSITIVE = better than G1 (same convention as 9C-9F). Paired per-task SEs are
computed where per-task values were saved (Test A); Tests B/C saved per-set means only, so their uncertainty is the seed spread."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "runs9g"
REF_9F = {"full": 0.024, "I1": 0.017}            # preregistered "substantial": full >= 3x, I1 >= 2x
INFAM = lambda R: [k for k in R["G1"] if k not in ("orig_in", "S_held_r4")]


def jl(p):
    p = OUT / p
    return json.loads(p.read_text()) if p.exists() else None


def paired(base, ev, keys, q="aulc"):
    d = np.concatenate([np.array(base[k][q]) - np.array(ev[k][q]) for k in keys])
    return {"mean": float(d.mean()), "se": float(d.std(ddof=1) / np.sqrt(len(d))), "n": int(len(d))}


def ret_gain(base, ev):
    return float(np.mean(np.array(base["orig_in"]["k8"]) - np.array(ev["orig_in"]["k8"])))


def cos(a, b):
    a, b = np.asarray(a), np.asarray(b); return float(a @ b / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-30))


def test_a():
    out = {}
    for d in ("R1", "R2", "R3"):
        R = jl(f"testA_{d}.json")
        if not R:
            continue
        cells = INFAM(R); o = {"external": {}, "specialists": {}}
        for key, ev in R["external"].items():
            o["external"][key] = {"in_family": paired(R["G1"], ev, cells), "per_cell": {c: paired(R["G1"], ev, [c])["mean"] for c in cells},
                                  "k16": paired(R["G1"], ev, cells, "k16")["mean"], "k1": paired(R["G1"], ev, cells, "k1")["mean"],
                                  "held_out": paired(R["G1"], ev, ["S_held_r4"]), "retention_k8": ret_gain(R["G1"], ev)}
        by_I = {}
        for I in ("I0", "I1", "full"):
            g = [o["external"][f"{I}_s{s}"]["in_family"]["mean"] for s in (0, 1) if f"{I}_s{s}" in o["external"]]
            h = [o["external"][f"{I}_s{s}"]["held_out"]["mean"] for s in (0, 1) if f"{I}_s{s}" in o["external"]]
            by_I[I] = {"in_family_mean": float(np.mean(g)), "seeds": g, "held_out_mean": float(np.mean(h)), "held_over_in": float(np.mean(h) / np.mean(g))}
        o["by_interface"] = by_I
        o["substantial"] = {"full": by_I["full"]["in_family_mean"] >= 3 * REF_9F["full"], "I1": by_I["I1"]["in_family_mean"] >= 2 * REF_9F["I1"],
                            "thresholds": {"full": 3 * REF_9F["full"], "I1": 2 * REF_9F["I1"]}}
        # distinct directions: specialist transfer matrix (rows: specialist trained on cell i; cols: evaluated on cell j)
        sp = R["specialists"]; M = {i: {j: paired(R["G1"], sp[i]["eval"], [j])["mean"] for j in cells + ["S_held_r4"]} for i in sp}
        dom = {}
        for j in cells:                                     # is the specialist for cell j the best on cell j, and by how much
            best_other = max(M[i][j] for i in sp if i != j); dom[j] = {"own": M[j][j], "best_other": best_other, "own_minus_other": M[j][j] - best_other}
        full_ext = {j: float(np.mean([o["external"][f"I1_s{s}"]["per_cell"][j] for s in (0, 1)])) for j in cells}
        cosm = {f"{i}~{j}": cos(sp[i]["delta"], sp[j]["delta"]) for a, i in enumerate(sp) for j in list(sp)[a + 1:]}
        n_distinct = sum(1 for j in cells if dom[j]["own_minus_other"] > 2 * 0.003)   # beyond ~2 x the typical per-cell paired SE (reported)
        o["specialists"] = {"transfer_matrix": M, "diagonal_dominance": dom, "I1_mixed_per_cell": full_ext, "param_cosines": cosm,
                            "n_functionally_distinct": n_distinct,
                            "per_cell_se_typical": float(np.median([paired(R["G1"], sp[i]["eval"], [j])["se"] for i in sp for j in cells]))}
        out[d] = o
    return out


def test_b():
    out = {"seeds": {}}
    rows = {r: {} for r in ("B2_recursive", "B2C_frozen")}
    for s in (0, 1, 2):
        B = jl(f"testB_s{s}.json")
        if not B:
            continue
        o = {}
        for r in rows:
            ck = B["routes"][r]["checkpoints"]
            o[r] = [{k: (x[k] if k != "rep" else x["rep"]) for k in ("step", "accepted", "acc_aulc_gain", "acc_k16_gain", "acc_ret_gain", "rep", "distance_rel", "BA_rel_W2", "step_norm", "cos_first_neg_grad")} for x in ck]
            o[r + "_best_verified"] = {k: v for k, v in B["routes"][r]["best_verified"].items() if k != "theta"}
            for x in ck:
                rows[r].setdefault(x["step"], []).append(x)
        b1 = B["routes"]["B1_conservative"]
        o["B1_conservative"] = {"rep": b1["rep"], "distance_rel": b1["distance_rel"], "head": b1["head"],
                                "n_accepted": sum(1 for h in b1["history"] if h.get("decision") in ("accept", "accepted", "provisional") or (h.get("selected") not in (None, "no_change"))),
                                "history": b1["history"]}
        if "B3_external" in B["routes"]:
            o["B3_external"] = [{k: x[k] for k in ("meta_step", "rep", "distance_rel", "BA_rel_W2")} for x in B["routes"]["B3_external"]["checkpoints"]]
            out["B3_external"] = o["B3_external"]
        out["seeds"][s] = o
    ext = out.get("B3_external", [])
    ext_final = next((x["rep"]["aulc"] for x in ext if x["meta_step"] == 240), None); out["B3_final_rep_aulc"] = ext_final
    summ = {}
    for r, d in rows.items():
        summ[r] = {}
        for st, xs in sorted(d.items()):
            a = [x["rep"]["aulc"] for x in xs]
            summ[r][st] = {"rep_aulc_mean": float(np.mean(a)), "rep_aulc_seeds": a, "held_aulc_mean": float(np.mean([x["rep"]["held_aulc"] for x in xs])),
                           "k16_mean": float(np.mean([x["rep"]["k16"] for x in xs])), "ret_mean": float(np.mean([x["rep"]["ret"] for x in xs])),
                           "n_accepted": sum(x["accepted"] for x in xs), "distance_rel_mean": float(np.mean([x["distance_rel"] for x in xs])),
                           "BA_rel_W2_mean": float(np.mean([x["BA_rel_W2"] for x in xs])),
                           "frac_of_B3": (float(np.mean(a)) / ext_final) if ext_final else None}
    dc = {}
    for st in summ["B2_recursive"]:
        diffs = [a - b for a, b in zip(summ["B2_recursive"][st]["rep_aulc_seeds"], summ["B2C_frozen"][st]["rep_aulc_seeds"])]
        dc[st] = {"mean": float(np.mean(diffs)), "seeds": diffs, "sd": float(np.std(diffs, ddof=1)) if len(diffs) > 1 else None}
    out["summary"] = summ; out["D_minus_C_matched_step"] = dc
    b1 = [out["seeds"][s]["B1_conservative"]["rep"]["aulc"] for s in out["seeds"]]
    out["B1_rep_aulc_mean"] = float(np.mean(b1)); out["B1_rep_aulc_seeds"] = b1
    return out


def test_c():
    C = jl("testC.json")
    if not C:
        return None
    G = C["generators"]; g1 = G["G1"]
    rows = {n: {k: v for k, v in g.items() if k != "proposal_vec"} for n, g in G.items()}
    # matched comparisons: self-improved vs frozen-updater route at the same seed and step
    pairs = {}
    for n, g in G.items():
        if g["class"] == "self_improved":
            m = n.replace("self_improved", "frozen_updater_route")
            if m in G:
                pairs[n] = {"step": int(n.split("_k")[-1]), "distance_self": g["distance_rel"], "distance_frozen": G[m]["distance_rel"],
                            "sub_self": g["subsequent_self_improvement_aulc"], "sub_frozen": G[m]["subsequent_self_improvement_aulc"],
                            "sub_self_minus_frozen": g["subsequent_self_improvement_aulc"] - G[m]["subsequent_self_improvement_aulc"],
                            "quality_self": g["quality_matched_aulc_gain"], "quality_frozen": G[m]["quality_matched_aulc_gain"]}
    by_class = {}
    for n, g in G.items():
        by_class.setdefault(g["class"], []).append(n)
    cls = {c: {"n": len(ns), "sub_mean": float(np.mean([G[n]["subsequent_self_improvement_aulc"] for n in ns])),
               "sub_minus_G1_mean": float(np.mean([G[n]["subsequent_self_improvement_aulc"] - g1["subsequent_self_improvement_aulc"] for n in ns])),
               "quality_mean": float(np.mean([G[n]["quality_matched_aulc_gain"] for n in ns])),
               "prop_cos_vs_G1_mean": float(np.mean([G[n]["proposal_cos_vs_G1"] for n in ns])),
               "prop_rel_change_mean": float(np.mean([G[n]["proposal_rel_change_vs_G1"] for n in ns])),
               "distance_mean": float(np.mean([G[n]["distance_rel"] for n in ns]))} for c, ns in by_class.items()}
    # relation to distance (all non-G1 generators): Pearson r of each measure with distance
    ng = [n for n in G if n != "G1"]; dist = np.array([G[n]["distance_rel"] for n in ng])
    corr = {}
    for k in ("subsequent_self_improvement_aulc", "quality_matched_aulc_gain", "proposal_rel_change_vs_G1", "cos_external_direction"):
        y = np.array([G[n][k] if G[n][k] is not None else np.nan for n in ng]); ok = ~np.isnan(y)
        corr[k] = float(np.corrcoef(dist[ok], y[ok])[0, 1]) if ok.sum() > 2 else None
    sm = [p["sub_self_minus_frozen"] for p in pairs.values()]
    return {"reference_directions": C["reference_directions"], "generators": rows, "self_vs_frozen_pairs": pairs, "by_class": cls,
            "corr_with_distance": corr, "G1_subsequent": g1["subsequent_self_improvement_aulc"], "G1_quality": g1["quality_matched_aulc_gain"],
            "self_minus_frozen_sub": {"mean": float(np.mean(sm)) if sm else None, "n_pairs": len(sm), "n_positive": int(sum(x > 0 for x in sm)),
                                      "sd": float(np.std(sm, ddof=1)) if len(sm) > 1 else None}}


def main():
    res = {"testA": test_a(), "chosen": jl("chosen_dist.json"), "testB": test_b(), "testC": test_c()}
    (OUT / "analysis.json").write_text(json.dumps(res, indent=1, default=float))
    A = res["testA"]
    for d, o in A.items():
        print(f"== Test A {d}: substantial {o['substantial']}")
        for I, b in o["by_interface"].items():
            print(f"   {I:5s} in-family {b['in_family_mean']:+.4f} seeds {[round(x, 4) for x in b['seeds']]}  held-out {b['held_out_mean']:+.4f}  held/in {b['held_over_in']:.2f}")
        for k, e in o["external"].items():
            print(f"   {k:8s} in {e['in_family']['mean']:+.4f}±{e['in_family']['se']:.4f}  k1 {e['k1']:+.4f} k16 {e['k16']:+.4f}  held {e['held_out']['mean']:+.4f}±{e['held_out']['se']:.4f}  ret {e['retention_k8']:+.4f}  cells {({c: round(v, 4) for c, v in e['per_cell'].items()})}")
        s = o["specialists"]; print("   specialists transfer (row = trained on):")
        for i, r in s["transfer_matrix"].items():
            print("     ", i, {j: round(v, 4) for j, v in r.items()})
        print("   dominance", {j: round(v["own_minus_other"], 4) for j, v in s["diagonal_dominance"].items()}, "typical SE", round(s["per_cell_se_typical"], 4), "n_distinct", s["n_functionally_distinct"])
        print("   param cos", {k: round(v, 3) for k, v in s["param_cosines"].items()})
    B = res["testB"]; print("== Test B  B3 final rep AULC", B["B3_final_rep_aulc"], "B3 traj", [(x["meta_step"], round(x["rep"]["aulc"], 4), round(x["distance_rel"], 3)) for x in B.get("B3_external", [])])
    for r, d in B["summary"].items():
        for st, x in d.items():
            print(f"   {r:13s} k={st:2d} rep {x['rep_aulc_mean']:+.4f} {[round(a, 4) for a in x['rep_aulc_seeds']]} held {x['held_aulc_mean']:+.4f} k16 {x['k16_mean']:+.4f} ret {x['ret_mean']:+.4f} acc {x['n_accepted']}/3 dist {x['distance_rel_mean']:.3f} BA {x['BA_rel_W2_mean']:.4f} frac {x['frac_of_B3']}")
    print("   D-C matched", {k: (round(v["mean"], 4), [round(a, 4) for a in v["seeds"]]) for k, v in B["D_minus_C_matched_step"].items()})
    print("   B1", B["B1_rep_aulc_mean"], [round(x, 4) for x in B["B1_rep_aulc_seeds"]], {s: (o["B1_conservative"]["distance_rel"], [h.get("selected") for h in o["B1_conservative"]["history"]]) for s, o in B["seeds"].items()})
    for s, o in B["seeds"].items():
        print("   best verified s", s, o["B2_recursive_best_verified"], o["B2C_frozen_best_verified"])
    C = res["testC"]
    if C:
        print("== Test C refs", {k: round(v, 5) for k, v in C["reference_directions"].items()}, "G1 sub", round(C["G1_subsequent"], 5), "G1 quality", round(C["G1_quality"], 5))
        for n, g in C["generators"].items():
            print(f"   {n:30s} d {g['distance_rel']:.3f} pcos {g['proposal_cos_vs_G1']:.3f} prel {g['proposal_rel_change_vs_G1']:.3f} q {g['quality_matched_aulc_gain']:+.5f} cext {g['cos_external_direction'] if g['cos_external_direction'] is None else round(g['cos_external_direction'], 3)} cgrad {g['cos_neg_gradient']:.3f} sub {g['subsequent_self_improvement_aulc']:+.5f}")
        print("   self-frozen sub", C["self_minus_frozen_sub"], "corr", C["corr_with_distance"])
        print("   by class", json.dumps(C["by_class"], indent=0))


if __name__ == "__main__":
    main()
