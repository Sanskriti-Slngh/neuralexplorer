"""Analysis of the parallel-generation experiments (Amendments 6-7). Reads runs10/final2.json and the PG experience logs.

Primary (Amendment 6, preserved; Holm over the five): E1 PG-E, E2 PG-PG_rand, E2 PG-PG_fixed, E4 PG-PG_fe (view Q, with K16
and retention non-inferior), E6 PG_cm-G1 (view Ca). Amendment 7 (secondary, each reported separately): E6 PG_cm vs B, vs
E_cm, vs G1+LS (view Ca); non-weight contribution of PG_cm heads (head vs its weights-only projection, view Ca); every
primary comparison also in views C and Ca; candidate quality; discovery cost and payback.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from srsi_gsm.analysis import hboot, holm


def heads(F, prefix):
    out = {}
    for k, r in F.items():
        if k.startswith(prefix + "_s") and k[len(prefix) + 2:].isdigit():
            out[int(k[len(prefix) + 2:])] = r
    return out


def per_seed_vs_ref(F, H, ref, key, metric="aulc"):
    R = F[ref][key]
    return [np.array(R) - np.array(h[key]) if metric == "retention" else np.array(R[metric]) - np.array(h[key][metric]) for _, h in sorted(H.items())]


def arm_vs_arm(F, A, B, key, metric="aulc"):
    """A's gain over B: pairs tasks; seeds are independent between arms, so per-task differences are taken between the
    arm means over seeds (the same sealed tasks), bootstrapped over tasks with seed resampling inside each arm."""
    def arr(H):
        return np.array([np.array(h[key]) if metric == "retention" else np.array(h[key][metric]) for _, h in sorted(H.items())])
    a, b = arr(A), arr(B)
    if not len(a) or not len(b):
        return {"mean": None}
    rng = np.random.default_rng(0); n_t = a.shape[1]; st = []
    for _ in range(10_000):
        ta = rng.integers(0, n_t, n_t); sa = rng.integers(0, len(a), len(a)); sb = rng.integers(0, len(b), len(b))
        st.append(float((b[sb][:, ta].mean(0) - a[sa][:, ta].mean(0)).mean()))
    st = np.array(st); m = float((b.mean(0) - a.mean(0)).mean())
    return {"mean": m, "lower95": float(np.quantile(st, 0.05)), "upper95": float(np.quantile(st, 0.95)), "p": float(np.mean(st <= 0)),
            "seeds": [len(a), len(b)]}


def compare(F, A, B, view):
    key = f"in_family|{view}"
    main = arm_vs_arm(F, A, B, key)
    if main.get("mean") is None:
        return {"aulc": main, "pass_uncorrected": False, "p": 1.0, "note": "arm missing"}
    k16 = arm_vs_arm(F, A, B, key, "k16"); ret = arm_vs_arm(F, A, B, f"retention|{view}", "retention")
    ok = main.get("mean") is not None and main["lower95"] > 0 and k16["lower95"] > -0.005 and ret["lower95"] > -0.01
    return {"aulc": main, "k16": k16, "retention": ret, "pass_uncorrected": bool(ok), "p": main.get("p", 1.0) if ok else 1.0}


def candidate_quality(lifedir, arm):
    """Per generation, from PG experience logs: finding (candidate gains) vs choosing (leader verified)."""
    gens, per_editor = [], {}
    for d in sorted(Path(lifedir).glob(f"PG_{arm}_s[0-9]")):
        if not (d / "experience.jsonl").exists():
            continue
        for line in open(d / "experience.jsonl"):
            r = json.loads(line); cs = r["candidates"]
            g = [c["select_gain"] for c in cs]
            if not g:
                continue
            best = max(cs, key=lambda c: c["select_gain"])
            gens.append({"seed": d.name, "gen": r["gen"], "n_candidates": len(g), "n_improving": int(sum(x > 0 for x in g)),
                         "best_editor": best["editor"], "best_minus_mean": float(max(g) - np.mean(g)), "best_gain": float(max(g)),
                         "mean_gain": float(np.mean(g)), "leader_verified": r["outcome"] == "committed", "leader": r.get("leader"),
                         "pred_err": [c["select_gain"] - c["predicted_mean"] for c in cs],
                         "pred_cover": [abs(c["select_gain"] - c["predicted_mean"]) <= c["predicted_sd"] for c in cs]})
            for c in cs:
                per_editor.setdefault(c["editor"], []).append((r["gen"], c["select_gain"]))
    if not gens:
        return None
    G = np.array([x["gen"] for x in gens])
    slope = lambda y: float(np.polyfit(G, np.array(y), 1)[0]) if len(set(G)) > 1 else None
    led = [x for x in gens if x["leader"]]
    return {"n_generations": len(gens), "mean_n_improving": float(np.mean([x["n_improving"] for x in gens])),
            "best_editor_counts": {e: sum(x["best_editor"] == e for x in gens) for e in {x["best_editor"] for x in gens}},
            "mean_best_minus_mean": float(np.mean([x["best_minus_mean"] for x in gens])),
            "leader_verified_rate": (sum(x["leader_verified"] for x in led) / len(led)) if led else None,
            "trend_per_generation": {"best_gain": slope([x["best_gain"] for x in gens]), "mean_gain": slope([x["mean_gain"] for x in gens]),
                                     "n_improving": slope([x["n_improving"] for x in gens])},
            "per_editor_trend": {e: float(np.polyfit([a for a, _ in v], [b for _, b in v], 1)[0]) if len({a for a, _ in v}) > 1 else None for e, v in per_editor.items()},
            "per_editor_mean_gain": {e: float(np.mean([b for _, b in v])) for e, v in per_editor.items()},
            "prediction": {"mean_abs_error": float(np.mean([abs(e) for x in gens for e in x["pred_err"]])),
                           "coverage_1sd": float(np.mean([c for x in gens for c in x["pred_cover"]]))},
            "note": "candidate gains are relative to the CURRENT head, which improves over a lifetime; a falling trend can reflect "
                    "less remaining headroom, not worse editors (compare arms, e.g. PG vs PG_fe, at the same generation)"}


def discovery_cost(lifedir, arm):
    tot, per = {}, []
    for d in sorted(Path(lifedir).glob(f"PG_{arm}_s[0-9]")):
        life = {}
        if not (d / "experience.jsonl").exists():
            continue
        for line in open(d / "experience.jsonl"):
            for cat, m in json.loads(line).get("discovery_cost", {}).items():
                for k, x in m.items():
                    life.setdefault(cat, {}).setdefault(k, 0.0); life[cat][k] += x
        per.append(life)
    for life in per:
        for cat, m in life.items():
            for k, x in m.items():
                tot.setdefault(cat, {}).setdefault(k, []).append(x)
    return {cat: {k: float(np.mean(v)) for k, v in m.items()} for cat, m in tot.items()}


def fe_to_target(curve_res, target, budgets=(3, 6, 12, 24, 48)):
    """FE needed to reach `target` residual on one task (log-linear interpolation between budgets); None if never."""
    for i, B in enumerate(budgets):
        if curve_res[i] <= target:
            if i == 0:
                return float(B)
            r0, r1 = curve_res[i - 1], curve_res[i]; lb0, lb1 = np.log(budgets[i - 1]), np.log(B)
            w = (r0 - target) / max(r0 - r1, 1e-12); return float(np.exp(lb0 + w * (lb1 - lb0)))
    return None


def main(out_dir, fname="final2.json", out_name="analysis_pg.json"):
    out_dir = Path(out_dir); F = json.loads((out_dir / fname).read_text()); L = out_dir / "lifetimes"
    H = {a: heads(F, a) for a in ("PG", "PG_rand", "PG_fixed", "PG_multi", "PG_fe", "PG_cm", "E", "E_cm", "B")}
    res = {"primary": {}, "secondary": {}}
    res["primary"]["E1_PG_vs_E"] = compare(F, H["PG"], H["E"], "Q")
    res["primary"]["E2_PG_vs_PG_rand"] = compare(F, H["PG"], H["PG_rand"], "Q")
    res["primary"]["E2_PG_vs_PG_fixed"] = compare(F, H["PG"], H["PG_fixed"], "Q")
    res["primary"]["E4_PG_vs_PG_fe"] = compare(F, H["PG"], H["PG_fe"], "Q")
    g1 = hboot(per_seed_vs_ref(F, H["PG_cm"], "G1", "in_family|Ca")) if H["PG_cm"] else {"mean": None}
    k16 = hboot(per_seed_vs_ref(F, H["PG_cm"], "G1", "in_family|Ca", "k16"), null=-0.005) if H["PG_cm"] else {"lower95": None}
    ret = hboot(per_seed_vs_ref(F, H["PG_cm"], "G1", "retention|Ca", "retention"), null=-0.01) if H["PG_cm"] else {"lower95": None}
    ok6 = g1.get("lower95") is not None and g1["lower95"] > 0 and k16["lower95"] > -0.005 and ret["lower95"] > -0.01
    res["primary"]["E6_PG_cm_vs_G1_Ca"] = {"aulc": g1, "k16": k16, "retention": ret, "pass_uncorrected": bool(ok6), "p": g1.get("p", 1.0) if ok6 else 1.0}
    res["holm_primary"] = holm({k: v["p"] for k, v in res["primary"].items()})
    res["secondary"]["E3_PG_vs_PG_multi_two_sided"] = {v: compare(F, H["PG"], H["PG_multi"], v) for v in ("Q", "Ca")}
    for k, (a, b) in {"E1": ("PG", "E"), "E2_rand": ("PG", "PG_rand"), "E2_fixed": ("PG", "PG_fixed"), "E4": ("PG", "PG_fe")}.items():
        res["secondary"][f"{k}_views_C_Ca"] = {v: compare(F, H[a], H[b], v) for v in ("C", "Ca")}
    sec6 = {"vs_B": compare(F, H["PG_cm"], H["B"], "Ca"), "vs_E_cm": compare(F, H["PG_cm"], H["E_cm"], "Ca"),
            "vs_G1_LS": hboot(per_seed_vs_ref(F, H["PG_cm"], "G1_LS", "in_family|Ca")) if H["PG_cm"] else None}
    W = heads(F, "PG_cm_weightsonly"); Cfg = heads(F, "PG_cm_configonly")
    sec6["non_weight_contribution"] = arm_vs_arm(F, H["PG_cm"], W, "in_family|Ca") if W else None    # head vs its weights-only projection
    sec6["weight_contribution"] = arm_vs_arm(F, H["PG_cm"], Cfg, "in_family|Ca") if Cfg else None
    nw = sec6["non_weight_contribution"]
    sec6["claim_compute_efficient_non_weight_discovery"] = bool(nw and nw.get("lower95") is not None and nw["lower95"] > 0 and ok6)
    res["secondary"]["E6_amendment7"] = sec6
    res["candidate_quality"] = {a: candidate_quality(L, a) for a in ("PG", "PG_fe", "PG_rand", "PG_fixed", "PG_multi", "PG_cm")}
    res["discovery_cost_per_lifetime"] = {a: discovery_cost(L, a) for a in ("PG", "PG_cm")}
    # payback: FE saved per task to reach G1's own B = 48 quality, vs the lifetime discovery FE (measured + analytic)
    pay = {}
    for a in ("PG", "PG_cm"):
        if not H[a]:
            continue
        g1c = F["G1"]["in_family_curves|Ca"]; saved = []
        for _, h in H[a].items():
            hc = h["in_family_curves|Ca"]
            for t in range(len(g1c)):
                need = fe_to_target(hc[t], g1c[t][-1]); saved.append(48.0 - need if need is not None else -np.inf)
        s = [x for x in saved if np.isfinite(x)]; frac_never = 1 - len(s) / len(saved)
        dc = res["discovery_cost_per_lifetime"].get(a, {}); disc_fe = sum(m.get("fe", 0) + m.get("analytic_fe", 0) for m in dc.values())
        mean_saved = float(np.mean(s)) if s else None
        pay[a] = {"mean_fe_saved_per_task_at_G1_quality": mean_saved, "fraction_tasks_never_reaching_G1_quality": frac_never,
                  "discovery_fe_per_lifetime": disc_fe,
                  "break_even_tasks": (disc_fe / mean_saved) if mean_saved and mean_saved > 0 else None}
    res["payback"] = pay
    res["decision_table_inputs"] = {
        "PG_beats_E": res["primary"]["E1_PG_vs_E"]["pass_uncorrected"], "PG_beats_PG_fe": res["primary"]["E4_PG_vs_PG_fe"]["pass_uncorrected"],
        "PG_beats_random": res["primary"]["E2_PG_vs_PG_rand"]["pass_uncorrected"], "PG_beats_always_tools": res["primary"]["E2_PG_vs_PG_fixed"]["pass_uncorrected"],
        "PG_cm_beats_weights_only_Ca": sec6["vs_B"]["pass_uncorrected"]}
    res["scope_note"] = ("Editors search a predefined, typed configuration space plus generator weights; enabling an existing "
                         "operator (e.g. line search) is autonomous configuration discovery, not the invention of a new learning algorithm.")
    (out_dir / out_name).write_text(json.dumps(res, indent=1, default=float))
    return res
