"""Task 9C analysis (TASK9C_PREREG.md as amended by Amendment 1). Exploratory: three task-stream seeds, no certification.
Reads runs9c/evals_s*_t*.json, baselines.json, tune.json, profile.json; writes runs9c/analysis.json."""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from srsi_meta.stats import hier_bootstrap  # noqa: E402
from srsi_persist.psv import BettingEProcess, Component  # noqa: E402

OUT = Path(__file__).resolve().parent.parent / "runs9c"
KS = [1, 2, 4, 8, 16]
PRIMARY = [f"S_in_r{r}" for r in (1, 2, 3, 4)] + [f"U_r{r}" for r in (1, 2, 3, 4)]
HELD = [f"S_held_r{r}" for r in (1, 2, 3, 4)] + ["orig_out"]
RET = ["orig_in"]
STAGE = {1: [f"S_in_r{r}" for r in (1, 2, 3, 4)], 2: ["U_r1", "U_r2"], 3: ["U_r3", "U_r4"]}
ALLSETS = PRIMARY + HELD + RET
MI_REL = 0.10


def load():
    runs = {}
    for p in sorted(OUT.glob("evals_s*_t*.json")):
        R = json.loads(p.read_text()); runs[(R["seed"], R["tseed"])] = R
    return runs


def vec(ev, sets, K=8):
    return np.concatenate([np.asarray(ev[s][str(K)], float) for s in sets])


def boot_diff(Avecs, Xvecs):
    """Per-seed paired (A - X) task vectors -> hierarchical bootstrap (positive = X better)."""
    return hier_bootstrap([a - x for a, x in zip(Avecs, Xvecs)])


def mean_curve(ev, sets):
    return {k: float(np.mean(vec(ev, sets, k))) for k in KS if str(k) in ev[sets[0]]}


def aulc(curve):
    xs = np.log2([k for k in KS if k in curve]); ys = [curve[k] for k in KS if k in curve]
    return float(np.trapezoid(ys, xs) / (xs[-1] - xs[0])) if len(xs) == 5 else None


def k_match(curve_by_k, target):
    """Smallest K (log2-interpolated) whose mean residual <= target; None if never reached."""
    ks = sorted(curve_by_k)
    for i, k in enumerate(ks):
        if curve_by_k[k] <= target:
            if i == 0:
                return float(k)
            k0, y0, y1 = ks[i - 1], curve_by_k[ks[i - 1]], curve_by_k[k]
            f = (y0 - target) / max(y0 - y1, 1e-12)
            return float(2 ** (np.log2(k0) + f * (np.log2(k) - np.log2(k0))))
    return None


def mi(b, ref_mean):
    rel = b["mean"] / ref_mean if ref_mean > 0 else 0.0
    return {"abs_reduction": b, "rel_reduction": rel, "meaningful": bool(rel >= MI_REL and b["lo"] > 0),
            "insufficient_evidence": bool(rel >= MI_REL and b["lo"] <= 0)}


def flat_ckpt(tag):
    p = OUT / "ckpt" / f"{tag}.pt"
    if not p.exists():
        return None
    sd = torch.load(p, map_location="cpu", weights_only=False)["gen"]
    return {k: v.reshape(-1).double() for k, v in sd.items()}


def g1_flat():
    sd = torch.load(OUT.parent / "runs6ct" / "rank4" / "ckpt" / "main_G1.pt", map_location="cpu", weights_only=False)["gen"]
    return {k: v.reshape(-1).double() for k, v in sd.items()}


def pcos(a, b, small):
    keys = [k for k in a if (not small) or k.split(".")[0] in ("log_alpha", "log_sigma", "coord_out")]
    va = torch.cat([a[k] for k in keys]); vb = torch.cat([b[k] for k in keys])
    return float(torch.dot(va, vb) / (va.norm() * vb.norm() + 1e-30))


def psv_lifetimes(gains, nulls=(0.0, 0.005), alphas=(0.0304, 0.0076), sims=2000, nmax=2000, seed=0):
    """Lifetimes needed by a betting e-process (srsi_persist.psv) to reject H0: E gain <= null, if lifetime gains were
    i.i.d. normal with the observed mean and s.d. (clipped to [-1, 1]). Planning number only."""
    mu, sd = float(np.mean(gains)), float(np.std(gains, ddof=1)) if len(gains) > 1 else 0.0
    rng = np.random.default_rng(seed); out = {"mu": mu, "sd": sd, "n_lifetimes_observed": len(gains), "estimates": {}}
    for null in nulls:
        comp = Component("gain", "lifetime", -1.0, 1.0, null)
        for a in alphas:
            ns = []
            for _ in range(sims):
                e = BettingEProcess(comp.m); n = None
                for i in range(1, nmax + 1):
                    e.update(comp.x(float(np.clip(rng.normal(mu, sd), -1, 1))))
                    if e.wealth >= 1 / a:
                        n = i; break
                ns.append(n if n is not None else nmax + 1)
            ns = np.array(ns)
            out["estimates"][f"null{null}_alpha{a}"] = {"median": float(np.median(ns)), "p90": float(np.quantile(ns, 0.9)),
                                                         "share_not_reached_by_nmax": float(np.mean(ns > nmax))}
    return out


def main():
    runs = load(); prof = json.loads((OUT / "profile.json").read_text())
    A = runs[(0, 0)]["versions"]["A"]["eval"]
    seeds = sorted({s for (s, t) in runs if t == 0})
    res = {"seeds": seeds, "tseeds_at_seed0": sorted(t for (s, t) in runs if s == 0), "exploratory": True, "no_certification": True}

    def versions(tag, tseed=0, ss=None):
        return [runs[(s, tseed)]["versions"][tag]["eval"] for s in (ss or seeds) if (s, tseed) in runs and tag in runs[(s, tseed)]["versions"]]

    finals = {"B_full": "B_full", "C_small": "C_small", "C_full": "C_full", "D_small": "D_small_stage3", "D_full": "D_full_stage3",
              "E_small": "E_small", "E_full": "E_full"}
    avail = {a: t for a, t in finals.items() if len(versions(t)) == len(seeds)}
    res["available_arms"] = list(avail); res["incomplete_arms"] = [a for a in finals if a not in avail]
    for (s, t), R in runs.items():
        if R.get("skipped"):
            res.setdefault("skipped", []).append({"seed": s, "tseed": t, "skipped": R["skipped"]})

    # ---- per-version summary tables
    tab = {"A": {"curve_primary": mean_curve(A, PRIMARY), "K8": {s: float(np.mean(A[s]["8"])) for s in ALLSETS}}}
    tab["A"]["aulc_primary"] = aulc(tab["A"]["curve_primary"])
    for arm, tag in avail.items():
        evs = versions(tag)
        tab[arm] = {"K8": {s: float(np.mean([np.mean(e[s]["8"]) for e in evs])) for s in ALLSETS},
                    "curve_primary": {k: float(np.mean([mean_curve(e, PRIMARY)[k] for e in evs])) for k in KS},
                    "curve_held": {k: float(np.mean([mean_curve(e, HELD)[k] for e in evs])) for k in KS}}
        tab[arm]["aulc_primary"] = aulc(tab[arm]["curve_primary"])
        tab[arm]["drift"] = [runs[(s, 0)]["versions"][tag]["drift"] for s in seeds]
    for st in (1, 2):
        for sub in ("small", "full"):
            tag = f"D_{sub}_stage{st}"
            evs = versions(tag)
            if len(evs) == len(seeds):
                tab[tag] = {"K8": {s: float(np.mean([np.mean(e[s]["8"]) for e in evs])) for s in ALLSETS}}
    res["table"] = tab

    # ---- learning efficiency: updates to matched error (target: A at K = 8, per set group)
    tgtP = float(np.mean(vec(A, PRIMARY))); eff = {"target_primary_A_K8": tgtP, "per_update_ms": {"generator": prof["G1_per_update_ms"]}}
    eff["A"] = {"K_match": k_match(tab["A"]["curve_primary"], tgtP)}
    for arm in avail:
        km = k_match(tab[arm]["curve_primary"], tgtP)
        eff[arm] = {"K_match": km, "cpu_ms_to_match": None if km is None else km * prof["G1_per_update_ms"]}
    eff["A"]["cpu_ms_to_match"] = eff["A"]["K_match"] * prof["G1_per_update_ms"] if eff["A"]["K_match"] else None
    if (OUT / "baselines.json").exists():
        bl = json.loads((OUT / "baselines.json").read_text())
        for m in ("SGD_dense", "Adam_dense", "LoRA_SGD", "LoRA_Adam"):
            cur = {}
            for key, ev in bl.items():
                if key.startswith(m + "_K"):
                    k = int(key.split("_K")[-1]); cur[k] = float(np.mean(vec(ev, PRIMARY, k)))
            km = k_match(cur, tgtP)
            eff[m] = {"curve_primary": dict(sorted(cur.items())), "K_match": km,
                      "cpu_ms_to_match": None if km is None else km * prof[f"{m}_per_update_ms"]}
        eff["oracle_rank4_ls_primary"] = float(np.mean(np.concatenate([bl["oracle_rank4_ls"][s]["-1"] for s in PRIMARY])))
    res["learning_and_wallclock_efficiency"] = eff

    # ---- hypotheses
    Ap = [vec(A, PRIMARY)] * len(seeds); Ah = [vec(A, HELD)] * len(seeds); Ar = [vec(A, RET)] * len(seeds)
    mA = float(np.mean(vec(A, PRIMARY))); mAh = float(np.mean(vec(A, HELD)))
    H = {}
    def gain(arm, sets, Avec):
        return boot_diff(Avec, [vec(e, sets) for e in versions(avail[arm])])
    if "C_full" in avail:
        H["H1_room_to_improve"] = mi(gain("C_full", PRIMARY, Ap), mA)
    if "C_small" in avail:
        g = mi(gain("C_small", PRIMARY, Ap), mA)
        ratio = g["abs_reduction"]["mean"] / H["H1_room_to_improve"]["abs_reduction"]["mean"] if "H1_room_to_improve" in H and H["H1_room_to_improve"]["abs_reduction"]["mean"] > 0 else None
        H["H2_small_subset_expressive"] = {**g, "gain_ratio_small_over_full": ratio,
                                           "pass": bool(g["meaningful"] and ratio is not None and ratio >= 0.5)}
    for sub in ("small", "full"):
        tags = ["A"] + [f"D_{sub}_stage{k}" for k in (1, 2, 3)]
        if not all(len(versions(t)) == len(seeds) for t in tags[1:]):
            continue
        ev = {t: ([A] * len(seeds) if t == "A" else versions(t)) for t in tags}
        inc = {}
        for k in (1, 2, 3):
            prev, cur = ev[tags[k - 1]], ev[tags[k]]
            own = boot_diff([vec(e, STAGE[k]) for e in prev], [vec(e, STAGE[k]) for e in cur])
            ref = float(np.mean([np.mean(vec(e, STAGE[k])) for e in prev]))
            earlier = {}
            for j in range(1, k):
                d = boot_diff([vec(e, STAGE[j]) for e in prev], [vec(e, STAGE[j]) for e in cur])   # positive = better
                earlier[f"stage{j}_cells"] = {"change": d, "degrades_beyond_0.01": bool(-d["lo"] >= 0.01)}
            profile = {s: float(np.mean([np.mean(p_[s]["8"]) - np.mean(c_[s]["8"]) for p_, c_ in zip(prev, cur)])) for s in ALLSETS}
            pos = {s: max(v, 0.0) for s, v in profile.items() if s in PRIMARY}
            share_own = sum(pos[s] for s in STAGE[k]) / max(sum(pos.values()), 1e-12)
            inc[f"increment{k}"] = {"own_cells": mi(own, ref), "earlier_cells": earlier, "gain_profile_K8": profile,
                                    "share_of_positive_primary_gain_on_own_cells": share_own,
                                    "primary_change": boot_diff([vec(e, PRIMARY) for e in prev], [vec(e, PRIMARY) for e in cur])}
        # functional novelty: correlation of per-task gain vectors between successive increments (primary set, seed-pooled)
        gv = {k: np.concatenate([vec(p_, PRIMARY) - vec(c_, PRIMARY) for p_, c_ in zip(ev[tags[k - 1]], ev[tags[k]])]) for k in (1, 2, 3)}
        corr = {f"inc{a}_vs_inc{b}": float(np.corrcoef(gv[a], gv[b])[0, 1]) for a, b in ((1, 2), (2, 3), (1, 3))}
        # parameter-space alignment (diagnostic only)
        G1f = g1_flat(); pc = {}
        for s in seeds:
            f = [G1f] + [flat_ckpt(f"s{s}_t0_D_{sub}_stage{k}") for k in (1, 2, 3)]
            if all(x is not None for x in f):
                d = [{n: f[k][n] - f[k - 1][n] for n in G1f} for k in (1, 2, 3)]
                pc[f"seed{s}"] = {"inc1_inc2": pcos(d[0], d[1], sub == "small"), "inc2_inc3": pcos(d[1], d[2], sub == "small")}
        h3 = all(inc[f"increment{k}"]["own_cells"]["meaningful"] for k in (1, 2, 3)) and \
            all(not v["degrades_beyond_0.01"] for k in (2, 3) for v in inc[f"increment{k}"]["earlier_cells"].values())
        H[f"H3_successive_{sub}"] = {"increments": inc, "functional_gain_correlation": corr, "parameter_cos_diagnostic": pc, "pass": bool(h3),
                                     "n_meaningful_increments": sum(inc[f"increment{k}"]["own_cells"]["meaningful"] for k in (1, 2, 3))}
    for sub in ("small", "full"):
        for kind in ("D", "C"):
            arm = f"{kind}_{sub}"
            if arm in avail:
                gi = gain(arm, PRIMARY, Ap); gh = gain(arm, HELD, Ah)
                rin = gi["mean"] / mA; rh = gh["mean"] / mAh
                H.setdefault("H4_transfer", {})[arm] = {"in_family": gi, "held_out": gh, "rel_in": rin, "rel_held": rh,
                                                        "pass": bool(gh["lo"] > 0 and rin > 0 and rh >= 0.5 * rin)}
        if f"D_{sub}" in avail and f"E_{sub}" in avail:
            dD = gain(f"D_{sub}", PRIMARY, Ap); dE = gain(f"E_{sub}", PRIMARY, Ap)
            e_minus_d = boot_diff([vec(e, PRIMARY) for e in versions(avail[f"E_{sub}"])], [vec(e, PRIMARY) for e in versions(avail[f"D_{sub}"])])
            kappa = dE["mean"] / dD["mean"] if dD["mean"] > 0 else None
            H.setdefault("H5_vs_single_global_fix_DIAGNOSTIC", {})[sub] = {
                "gain_D": dD, "gain_E": dE, "E_residual_minus_D_residual": e_minus_d, "kappa_G": kappa,
                "D_better_than_E": bool(e_minus_d["lo"] > 0), "captured_by_single_global_fix": bool(e_minus_d["lo"] <= 0 and (kappa is None or kappa > 0.8))}
    for arm in avail:
        r = boot_diff(Ar, [vec(e, RET) for e in versions(avail[arm])])           # positive = better retention
        H.setdefault("H6_retention", {})[arm] = {"change": r, "forgetting_beyond_0.01": bool(-r["lo"] >= 0.01), "pass": bool(-r["lo"] < 0.01)}
    res["hypotheses"] = H

    # ---- optimisation-failure check (train objective first vs last logged)
    of = {}
    for arm, tag in avail.items():
        rows = []
        for s in seeds:
            lg = runs[(s, 0)]["logs"].get(tag) or {}
            cur = lg.get("curve", [])
            if cur:
                rows.append((cur[0]["train_eval_norm_mse"], cur[-1]["train_eval_norm_mse"]))
        if rows:
            of[arm] = {"first_last": rows, "rel_drop_mean": float(np.mean([(a - b) / a for a, b in rows]))}
    res["optimisation_check"] = of

    # ---- task-stream vs generator-training-seed variation (D_small, E_small; primary gain over A)
    var = {}
    for arm, tag in (("D_small", "D_small_stage3"), ("E_small", "E_small")):
        across_stream = [float(np.mean(vec(A, PRIMARY) - vec(runs[(s, 0)]["versions"][tag]["eval"], PRIMARY))) for s in seeds if tag in runs[(s, 0)]["versions"]]
        across_train = [float(np.mean(vec(A, PRIMARY) - vec(runs[(0, t)]["versions"][tag]["eval"], PRIMARY))) for t in res["tseeds_at_seed0"] if tag in runs[(0, t)]["versions"]]
        var[arm] = {"gains_across_task_streams": across_stream, "sd_task_stream": float(np.std(across_stream, ddof=1)) if len(across_stream) > 1 else None,
                    "gains_across_training_seeds_at_stream0": across_train, "sd_training_seed": float(np.std(across_train, ddof=1)) if len(across_train) > 1 else None}
    res["variation"] = var

    # ---- PSV evidence estimate: lifetimes = independent task streams of D (small, then full)
    psv = {}
    for arm, tag in (("D_small", "D_small_stage3"), ("D_full", "D_full_stage3")):
        g = [float(np.mean(vec(A, PRIMARY) - vec(runs[(s, 0)]["versions"][tag]["eval"], PRIMARY))) for s in seeds if tag in runs[(s, 0)]["versions"]]
        if len(g) >= 2:
            psv[arm] = psv_lifetimes(g)
    res["psv_lifetime_evidence_estimate"] = psv

    # ---- classification (Amendment 1)
    h3s = H.get("H3_successive_small", {}).get("pass"); h3f = H.get("H3_successive_full", {}).get("pass")
    if h3f and not (h3s and H.get("H2_small_subset_expressive", {}).get("pass")):
        cls = "editable-interface limitation (full generator shows successive improvement; 70-parameter subset does not)"
    elif h3s:
        cls = "successive improvement demonstrated with the 70-parameter subset (exploratory)"
    elif not H.get("H1_room_to_improve", {}).get("meaningful", False):
        cls = "insufficient headroom (or insufficient evidence; see H1)"
    else:
        cls = "no successive improvement demonstrated under the tested conditions (see failure taxonomy)"
    res["classification"] = cls
    led = json.loads((OUT / "cpu_ledger.json").read_text()); res["cpu_ledger_used_s"] = led["used_s"]
    (OUT / "analysis.json").write_text(json.dumps(res, indent=1, default=float))
    print(cls); print(json.dumps({k: (v.get("pass") if isinstance(v, dict) and "pass" in v else "see analysis") for k, v in H.items()}, indent=1))


if __name__ == "__main__":
    main()
