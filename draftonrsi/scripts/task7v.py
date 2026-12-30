"""Task 7V: training-free statistical verifier - diagnostics (approved 2026-12-30). Caps: GPU 300 s, CPU 300 s
(ledgers runs7v/). No training of anything, no trust-region change (tau = 0.1), no flood-fill optimisation.

PRE-SPECIFIED before running (nothing below is tuned on validation):

stage shrinkage (CPU; existing results only)
    Data: 7SF (runs7sf/eval.json hold, 64 episodes; runs7sf/outcomes.json final-generator rows = historical) and 7S-B
    (runs7s/measure.json: val 64 = reporting; train 160 = historical). Per episode e, candidate k = 1..7:
        y_ek  = W_check(c0) - W_check(k)       4-instance check gain (acceptance-role data)
        theta = W_q(c0) - W_q(k)               fresh-query gain (reporting only)
    Normal-normal empirical Bayes per slot k: theta ~ N(mu_k, tau_k^2), y | theta ~ N(theta, sigma^2).
        sigma^2 (noise of a 4-instance mean) from the replicate identity Var(y_one - y) = (3/4) s_inst^2, so
        sigma^2 = Var(y_one - y) / 3, with y_one the 1-instance gain (check instance 1)   [check data only]
        mu_k = mean_e y_ek,  tau_k^2 = max(Var_e y_ek - sigma^2, 0.01)                   [check data only]
        posterior mean  theta_hat = mu_k + tau_k^2 / (tau_k^2 + sigma^2) (y_ek - mu_k)
    Variants: EB_hist  - hyperparameters from the historical rows' CHECK data (no fresh labels);
              EB_online - from earlier validation episodes' checks only (fixed random order, seed 0; raw until 8 seen);
              EB_label - mu_k, tau_k from historical FRESH outcomes, sigma^2 = Var(y - theta) (uses labels; reference).
    Policies (the acceptance rule (a)-(c) on measured checks is unchanged; only the ranking changes):
        EB_*_exhaustive: check all 8, take the highest theta_hat that passes (a)-(c);
        EB_hist_prior_top2: check the 2 highest mu_k (+ c0), take the higher theta_hat that passes.
    Reported against: exhaustive (raw), slot_prior_2, verifier_2 (7SF learned verifier), random_2, Taylor_2, H1, C1,
    oracle; paired episode bootstrap; apparent (check / posterior) vs realised (fresh) gain of the selected candidate.

stage measure (GPU, inference only)
    Edits per episode (14): no-update; H1; h1..h6 (7SF final decoders); C1; C1mix; E_R; E_SH; E_RM; E_DN.
    Episodes: 64 val_in held-out (reporting) and 64 training-stream episodes (index 470,000+; calibration only).
    Instances per episode: POOL = 4 support check instances + queries 1-32 (36; the candidate-evaluation pool);
    REF = queries 33-64 (32; held-out reference); RET = 32 base-distribution instances (retention).
    Per instance, edit, loop 1-8: exact; cell accuracy (target cells); loss l_t (as in training); label-free
    confidence (mean max-softmax over the predicted extent); stability (prediction identical to previous loop).

stage analyze (CPU)
    Scores (per instance; lower is better for areas): W = sum_t (1 - exact_t) [the decision metric];
    CW = sum_t (1 - cellacc_t); LW = sum_t l_t; label-free: UW = sum_t (1 - conf_t), SW = sum_t (1 - stable_t).
    A1 reliability: corr(pool n-instance paired difference by score, REF paired W difference), n in {1,2,4,8,16,36}.
    A2 fixed-n exhaustive selection by score vs incumbent (H1 for set A; C1 for set B): realised REF gain, apparent gain.
    A3 sequential acceptance on the actual per-instance data, incumbents H1 / C1 / no-update, looks at n = 4, 8, 16, 36:
        R_bet   one-sided betting test (Ville; anytime-valid) on X = (d + 8)/16, d = W_inc - W_k, H0: E d <= delta,
                predictable lambda; Bonferroni over candidates; IUT with acc8 non-inferiority (H0: E dA <= -0.02)
                and retention non-inferiority on RET (H0: E dR <= -0.02), each by the same betting test;
        R_t     the same tests by a one-sided paired t-test at each look, Bonferroni over candidates and looks
                (normal approximation: a heuristic at these n);
        elimination (both): drop k when its upper bound < the best lower bound (same bounds).
        Reported: acceptance rate, mean instances used, realised REF gain, and erroneous acceptance against REF
        (accepted k whose REF W is worse than the incumbent's by > 0; REF itself is noisy, so this over-counts errors).
"""
import json
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from scripts import task7hb as HB  # noqa: E402
from scripts import task7poc as PC  # noqa: E402
from scripts import task7s as S7  # noqa: E402
from scripts import task7sf as SF  # noqa: E402
from srsi_env import flood_families as FF  # noqa: E402
from srsi_meta import flood_adapt as FA  # noqa: E402
from srsi_meta import hyperlora as HL  # noqa: E402
from srsi_meta import speculative as SP  # noqa: E402
from srsi_meta.stats import hier_bootstrap, paired_difference  # noqa: E402
from srsi_model.budget import CPUBudget, GPUBudget  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "runs7v"
GPU_CAP, CPU_CAP = 300, 300
EDITS = ["no_update", "H1", "h1", "h2", "h3", "h4", "h5", "h6", "C1", "C1mix", "E_R", "E_SH", "E_RM", "E_DN"]
SET_A = [0, 1, 2, 3, 4, 5, 6, 7]                 # 7SF candidate set
SET_B = [0, 1, 8, 9, 10, 11, 12, 13]             # 7S-B candidate set
P = {"cal_offset": 470_000, "n_pool_q": 32, "n_ref": 32, "n_ret": 32, "delta": 0.0, "eps_acc": 0.02, "eps_ret": 0.02, "alpha": 0.05,
     "looks": [4, 8, 16, 36], "seed": 0}


def wj(n, o):
    (OUT / n).write_text(json.dumps(o, indent=1, default=float))


def rj(p):
    return json.loads(Path(p).read_text())


# ---------------------------------------------------------------- stage shrinkage (existing results)
def eb_fit(Y, Y1):
    """Y [E, 7] 4-instance gains, Y1 [E, 7] 1-instance gains -> (mu [7], tau2 [7], sigma2)."""
    s2 = float(np.var(Y1 - Y) / 3)
    mu = Y.mean(0); tau2 = np.maximum(Y.var(0) - s2, 0.01)
    return mu, tau2, s2


def eb_post(y, mu, tau2, s2):
    return mu + tau2 / (tau2 + s2) * (y - mu)


def gains(rows, key):
    return np.array([[r[key][0] - w for w in r[key][1:]] for r in rows])


def choose_by(meas, order_scores, cands):
    """Highest score among cands passing the measured acceptance rule (a)-(c); else 0."""
    ok = [k for k in cands if SP.accept(meas, k, 0.25)]
    return max(ok, key=lambda k: (order_scores[k], -k)) if ok else 0


def shrink_one(name, hist, val, extra=None):
    Yh, Y1h = gains(hist, "W_check"), gains(hist, "W_one"); Th = gains(hist, "W_q")
    Yv, Y1v, Tv = gains(val, "W_check"), gains(val, "W_one"), gains(val, "W_q")
    E = len(val); res = {"n_hist": len(hist), "n_val": E}
    mu_h, t2_h, s2_h = eb_fit(Yh, Y1h)
    s2_l = float(np.var(Yh - Th)); mu_l = Th.mean(0); t2_l = np.maximum(Th.var(0), 0.01)
    res["hyper"] = {"EB_hist": {"mu": mu_h.tolist(), "tau2": t2_h.tolist(), "sigma2": s2_h, "shrink_weight": (t2_h / (t2_h + s2_h)).tolist()},
                    "EB_label": {"mu": mu_l.tolist(), "tau2": t2_l.tolist(), "sigma2": s2_l, "shrink_weight": (t2_l / (t2_l + s2_l)).tolist()}}
    order = np.random.default_rng(P["seed"]).permutation(E)
    pick = {p: np.zeros(E, int) for p in ("exhaustive_raw", "EB_hist_exhaustive", "EB_online_exhaustive", "EB_label_exhaustive", "EB_hist_prior_top2", "prior_top2_raw")}
    app = {p: np.zeros(E) for p in pick}
    seen = []
    for e in order:
        r = val[e]; meas = {k: r[k] for k in ("W_check", "c8_check", "c8_ret")}; y = Yv[e]
        sc = {"exhaustive_raw": y, "EB_hist_exhaustive": eb_post(y, mu_h, t2_h, s2_h), "EB_label_exhaustive": eb_post(y, mu_l, t2_l, s2_l)}
        if len(seen) >= 8:
            mo, to, so = eb_fit(Yv[seen], Y1v[seen]); sc["EB_online_exhaustive"] = eb_post(y, mo, to, so)
        else:
            sc["EB_online_exhaustive"] = y
        for p, s in sc.items():
            k = choose_by(meas, np.r_[-1e9, s], range(1, 8)); pick[p][e] = k; app[p][e] = (s[k - 1] if k else 0.0)
        top = list(np.argsort(-mu_h)[:2] + 1)
        ph = eb_post(y, mu_h, t2_h, s2_h)
        k = choose_by(meas, np.r_[-1e9, ph], top); pick["EB_hist_prior_top2"][e] = k; app["EB_hist_prior_top2"][e] = ph[k - 1] if k else 0
        k = choose_by(meas, np.r_[-1e9, y], top); pick["prior_top2_raw"][e] = k; app["prior_top2_raw"][e] = y[k - 1] if k else 0
        seen.append(e)
    W = {p: np.array([val[e]["W_q"][pick[p][e]] for e in range(E)]) for p in pick}
    W["H1_alone"] = np.array([r["W_q"][1] for r in val]); W["oracle"] = np.array([min(r["W_q"]) for r in val])
    if extra:
        W.update(extra)
    WH1 = W["H1_alone"]; W0 = np.array([r["W_q"][0] for r in val])
    res["policies"] = {}
    for p, w in W.items():
        row = {"W": float(w.mean()), "gain_over_no_update": float((W0 - w).mean()), "incremental_over_H1": hier_bootstrap([WH1 - w])}
        if p in pick:
            I_sel = np.array([Tv[e][pick[p][e] - 1] if pick[p][e] else 0.0 for e in range(E)])
            row["apparent_gain_over_no_update"] = float(app[p].mean()); row["realised_gain_over_no_update"] = float(I_sel.mean())
            row["picks"] = np.bincount(pick[p], minlength=8).tolist()
        res["policies"][p] = row
    res["paired_W_reduction"] = {}
    for a in [p for p in W if p.startswith("EB")]:
        for b in ("exhaustive_raw", "prior_top2_raw", "H1_alone") + tuple(extra or {}):
            res["paired_W_reduction"][f"{a}_minus_{b}"] = paired_difference([W[b]], [W[a]])
    wj(f"shrinkage_{name}.json", res)
    print(name, json.dumps({p: (round(v["W"], 3), round(v["incremental_over_H1"]["mean"], 3), v.get("apparent_gain_over_no_update"), v.get("realised_gain_over_no_update")) for p, v in res["policies"].items()}, default=lambda x: round(x, 3)))
    for k, v in res["paired_W_reduction"].items():
        print("  ", k, round(v["mean"], 3), round(v["lo"], 3), round(v["hi"], 3))


def stage_shrinkage():
    A = rj(ROOT / "runs7sf/analysis.json"); C = rj(ROOT / "runs7sf/controls.json")
    hist = [r for r in rj(ROOT / "runs7sf/outcomes.json")["rows"] if r["generator"] == "final"]; val = rj(ROOT / "runs7sf/eval.json")["hold"]
    extra = {p: np.array(A["policies"][p]["W_per_episode"]) for p in ("verifier_2", "random_2", "taylor_2", "C1_alone", "exhaustive")}
    extra["slot_prior_2 (7SF control)"] = np.array(C["_W"]["slot_prior_2"])
    assert np.allclose(extra["exhaustive"], [r["W_q"][SP.choose({k: r[k] for k in ("W_check", "c8_check", "c8_ret")}, list(range(1, 8)), 0.25)] for r in val])
    shrink_one("7SF", hist, val, extra)
    M = rj(ROOT / "runs7s/measure.json")
    shrink_one("7SB", M["train"], M["val"])


# ---------------------------------------------------------------- stage measure (GPU, inference only)
@torch.no_grad()
def score_pairs(m, sp, st, pairs, d):
    """[N, 8] exact, cellacc, loss, conf (label-free), stable (label-free)."""
    ctx = FA.merged(sp, st) if st is not None else __import__("contextlib").nullcontext()
    with ctx:
        b = FA.batch_of([g for g, _ in pairs], [y for _, y in pairs], d)
        outs, _ = FA.run_loops(m, b, 8, range(1, 9))
        ex = FA.exact_rows(outs, b, range(1, 9)).T
        L, _ = FA.per_loop_losses(outs, b, range(1, 9))
        tc = b["target_cells"]; msk = tc != -100; n = msk.sum((1, 2)).clamp_min(1); C = b["canvas_side"]
        ca, cf, sb, prev = [], [], [], None
        for t in range(1, 9):
            cells, hl, wl = outs[t]
            ca.append(((cells.argmax(-1) == tc) & msk).sum((1, 2)) / n)
            ph, pw = hl[:, :C].argmax(-1) + 1, wl[:, :C].argmax(-1) + 1            # predicted extent (label-free)
            rr = torch.arange(cells.shape[1], device=d)[None, :, None]; cc = torch.arange(cells.shape[2], device=d)[None, None, :]
            pm = (rr < ph[:, None, None]) & (cc < pw[:, None, None])
            mp = cells.softmax(-1).max(-1).values
            cf.append((mp * pm).sum((1, 2)) / pm.sum((1, 2)).clamp_min(1))
            key = torch.cat([cells.argmax(-1).flatten(1), ph[:, None], pw[:, None]], 1)
            sb.append(torch.zeros(len(key), dtype=torch.bool, device=d) if prev is None else (key == prev).all(1)); prev = key
    f = lambda x: torch.stack(x, 1).float().cpu().numpy()
    return ex.cpu().numpy(), f(ca), L.T.float().cpu().numpy(), f(cf), torch.stack(sb, 1).cpu().numpy()


def stage_measure():
    d = SF.dev(); m, sp, H, hyp = SF.setup(d, ROOT / "runs7sf/ckpt/hyp_final.pt"); ex = PC.excl(); D = PC.data()
    ext = S7.external_edits(d)                                                # C1, C1mix, E_R, E_SH, E_RM, E_DN
    eps, fams, sel, hold = HB.val_halves(D)
    val = [(eps[i][0], eps[i][1], fams[i], f"val/{i}") for i in hold]
    cal = []
    for i in range(64):
        f = FF.TRAIN_FAMILIES[i % 4]; ep = FF.train_episode(f, P["cal_offset"] + i // 4, 16, 64, ex); cal.append((ep.support, ep.query, f, f"cal/{i}"))
    t0 = time.time(); out = {}
    for split, rows in (("val", val), ("cal", cal)):
        arr = {k: [] for k in ("exact", "cellacc", "loss", "conf", "stable")}; meta = []
        for j, (sup, q, fam, key) in enumerate(rows):
            feats = HL.support_features(m, sp, sup[:12], d)
            with torch.no_grad():
                cands, _ = SP.candidate_set_dec(H, hyp, feats, sp, 0.1)
            r = FF.rng("7v", "ret", key)
            ret = [FF.base_instance(r, i % 5, exclude=ex)[:2] for i in range(P["n_ret"])]
            pairs = sup[12:16] + q[:P["n_pool_q"]] + q[P["n_pool_q"]:P["n_pool_q"] + P["n_ref"]] + ret
            per = {k: [] for k in arr}
            for st in cands + ext:
                for k, v in zip(arr, score_pairs(m, sp, st, pairs, d)):
                    per[k].append(v)
            for k in arr:
                arr[k].append(np.stack(per[k]))                                 # [14, 100, 8]
            meta.append({"key": key, "family": fam})
        np.savez_compressed(OUT / f"scores_{split}.npz", **{k: np.stack(v).astype(np.float16 if k in ("cellacc", "loss", "conf") else bool) for k, v in arr.items()})
        out[split] = meta
    out["layout"] = {"edits": EDITS, "pool": [0, 36], "ref": [36, 68], "ret": [68, 100]}; out["wall_s"] = time.time() - t0
    wj("measure_meta.json", out); print("measure wall", round(out["wall_s"], 1))


# ---------------------------------------------------------------- stage analyze (CPU)
def load(split):
    z = np.load(OUT / f"scores_{split}.npz")
    ex, ca, lo, cf, sb = (z[k].astype(np.float64) for k in ("exact", "cellacc", "loss", "conf", "stable"))
    S = {"W (exact)": (1 - ex).sum(-1), "CW (cell)": (1 - ca).sum(-1), "LW (loss)": lo.sum(-1),
         "UW (label-free conf)": (1 - cf).sum(-1), "SW (label-free stability)": (1 - sb).sum(-1)}
    return S, ex[..., 7]                                                         # scores [E, 14, 100]; acc8 [E, 14, 100]


def bet_reject(x, m, alpha, n_plan=None):
    """One-sided betting test of H0: E[x_i | past] <= m for x in [0, 1] (Ville's inequality: P_H0(sup wealth >= 1/alpha)
    <= alpha, valid for ANY predictable lambda >= 0). Wealth K_n = prod (1 + lambda_i (x_i - m)); lambda_i is a
    growth-rate (Kelly-type) plug-in from PAST observations only (pseudo-observation 0.5, variance prior 0.25),
    clipped to [0, 0.9/m] so wealth stays positive. Returns the first index with K >= 1/alpha, else None."""
    K, mean, M2, n = 1.0, 0.5, 0.25, 1                                         # running stats incl. one pseudo-obs
    for i, xi in enumerate(x):
        var = max(M2 / n, 1e-3)
        lam = min(max((mean - m) / var, 0.0), 0.9 / m)
        K *= 1 + lam * (xi - m)
        n += 1; dlt = xi - mean; mean += dlt / n; M2 += dlt * (xi - mean)
        if K >= 1 / alpha:
            return i
    return None


def t_lcb(d, a):
    from scipy.stats import t as tdist
    n = len(d)
    if n < 2:
        return -np.inf, np.inf
    sd = d.std(ddof=1) / np.sqrt(n); q = tdist.ppf(1 - a, n - 1)
    return d.mean() - q * max(sd, 1e-9), d.mean() + q * max(sd, 1e-9)


def validity_check(n_sim=2000, n=36, alpha=0.05, seed=1):
    """Type-I error of bet_reject at the null boundary (E x = m exactly) for three bounded distributions."""
    g = np.random.default_rng(seed); out = {}
    for name, draw in (("bernoulli", lambda m: (g.random(n) < m).astype(float)), ("three-point", lambda m: g.choice([0.0, m, 1.0], n, p=[(1 - m) / 2, m, (1 - m) / 2]) if False else g.choice([m - min(m, 1 - m), m, m + min(m, 1 - m)], n)),
                       ("beta", lambda m: g.beta(2 * m / (1 - m) if m < 1 else 1, 2, n))):
        for m in (0.5, 0.51):
            rej = sum(bet_reject(draw(m), m, alpha) is not None for _ in range(n_sim))
            out[f"{name}, m={m}"] = rej / n_sim
    return out


def stage_analyze():
    Sv, A8v = load("val"); Sc, A8c = load("cal"); res = {"betting_test_type_I_at_null_boundary (alpha 0.05)": validity_check()}
    pool, ref, ret = slice(0, 36), slice(36, 68), slice(68, 100); rng = np.random.default_rng(P["seed"])
    E = Sv["W (exact)"].shape[0]
    # A1 reliability: corr of n-instance pool paired differences (score s) with REF W differences, over (episode, pair)
    def pairs_of(cset, inc):
        return [(inc, k) for k in cset if k not in (inc, 0)]
    A1 = {}
    for setname, cset, inc in (("A vs H1", SET_A, 1), ("B vs C1", SET_B, 8)):
        A1[setname] = {}
        refd = np.array([[Sv["W (exact)"][e, i, ref].mean() - Sv["W (exact)"][e, k, ref].mean() for (i, k) in pairs_of(cset, inc)] for e in range(E)]).ravel()
        for s, X in Sv.items():
            A1[setname][s] = {}
            for n in (1, 2, 4, 8, 16, 36):
                cs = []
                for rep in range(20 if n < 36 else 1):
                    idx = rng.choice(36, n, replace=False) if n < 36 else np.arange(36)
                    dd = np.array([[X[e, i, pool][idx].mean() - X[e, k, pool][idx].mean() for (i, k) in pairs_of(cset, inc)] for e in range(E)]).ravel()
                    cs.append(np.corrcoef(dd, refd)[0, 1])
                A1[setname][s][n] = float(np.nanmean(cs))
        # REF split-half reliability (the attenuation ceiling for every score)
        h1 = np.array([[Sv["W (exact)"][e, i, 36:52].mean() - Sv["W (exact)"][e, k, 36:52].mean() for (i, k) in pairs_of(cset, inc)] for e in range(E)]).ravel()
        h2 = np.array([[Sv["W (exact)"][e, i, 52:68].mean() - Sv["W (exact)"][e, k, 52:68].mean() for (i, k) in pairs_of(cset, inc)] for e in range(E)]).ravel()
        A1[setname]["REF split-half corr (16 vs 16)"] = float(np.corrcoef(h1, h2)[0, 1])
    res["A1_reliability_corr_with_REF"] = A1
    # A2 fixed-n exhaustive selection by score vs incumbent
    A2 = {}
    for setname, cset, inc in (("A vs H1", SET_A, 1), ("B vs C1", SET_B, 8)):
        A2[setname] = {}
        cand = [k for k in cset if k not in (0,)]
        Wref = Sv["W (exact)"][:, :, ref].mean(-1)
        A2[setname]["oracle_REF_gain_over_incumbent"] = float(np.mean(Wref[:, inc] - Wref[:, cand].min(1)))
        for s, X in Sv.items():
            A2[setname][s] = {}
            for n in (4, 8, 16, 36):
                sel = np.array([cand[int(np.argmin(X[e][cand][:, :n].mean(-1)))] for e in range(E)])
                app = np.array([X[e, inc, :n].mean() - X[e, k, :n].mean() for e, k in enumerate(sel)])
                real = np.array([Wref[e, inc] - Wref[e, k] for e, k in enumerate(sel)])
                A2[setname][s][n] = {"realised_REF_W_gain": float(real.mean()), "apparent_gain_in_score_units": float(app.mean())}
    res["A2_fixed_n_selection"] = A2
    # A3 sequential acceptance with elimination (decision metric W; IUT with acc8 and retention non-inferiority)
    A3 = {}
    a = P["alpha"]
    for setname, cset, inc in (("A vs H1", SET_A, 1), ("A vs C1", SET_A[1:] + [8], 8), ("B vs C1", SET_B, 8), ("A vs no-update", SET_A, 0)):
        cand = [k for k in cset if k != inc and k != 0] if inc != 0 else [k for k in cset if k != 0]
        K = len(cand)
        for rule in ("R_bet", "R_t"):
            acc, used, real, err, picks = 0, [], [], 0, []
            Wref = Sv["W (exact)"][:, :, ref].mean(-1)
            for e in range(E):
                perm = rng.permutation(36)
                Xw = Sv["W (exact)"][e][:, pool][:, perm]; Xa = A8v[e][:, pool][:, perm]; Xr = A8v[e][:, ret]
                alive = list(cand); chosen = None; n_used = 0
                for nl in P["looks"]:
                    n_used = nl; lcb, ucb, okc = {}, {}, {}
                    for k in alive:
                        dW = Xw[inc, :nl] - Xw[k, :nl]; dA = Xa[k, :nl] - Xa[inc, :nl]; dR = Xr[k] - Xr[inc]
                        if rule == "R_t":
                            al = a / (K * len(P["looks"]))
                            lcb[k], ucb[k] = t_lcb(dW, al)
                            okc[k] = lcb[k] > P["delta"] and t_lcb(dA, al)[0] > -P["eps_acc"] and t_lcb(dR, a / K)[0] > -P["eps_ret"]
                        else:
                            al = a / K
                            rej = bet_reject((dW + 8) / 16, (P["delta"] + 8) / 16, al, 36)
                            rejA = bet_reject((dA + 1) / 2, (1 - P["eps_acc"]) / 2, al, 36)
                            rejR = bet_reject((dR + 1) / 2, (1 - P["eps_ret"]) / 2, al, 32)
                            okc[k] = rej is not None and rejA is not None and rejR is not None
                            lcb[k], ucb[k] = t_lcb(dW, al)                       # elimination only (heuristic bounds)
                    if any(okc.values()):
                        chosen = max([k for k in alive if okc[k]], key=lambda k: lcb[k]); break
                    best_l = max(lcb.values()); alive = [k for k in alive if ucb[k] >= best_l]
                    if not alive:
                        break
                used.append(n_used)
                if chosen is not None:
                    acc += 1; g = Wref[e, inc] - Wref[e, chosen]; real.append(g); err += g < 0; picks.append(EDITS[chosen])
                else:
                    real.append(0.0)
            A3[f"{setname} | {rule}"] = {"accept_rate": acc / E, "mean_instances_used": float(np.mean(used)), "realised_REF_gain_over_incumbent": float(np.mean(real)),
                                         "erroneous_accepts_vs_REF (REF noisy)": int(err), "picks": {p: picks.count(p) for p in set(picks)}}
    res["A3_sequential"] = A3
    # A4 per-instance noise of paired W differences and label-free correlation on REF inputs (PPI feasibility)
    A4 = {}
    for s, X in Sv.items():
        d = np.array([[X[e, 1, ref] - X[e, k, ref] for k in range(2, 8)] for e in range(E)])  # [E, 6, 32]
        dW = np.array([[Sv["W (exact)"][e, 1, ref] - Sv["W (exact)"][e, k, ref] for k in range(2, 8)] for e in range(E)])
        A4[s] = {"per_instance_sd_of_paired_diff (set A vs H1)": float(d.std(-1).mean()),
                 "instance_level_corr_with_W_diff": float(np.corrcoef(d.ravel(), dW.ravel())[0, 1])}
    res["A4_instance_level"] = A4
    wj("analysis.json", res)
    print(json.dumps(res["A1_reliability_corr_with_REF"], indent=1, default=lambda x: round(x, 3)))
    print(json.dumps(res["A3_sequential"], indent=1)); print(json.dumps(res["A4_instance_level"], indent=1))


def stage_decompose():
    """POST-HOC (added after analyze): which IUT component blocks acceptance; samples needed; W-only acceptance;
    CIs for the continuous-vs-exact selection difference. Same data, same tests."""
    Sv, A8v = load("val"); E = Sv["W (exact)"].shape[0]; pool, ref, ret = slice(0, 36), slice(36, 68), slice(68, 100); a = P["alpha"]
    res = {}; rng = np.random.default_rng(1)
    for setname, cset, inc in (("A vs no-update", SET_A, 0), ("A vs H1", SET_A, 1), ("B vs C1", SET_B, 8)):
        cand = [k for k in cset if k not in (inc, 0)] if inc else [k for k in cset if k != 0]; K = len(cand); r = {}
        comp = {"W gain > 0": [], "acc8 non-inferior (-0.02)": [], "retention non-inferior (-0.02)": []}; nreq = {k: [] for k in comp}
        for e in range(E):
            for k in cand:
                dW = Sv["W (exact)"][e, inc, pool] - Sv["W (exact)"][e, k, pool]; dA = A8v[e, k, pool] - A8v[e, inc, pool]; dR = A8v[e, k, ret] - A8v[e, inc, ret]
                for name, x, m in (("W gain > 0", (dW + 8) / 16, 0.5), ("acc8 non-inferior (-0.02)", (dA + 1) / 2, (1 - P["eps_acc"]) / 2),
                                   ("retention non-inferior (-0.02)", (dR + 1) / 2, (1 - P["eps_ret"]) / 2)):
                    comp[name].append(bet_reject(x, m, a / K) is not None)
                    lams = np.linspace(0, 0.99 / m, 200)                     # empirically optimal betting growth rate
                    g = max(float(np.mean(np.log1p(l * (x - m)))) for l in lams)
                    nreq[name].append(np.log(K / a) / g if g > 1e-12 else np.inf)
        r["component_pass_rate (betting, n=36 / 32)"] = {k: float(np.mean(v)) for k, v in comp.items()}
        r["approx_n_needed_median (log(K/alpha)/optimal empirical growth)"] = {k: float(np.median(v)) for k, v in nreq.items()}
        r["share_with_no_positive_effect (n_needed = inf)"] = {k: float(np.mean(np.isinf(v))) for k, v in nreq.items()}
        res[setname] = r
    # selection by LW vs W at n = 4, 8 (paired over episodes)
    sel = {}
    for setname, cset, inc in (("A vs H1", SET_A, 1), ("B vs C1", SET_B, 8)):
        cand = [k for k in cset if k != 0]; Wref = Sv["W (exact)"][:, :, ref].mean(-1)
        for n in (4, 8, 16):
            g = {}
            for s_ in ("W (exact)", "LW (loss)", "CW (cell)"):
                X = Sv[s_]; ks = [cand[int(np.argmin(X[e][cand][:, :n].mean(-1)))] for e in range(E)]
                g[s_] = np.array([Wref[e, inc] - Wref[e, k] for e, k in enumerate(ks)])
            sel[f"{setname}, n={n}"] = {f"{s_} minus W (exact)": paired_difference([g["W (exact)"]], [g["W (exact)"] - (g[s_] - g["W (exact)"])]) for s_ in ("LW (loss)", "CW (cell)")}
    res["selection_gain_difference_vs_exact (REF W; positive = better than exact)"] = sel
    wj("decompose.json", res); print(json.dumps(res, indent=1, default=lambda x: round(x, 3) if isinstance(x, float) else x))


def power():
    b = subprocess.run(["pmset", "-g", "batt"], capture_output=True, text=True).stdout
    return "AC Power" in b, b.strip().splitlines()[0] if b.strip() else ""


if __name__ == "__main__":
    OUT.mkdir(exist_ok=True); stage = sys.argv[1]
    if stage in ("shrinkage", "analyze", "decompose"):
        with CPUBudget(OUT / "cpu_ledger.json", CPU_CAP, f"task7v:{stage}"):
            {"shrinkage": stage_shrinkage, "analyze": stage_analyze, "decompose": stage_decompose}[stage]()
    else:
        ac, line = power()
        if not ac:
            raise SystemExit(f"STOP: AC power required ({line})")
        with open(OUT / "power_log.jsonl", "a") as f:
            f.write(json.dumps({"time": time.strftime("%Y-%m-%dT%H:%M:%S"), "stage": stage, "power": line}) + "\n")
        with GPUBudget(OUT / "gpu_ledger.json", GPU_CAP, f"task7v:{stage}"):
            stage_measure()
