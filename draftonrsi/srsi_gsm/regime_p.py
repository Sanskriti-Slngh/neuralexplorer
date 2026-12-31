"""Regime P: full-information planted-fault episodes (selector pre-training pool and the B1 held-out evaluation) and the
preregistered B1 analysis (Amendment 2 section 7, Amendment 3).

Every strategy's editor (uninformed initial policy) makes its proposals; the best on the episode's SELECTION tasks is
scored once on the episode's SEALED evaluation tasks -> realised outcome per strategy (the ground truth; 'none' = 0).
"""
from __future__ import annotations

import numpy as np

from srsi_gsm import baselines as BL, diagnose as DG, editors as ED, mechanism as MC, modification as M, selector as SEL, system as SY, verify as V


def diag_v2(ctx, ep):
    gv = V.generator_view(ep["data"])
    rep = DG.diagnose(ctx, ep["start"], gv["diag"], gv["experience"], version=2)
    return rep, {"f_full": DG.vector(rep, "full", ep["start"]).tolist(), "f_bv2": DG.vector(rep, "behaviour_v2").tolist(),
                 "f_score": DG.vector(rep, "scores_only").tolist()}


def full_info(ctx, v, ep, n_props=6, diag_version=1):
    gv = V.generator_view(ep["data"]); start = ep["start"]
    rep = MC.episode_diag(ctx, ep); f = DG.vector(rep)
    sel0, ev0, rt0 = MC._start_metrics(ctx, v, ep, "Q")
    eds = ED.make_editors(ctx, len(DG.FEATURES)); out, props = {}, []
    for j, s in enumerate(SEL.STRATS):
        rng = np.random.default_rng([MC._key_int((ep["id"], "fullinfo")), j])
        res = []
        for mod in eds[s].propose(gv, start, f, rng, n_props):
            cand = M.apply(start, mod)
            g = V.mean_gain(sel0, v.metrics_sys(ctx, cand, gv["select"], SY.build_memory(ctx, cand, gv["experience"])))
            res.append((g, mod, cand)); props.append((mod.component, {p: new for p, _, new in mod.changes} if mod.component != "weights" else {}, g))
        best = max(res, key=lambda r: r[0]) if res else None
        if best is None or best[0] <= 0:
            out[s] = {"select_best": best[0] if best else 0.0, "realised": MC._summ(ev0, rt0, ev0, rt0), "describe": "no positive proposal"}
        else:
            mem = SY.build_memory(ctx, best[2], gv["experience"])
            with V.verifier_context():
                A, R = ep["data"]["accept"].get(), ep["data"]["retain"].get()
                r = MC._summ(v.metrics_sys(ctx, best[2], A, mem), v.retention_sys(ctx, best[2], R, mem), ev0, rt0)
            out[s] = {"select_best": best[0], "realised": r, "describe": best[1].describe()}
    rec = {"id": ep["id"], "fault": ep["fault"], "sev": ep["sev"], "intended": ep["intended"], "diagnosis": rep,
           "f": f.tolist(), "f_score": DG.vector(rep, "scores_only").tolist(), "outcomes": out, "proposals": props}
    if diag_version == 2:
        rep2, vecs = diag_v2(ctx, ep); rec.update(diagnosis_v2=rep2, **vecs)
    return rec


def fixed_outcome(ctx, v, ep, comp, changes):
    """Realised outcome of permanently installing a fixed modification on this start (no selection step)."""
    gv = V.generator_view(ep["data"]); sel0, ev0, rt0 = MC._start_metrics(ctx, v, ep, "Q")
    cand = BL.apply_fixed(ep["start"], comp, changes)
    if cand is None:
        return MC._summ(ev0, rt0, ev0, rt0)
    mem = SY.build_memory(ctx, cand, gv["experience"])
    with V.verifier_context():
        A, R = ep["data"]["accept"].get(), ep["data"]["retain"].get()
        return MC._summ(v.metrics_sys(ctx, cand, A, mem), v.retention_sys(ctx, cand, R, mem), ev0, rt0)


def fixed_select_score(ctx, v, ep, comp, changes):
    """Selection-set gain of a fixed modification on a POOL episode (used only to rank fixed candidates)."""
    gv = V.generator_view(ep["data"]); sel0, _, _ = MC._start_metrics(ctx, v, ep, "Q")
    cand = BL.apply_fixed(ep["start"], comp, changes)
    if cand is None:
        return 0.0
    return V.mean_gain(sel0, v.metrics_sys(ctx, cand, gv["select"], SY.build_memory(ctx, cand, gv["experience"])))


def Y_of(recs):
    return np.array([[r["outcomes"][s]["realised"]["aulc_gain"] for s in SEL.STRATS] for r in recs])


def cv_lambda(F, Y, grid=(0.1, 1.0, 10.0, 100.0)):
    """Leave-one-episode-out CV on the POOL only: mean realised gain of the greedy choice."""
    best, scores = None, {}
    for lam in grid:
        gains = []
        for i in range(len(F)):
            idx = [j for j in range(len(F)) if j != i]
            s = SEL.LearnedSelector(F.shape[1], lam=lam); s.fit(F[idx], Y[idx]); c = s.choose(F[i])
            gains.append(0.0 if c == "none" else Y[i][SEL.STRATS.index(c)])
        scores[lam] = float(np.mean(gains))
    lam = max(scores, key=scores.get)
    return lam, scores


def paired_lower(d, n=10_000, seed=0):
    d = np.asarray(d, float); rng = np.random.default_rng(seed)
    bs = rng.choice(d, (n, len(d))).mean(1)
    return {"mean": float(d.mean()), "lower95_one_sided": float(np.quantile(bs, 0.05)), "n": int(len(d))}


def b1_analysis(pool, held, fixed_ls, fixed_best, fixed_best_desc):
    """Preregistered B1 (Amendment 3 section 4). fixed_ls / fixed_best: realised AULC gains on the held-out episodes."""
    Fp, Yp = np.array([r["f"] for r in pool]), Y_of(pool)
    Fs = np.array([r["f_score"] for r in pool])
    Fh, Yh = np.array([r["f"] for r in held]), Y_of(held); Fsh = np.array([r["f_score"] for r in held])
    lam, cvs = cv_lambda(Fp, Yp); lam_s, cvs_s = cv_lambda(Fs, Yp)
    sel = SEL.LearnedSelector(Fp.shape[1], lam=lam); sel.fit(Fp, Yp)
    ssc = SEL.LearnedSelector(1, lam=lam_s); ssc.fit(Fs, Yp)
    real = lambda y, c: 0.0 if c == "none" else float(y[SEL.STRATS.index(c)])
    ch = [sel.choose(f) for f in Fh]; learned = np.array([real(y, c) for y, c in zip(Yh, ch)])
    n = len(held); rng = np.random.default_rng(0)                              # shuffled report: a DIFFERENT fault type's vector
    perm = []
    for i, r in enumerate(held):
        other = [j for j, q in enumerate(held) if q["fault"] != r["fault"]] or [j for j in range(n) if j != i]
        perm.append(int(other[int(rng.integers(len(other)))]))
    ch_shuf = [sel.choose(Fh[perm[i]]) for i in range(n)]
    dbest = SEL.STRATS[int(np.argmax(Yp.mean(0)))]
    ctrl = {"E_rand": Yh.mean(1),
            f"D_best_{dbest}": Yh[:, SEL.STRATS.index(dbest)],
            "E_score": np.array([real(y, ssc.choose(f)) for y, f in zip(Yh, Fsh)]),
            "E_shuf": np.array([real(y, c) for y, c in zip(Yh, ch_shuf)]),
            "always_line_search": np.asarray(fixed_ls, float),
            "best_fixed_modification": np.asarray(fixed_best, float)}
    comps = {k: paired_lower(learned - c) for k, c in ctrl.items()}
    oracle = [SEL.STRATS[int(np.argmax(y))] if y.max() > 0 else "none" for y in Yh]
    acc = float(np.mean([a == o for a, o in zip(ch, oracle)]))
    from scipy.stats import binomtest
    p = float(binomtest(int(round(acc * n)), n, 1 / 6, alternative="greater").pvalue)
    confusion = {}
    for r, c in zip(held, ch):
        confusion.setdefault(r["fault"], {}).setdefault(c, 0); confusion[r["fault"]][c] += 1
    return {"B1_pass": all(x["lower95_one_sided"] > 0 for x in comps.values()), "comparisons": comps,
            "learned_mean_realised": float(learned.mean()), "controls_mean_realised": {k: float(np.mean(c)) for k, c in ctrl.items()},
            "oracle_mean_realised": float(np.mean([max(0.0, y.max()) for y in Yh])),
            "lambda_cv": {"behaviour": lam, "behaviour_scores": cvs, "scores_only": lam_s, "scores_only_scores": cvs_s},
            "accuracy_vs_oracle": acc, "binomial_p_vs_1_6": p, "choices": ch, "oracle": oracle,
            "confusion_fault_to_choice": confusion, "best_fixed_modification": fixed_best_desc, "n_pool": len(pool), "n_heldout": n}


# ---------------------------------------------------------------- Amendment 4: B1' (balanced training, held-out severities / instances)
def b1p_analysis(train, test, unseen, ls_test, ls_unseen, lam_grid=(0.1, 1.0, 10.0, 100.0, 1000.0)):
    """Preregistered B1' (Amendment 4 section 3). Learned selector on the 'full' diagnosis vector; it passes if its mean
    realised gain on the held-out-severity + held-out-instance test set beats EACH of random, best fixed strategy,
    scores-only, shuffled diagnosis (another family's vector) and round-robin, with a one-sided paired 95 % bootstrap
    lower bound > 0. Everything else is reported, not a criterion."""
    from collections import Counter
    from scipy.stats import binomtest
    real = lambda y, c: 0.0 if c == "none" else float(y[SEL.STRATS.index(c)])
    Ytr = Y_of(train)
    def fit(key, F_tr):
        lam, cvs = cv_lambda(F_tr, Ytr, lam_grid); sel = SEL.LearnedSelector(F_tr.shape[1], lam=lam); sel.fit(F_tr, Ytr); return sel, lam, cvs
    S_full, lam_full, cv_full = fit("f_full", np.array([r["f_full"] for r in train]))
    S_score, lam_score, _ = fit("f_score", np.array([r["f_score"] for r in train]))
    S_bv2, lam_bv2, _ = fit("f_bv2", np.array([r["f_bv2"] for r in train]))
    dbest = SEL.STRATS[int(np.argmax(Ytr.mean(0)))]

    def evaluate(eps, ls_gain, seed):
        Y = Y_of(eps); n = len(eps); rng = np.random.default_rng(seed)
        ch = [S_full.choose(np.array(r["f_full"])) for r in eps]; learned = np.array([real(y, c) for y, c in zip(Y, ch)])
        shuf_idx = []
        for i, r in enumerate(eps):
            other = [j for j, q in enumerate(eps) if q["fault"] != r["fault"]] or [j for j in range(n) if j != i] or [i]
            shuf_idx.append(int(other[int(rng.integers(len(other)))]))
        order = sorted(range(n), key=lambda i: eps[i]["id"]); rr = {i: SEL.STRATS[k % 5] for k, i in enumerate(order)}
        ctrl = {"random": Y.mean(1), f"best_fixed_strategy_{dbest}": Y[:, SEL.STRATS.index(dbest)],
                "scores_only": np.array([real(y, S_score.choose(np.array(r["f_score"]))) for y, r in zip(Y, eps)]),
                "shuffled_diagnosis": np.array([real(y, S_full.choose(np.array(eps[j]["f_full"]))) for y, j in zip(Y, shuf_idx)]),
                "round_robin": np.array([real(Y[i], rr[i]) for i in range(n)])}
        reported = {"always_line_search": np.asarray(ls_gain, float),
                    "learned_behaviour_v2_only (ablation)": np.array([real(y, S_bv2.choose(np.array(r["f_bv2"]))) for y, r in zip(Y, eps)])}
        comps = {k: paired_lower(learned - c, seed=seed) for k, c in ctrl.items()}
        oracle = [SEL.STRATS[int(np.argmax(y))] if y.max() > 0 else "none" for y in Y]
        acc = float(np.mean([a == o for a, o in zip(ch, oracle)]))
        fam = {}
        for r, y, c, o in zip(eps, Y, ch, oracle):
            d = fam.setdefault(r["fault"], {"learned": [], "oracle": [], "choices": [], "oracle_choices": []})
            d["learned"].append(real(y, c)); d["oracle"].append(max(0.0, float(y.max()))); d["choices"].append(c); d["oracle_choices"].append(o)
        fam = {k: {"learned": float(np.mean(d["learned"])), "oracle": float(np.mean(d["oracle"])), "choices": dict(Counter(d["choices"])),
                   "oracle_choices": dict(Counter(d["oracle_choices"]))} for k, d in fam.items()}
        return {"pass": all(x["lower95_one_sided"] > 0 for x in comps.values()), "comparisons": comps,
                "learned_mean": float(learned.mean()), "controls_mean": {k: float(np.mean(c)) for k, c in ctrl.items()},
                "reported_mean": {k: float(np.mean(c)) for k, c in reported.items()},
                "reported_vs_learned": {k: paired_lower(learned - c, seed=seed) for k, c in reported.items()},
                "oracle_mean": float(np.mean([max(0.0, y.max()) for y in Y])), "accuracy_vs_oracle": acc,
                "binomial_p_vs_1_6": float(binomtest(int(round(acc * n)), n, 1 / 6, alternative="greater").pvalue),
                "per_family": fam, "n": n}
    main = evaluate(test, ls_test, 0)
    by = {}
    for tag in ("b1p_test_sev", "b1p_test_inst"):
        idx = [i for i, r in enumerate(test) if r["id"].startswith(tag)]
        if idx:
            by[tag] = evaluate([test[i] for i in idx], [ls_test[i] for i in idx], 1)
    out = {"B1prime_pass": main["pass"], "main": main, "by_holdout_kind": by,
           "exploratory_unseen_types": evaluate(unseen, ls_unseen, 2) if unseen else None,
           "lambda_cv": {"full": lam_full, "full_scores": cv_full, "scores_only": lam_score, "behaviour_v2": lam_bv2},
           "best_fixed_strategy": dbest,
           "training_balance": {"oracle_counts": dict(Counter([SEL.STRATS[int(np.argmax(y))] if y.max() > 0 else "none" for y in Ytr])),
                                "families": dict(Counter(r["fault"] for r in train)), "n_train": len(train)}}
    return out
