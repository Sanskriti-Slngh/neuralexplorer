"""Task 10 Stage 4: small diagnostic (no training). Ledger runs10/cpu_ledger.json, self-imposed cap 300 CPU-s.
Linear environment, distribution R2 (Task 9G choice). Criteria below are fixed BEFORE any run.

Stages
  manip      manipulation checks: does each editor's operation change the behaviour it is meant to change?
  episodes   planted-fault episodes: break ONE component of G1 (or nothing), diagnose (support only), let EVERY editor make
             its proposals (uninformed policies; 6 per config editor, 3 scales for the weight editor) and measure the best
             selection-set AULC gain per strategy. Fresh namespaces per episode. Train: 2 severities x 2 seeds per fault;
             test: a HELD-OUT severity x 2 seeds, plus a held-out fault variant (learning rate too HIGH) never in training.
  compose    composition: a double fault (learning + execution) repaired by each single targeted fix vs the composite;
             interaction of workspace with learning (example weighting) and with tools (gradient projection).
  analyze    repair table, selector comparison, composition table -> runs10/stage4.json

Preregistered Stage-4 criteria (descriptive diagnostic; no certification):
  M   each manipulation check moves in its predicted direction (on >= 75 % of the diagnosis tasks where per-task).
  R   per fault type: the intended editor has the highest mean best-gain among the five strategies ("intended fix is best");
      every fault type is reported, including those where it is not.
  S   learned behaviour-only selector (full-information ridge fit on train episodes) vs random, fixed-best-on-train,
      scores-only and shuffled-report selectors on TEST episodes. Passes if its accuracy against the per-episode oracle
      (argmax over the five strategies and 'none' = 0) and its mean realised gain both exceed every control; exact
      binomial p against chance 1/6 reported. The with-config selector is reported separately (it can read the settings).
  C   composite repair of the double fault beats both single repairs on fresh verifier-only data (2 seeds, each).
"""
from __future__ import annotations

import json
import math
import sys
import time
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from srsi_gsm import diagnose as DG, editors as ED, modification as M, selector as SEL, system as SY, verify as V  # noqa: E402
from srsi_meta import selfmod as S  # noqa: E402
from srsi_model.budget import CPUBudget  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "runs10"
LEDGER, CAP = OUT / "cpu_ledger.json", 300.0
SIZES = {"construct": 4, "diag": 4, "experience": 8, "select": 8, "accept": 16, "retain": 8}
N_PROPS = 6

FAULTS = {   # name: (intended strategy, train severities, test severity)
    "learning": ("learning", [-1.5, -2.0], -2.5),
    "execution": ("execution", [0.2, 0.3], 0.45),
    "tools": ("tools", [2, 3], 1),
    "workspace": ("workspace", [(1, 1.0), (2, 1.0)], (1, 0.7)),
    "weights": ("weights", [0.6, 1.0], 0.8),
    "none": ("none", [None, None], None),
}
HELDOUT_VARIANT = {"learning_high": ("learning", 2.0)}


def jdump(p, o):
    p = Path(p); p.parent.mkdir(parents=True, exist_ok=True); t = p.with_suffix(".tmp"); t.write_text(json.dumps(o, indent=1, default=float)); t.replace(p)


def weight_fault_dir(ctx):
    p = OUT / "weight_fault_dir.pt"
    if p.exists():
        return torch.load(p, weights_only=False)
    from scripts import task9f as TF
    obj = TF.gen_for(ctx.space, "I1"); tasks = [ctx.sampler(ctx.env, ("t10s4_faultdir",), i) for i in range(8)]
    g, _, _ = S.performance_gradient(ctx.env, ctx.model, ctx.space, obj, list(ctx.theta_root), tasks, iface=ctx.iface)
    u = S.flat(g); u = u / u.norm(); torch.save(u, p); return u


def faulted(ctx, fault, sev):
    root = ctx.root_system()
    if fault == "learning" or fault == "learning_high":
        return root.with_changes({"learning.log_lr_scale": float(sev)})
    if fault == "execution":
        return root.with_changes({"execution.early_stop_tol": float(sev)})
    if fault == "tools":
        return root.with_changes({"tools.linesearch": True, "tools.ls_grid": "extreme", "tools.ls_subset": int(sev)})
    if fault == "workspace":
        r, mix = sev
        return root.with_changes({"workspace.enabled": True, "workspace.retrieval": "global", "workspace.rank": int(r), "workspace.init_mix": float(mix)})
    if fault == "weights":
        u = weight_fault_dir(ctx); radius = 0.10 * float(S.flat(list(ctx.theta_root)).norm())
        th = S.unflat(S.flat(list(ctx.theta_root)) + float(sev) * radius * u, ctx.iface)       # ascent on the objective
        return root.with_changes({}, theta=th)
    return root


def episode_list():
    eps = []
    for f, (intended, tr, te) in FAULTS.items():
        for si, sev in enumerate(tr):
            for seed in (0, 1):
                eps.append({"id": f"{f}_tr{si}_s{seed}", "fault": f, "sev": sev, "split": "train", "intended": intended, "seed": seed})
        for seed in (2, 3):
            eps.append({"id": f"{f}_te_s{seed}", "fault": f, "sev": te, "split": "test", "intended": intended, "seed": seed})
    for f, (intended, sev) in HELDOUT_VARIANT.items():
        for seed in (2, 3):
            eps.append({"id": f"{f}_te_s{seed}", "fault": f, "sev": sev, "split": "test_variant", "intended": intended, "seed": seed})
    return eps


def run_episode(ctx, ep, v):
    t0 = time.process_time()
    data = V.roles(ctx, ep["seed"], 0, SIZES, prefix=f"t10s4_{ep['id']}"); view = V.generator_view(data)
    Sf = faulted(ctx, ep["fault"], ep["sev"])
    rep = DG.diagnose(ctx, Sf, view["diag"], view["experience"])
    f = DG.vector(rep)
    m_f = v.metrics_sys(ctx, Sf, view["select"], SY.build_memory(ctx, Sf, view["experience"]))
    root = ctx.root_system()
    restore = V.mean_gain(m_f, v.metrics_sys(ctx, root, view["select"], SY.build_memory(ctx, root, view["experience"])))
    eds = ED.make_editors(ctx, len(DG.FEATURES)); out = {}
    for j, s in enumerate(SEL.STRATS):
        rng = np.random.default_rng([ep["seed"], j, 10])
        mods = eds[s].propose(view, Sf, f, rng, N_PROPS if s != "weights" else 3)
        res = []
        for mod in mods:
            c = M.apply(Sf, mod)
            res.append({"gain": V.mean_gain(m_f, v.metrics_sys(ctx, c, view["select"], SY.build_memory(ctx, c, view["experience"]))), "describe": mod.describe()})
        best = max(res, key=lambda r: r["gain"]) if res else {"gain": 0.0, "describe": "no proposal"}
        out[s] = {"best": best["gain"], "best_describe": best["describe"], "all": [r["gain"] for r in res]}
    return {**ep, "sev": str(ep["sev"]), "diagnosis": rep, "with_config": DG.vector(rep, "with_config", Sf).tolist(), "restore_gain": restore,
            "outcomes": out, "cpu_s": time.process_time() - t0}


def stage_episodes():
    ctx = SY.Ctx("R2"); v = V.SystemVerifier(); path = OUT / "stage4_episodes.json"
    done = json.loads(path.read_text()) if path.exists() else {}
    for ep in episode_list():
        if ep["id"] in done:
            continue
        done[ep["id"]] = run_episode(ctx, ep, v); jdump(path, done)
        r = done[ep["id"]]; print(ep["id"], "restore", round(r["restore_gain"], 4), {s: round(o["best"], 4) for s, o in r["outcomes"].items()}, round(r["cpu_s"], 1), flush=True)


# ---------------------------------------------------------------- manipulation checks
def stage_manip():
    ctx = SY.Ctx("R2"); root = ctx.root_system(); v = V.SystemVerifier()
    full = [ctx.sampler(ctx.env, ("t10s4_manip",), i) for i in range(8)]
    exp = [V.support_only(ctx.sampler(ctx.env, ("t10s4_manip_exp",), i)) for i in range(12)]
    res = {}

    def per_task(fn):
        return [fn(t) for t in full]

    def run(s, t, K, mem=None):
        a = SY.new_acct(); dW, lg, a = SY.system_adapt(ctx, s, t["support"], K, mem, a); return dW, lg, a

    rel = lambda dW: float(dW.norm() / ctx.env.W0.norm())
    for name, sh in (("lr_up", 1.0), ("lr_down", -1.0)):
        s = root.with_changes({"learning.log_lr_scale": sh})
        r = per_task(lambda t: rel(run(s, t, 1)[0]) / rel(run(root, t, 1)[0]))
        res[f"learning_{name}_step_norm_ratio"] = {"values": r, "predicted": ">1" if sh > 0 else "<1", "pass": np.mean([(x > 1) == (sh > 0) for x in r]) >= 0.75}

    def spread(s, t):
        dW = run(s, t, 8)[0]; e = (t["support"]["X"] @ (ctx.env.W0 + dW).T - t["support"]["Y"]).pow(2).mean(-1); return float(e.max() / e.mean())
    sp = root.with_changes({"learning.example_power": 1.0})
    r = per_task(lambda t: spread(sp, t) / spread(root, t))
    res["learning_example_power_residual_spread_ratio"] = {"values": r, "predicted": "<1", "pass": np.mean([x < 1 for x in r]) >= 0.75}
    mb = root.with_changes({"learning.minibatch_frac": 0.5})
    r = per_task(lambda t: S._cos(run(mb, t, 1)[0].reshape(-1), run(root, t, 1)[0].reshape(-1)))
    res["learning_minibatch_first_step_cos"] = {"values": r, "predicted": "<0.999", "pass": np.mean([x < 0.999 for x in r]) >= 0.75}

    hi = root.with_changes({"learning.log_lr_scale": 2.0}); hib = hi.with_changes({"execution.backtrack_retries": 3})
    def frac_inc(s, t):
        lg = run(s, t, 16)[1]; tr = [float((t["support"]["X"] @ (ctx.env.W0 + ctx.space.dense(st)[0].detach()).T - t["support"]["Y"]).pow(2).mean()) for st in lg["trace"]]
        return float(np.mean([b > a for a, b in zip(tr[:-1], tr[1:])]))
    r = per_task(lambda t: (frac_inc(hib, t), frac_inc(hi, t)))
    res["execution_backtrack_increase_fraction"] = {"values": r, "predicted": "with <= without, lower on average", "pass": np.mean([a <= b for a, b in r]) >= 0.75 and np.mean([a for a, _ in r]) < np.mean([b for _, b in r])}
    es = root.with_changes({"execution.early_stop_tol": 0.05})
    r = per_task(lambda t: run(es, t, 16)[2]["stopped_steps"])
    res["execution_early_stop_steps_saved"] = {"values": r, "predicted": ">0", "pass": np.mean([x > 0 for x in r]) >= 0.75}
    ls = root.with_changes({"tools.linesearch": True})
    r = per_task(lambda t: float(np.mean([a != 1.0 for a in run(ls, t, 8)[2]["ls_alpha"]])))
    res["tools_linesearch_rescaled_step_fraction"] = {"values": r, "predicted": ">0", "pass": np.mean([x > 0 for x in r]) >= 0.75}

    gp = root.with_changes({"workspace.enabled": True, "tools.grad_project": 1.0}); gp0 = root.with_changes({"workspace.enabled": True})
    mem = SY.build_memory(ctx, gp, exp); mem0 = SY.build_memory(ctx, gp0, exp)
    def in_basis(s, m, t):
        dW, lg, _ = run(s, t, 8, m); basis = SY.memory_basis(m, s.cfg, SY.task_key(ctx, t["support"]))
        dA = lg["trace"][-1]["A"][0].detach() - lg["trace"][0]["A"][0].detach()
        return float((dA @ basis.T).pow(2).sum() / dA.pow(2).sum().clamp_min(1e-30))
    r = per_task(lambda t: (in_basis(gp, mem, t), in_basis(gp0, mem0, t)))
    res["tools_grad_project_A_update_in_workspace_subspace"] = {"values": r, "predicted": "projected > unprojected", "pass": np.mean([a > b for a, b in r]) >= 0.75}

    ws = root.with_changes({"workspace.enabled": True, "workspace.init_mix": 1.0}); wm = SY.build_memory(ctx, ws, exp)
    def overlap(t):
        Vt = torch.linalg.svd(t["hidden"].get()["dW"])[2][:t["rank"]]
        b = SY.memory_basis(wm, ws.cfg, SY.task_key(ctx, t["support"]))
        A0 = torch.linalg.qr(ctx.space.A0[0].T)[0].T
        return float((Vt @ b.T).pow(2).sum() / t["rank"]), float((Vt @ A0.T).pow(2).sum() / t["rank"])
    r = [overlap(t) for t in full if t["kind"] == "structured"]
    res["workspace_init_overlap_with_true_rowspace_structured"] = {"values": r, "predicted": "workspace > A0", "pass": np.mean([a > b for a, b in r]) >= 0.75 if r else None,
                                                                  "note": "uses hidden edits for the CHECK only (experimenter analysis, never a system input)"}
    sup4 = lambda s, t, m=None: float(SY.L.mse_with(ctx.env, run(s, t, 4, m)[0], t["support"]))
    r = [(sup4(ws, t, wm) / sup4(root, t), t["kind"]) for t in full]
    res["workspace_support_loss_ratio_k4"] = {"values": r, "predicted": "<1 on structured tasks", "pass": np.mean([x < 1 for x, k in r if k == "structured"]) >= 0.75 if any(k == "structured" for _, k in r) else None}

    data = V.roles(ctx, 0, 0, SIZES, prefix="t10s4_manipw"); view = V.generator_view(data)
    wmod = ED.WeightEditor(ctx).propose(view, root, np.zeros(1), np.random.default_rng(0), 3)[-1]
    wsys = M.apply(root, wmod)
    r = per_task(lambda t: float((run(wsys, t, 8)[0] - run(root, t, 8)[0]).norm() / run(root, t, 8)[0].norm()))
    res["weights_editor_changes_solver_edit_rel"] = {"values": r, "predicted": ">0", "pass": np.mean([x > 0 for x in r]) >= 0.75}
    jdump(OUT / "stage4_manip.json", res)
    for k, x in res.items():
        print(k, x["pass"], [round(a, 4) if isinstance(a, float) else a for a in x["values"]][:8])


# ---------------------------------------------------------------- composition
def stage_compose():
    ctx = SY.Ctx("R2"); v = V.SystemVerifier(); root = ctx.root_system(); out = {"double_fault": [], "interactions": {}}
    for seed in (0, 1):
        data = V.roles(ctx, seed, 0, SIZES, prefix=f"t10s4_compose{seed}"); view = V.generator_view(data)
        Sf = root.with_changes({"learning.log_lr_scale": -2.0, "execution.early_stop_tol": 0.3})
        fixL = M.config_mod(Sf, "learning", "learning_editor", {"learning.log_lr_scale": 0.0})
        fixE = M.config_mod(Sf, "execution", "execution_editor", {"execution.early_stop_tol": 0.0})
        comp, both = M.compose(Sf, [("learning", "learning_editor", {"learning.log_lr_scale": 0.0}), ("execution", "execution_editor", {"execution.early_stop_tol": 0.0})])
        systems = {"faulted": Sf, "fix_learning": M.apply(Sf, fixL), "fix_execution": M.apply(Sf, fixE), "composite": both}
        with V.verifier_context():
            A = data["accept"].get()
            ms = {k: v.metrics_sys(ctx, s_, A) for k, s_ in systems.items()}
        row = {k: V.mean_gain(ms["faulted"], m) for k, m in ms.items() if k != "faulted"}
        row["composite_beats_both"] = row["composite"] > max(row["fix_learning"], row["fix_execution"]); row["seed"] = seed
        # editors' own best proposals, composed
        eds = ED.make_editors(ctx, len(DG.FEATURES)); f = DG.vector(DG.diagnose(ctx, Sf, view["diag"], view["experience"]))
        m_f = v.metrics_sys(ctx, Sf, view["select"])
        best = {}
        for s in ("learning", "execution"):
            mods = eds[s].propose(view, Sf, f, np.random.default_rng([seed, 7]), N_PROPS)
            g = [(V.mean_gain(m_f, v.metrics_sys(ctx, M.apply(Sf, m), view["select"])), m) for m in mods]
            best[s] = max(g, key=lambda x: x[0])
        chL = {p: new for p, _, new in best["learning"][1].changes}; chE = {p: new for p, _, new in best["execution"][1].changes}
        _, ed_both = M.compose(Sf, [("learning", "learning_editor", chL), ("execution", "execution_editor", chE)])
        with V.verifier_context():
            A = data["accept"].get()
            row["editor_proposals"] = {"learning": {"describe": best["learning"][1].describe(), "gain": V.mean_gain(ms["faulted"], v.metrics_sys(ctx, M.apply(Sf, best["learning"][1]), A))},
                                       "execution": {"describe": best["execution"][1].describe(), "gain": V.mean_gain(ms["faulted"], v.metrics_sys(ctx, M.apply(Sf, best["execution"][1]), A))},
                                       "composite": V.mean_gain(ms["faulted"], v.metrics_sys(ctx, ed_both, A))}
        out["double_fault"].append(row); print("double fault", seed, json.dumps(row, default=float)[:400])
    exp = [V.support_only(ctx.sampler(ctx.env, ("t10s4_int_exp",), i)) for i in range(12)]
    tasks = [ctx.sampler(ctx.env, ("t10s4_int",), i) for i in range(24)]
    struct = [t for t in tasks if t["kind"] == "structured"]
    ws = {"workspace.enabled": True, "workspace.init_mix": 1.0}
    pairs = {"workspace_x_example_weighting": (ws, {"learning.example_power": 1.0}),
             "workspace_x_grad_projection": ({"workspace.enabled": True}, {"tools.grad_project": 1.0})}
    for name, (a, b) in pairs.items():
        sysd = {"base": root, "A": root.with_changes(a), "B": root.with_changes(b), "AB": root.with_changes({**a, **b})}
        rows = {}
        for subset, ts in (("all", tasks), ("structured", struct)):
            m = {k: v.metrics_sys(ctx, s_, ts, SY.build_memory(ctx, s_, exp)) for k, s_ in sysd.items()}
            g = {k: V.mean_gain(m["base"], m[k]) for k in ("A", "B", "AB")}
            g["interaction"] = (g["AB"] - g["A"]) - (g["B"] - 0.0); rows[subset] = g
        out["interactions"][name] = rows; print(name, json.dumps(rows, default=float))
    jdump(OUT / "stage4_compose.json", out)


# ---------------------------------------------------------------- analysis (no model evaluations)
def stage_analyze():
    E = json.loads((OUT / "stage4_episodes.json").read_text())
    ch = list(SEL.CHOICES)
    def ys(e):
        return np.array([e["outcomes"][s]["best"] for s in SEL.STRATS])
    def oracle(e):
        y = ys(e); return SEL.STRATS[int(np.argmax(y))] if y.max() > 0 else "none"
    def realised(e, s):
        return 0.0 if s == "none" else e["outcomes"][s]["best"]
    tr = [e for e in E.values() if e["split"] == "train"]; te = [e for e in E.values() if e["split"] == "test"]; tv = [e for e in E.values() if e["split"] == "test_variant"]
    rep = {"repair_table": {}, "selectors": {}, "n": {"train": len(tr), "test": len(te), "test_variant": len(tv)}}
    for f in list(FAULTS) + list(HELDOUT_VARIANT):
        es = [e for e in E.values() if e["fault"] == f]
        if not es:
            continue
        mean = {s: float(np.mean([e["outcomes"][s]["best"] for e in es])) for s in SEL.STRATS}
        intended = es[0]["intended"]; best_s = max(mean, key=mean.get)
        rep["repair_table"][f] = {"intended": intended, "mean_best_gain": mean, "best_strategy": best_s if mean[best_s] > 0 else "none",
                                  "intended_is_best": (best_s if mean[best_s] > 0 else "none") == intended,
                                  "restore_gain_mean": float(np.mean([e["restore_gain"] for e in es])),
                                  "oracle_choices": [oracle(e) for e in es]}
    feats = {"behaviour": lambda e: DG.vector(e["diagnosis"]), "scores_only": lambda e: DG.vector(e["diagnosis"], "scores_only"),
             "with_config": lambda e: np.array(e["with_config"])}

    def evaluate(choose, eps):
        c = [choose(e) for e in eps]
        return {"accuracy_vs_oracle": float(np.mean([a == oracle(e) for a, e in zip(c, eps)])),
                "accuracy_vs_intended": float(np.mean([a == e["intended"] for a, e in zip(c, eps)])),
                "mean_realised_gain": float(np.mean([realised(e, a) for a, e in zip(c, eps)])),
                "mean_regret": float(np.mean([max(0.0, ys(e).max()) - realised(e, a) for a, e in zip(c, eps)])), "choices": c}
    sels = {}
    for kind, fx in feats.items():
        s = SEL.LearnedSelector(len(fx(tr[0])), lam=1.0); s.fit(np.array([fx(e) for e in tr]), np.array([ys(e) for e in tr]))
        sels[f"learned_{kind}"] = (lambda e, s=s, fx=fx: s.choose(fx(e)))
    sb = SEL.LearnedSelector(len(feats["behaviour"](tr[0])), lam=1.0); sb.fit(np.array([feats["behaviour"](e) for e in tr]), np.array([ys(e) for e in tr]))
    perm = {}
    for grp in (te, tv, tr):                                                  # another episode's report, within the same split
        perm.update({e["id"]: grp[(i + 1) % len(grp)] for i, e in enumerate(grp)})
    sels["learned_shuffled_report"] = lambda e: sb.choose(feats["behaviour"](perm[e["id"]]))
    fixed = max(SEL.STRATS, key=lambda s: np.mean([e["outcomes"][s]["best"] for e in tr]))
    sels[f"fixed_{fixed}"] = lambda e: fixed
    sels["oracle"] = oracle
    for split, eps in (("test", te), ("test_variant", tv), ("train", tr)):
        rep["selectors"][split] = {k: evaluate(fn, eps) for k, fn in sels.items()}
        y = [ys(e) for e in eps]                                                     # random over the five strategies (exact expectation)
        rep["selectors"][split]["random_5"] = {"accuracy_vs_oracle": float(np.mean([np.mean([s == oracle(e) for s in SEL.STRATS]) for e in eps])),
                                               "accuracy_vs_intended": float(np.mean([np.mean([s == e["intended"] for s in SEL.STRATS]) for e in eps])),
                                               "mean_realised_gain": float(np.mean([v.mean() for v in y])),
                                               "mean_regret": float(np.mean([max(0, v.max()) - v.mean() for v in y]))}
        rep["selectors"][split]["random_6_incl_none"] = {"accuracy_vs_oracle": float(np.mean([np.mean([s == oracle(e) for s in ch]) for e in eps])),
                                                         "mean_realised_gain": float(np.mean([np.append(v, 0.0).mean() for v in y]))}
    from scipy.stats import binomtest
    t = rep["selectors"]["test"]["learned_behaviour"]; k = int(round(t["accuracy_vs_oracle"] * len(te)))
    rep["S_binomial_p_vs_1_6"] = float(binomtest(k, len(te), 1 / 6, alternative="greater").pvalue)
    ctrl = [k_ for k_ in rep["selectors"]["test"] if k_ not in ("learned_behaviour", "oracle", "learned_with_config")]
    rep["S_pass"] = all(t["accuracy_vs_oracle"] > rep["selectors"]["test"][c]["accuracy_vs_oracle"] and t["mean_realised_gain"] > rep["selectors"]["test"][c]["mean_realised_gain"] for c in ctrl)
    rep["S_controls"] = ctrl
    rep["R_intended_best"] = {f: r["intended_is_best"] for f, r in rep["repair_table"].items()}
    man = json.loads((OUT / "stage4_manip.json").read_text()) if (OUT / "stage4_manip.json").exists() else {}
    rep["M_pass"] = {k: x["pass"] for k, x in man.items()}
    comp = json.loads((OUT / "stage4_compose.json").read_text()) if (OUT / "stage4_compose.json").exists() else {}
    rep["C_pass"] = [r["composite_beats_both"] for r in comp.get("double_fault", [])]
    rep["cpu_episodes_s"] = float(sum(e["cpu_s"] for e in E.values()))
    jdump(OUT / "stage4.json", rep)
    print(json.dumps({k: rep[k] for k in ("n", "M_pass", "R_intended_best", "S_pass", "S_binomial_p_vs_1_6", "C_pass")}, indent=1))
    for f, r in rep["repair_table"].items():
        print(f"{f:14s} intended {r['intended']:10s} best {r['best_strategy']:10s} restore {r['restore_gain_mean']:+.4f}", {s: round(x, 4) for s, x in r["mean_best_gain"].items()})
    for split in ("test", "test_variant"):
        for k_, x in rep["selectors"][split].items():
            print(f"  {split:12s} {k_:26s} acc_oracle {x['accuracy_vs_oracle']:.2f} acc_intended {x.get('accuracy_vs_intended', float('nan')):.2f} gain {x['mean_realised_gain']:+.4f}", x.get("choices", ""))


# ---------------------------------------------------------------- EXPLORATORY (added after the preregistered analysis; not a criterion)
def stage_explore():
    """(1) Fresh-data check of the one modification that improved the UNBROKEN G1 on selection data (tools.linesearch on):
    48 fresh verifier-only tasks + 24 retention, provisional decision and one PSV certification window (alpha 0.05).
    (2) Selector with ridge lambda chosen by leave-one-episode-out CV on TRAIN episodes only (sample-size diagnosis)."""
    from scipy.stats import binomtest
    ctx = SY.Ctx("R2"); v = V.SystemVerifier(); root = ctx.root_system(); out = {}
    from scripts import task9d as T9D
    A = [ctx.sampler(ctx.env, ("t10s4_explore_acc",), i) for i in range(48)]; R = [T9D.orig_task(ctx.env, ("t10s4_explore_ret",), i) for i in range(24)]
    ls = root.with_changes({"tools.linesearch": True})
    acct = SY.new_acct(); m0 = v.metrics_sys(ctx, root, A); acct1 = SY.new_acct(); m1 = v.metrics_sys(ctx, ls, A, None, acct1)
    r0, r1 = v.retention_sys(ctx, root, R), v.retention_sys(ctx, ls, R)
    dec = v.provisional(m0, m1, r0, r1); dec["certification"] = v.certify("t10s4_ls", "G1", "G1+ls", 0.05, m0, m1, r0, r1)["status"]
    dec["extra_support_forwards_per_generator_step"] = acct1["extra_fwd"] / max(1, acct1["gen_steps"])
    out["G1_plus_linesearch_fresh"] = dec; print("G1 + linesearch on fresh data", json.dumps(dec, default=float))
    E = json.loads((OUT / "stage4_episodes.json").read_text())
    tr = [e for e in E.values() if e["split"] == "train"]; te = [e for e in E.values() if e["split"] == "test"]
    ys = lambda e: np.array([e["outcomes"][s]["best"] for s in SEL.STRATS])
    oracle = lambda e: SEL.STRATS[int(np.argmax(ys(e)))] if ys(e).max() > 0 else "none"
    real = lambda e, s: 0.0 if s == "none" else e["outcomes"][s]["best"]
    fx = lambda e: DG.vector(e["diagnosis"])
    def fit(eps, lam):
        s = SEL.LearnedSelector(len(fx(eps[0])), lam=lam); s.fit(np.array([fx(e) for e in eps]), np.array([ys(e) for e in eps])); return s
    cv = {}
    for lam in (0.1, 1.0, 10.0, 100.0):
        cv[lam] = float(np.mean([real(e, fit([x for x in tr if x is not e], lam).choose(fx(e))) for e in tr]))
    lam = max(cv, key=cv.get); s = fit(tr, lam); ch = [s.choose(fx(e)) for e in te]
    acc = float(np.mean([c == oracle(e) for c, e in zip(ch, te)]))
    out["selector_cv_lambda"] = {"cv_realised_gain": cv, "lambda": lam, "test_accuracy_vs_oracle": acc, "test_mean_realised_gain": float(np.mean([real(e, c) for c, e in zip(ch, te)])),
                                 "binomial_p_vs_1_6": float(binomtest(int(round(acc * len(te))), len(te), 1 / 6, alternative="greater").pvalue), "choices": ch}
    print("selector cv", json.dumps(out["selector_cv_lambda"], default=float))
    jdump(OUT / "stage4_explore.json", out)


if __name__ == "__main__":
    torch.set_num_threads(1)
    OUT.mkdir(parents=True, exist_ok=True)
    st = sys.argv[1]
    with CPUBudget(LEDGER, CAP, f"task10_stage4:{st}"):
        {"manip": stage_manip, "episodes": stage_episodes, "compose": stage_compose, "analyze": stage_analyze, "explore": stage_explore}[st]()
