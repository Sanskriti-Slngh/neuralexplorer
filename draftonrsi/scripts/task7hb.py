"""Task 7H-B: structured LoRA hypernetwork H1 vs G1 (TASK7HA_DESIGN.md section 5; approval of 41ef3d7).

Validation only (no sealed data). Base S0, the unchanged rank-4 edit space (tau = 0.1), the Task 7-PoC training stream.
Stages (GPU unless noted; every GPU stage checks AC power and the 35-GPU-minute ledger):
    check        MPS integration (zero edit at init, MPS vs CPU edits and gradients, one end-to-end meta-step) + profile
    sup ARM      supervised C1 reproduction (diagnostic, NOT a gate): ARM in sup_H1, sup_const, sup_ud, sup_u, sup_gonly,
                 sup_noSA, sup_H1_cont600 (continuation of sup_H1 to 600 steps)
    pilot        end-to-end H1 meta-lr pilot {3e-4, 1e-3, 3e-3}, first 150 steps of the 1,000-step schedule
    e2e ARM      end-to-end training: e2e_H1 (continues the selected pilot), e2e_const, e2e_ud (optional)
    eval         every method on validation; controls; latency; criteria
    run          priority order with budget guards: check, sup_H1, sup_const, pilot, e2e_H1, e2e_const, eval, then the
                 optional arms (sup_H1_cont600, sup_gonly, sup_ud, sup_u, sup_noSA, e2e_ud + re-eval) while budget remains
    smoke  CPU   everything at toy size into runs7hb/smoke
Supervised and end-to-end runs are independently initialised (seed 0 each). Selection and reporting use disjoint
val_in halves: episodes 0-15 of each family (pilot selection, T_dep) and 16-31 (held-out reporting).
"""
import json
import shutil
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from scripts import task7b as T  # noqa: E402
from scripts import task7poc as PC  # noqa: E402
from scripts import task7pocd as PD  # noqa: E402
from srsi_meta import flood_adapt as FA  # noqa: E402
from srsi_meta import hyperlora as HL  # noqa: E402
from srsi_meta.adapt import Held  # noqa: E402
from srsi_meta.meta_train import meta_train  # noqa: E402
from srsi_meta.rules import Adam  # noqa: E402
from srsi_meta.stats import hier_bootstrap, paired_difference  # noqa: E402
from srsi_model.budget import CPUBudget, GPUBudget  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "runs7hb"
GPU_CAP, CPU_CAP = 2100, 300
P = {"sup_steps": 150, "sup_mb": 2, "sup_lr": 1e-3, "sup_cont": 600, "e2e_steps": 1000, "e2e_mb": 4, "pilot_steps": 150,
     "pilot_lrs": [3e-4, 1e-3, 3e-3], "val_sup_per_family": 8, "half": 16, "monitor_every": 25, "ret_eps": 32, "cross_per_family": 10, "tau": 0.1, "other_limit": None}
SUP_ARMS = {"sup_H1": ("full", True), "sup_const": ("const", True), "sup_ud": ("ud", True), "sup_u": ("u", True),
            "sup_gonly": ("gonly", True), "sup_noSA": ("full", False)}
E2E_ARMS = {"e2e_H1": ("full", True), "e2e_const": ("const", True), "e2e_ud": ("ud", True)}
EST = {"check": 90, "sup": 90, "sup_H1_cont600": 200, "pilot": 600, "e2e_H1": 800, "e2e_const": 300, "e2e_ud": 900, "eval": 420}
SMOKE = False


def dev():
    return torch.device("cpu") if SMOKE or not torch.backends.mps.is_available() else torch.device("mps")


def wj(n, o):
    (OUT / n).write_text(json.dumps(o, indent=1))


def rj(n):
    return json.loads((OUT / n).read_text())


def ck(n):
    (OUT / "ckpt").mkdir(parents=True, exist_ok=True)
    return OUT / "ckpt" / n


def make(sp, mode, sa=True):
    torch.manual_seed(0)                                                    # independent fresh initialisation per run
    return HL.HyperLoRA(sp, mode, self_attn=sa)


def edit_fn(H, m, sp, d):
    def fn(sup):
        with torch.enable_grad():
            st, _ = HL.hyper_edit(H, m, sp, sup, d, P["tau"])
        return {k: [x.detach() for x in v] for k, v in st.items()}
    return fn


def run_sup(m, sp, d, Dt):
    def fn(gen, ep):
        st, lg = HL.hyper_edit(gen, m, sp, ep["support"], d, P["tau"])
        s = PD.edit_stats(sp, st, Dt)
        return PD.dense_loss(sp, st, Dt), {"dense_rel_err": s["rel_err"], "dense_cos": s["cos"]}, lg
    return fn


def run_e2e(m, sp, d):
    rb = T.ret_base(m, d)

    def fn(gen, ep):
        st, lg = HL.hyper_edit(gen, m, sp, ep["support"], d, P["tau"])
        obj, parts = FA.flood_objective(m, sp, st, None, Held(ep["query"]), Held(ep["ret"]), rb(ep["ret"]), d)
        return obj, parts, lg
    return fn


def monitor(m, sp, d, probe):
    def fn(gen, gnorms):
        ef = edit_fn(gen, m, sp, d); st = ef(probe[0])
        E, _ = FA.predict_matrix(m, [g for g, _ in probe[1]], [y for _, y in probe[1]], d, loops=FA.T_MAX, space=sp, st=st)
        net = sum(v for k, v in gnorms.items() if k not in ("s_A", "s_B"))
        return {"eval_task_normalised_residual": float(FA.wrong_loops(E).mean()) / FA.T_MAX, "network_grad_norm": float(net),
                "edit_rel_norms": [float(r) for r in sp.rel_norms(st)], "trust_region_saturated": list(getattr(sp, "last_saturated", [])),
                "s_B": gen.s_B.detach().cpu().tolist(), "s_A": gen.s_A.detach().cpu().tolist(),
                "params_finite": bool(all(torch.isfinite(p).all() for p in gen.parameters()))}
    return fn


def health(log):
    """R1: finite throughout (no non-finite stop, finite parameters at every check). R2: no persistent (>= 3 consecutive
    checks from step 10) network meta-gradient collapse (< 1e-6) while the probe is unsolved (W/8 >= 0.01)."""
    M = log.get("monitor", []); late = [x for x in M if x["step"] >= 10]
    r1 = "nonfinite_at_step" not in log and all(x["params_finite"] for x in M)
    run = 0; r2 = True
    for x in late:
        run = run + 1 if (x["network_grad_norm"] < 1e-6 and x["eval_task_normalised_residual"] >= 0.01) else 0
        if run >= 3:
            r2 = False
    return {"R1_finite": bool(r1), "R2_no_persistent_gradient_collapse": bool(r2), "healthy": bool(r1 and r2),
            "final_trust_region_saturation": float(np.mean(M[-1]["trust_region_saturated"])) if M and M[-1]["trust_region_saturated"] else None,
            "final_edit_rel_norm_mean": float(np.mean(M[-1]["edit_rel_norms"])) if M else None}


def base(d):
    m = T.load_model(T.S0_CKPT, d); return m, PC.edit_space(m)


def val_halves(D):
    eps, fams = T.val(D, "val_in")
    idx = {f: [i for i, x in enumerate(fams) if x == f] for f in sorted(set(fams))}
    sel = [i for f in idx for i in idx[f][:P["half"]]]; hold = [i for f in idx for i in idx[f][P["half"]:]]
    return eps, fams, sel, hold


# ---------------------------------------------------------------- check + profile
def stage_check():
    d, cpu = dev(), torch.device("cpu"); res = {"device": str(d)}
    M = {x: base(x) for x in (d, cpu)}
    ep = PC.stream(PC.excl())(1, 0); Dt = {x: PD.target(M[x][1], x) for x in (d, cpu)}
    for mode in HL.MODES:
        Hs = {}
        for x in (d, cpu):
            H = make(M[x][1], mode); st, _ = HL.hyper_edit(H, *M[x], ep["support"], x, P["tau"])
            res[f"{mode}_zero_edit_at_init_{x.type}"] = all(float(b.abs().max()) == 0 for b in st["B"])
            with torch.no_grad():
                H.s_B.fill_(0.5)
            Hs[x] = H
        e = {}; g = {}
        for x in (d, cpu):
            st, _ = HL.hyper_edit(Hs[x], *M[x], ep["support"], x, P["tau"])
            loss = PD.dense_loss(M[x][1], st, Dt[x]); Hs[x].zero_grad(); loss.backward()
            e[x] = torch.cat([y.detach().float().cpu().reshape(-1) for y in M[x][1].dense(st)])
            g[x] = torch.cat([(p.grad if p.grad is not None else torch.zeros_like(p)).detach().float().cpu().reshape(-1) for p in Hs[x].parameters()])
        res[f"{mode}_edit_rel_err_dev_vs_cpu"] = float((e[d] - e[cpu]).norm() / e[cpu].norm().clamp_min(1e-30))
        res[f"{mode}_grad_cos_dev_vs_cpu"] = float(torch.nn.functional.cosine_similarity(g[d], g[cpu], 0))
        res[f"{mode}_grad_finite"] = bool(torch.isfinite(g[d]).all())
    m, sp = M[d]; H = make(sp, "full")
    log = meta_train(H, lambda s, j: PC.stream(PC.excl())(s, j), run_e2e(m, sp, d), 1, 1e-3, P["e2e_mb"], log_every=1)
    res["e2e_meta_step_finite"] = "nonfinite_at_step" not in log; res["e2e_meta_step_groups_nonzero"] = log["curve"][0]["group_grad_norms"]
    tol_ok = all(res[f"{mo}_zero_edit_at_init_{x.type}"] for mo in HL.MODES for x in (d, cpu)) and \
        all(res[f"{mo}_edit_rel_err_dev_vs_cpu"] <= 1e-3 and res[f"{mo}_grad_cos_dev_vs_cpu"] >= 0.999 and res[f"{mo}_grad_finite"] for mo in HL.MODES) and res["e2e_meta_step_finite"]
    res["passes"] = bool(tol_ok)
    res["profile"] = profile(d, M, ep)
    wj("check.json", res); print(json.dumps({k: v for k, v in res.items() if k != "profile"}, indent=1)[:3000]); print(json.dumps(res["profile"], indent=1))


def profile(d, M, ep):
    from torch.utils.flop_counter import FlopCounterMode
    m, sp = M[d]; out = {"n_params": {mo: make(sp, mo).n_params() for mo in HL.MODES}}
    out["n_params"]["full_noSA"] = make(sp, "full", False).n_params()
    out["n_params"]["G1"] = T.gen_new(sp, 1e-2).n_params()

    def timeit(fn, n=5, warm=2):
        for _ in range(warm):
            fn()
        ts = []
        for _ in range(n):
            if d.type == "mps":
                torch.mps.synchronize()
            t = time.time(); fn()
            if d.type == "mps":
                torch.mps.synchronize()
            ts.append(time.time() - t)
        return float(np.median(ts))
    for mo in HL.MODES:
        H = make(sp, mo)
        out[f"adapt_{mo}_s_{d.type}"] = timeit(lambda: HL.hyper_edit(H, m, sp, ep["support"], d, P["tau"]))
    out[f"adapt_LoRA_Adam_K4_s_{d.type}"] = timeit(lambda: FA.adapt_flood(m, sp, Adam(1e-2), ep["support"], 4, d, tau=P["tau"]))
    g1 = T.gen_new(sp, 1e-2); out[f"adapt_G1_K4_s_{d.type}"] = timeit(lambda: FA.adapt_flood(m, sp, g1, ep["support"], 4, d, tau=P["tau"]))
    H = make(sp, "full"); fn = run_e2e(m, sp, d); eps = [PC.stream(PC.excl())(1, j) for j in range(P["e2e_mb"])]
    opt = torch.optim.AdamW(H.parameters(), lr=1e-5)

    def meta_step():
        opt.zero_grad()
        for e in eps:
            o, _, _ = fn(H, e); (o / len(eps)).backward()
        opt.step()
    out[f"e2e_meta_step_H1_mb4_s_{d.type}"] = timeit(meta_step, n=3, warm=1)
    Hc = make(sp, "const"); fc = run_e2e(m, sp, d); optc = torch.optim.AdamW(Hc.parameters(), lr=1e-5)

    def meta_step_c():
        optc.zero_grad()
        for e in eps:
            o, _, _ = fc(Hc, e); (o / len(eps)).backward()
        optc.step()
    out[f"e2e_meta_step_const_mb4_s_{d.type}"] = timeit(meta_step_c, n=3, warm=1)
    if d.type == "mps":
        out["mps_driver_allocated_GB"] = torch.mps.driver_allocated_memory() / 1e9
    cpu = torch.device("cpu"); mc, spc = M[cpu]; torch.set_num_threads(1)
    for mo in ("full", "const"):
        Hm = make(spc, mo); out[f"adapt_{mo}_s_cpu1thread"] = timeit(lambda: HL.hyper_edit(Hm, mc, spc, ep["support"], cpu, P["tau"]), n=3, warm=1)
    out["adapt_LoRA_Adam_K4_s_cpu1thread"] = timeit(lambda: FA.adapt_flood(mc, spc, Adam(1e-2), ep["support"], 4, cpu, tau=P["tau"]), n=3, warm=1)
    out["adapt_G1_K4_s_cpu1thread"] = timeit(lambda: FA.adapt_flood(mc, spc, T.gen_new(spc, 1e-2), ep["support"], 4, cpu, tau=P["tau"]), n=3, warm=1)
    torch.set_num_threads(4)
    Hf = make(spc, "full")
    with FlopCounterMode(display=False) as fc1:
        feats = HL.support_features(mc, spc, ep["support"], cpu)
    with FlopCounterMode(display=False) as fc2, torch.no_grad():
        Hf(feats)
    out["flops_support_features_fwd_bwd"] = int(fc1.get_total_flops()); out["flops_H1_full_forward"] = int(fc2.get_total_flops())
    out["flops_LoRA_Adam_K4_backbone_estimate"] = FA.adaptation_flops([g for g, _ in ep["support"]], 4)
    out["n_tokens_per_matrix"] = [int(len(u)) for u in feats["U"]]
    return out


# ---------------------------------------------------------------- supervised (diagnostic)
def stage_sup(arm):
    d = dev(); m, sp = base(d); Dt = PD.target(sp, d); D = PC.data()
    veps, vf = T.val(D, "val_in", per_family=P["val_sup_per_family"]); ret = D.episodes("val_ret")[0][1]
    stream = PC.stream(PC.excl())
    if arm == "sup_H1_cont600":
        mode, sa = SUP_ARMS["sup_H1"]; c = ck("sup_H1_cont600.pt")
        if not c.exists():
            shutil.copy(ck("sup_H1.pt"), c)
        steps, total = P["sup_cont"], P["sup_cont"]
    else:
        mode, sa = SUP_ARMS[arm]; c = ck(f"{arm}.pt"); steps, total = P["sup_steps"], P["sup_steps"]
    H = make(sp, mode, sa)
    log = meta_train(H, lambda s, j: stream(s, j), run_sup(m, sp, d, Dt), steps, P["sup_lr"], P["sup_mb"], total_steps=total,
                     log_every=5, ckpt=c, ckpt_every=50, resume=c if c.exists() else None, monitor_fn=monitor(m, sp, d, veps[0]), monitor_every=P["monitor_every"])
    a0 = PC.alpha0(); rows, rrows, sts = [], [], []
    ef = edit_fn(H, m, sp, d)
    for sup, q in veps:
        st = ef(sup); sts.append(PD.edit_stats(sp, st, Dt))
        rows.append(FA.predict_matrix(m, [g for g, _ in q], [y for _, y in q], d, space=sp, st=st))
        rrows.append(FA.predict_matrix(m, [g for g, _ in ret], [y for _, y in ret], d, loops=FA.T_MAX, space=sp, st=st))
    s = T.summarise(rows, vf, a0)
    err = float(np.mean([x["rel_err"] for x in sts])); W, Td = s["pooled"]["W"], s["common_target"]["depth"]
    res = {"arm": arm, "mode": mode, "self_attn": sa, "steps": log["meta_steps"], "health": health(log), "n_params": H.n_params(),
           "val": {"dense_rel_err_mean": err, "dense_rel_err_ci": hier_bootstrap([[x["rel_err"] for x in sts]]), "dense_cos_mean": float(np.mean([x["cos"] for x in sts])),
                   "rel_err_per_matrix": np.mean([x["rel_err_per_matrix"] for x in sts], 0).tolist(), "cos_per_matrix": np.mean([x["cos_per_matrix"] for x in sts], 0).tolist(),
                   "rel_norm_per_matrix": np.mean([x["rel_norm_per_matrix"] for x in sts], 0).tolist(),
                   "W": W, "acc_by_loop": s["pooled"]["acc_by_loop"], "T_dep": Td, "retention_acc8": float(np.mean([r[0][:, 7].mean() for r in rrows])),
                   "dose_response_predicted_W": PD.dose_predicted_W(err)},
           "verdict": PD.verdict(err, W, Td), "log": log}
    wj(f"{arm}.json", res); print(arm, res["verdict"], "err %.3f cos %.3f W %.2f T_dep %s" % (err, res["val"]["dense_cos_mean"], W, Td), flush=True)


# ---------------------------------------------------------------- end-to-end
def stage_pilot():
    d = dev(); m, sp = base(d); D = PC.data(); eps, fams, sel, _ = val_halves(D); a0 = PC.alpha0()
    veps, vf = [eps[i] for i in sel], [fams[i] for i in sel]; res = {"candidates": {}}
    for lr in P["pilot_lrs"]:
        H = make(sp, "full"); c = ck(f"pilot_{lr}.pt")
        log = meta_train(H, lambda s, j: PC.stream(PC.excl())(s, j), run_e2e(m, sp, d), P["e2e_steps"], lr, P["e2e_mb"], total_steps=P["e2e_steps"],
                         stop_at=P["pilot_steps"], log_every=10, ckpt=c, ckpt_every=50, resume=c if c.exists() else None,
                         monitor_fn=monitor(m, sp, d, veps[0]), monitor_every=P["monitor_every"])
        s = T.summarise([FA.predict_matrix(m, [g for g, _ in q], [y for _, y in q], d, loops=FA.T_MAX, space=sp, st=edit_fn(H, m, sp, d)(sup)) for sup, q in veps], vf, a0)
        res["candidates"][str(lr)] = {"val_W": s["pooled"]["W"], "val_acc8": s["pooled"]["acc_by_loop"]["8"], **health(log), "log": log}
        wj("pilot.json", res); print("pilot", lr, round(s["pooled"]["W"], 3), res["candidates"][str(lr)]["healthy"], flush=True)
    ok = {float(k): v for k, v in res["candidates"].items() if v["healthy"]}
    res["selection"] = {"lr": min(ok, key=lambda k: (ok[k]["val_W"], k)) if ok else None, "reason": "healthy" if ok else "NO HEALTHY CANDIDATE"}
    res["passes"] = bool(ok); wj("pilot.json", res)


def stage_e2e(arm):
    d = dev(); m, sp = base(d); D = PC.data(); eps, fams, sel, _ = val_halves(D)
    lr = rj("pilot.json")["selection"]["lr"]; mode, sa = E2E_ARMS[arm]; c = ck(f"{arm}.pt")
    if arm == "e2e_H1" and not c.exists():
        shutil.copy(ck(f"pilot_{lr}.pt"), c)                               # the pilot is the first 150 steps of this run
    H = make(sp, mode, sa)
    log = meta_train(H, lambda s, j: PC.stream(PC.excl())(s, j), run_e2e(m, sp, d), P["e2e_steps"], lr, P["e2e_mb"], total_steps=P["e2e_steps"],
                     log_every=10, ckpt=c, ckpt_every=50, resume=c if c.exists() else None, monitor_fn=monitor(m, sp, d, eps[sel[0]]), monitor_every=P["monitor_every"])
    wj(f"{arm}.json", {"arm": arm, "mode": mode, "lr": lr, "n_params": H.n_params(), "health": health(log), "log": log})
    print(arm, log["meta_steps"], health(log)["healthy"], flush=True)


def load_h(sp, arm):
    mode, sa = E2E_ARMS[arm]; H = make(sp, mode, sa); H.load_state_dict(torch.load(ck(f"{arm}.pt"), weights_only=False)["gen"]); return H


def stage_eval():
    d = dev(); D = PC.data(); a0 = PC.alpha0(); eps, fams, sel, hold = val_halves(D); ret = D.episodes("val_ret")[0][1]
    M, g1 = PC.build_methods(d); m0, sp0, _ = M["S0"]
    for arm in E2E_ARMS:
        if (OUT / f"{arm}.json").exists():
            H = load_h(sp0, arm); M[arm.replace("e2e_", "H1-" if arm != "e2e_H1" else "")] = (m0, sp0, edit_fn(H, m0, sp0, d))
    names = [k for k in M if k not in ("metasgd",)]
    res = {"alpha0": a0, "split_note": "T_dep chosen on val_in episodes 0-15 per family (sel); results reported on episodes 16-31 (hold)", "methods": {}}
    for name in names:
        r_sel, _, _ = PC.eval_method(M, name, [eps[i] for i in sel], d)
        r_hold, rr, at = PC.eval_method(M, name, [eps[i] for i in hold], d, ret=ret, n_ret=P["ret_eps"])
        (OUT / "eval_arrays").mkdir(exist_ok=True)
        np.savez_compressed(OUT / "eval_arrays" / f"val_in_hold_{name}.npz", E=np.stack([x[0] for x in r_hold]), S=np.stack([x[1] for x in r_hold]))
        Td = T.summarise(r_sel, None, a0)["common_target"]["depth"]
        s = T.summarise(r_hold, [fams[i] for i in hold], a0)
        Eh = np.concatenate([x[0] for x in r_hold])
        row = {"T_dep_from_sel_half": Td, "hold": {"W": s["pooled"]["W"], "acc_by_loop": s["pooled"]["acc_by_loop"], "W_per_episode": s["W_per_episode"],
                                                    "acc_at_T_dep": float(Eh[:, Td - 1].mean()) if Td else None,
                                                    "per_episode_acc_at_T_dep": [float(x[0][:, Td - 1].mean()) for x in r_hold] if Td else None,
                                                    "per_episode_acc8": [float(x[0][:, 7].mean()) for x in r_hold],
                                                    "acc_at_matched_depth": {str(t): s["pooled"]["acc_by_loop"][str(t)] for t in (3, 4, 5, 6, 7, 8)},
                                                    "W_by_family": {f: float(np.mean(v["W_per_episode"])) for f, v in s["by_family"].items()},
                                                    "stability_halt": s["stability_halt"]},
               "retention_acc8": float(np.mean([x[0][:, 7].mean() for x in rr])) if rr else None,
               "retention_per_episode_acc8": [float(x[0][:, 7].mean()) for x in rr], "adapt_s_per_episode": at}
        for sp_name in ("val_out", "val_hard"):
            rws, _, _ = PC.eval_method(M, name, D.episodes(sp_name)[:P["other_limit"]], d)
            ss = T.summarise(rws, None, a0); row[sp_name] = {"W": ss["pooled"]["W"], "acc8": ss["pooled"]["acc_by_loop"]["8"], "acc_by_loop": ss["pooled"]["acc_by_loop"]}
        res["methods"][name] = row
        print("eval", name, Td, round(row["hold"]["W"], 3), round(row["hold"]["acc_by_loop"]["8"], 4), row["retention_acc8"], flush=True)
        wj("eval_partial.json", res)
    res["controls"] = controls(M, [eps[i] for i in hold], [fams[i] for i in hold], d, a0)
    T_list = sorted({v["T_dep_from_sel_half"] for v in res["methods"].values() if v["T_dep_from_sel_half"]} | {8})
    if "H1" in M:
        res["latency"] = PC.latency(M, M["H1"][2](eps[hold[0]][0]), T_list, d)
    res["criteria"] = criteria(res)
    wj("eval.json", res); print(json.dumps(res["criteria"], indent=1))


_T0 = {"t": None, "used_before": 0.0}


def left():
    """Seconds left in the GPU budget for the current stage (the aggregate watchdog would kill the process at 0)."""
    return GPU_CAP - _T0["used_before"] - (time.time() - _T0["t"]) if _T0["t"] else 1e9


def stage_eval_priority():
    """Priority-ordered validation evaluation within the remaining budget (added after profiling showed the full
    evaluation would not fit). Components, in order, each skipped if its estimate exceeds the time left; eval.json and
    the criteria are rewritten after every component: (1) H1, H1-const, G1, S0 on both val_in halves + retention;
    (2) H1 controls (shuffled family support, cross-family matrix); (3) Adam_dense; (4) C1; (5) latency; (6) LoRA_Adam;
    (7) the remaining methods (SGD_dense, LoRA_SGD, C2, S1) and val_out / val_hard for every evaluated method."""
    _T0["t"], _T0["used_before"] = time.time(), (0.0 if SMOKE else used())
    d = dev(); D = PC.data(); a0 = PC.alpha0(); eps, fams, sel, hold = val_halves(D); ret = D.episodes("val_ret")[0][1]
    M, _ = PC.build_methods(d); m0, sp0, _ = M["S0"]
    for arm in E2E_ARMS:
        if (OUT / f"{arm}.json").exists():
            H = load_h(sp0, arm); M[arm.replace("e2e_", "H1-" if arm != "e2e_H1" else "")] = (m0, sp0, edit_fn(H, m0, sp0, d))
    res = {"alpha0": a0, "split_note": "T_dep chosen on val_in episodes 0-15 per family (sel); results reported on episodes 16-31 (hold)",
           "methods": {}, "skipped": [], "components_done": []}

    def save():
        res["criteria"] = criteria(res); wj("eval.json", res)

    def one(name, with_ret):
        r_sel, _, _ = PC.eval_method(M, name, [eps[i] for i in sel], d)
        r_hold, rr, at = PC.eval_method(M, name, [eps[i] for i in hold], d, ret=ret if with_ret else None, n_ret=P["ret_eps"])
        (OUT / "eval_arrays").mkdir(exist_ok=True)
        np.savez_compressed(OUT / "eval_arrays" / f"val_in_hold_{name}.npz", E=np.stack([x[0] for x in r_hold]), S=np.stack([x[1] for x in r_hold]))
        Td = T.summarise(r_sel, None, a0)["common_target"]["depth"]; s = T.summarise(r_hold, [fams[i] for i in hold], a0)
        Eh = np.concatenate([x[0] for x in r_hold])
        res["methods"][name] = {"T_dep_from_sel_half": Td, "hold": {"W": s["pooled"]["W"], "acc_by_loop": s["pooled"]["acc_by_loop"], "W_per_episode": s["W_per_episode"],
                                "acc_at_T_dep": float(Eh[:, Td - 1].mean()) if Td else None, "per_episode_acc_at_T_dep": [float(x[0][:, Td - 1].mean()) for x in r_hold] if Td else None,
                                "per_episode_acc8": [float(x[0][:, 7].mean()) for x in r_hold], "acc_at_matched_depth": {str(t): s["pooled"]["acc_by_loop"][str(t)] for t in (3, 4, 5, 6, 7, 8)},
                                "W_by_family": {f: float(np.mean(v["W_per_episode"])) for f, v in s["by_family"].items()}, "stability_halt": s["stability_halt"]},
                                "retention_acc8": float(np.mean([x[0][:, 7].mean() for x in rr])) if rr else None,
                                "retention_per_episode_acc8": [float(x[0][:, 7].mean()) for x in rr], "adapt_s_per_episode": at}
        print("eval", name, Td, round(s["pooled"]["W"], 3), round(s["pooled"]["acc_by_loop"]["8"], 4), res["methods"][name]["retention_acc8"], "left %.0f" % left(), flush=True)

    plan = [("core", 110, lambda: [one(n, True) for n in ("H1", "H1-const", "G1", "S0") if n in M]),
            ("controls_H1", 40, lambda: res.__setitem__("controls", controls({k: M[k] for k in M}, [eps[i] for i in hold], [fams[i] for i in hold], d, a0, names=("H1",)))),
            ("Adam_dense", 40, lambda: one("Adam_dense", True)), ("C1", 15, lambda: one("C1", True)),
            ("latency", 30, lambda: res.__setitem__("latency", PC.latency(M, M["H1"][2](eps[hold[0]][0]), sorted({v["T_dep_from_sel_half"] for v in res["methods"].values() if v["T_dep_from_sel_half"]} | {8}), d))),
            ("LoRA_Adam", 30, lambda: one("LoRA_Adam", True)),
            ("rest", 120, lambda: [one(n, False) for n in ("SGD_dense", "LoRA_SGD", "C2", "S1", "H1-ud") if n in M])]
    for name, est, fn in plan:
        if left() < est + 10:
            res["skipped"].append({"component": name, "estimate_s": est, "left_s": left()}); print("skip (budget)", name, flush=True); continue
        fn(); res["components_done"].append(name); save()
    save(); print(json.dumps(res["criteria"], indent=1))


def stage_eval_cpu():
    """CPU completion of the evaluation (added after the GPU budget ran out with the 'core' component skipped):
    H1, S0, G1, H1-const on both val_in halves (loops 1-8: W and T_dep need no more), retention (loops 1-8, first
    16 held-out episodes) for H1, S0 (then G1, H1-const if CPU budget remains). Single thread, CPU ledger."""
    import resource
    torch.set_num_threads(1)
    cpu = torch.device("cpu"); D = PC.data(); a0 = PC.alpha0(); eps, fams, sel, hold = val_halves(D); ret = D.episodes("val_ret")[0][1]
    res = rj("eval.json"); M, _ = PC.build_methods(cpu); m0, sp0, _ = M["S0"]
    for arm in ("e2e_H1", "e2e_const"):
        H = load_h(sp0, arm); M[arm.replace("e2e_", "H1-" if arm != "e2e_H1" else "")] = (m0, sp0, edit_fn(H, m0, sp0, cpu))
    led = json.loads((OUT / "cpu_ledger.json").read_text()) if (OUT / "cpu_ledger.json").exists() else {"used_s": 0.0}
    t0 = sum(resource.getrusage(resource.RUSAGE_SELF)[:2]); used0 = led.get("used_s", 0.0)
    cleft = lambda: CPU_CAP - used0 - (sum(resource.getrusage(resource.RUSAGE_SELF)[:2]) - t0)
    res["cpu_completion"] = {"device": "cpu (1 thread)", "loops": "1-8", "retention_episodes": 16, "methods": []}
    plan = [("H1", 50, True), ("S0", 15, True), ("G1", 105, False), ("H1-const", 15, False), ("G1", 45, "ret_only"), ("H1-const", 45, "ret_only")]
    for name, est, with_ret in plan:
        if cleft() < est + 10:
            res.setdefault("skipped", []).append({"component": f"cpu:{name}:{with_ret}", "estimate_s": est, "left_s": cleft()}); continue
        if with_ret == "ret_only":
            rr = [FA.predict_matrix(m0, [g for g, _ in ret], [y for _, y in ret], cpu, loops=FA.T_MAX, space=sp0, st=M[name][2](eps[i][0])) for i in hold[:16]]
            res["methods"][name]["retention_acc8"] = float(np.mean([x[0][:, 7].mean() for x in rr]))
            res["methods"][name]["retention_per_episode_acc8"] = [float(x[0][:, 7].mean()) for x in rr]
        else:
            r_sel, _, _ = PC.eval_method(M, name, [eps[i] for i in sel], cpu, loops=FA.T_MAX)
            r_hold, rr, at = PC.eval_method(M, name, [eps[i] for i in hold], cpu, ret=ret if with_ret else None, n_ret=16, loops=FA.T_MAX)
            Td = T.summarise(r_sel, None, a0)["common_target"]["depth"]; s_ = T.summarise(r_hold, [fams[i] for i in hold], a0)
            Eh = np.concatenate([x[0] for x in r_hold])
            res["methods"][name] = {"T_dep_from_sel_half": Td, "hold": {"W": s_["pooled"]["W"], "acc_by_loop": s_["pooled"]["acc_by_loop"], "W_per_episode": s_["W_per_episode"],
                                    "acc_at_T_dep": float(Eh[:, Td - 1].mean()) if Td else None, "per_episode_acc_at_T_dep": [float(x[0][:, Td - 1].mean()) for x in r_hold] if Td else None,
                                    "per_episode_acc8": [float(x[0][:, 7].mean()) for x in r_hold], "acc_at_matched_depth": {str(t): s_["pooled"]["acc_by_loop"][str(t)] for t in (3, 4, 5, 6, 7, 8)},
                                    "W_by_family": {f: float(np.mean(v["W_per_episode"])) for f, v in s_["by_family"].items()}, "stability_halt": s_["stability_halt"]},
                                    "retention_acc8": float(np.mean([x[0][:, 7].mean() for x in rr])) if rr else None,
                                    "retention_per_episode_acc8": [float(x[0][:, 7].mean()) for x in rr], "adapt_s_per_episode_cpu1thread": at}
        res["cpu_completion"]["methods"].append(f"{name}:{with_ret}")
        res["criteria"] = criteria(res); wj("eval.json", res)
        print("cpu-eval", name, with_ret, res["methods"][name]["T_dep_from_sel_half"], round(res["methods"][name]["hold"]["W"], 3), res["methods"][name]["retention_acc8"], "cpu left %.0f" % cleft(), flush=True)
    res["criteria"] = criteria(res); wj("eval.json", res); print(json.dumps(res["criteria"], indent=1))


def controls(M, eps, fams, d, a0, names=("H1", "H1-ud", "LoRA_Adam")):
    out = {}; fam_order = sorted(set(fams)); idx = {f: [i for i, x in enumerate(fams) if x == f] for f in fam_order}
    for name in [n for n in names if n in M]:
        m, sp, ef = M[name]
        nxt = {f: fam_order[(k + 1) % len(fam_order)] for k, f in enumerate(fam_order)}
        shuffled = [(eps[idx[nxt[f]][idx[f].index(i)]][0], eps[i][1]) for f in fam_order for i in idx[f]]
        rows, _, _ = PC.eval_method(M, name, shuffled, d)
        own = [i for f in fam_order for i in idx[f]]
        own_rows, _, _ = PC.eval_method(M, name, [eps[i] for i in own], d)
        out[f"{name}_shuffled_family_support"] = {"W": T.summarise(rows)["pooled"]["W"], "W_per_episode": T.summarise(rows)["W_per_episode"],
                                                  "W_own_same_order": T.summarise(own_rows)["pooled"]["W"], "W_own_per_episode": T.summarise(own_rows)["W_per_episode"]}
        K = min(P["cross_per_family"], min(len(v) for v in idx.values())); Mx = {}
        edits = {f: [ef(eps[idx[f][k]][0]) for k in range(K)] for f in fam_order}
        for f in fam_order:
            for g in fam_order:
                Ws = []
                for k in range(K):
                    q = eps[idx[g][k]][1]
                    E, _ = FA.predict_matrix(m, [x for x, _ in q], [y for _, y in q], d, loops=FA.T_MAX, space=sp, st=edits[f][k])
                    Ws.append(float(FA.wrong_loops(E).mean()))
                Mx[f"{f}->{g}"] = float(np.mean(Ws))
        out[f"{name}_cross_family_W"] = {"matrix": Mx, "matched_mean": float(np.mean([Mx[f"{f}->{f}"] for f in fam_order])),
                                         "mismatched_mean": float(np.mean([v for k, v in Mx.items() if k.split("->")[0] != k.split("->")[1]]))}
    return out


def criteria(res):
    M = res["methods"]; W = lambda k: M[k]["hold"]["W_per_episode"]; c = {}
    sup = rj("sup_H1.json") if (OUT / "sup_H1.json").exists() else None
    cont = rj("sup_H1_cont600.json") if (OUT / "sup_H1_cont600.json").exists() else None
    c["S1_supervised_reaches_C1"] = bool((sup and sup["verdict"] == "reaches") or (cont and cont["verdict"] == "reaches"))
    if "H1" not in M:
        return c
    if "G1" not in M:
        return c
    c["W_G1_minus_H1"] = paired_difference([W("G1")], [W("H1")])
    TH, TG = M["H1"]["T_dep_from_sel_half"], M["G1"]["T_dep_from_sel_half"]
    c["T_dep"] = {k: v["T_dep_from_sel_half"] for k, v in M.items()}
    c["E1_beyond_G1"] = bool(c["W_G1_minus_H1"]["mean"] >= 0.5 and c["W_G1_minus_H1"]["lo"] > 0 and TH is not None and (TG is None or TH <= TG - 1))
    c["acc8_H1_minus_S0"] = paired_difference([M["H1"]["hold"]["per_episode_acc8"]], [M["S0"]["hold"]["per_episode_acc8"]])
    c["retention_H1_minus_S0"] = paired_difference([M["H1"]["retention_per_episode_acc8"]], [M["S0"]["retention_per_episode_acc8"]])
    c["E2_correctness_retention"] = bool(c["acc8_H1_minus_S0"]["lo"] >= -0.02 and c["retention_H1_minus_S0"]["lo"] >= -0.02)
    if TH and M["S0"]["T_dep_from_sel_half"]:
        c["acc_H1_at_Tdep_minus_S0_at_Tdep"] = paired_difference([M["H1"]["hold"]["per_episode_acc_at_T_dep"]], [M["S0"]["hold"]["per_episode_acc_at_T_dep"]])
    if "Adam_dense" in M:
        c["W_AdamDense_minus_H1"] = paired_difference([W("Adam_dense")], [W("H1")]); c["E3_beyond_conventional"] = bool(c["W_AdamDense_minus_H1"]["lo"] > 0)
    else:
        c["E3_beyond_conventional"] = "not evaluated (budget)"
    sh = res.get("controls", {}).get("H1_shuffled_family_support")
    c["W_shuffled_minus_own"] = paired_difference([sh["W_per_episode"]], [sh["W_own_per_episode"]]) if sh else None
    c["W_const_minus_H1"] = paired_difference([W("H1-const")], [W("H1")]) if "H1-const" in M else None
    c["E4_uses_support"] = bool(sh and c["W_shuffled_minus_own"]["mean"] >= 0.25 and c["W_shuffled_minus_own"]["lo"] > 0 and c["W_const_minus_H1"] and c["W_const_minus_H1"]["lo"] > 0)
    c["W_C1_minus_H1"] = paired_difference([W("C1")], [W("H1")]) if "C1" in M else "not evaluated (budget)"
    c["stronger_generator_than_G1"] = bool(c["E1_beyond_G1"] and c["E2_correctness_retention"])
    c["task_conditioned"] = bool(c["stronger_generator_than_G1"] and c["E4_uses_support"])
    return c


# ---------------------------------------------------------------- orchestration
def power():
    """AC power, or (user instruction of 2026-12-29: "run without plugging in unless at 10 percent") battery above 10%.
    Checked before every stage; the battery level and Low Power Mode state are logged (latency is measured as found)."""
    import re
    b = subprocess.run(["pmset", "-g", "batt"], capture_output=True, text=True).stdout
    line = " ".join(x.strip() for x in b.strip().splitlines())
    if "AC Power" in b:
        return True, line
    pct = re.search(r"(\d+)%", b); lpm = re.search(r"lowpowermode\s+(\d)", subprocess.run(["pmset", "-g"], capture_output=True, text=True).stdout)
    ok = pct is not None and int(pct.group(1)) > 10
    return ok, line + f" | battery allowed above 10% (user); low_power_mode={lpm.group(1) if lpm else '?'}"


def used():
    p = OUT / "gpu_ledger.json"
    return json.loads(p.read_text())["used_s"] if p.exists() else 0.0


def gpu(name, fn, est):
    if SMOKE:
        return fn()
    ac, line = power()
    if not ac:
        raise SystemExit(f"STOP: AC power required ({line})")
    if GPU_CAP - used() < est:
        raise SystemExit(f"STOP: stage {name} estimate {est} s exceeds the remaining budget {GPU_CAP - used():.0f} s")
    with open(OUT / "power_log.jsonl", "a") as f:
        f.write(json.dumps({"time": time.strftime("%Y-%m-%dT%H:%M:%S"), "stage": name, "power": line}) + "\n")
    with GPUBudget(OUT / "gpu_ledger.json", GPU_CAP, f"task7hb:{name}"):
        fn()


def done(f):
    return (OUT / f).exists()


def run_all():
    if not done("check.json"):
        gpu("check", stage_check, EST["check"])
    if not rj("check.json")["passes"] and not SMOKE:
        raise SystemExit("STOP: MPS integration check failed")
    for arm in ("sup_H1", "sup_const"):
        if not done(f"{arm}.json"):
            gpu(arm, lambda arm=arm: stage_sup(arm), EST["sup"])
        if not rj(f"{arm}.json")["health"]["R1_finite"] and not SMOKE:
            raise SystemExit(f"STOP: {arm} non-finite")
    if not done("pilot.json") or "selection" not in rj("pilot.json"):
        gpu("pilot", stage_pilot, EST["pilot"])
    if not rj("pilot.json")["passes"] and not SMOKE:
        raise SystemExit("STOP: no healthy pilot candidate")
    for arm in ("e2e_H1", "e2e_const"):
        if not done(f"{arm}.json"):
            gpu(arm, lambda arm=arm: stage_e2e(arm), EST[arm])
        if not rj(f"{arm}.json")["health"]["R1_finite"] and not SMOKE:
            raise SystemExit(f"STOP: {arm} non-finite")
    if not done("eval.json"):
        gpu("eval", stage_eval_priority, 60)
    return
    opt = [("sup_H1_cont600", EST["sup_H1_cont600"]), ("sup_gonly", EST["sup"]), ("sup_ud", EST["sup"]), ("sup_u", EST["sup"]), ("sup_noSA", EST["sup"])]
    for arm, est in opt:
        if not done(f"{arm}.json"):
            if not SMOKE and GPU_CAP - used() < est + 30:
                print("skip (budget)", arm); continue
            gpu(arm, lambda arm=arm: stage_sup(arm), est)
    if not done("e2e_ud.json") and (SMOKE or GPU_CAP - used() >= EST["e2e_ud"] + EST["eval"] + 30):
        gpu("e2e_ud", lambda: stage_e2e("e2e_ud"), EST["e2e_ud"])
        (OUT / "eval.json").rename(OUT / "eval_before_e2e_ud.json")
        gpu("eval", stage_eval, EST["eval"])


def stage_smoke():
    global OUT, SMOKE
    OUT, SMOKE = ROOT / "runs7hb" / "smoke", True; OUT.mkdir(parents=True, exist_ok=True)
    P.update({"sup_steps": 2, "sup_mb": 1, "sup_cont": 3, "e2e_steps": 3, "e2e_mb": 2, "pilot_steps": 2, "pilot_lrs": [1e-3], "val_sup_per_family": 1,
              "half": 1, "monitor_every": 1, "ret_eps": 1, "cross_per_family": 1, "other_limit": 1})
    n0 = len(PC.data().sealed_accesses())
    T.val_orig = T.val
    T.val = lambda D, name, per_family=None: T.val_orig(D, name, per_family=2 if per_family is None else min(per_family, 2))
    PC.data_orig = PC.data
    run_all()
    assert len(PC.data().sealed_accesses()) == n0, "sealed data touched"
    print("smoke complete")


if __name__ == "__main__":
    stage = sys.argv[1]; OUT.mkdir(exist_ok=True)
    if stage == "eval_cpu":
        with CPUBudget(OUT / "cpu_ledger.json", CPU_CAP, "task7hb:eval_cpu"):
            stage_eval_cpu()
        sys.exit(0)
    if stage == "smoke":
        torch.set_num_threads(4)
        with CPUBudget(OUT / "cpu_ledger.json", CPU_CAP, "task7hb:smoke"):
            stage_smoke()
    elif stage == "run":
        run_all()
    else:
        fns = {"check": stage_check, "pilot": stage_pilot, "eval": stage_eval}
        if stage in fns:
            gpu(stage, fns[stage], EST.get(stage, 60))
        elif stage in SUP_ARMS or stage == "sup_H1_cont600":
            gpu(stage, lambda: stage_sup(stage), EST["sup"])
        elif stage in E2E_ARMS:
            gpu(stage, lambda: stage_e2e(stage), EST[stage])
