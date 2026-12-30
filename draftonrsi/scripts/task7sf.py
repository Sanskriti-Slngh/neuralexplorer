"""Task 7S full run (approved 2026-12-30): speculative generator-verifier with SIX TRAINABLE PER-HYPOTHESIS DECODERS
initialised from H1 (H1 frozen and unchanged as c1), each conditioned on the existing support context and gradient
features (no extra support pass). Hard caps: GPU 1,920 s, CPU 300 s (ledgers in runs7sf/). AC power required.

Stages (in this order; each a separate process):
    tests     CPU  correctness tests (tests/test_task7s.py, tests/test_task7sf.py)
    profile   GPU  reprofile the modified architecture (latency, FLOPs, WTA step, outcome / evaluation episodes); writes
                   plan.json: evaluation compute RESERVED first, then the training step count that fits
    train     GPU  relaxed-WTA training of the 6 hypotheses on the 7-PoC generator-training stream (index 300,000+)
    eval      GPU  all 128 val_in episodes (selection half: T_dep; held-out half: reporting), every candidate + C1 alone,
                   shuffled-support diagnostic (held-out half), val_ret retention (16 held-out episodes)
    outcomes  GPU  verifier labels: fresh training stream (index 400,000+), final generator + mid-training replay (25%)
    verifier  CPU  verifier trained on outcomes only (early stopping on held-out TRAINING episodes)
    analyze   CPU  policies, G1-G4 (original definitions), added metrics, break-even
Data roles: generator training = 7-PoC cache; verifier training = fresh stream 400,000+; acceptance = each episode's 4
check instances + 16-instance training-distribution retention probe; reporting = val_in (sel half only for T_dep),
val_ret. Validation outcomes never train anything.
"""
import itertools
import json
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from scripts import task7b as T  # noqa: E402
from scripts import task7hb as HB  # noqa: E402
from scripts import task7poc as PC  # noqa: E402
from scripts import task7s as S7  # noqa: E402
from srsi_env import flood_families as FF  # noqa: E402
from srsi_meta import flood_adapt as FA  # noqa: E402
from srsi_meta import hyperlora as HL  # noqa: E402
from srsi_meta import speculative as SP  # noqa: E402
from srsi_meta.adapt import Held  # noqa: E402
from srsi_meta.meta_train import _sched  # noqa: E402
from srsi_model.budget import CPUBudget, GPUBudget  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "runs7sf"
GPU_CAP, CPU_CAP = 1920, 300
P = {"n_adapt": 12, "n_check": 4, "n_retprobe": 16, "n_retlab": 32, "tau": 0.1, "delta": 0.25, "m": 2,
     "mb": 4, "k_sample": 4, "eps_wta": 0.05, "drop_winner": 0.01, "lr": 1e-3, "warm": 25, "floor": 0.1, "max_steps": 500,
     "monitor_every": 50, "out_offset": 400_000, "mon_offset": 450_000, "out_max": 1000, "out_min": 200, "replay_share": 0.25,
     "eval_reserve_factor": 1.3, "margin_s": 120, "n_valret_eps": 16}
NAMES = ["no_update", "H1"] + [f"h{k}" for k in range(1, 7)]
FAMS = FF.TRAIN_FAMILIES


def dev(cpu=False):
    return torch.device("cpu") if cpu or not torch.backends.mps.is_available() else torch.device("mps")


def wj(n, o):
    (OUT / n).write_text(json.dumps(o, indent=1))


def rj(n):
    return json.loads((OUT / n).read_text())


def sync(d):
    if d.type == "mps":
        torch.mps.synchronize()


def gpu_used():
    L = OUT / "gpu_ledger.json"
    return json.loads(L.read_text())["used_s"] if L.exists() and "used_s" in json.loads(L.read_text()) else 0.0


def setup(d, ckpt=None):
    m, sp = HB.base(d); H = S7.load_h1(sp); hyp = SP.HypDecoders(H, sp)
    if ckpt is not None:
        hyp.load_state_dict(torch.load(ckpt, map_location="cpu", weights_only=False)["hyp"])
    hyp.eval()
    return m, sp, H, hyp


def c1_edit(d):
    e = torch.load(ROOT / "runs7poc" / "ckpt" / "C1.pt", map_location="cpu", weights_only=False)["edit"]
    return {k: [x.to(d) for x in v] for k, v in e.items()}


def flat(sp, st):
    return torch.cat([x.reshape(-1) / w for x, w in zip(sp.dense(st), sp.wnorm)])


def cosm(sp, sts):
    E = torch.stack([flat(sp, s) for s in sts]); E = E / E.norm(dim=1, keepdim=True).clamp_min(1e-30)
    return (E @ E.T).cpu().numpy()


# ---------------------------------------------------------------- one episode: candidates and actual measurements
def measure(m, sp, H, hyp, support, query, d, probe, retlab=None, extra=None, shuffled_support=None, geometry=False):
    adapt, check = support[:P["n_adapt"]], support[P["n_adapt"]:P["n_adapt"] + P["n_check"]]
    feats = HL.support_features(m, sp, adapt, d)
    with torch.no_grad():
        cands, Z = SP.candidate_set_dec(H, hyp, feats, sp, P["tau"])
    sets = [check, probe, query] + ([retlab] if retlab is not None else [])
    cut = np.cumsum([0] + [len(x) for x in sets]); allp = [x for s in sets for x in s]
    h1d = sp.dense(cands[1])
    o = {k: [] for k in ("W_check", "c8_check", "c8_ret", "W_one", "taylor", "feat", "W_q", "acc8_q", "accloop_q", "retlab_acc8")}

    def run(st):
        E, _ = FA.predict_matrix(m, [g for g, _ in allp], [y for _, y in allp], d, loops=FA.T_MAX, space=sp, st=st)
        return [E[cut[i]:cut[i + 1]] for i in range(len(sets))]
    for st in cands:
        Es = run(st); Ec, Er, Eq = Es[:3]
        o["W_check"].append(float(FA.wrong_loops(Ec).mean())); o["c8_check"].append(int(Ec[:, 7].sum()))
        o["W_one"].append(float(FA.wrong_loops(Ec[:1]).mean())); o["c8_ret"].append(int(Er[:, 7].sum()))
        o["W_q"].append(float(FA.wrong_loops(Eq).mean())); o["acc8_q"].append(float(Eq[:, 7].mean())); o["accloop_q"].append(Eq.mean(0).tolist())
        if retlab is not None:
            o["retlab_acc8"].append(float(Es[3][:, 7].mean()))
        with torch.no_grad():
            o["taylor"].append(float(SP.taylor(sp, feats["G"], st).sum()))
            o["feat"].append(SP.cand_features(sp, feats["G"], st, h1d).cpu().tolist())
    o["shared"] = SP.Verifier.shared_input(Z, feats["context"]).cpu().tolist()
    if extra is not None:                                                    # C1 alone (not a candidate; no checks)
        Eq = run(extra)[2]
        o["C1"] = {"W_q": float(FA.wrong_loops(Eq).mean()), "acc8_q": float(Eq[:, 7].mean()), "accloop_q": Eq.mean(0).tolist()}
    if geometry:
        with torch.no_grad():
            C = cosm(sp, cands[1:]); iu = np.triu_indices(6, 1)
            o["geom"] = {"hyp_pairwise_cos": C[1:, 1:][iu].tolist(), "hyp_cos_to_H1": C[0, 1:].tolist(),
                         "rel_norm_over_tau": [float(torch.stack(sp.rel_norms(s)).mean() / P["tau"]) for s in cands[1:]]}
    if shuffled_support is not None:                                         # same episode, another family's support
        fs = HL.support_features(m, sp, shuffled_support[:P["n_adapt"]], d)
        with torch.no_grad():
            cs, _ = SP.candidate_set_dec(H, hyp, fs, sp, P["tau"])
        sh = {k: [] for k in ("W_check", "c8_check", "c8_ret", "W_q", "acc8_q", "cos_to_true")}
        for k in range(1, 8):
            Ec, Er, Eq = run(cs[k])[:3]
            sh["W_check"].append(float(FA.wrong_loops(Ec).mean())); sh["c8_check"].append(int(Ec[:, 7].sum())); sh["c8_ret"].append(int(Er[:, 7].sum()))
            sh["W_q"].append(float(FA.wrong_loops(Eq).mean())); sh["acc8_q"].append(float(Eq[:, 7].mean()))
            with torch.no_grad():
                sh["cos_to_true"].append(float(torch.nn.functional.cosine_similarity(flat(sp, cs[k]), flat(sp, cands[k]), 0)))
        o["shuffled"] = sh
    o["_cands"] = cands
    return o


def strip(o):
    return {k: v for k, v in o.items() if not k.startswith("_")}


def base_set(tag, k, n, ex):
    r = FF.rng("7sf", tag, k)
    return [FF.base_instance(r, i % 5, exclude=ex)[:2] for i in range(n)]


# ---------------------------------------------------------------- WTA objective
def wta_batch_loss(m, sp, H, hyp, eps, d, rb, rng):
    tot, wins, Lw, Lm = 0.0, [], [], []
    for e in eps:
        f = HL.support_features(m, sp, e["support"][:P["n_adapt"]], d)
        with torch.no_grad():
            Z = SP.h1_trunk(H, f)
        ks = sorted(rng.choice(6, P["k_sample"], replace=False).tolist())
        Ls = torch.stack([FA.flood_objective(m, sp, sp.project(s, P["tau"]), None, Held(e["query"]), Held(e["ret"]), rb(e["ret"]), d)[0]
                          for s in hyp(Z, f, which=ks)])
        wi = int(torch.argmin(Ls.detach()))
        if rng.random() < P["drop_winner"]:
            wi = int(rng.integers(len(ks)))
        w = torch.full_like(Ls, P["eps_wta"] / (len(ks) - 1)); w[wi] = 1 - P["eps_wta"]
        tot = tot + (w * Ls).sum() / len(eps); wins.append(ks[wi]); Lw.append(float(Ls[wi].detach())); Lm.append(float(Ls.detach().mean()))
    return tot, wins, float(np.mean(Lw)), float(np.mean(Lm))


def monitor(m, sp, H, hyp, d, rb, probes):
    rows = []
    for e in probes:
        f = HL.support_features(m, sp, e["support"][:P["n_adapt"]], d)
        with torch.no_grad():
            c, _ = SP.candidate_set_dec(H, hyp, f, sp, P["tau"])
            L = [float(FA.flood_objective(m, sp, s, None, Held(e["query"]), Held(e["ret"]), rb(e["ret"]), d)[0]) for s in c[1:]]
            C = cosm(sp, c[1:]); iu = np.triu_indices(6, 1)
        rows.append({"obj_H1": L[0], "obj_hyp": L[1:], "hyp_pairwise_cos_mean": float(C[1:, 1:][iu].mean()), "hyp_cos_to_H1_mean": float(C[0, 1:].mean())})
    return {"obj_H1": float(np.mean([r["obj_H1"] for r in rows])), "obj_hyp": np.mean([r["obj_hyp"] for r in rows], 0).tolist(),
            "hyp_pairwise_cos_mean": float(np.mean([r["hyp_pairwise_cos_mean"] for r in rows])), "hyp_cos_to_H1_mean": float(np.mean([r["hyp_cos_to_H1_mean"] for r in rows]))}


def monitor_probes(ex):
    out = []
    for i in range(4):
        ep = FF.train_episode(FAMS[i], P["mon_offset"] + i, 16, 32, ex)
        out.append({"support": ep.support, "query": ep.query, "ret": base_set("mon_ret", i, 16, ex)})
    return out


# ---------------------------------------------------------------- stages
def stage_tests():
    r = subprocess.run([sys.executable, "-m", "pytest", "-q", "tests/test_task7s.py", "tests/test_task7sf.py"], cwd=ROOT, capture_output=True, text=True)
    tail = r.stdout.strip().splitlines()[-1] if r.stdout.strip() else r.stderr[-500:]
    wj("tests.json", {"returncode": r.returncode, "summary": tail}); print(tail)
    if r.returncode != 0:
        print(r.stdout[-3000:]); raise SystemExit("STOP: correctness tests failed")


def stage_profile():
    from torch.utils.flop_counter import FlopCounterMode
    d = dev(); m, sp, H, hyp = setup(d); ex = PC.excl(); D = PC.data(); rb = T.ret_base(m, d); res = {"device": str(d)}
    eps, fams, sel, hold = HB.val_halves(D); c1 = c1_edit(d); ret = D.episodes("val_ret")[0][1]

    def timeit(fn, n=3, warm=1):
        for _ in range(warm):
            fn()
        ts = []
        for _ in range(n):
            sync(d); t = time.time(); fn(); sync(d); ts.append(time.time() - t)
        return float(np.median(ts))
    # GPU smoke of training: 2 real optimiser steps on a THROWAWAY copy; finite loss and gradients required
    hyp_t = SP.HypDecoders(H, sp); hyp_t.train(); opt = torch.optim.AdamW(hyp_t.parameters(), lr=P["lr"], weight_decay=0.0, betas=(0.9, 0.95))
    rng = np.random.default_rng(0); smoke = []

    def step():
        e4 = [PC.stream_uncached(1, j, ex) for j in range(P["mb"])]
        L, wins, lw, lm = wta_batch_loss(m, sp, H, hyp_t, e4, d, rb, rng); opt.zero_grad(); L.backward()
        ok = bool(torch.isfinite(L)) and all(torch.isfinite(p.grad).all() for p in hyp_t.parameters() if p.grad is not None)
        torch.nn.utils.clip_grad_norm_(hyp_t.parameters(), 1.0); opt.step(); smoke.append({"loss": float(L.detach()), "finite": ok, "wins": wins})
    res["t_wta_step"] = timeit(step, n=3, warm=1)
    res["smoke_steps"] = smoke
    if not all(s["finite"] for s in smoke):
        wj("profile.json", res); raise SystemExit("STOP: non-finite WTA step")
    del hyp_t, opt
    probes = monitor_probes(ex)
    res["t_monitor"] = timeit(lambda: monitor(m, sp, H, hyp, d, rb, probes), n=1, warm=0)
    ep = eps[hold[0]]; probe = base_set("retprobe-prof", 0, P["n_retprobe"], ex); retlab = base_set("retlab-prof", 0, P["n_retlab"], ex)
    tr = FF.train_episode("R", P["out_offset"] + 90_000, 16, 32, ex)
    res["t_outcome_episode"] = timeit(lambda: measure(m, sp, H, hyp, tr.support, tr.query, d, probe, retlab=retlab), n=3)
    res["t_eval_episode_sel"] = timeit(lambda: measure(m, sp, H, hyp, ep[0], ep[1], d, probe, extra=c1), n=3)
    res["t_eval_episode_hold"] = timeit(lambda: measure(m, sp, H, hyp, ep[0], ep[1], d, probe, extra=c1, shuffled_support=eps[hold[20]][0], geometry=True), n=3)
    o = measure(m, sp, H, hyp, ep[0], ep[1], d, probe)
    res["t_valret_episode_9_edits"] = timeit(lambda: [FA.predict_matrix(m, [g for g, _ in ret], [y for _, y in ret], d, loops=FA.T_MAX, space=sp, st=s) for s in o["_cands"] + [c1]], n=1, warm=0)
    # component latencies (adaptation path)
    adapt, check = ep[0][:12], ep[0][12:16]; feats = HL.support_features(m, sp, adapt, d)
    res["t_support_pass_12"] = timeit(lambda: HL.support_features(m, sp, adapt, d), n=5, warm=2)      # needs autograd: outside no_grad
    with torch.no_grad():
        Z = SP.h1_trunk(H, feats)
        res["t_h1_trunk"] = timeit(lambda: SP.h1_trunk(H, feats), n=5, warm=2)
        res["t_decode_H1"] = timeit(lambda: sp.project(SP.h1_decode(H, Z), 0.1), n=5, warm=2)
        res["t_decode_6_hyp"] = timeit(lambda: [sp.project(s, 0.1) for s in hyp(Z, feats)], n=5, warm=2)
        st = sp.project(SP.h1_decode(H, Z), 0.1)
        res["t_check_4inst"] = timeit(lambda: FA.predict_matrix(m, [g for g, _ in check], [y for _, y in check], d, loops=8, space=sp, st=st), n=5, warm=2)
        res["t_one_instance"] = timeit(lambda: FA.predict_matrix(m, [g for g, _ in check[:1]], [y for _, y in check[:1]], d, loops=8, space=sp, st=st), n=5, warm=2)
        res["t_retprobe_16"] = timeit(lambda: FA.predict_matrix(m, [g for g, _ in probe], [y for _, y in probe], d, loops=8, space=sp, st=st), n=5, warm=2)
        res["t_taylor_8"] = timeit(lambda: [SP.taylor(sp, feats["G"], c) for c in o["_cands"]], n=5, warm=2)
        res["t_cand_features_8"] = timeit(lambda: [SP.cand_features(sp, feats["G"], c, sp.dense(st)) for c in o["_cands"]], n=5, warm=2)
        V = SP.Verifier(d_cand=35 + SP.N_CAND).to(d); s_in = torch.tensor([o["shared"]], device=d).float()
        cf = torch.cat([torch.tensor([o["feat"]], device=d).float(), SP.slot_onehot().to(d)[None]], -1)
        res["t_verifier"] = timeit(lambda: V(s_in, cf), n=5, warm=2)
    # FLOPs on CPU
    cpu = torch.device("cpu"); mc, spc, Hc, hc = setup(cpu); fc = HL.support_features(mc, spc, adapt, cpu); fl = {}
    with FlopCounterMode(display=False) as f:
        HL.support_features(mc, spc, adapt, cpu)
    fl["support_pass_12"] = f.get_total_flops()
    with FlopCounterMode(display=False) as f, torch.no_grad():
        Zc = SP.h1_trunk(Hc, fc)
    fl["h1_trunk"] = f.get_total_flops()
    with FlopCounterMode(display=False) as f, torch.no_grad():
        stc = spc.project(SP.h1_decode(Hc, Zc), 0.1)
    fl["decode_H1"] = f.get_total_flops()
    with FlopCounterMode(display=False) as f, torch.no_grad():
        [spc.project(s, 0.1) for s in hc(Zc, fc)]
    fl["decode_6_hyp"] = f.get_total_flops()
    with FlopCounterMode(display=False) as f:
        FA.predict_matrix(mc, [g for g, _ in check], [y for _, y in check], cpu, loops=8, space=spc, st=stc)
    fl["check_4inst"] = f.get_total_flops()
    with FlopCounterMode(display=False) as f:
        FA.predict_matrix(mc, [g for g, _ in probe], [y for _, y in probe], cpu, loops=8, space=spc, st=stc)
    fl["retprobe_16"] = f.get_total_flops()
    q64 = ep[1]
    with FlopCounterMode(display=False) as f:
        FA.predict_matrix(mc, [g for g, _ in q64], [y for _, y in q64], cpu, loops=8, space=spc, st=stc)
    fl["query_loop_per_instance"] = f.get_total_flops() / (len(q64) * 8)
    fl["one_instance"] = fl["check_4inst"] / 4
    e1 = PC.stream_uncached(1, 0, ex); rbc = T.ret_base(mc, cpu); hc.train()
    with FlopCounterMode(display=False) as f:
        Zc2 = SP.h1_trunk(Hc, fc)
        L = FA.flood_objective(mc, spc, spc.project(hc(Zc2, fc, which=[0])[0], 0.1), None, Held(e1["query"]), Held(e1["ret"]), rbc(e1["ret"]), cpu)[0]
        L.backward()
    fl["wta_one_candidate_fwd_bwd"] = f.get_total_flops()
    fl["wta_step"] = P["mb"] * (fl["support_pass_12"] + fl["h1_trunk"] + P["k_sample"] * fl["wta_one_candidate_fwd_bwd"])
    fl["outcome_episode"] = fl["support_pass_12"] + fl["h1_trunk"] + fl["decode_H1"] + fl["decode_6_hyp"] + 8 * (fl["check_4inst"] + fl["retprobe_16"] + (32 + 32) * 8 * fl["query_loop_per_instance"])
    res["flops"] = {k: float(v) for k, v in fl.items()}
    if d.type == "mps":
        res["mps_driver_allocated_GB"] = torch.mps.driver_allocated_memory() / 1e9
    wj("profile.json", res)
    # plan: evaluation compute reserved FIRST, then outcomes minimum, then training
    used = gpu_used() + 0.0
    t_prof_now = time.time()
    eval_est = 64 * res["t_eval_episode_sel"] + 64 * res["t_eval_episode_hold"] + P["n_valret_eps"] * res["t_valret_episode_9_edits"] + 20
    eval_reserve = P["eval_reserve_factor"] * eval_est
    out_min_cost = P["out_min"] * res["t_outcome_episode"] * 1.1 + 15
    per_step = res["t_wta_step"] * 1.03 + res["t_monitor"] / P["monitor_every"]
    plan = {"eval_estimate_s": eval_est, "eval_reserve_s": eval_reserve, "outcomes_min_cost_s": out_min_cost, "margin_s": P["margin_s"],
            "per_step_s": per_step, "profile_stage_elapsed_note": "GPU used before this stage's end is read from the ledger at train start"}
    wj("plan.json", plan); print(json.dumps({k: res[k] for k in res if k.startswith("t_")}, indent=1)); print(json.dumps(plan, indent=1))


def stage_train():
    d = dev(); m, sp, H, hyp = setup(d); hyp.train(); ex = PC.excl(); rb = T.ret_base(m, d); plan = rj("plan.json")
    used = gpu_used(); avail = GPU_CAP - used - plan["eval_reserve_s"] - plan["outcomes_min_cost_s"] - plan["margin_s"] - 20
    n_steps = int(min(P["max_steps"], avail // plan["per_step_s"]))
    if n_steps < 100:
        raise SystemExit(f"STOP: only {n_steps} training steps fit after reserving evaluation ({avail:.0f} s)")
    allot = n_steps * plan["per_step_s"] * 1.1 + 20                          # hard stage allotment (stop, save, report)
    plan.update({"gpu_used_at_train_start": used, "n_steps": n_steps, "train_allotment_s": allot}); wj("plan.json", plan)
    H_before = {k: v.detach().cpu().clone() for k, v in H.state_dict().items()}
    stream = PC.stream(ex); probes = monitor_probes(ex); rng = np.random.default_rng(0)
    opt = torch.optim.AdamW(hyp.parameters(), lr=P["lr"], weight_decay=0.0, betas=(0.9, 0.95))
    log = {"curve": [], "monitor": [], "wins": [0] * 6, "n_steps_planned": n_steps}
    log["monitor"].append({"step": 0, **monitor(m, sp, H, hyp, d, rb, probes)})
    (OUT / "ckpt").mkdir(exist_ok=True); t0 = time.time(); status = "completed"
    for s in range(1, n_steps + 1):
        for g in opt.param_groups:
            g["lr"] = P["lr"] * _sched(s, n_steps, P["warm"], P["floor"])
        L, wins, lw, lm = wta_batch_loss(m, sp, H, hyp, [stream(s, j) for j in range(P["mb"])], d, rb, rng)
        opt.zero_grad(set_to_none=True); L.backward()
        if not torch.isfinite(L) or not all(torch.isfinite(p.grad).all() for p in hyp.parameters() if p.grad is not None):
            status = f"nonfinite_at_step_{s}"; break
        gn = float(torch.nn.utils.clip_grad_norm_(hyp.parameters(), 1.0)); opt.step()
        for w in wins:
            log["wins"][w] += 1
        if s % 10 == 0 or s == 1:
            log["curve"].append({"step": s, "t": round(time.time() - t0, 1), "loss": float(L.detach()), "winner_obj": lw, "mean_obj": lm, "grad_norm": gn,
                                 "eta_abs_mean": float(hyp.eta.detach().abs().mean())})
        if s % P["monitor_every"] == 0 or s == n_steps:
            log["monitor"].append({"step": s, **monitor(m, sp, H, hyp, d, rb, probes)})
            print(json.dumps(log["curve"][-1]), json.dumps(log["monitor"][-1]), flush=True)
        if s == n_steps // 2:
            torch.save({"hyp": hyp.state_dict(), "step": s}, OUT / "ckpt" / "hyp_mid.pt")
        if time.time() - t0 > allot:
            status = f"stopped_at_allotment_step_{s}"; break
    log["steps"] = s; log["status"] = status; log["wall_s"] = time.time() - t0
    torch.save({"hyp": hyp.state_dict(), "step": s}, OUT / "ckpt" / "hyp_final.pt")
    log["H1_unchanged"] = all(torch.equal(v.detach().cpu(), H_before[k]) for k, v in H.state_dict().items())
    log["eta_final"] = hyp.eta.detach().cpu().tolist()
    wj("train.json", log); print(status, "H1 unchanged:", log["H1_unchanged"], "wins:", log["wins"])


def stage_eval():
    d = dev(); m, sp, H, hyp = setup(d, OUT / "ckpt" / "hyp_final.pt"); ex = PC.excl(); D = PC.data(); c1 = c1_edit(d)
    eps, fams, sel, hold = HB.val_halves(D); ret = D.episodes("val_ret")[0][1]; three = np.array([min(g.shape) == 3 for g, _ in ret])
    rows = {"sel": [], "hold": []}; t0 = time.time()
    for i in sel:
        o = measure(m, sp, H, hyp, eps[i][0], eps[i][1], d, base_set("retprobe-val", i, P["n_retprobe"], ex), extra=c1)
        rows["sel"].append({"episode": i, "family": fams[i], **strip(o)})
    for j, i in enumerate(hold):
        sh = hold[(j + 16) % len(hold)]                                       # another family's held-out support
        assert fams[sh] != fams[i]
        o = measure(m, sp, H, hyp, eps[i][0], eps[i][1], d, base_set("retprobe-val", i, P["n_retprobe"], ex), extra=c1, shuffled_support=eps[sh][0], geometry=True)
        r = {"episode": i, "family": fams[i], "shuffled_from": sh, **strip(o)}
        if (j % 16) < P["n_valret_eps"] // 4:                                 # 4 per family: val_ret under every candidate + C1
            r["val_ret"] = []
            for st in o["_cands"] + [c1]:
                E, _ = FA.predict_matrix(m, [g for g, _ in ret], [y for _, y in ret], d, loops=FA.T_MAX, space=sp, st=st)
                r["val_ret"].append({"acc8": float(E[:, 7].mean()), "acc8_three_sided": float(E[three, 7].mean())})
        rows["hold"].append(r)
    rows["wall_s"] = time.time() - t0
    wj("eval.json", rows); print("eval wall", round(rows["wall_s"], 1))


def stage_outcomes():
    d = dev(); ex = PC.excl(); plan = rj("plan.json"); prof = rj("profile.json")
    rem = GPU_CAP - gpu_used() - 40
    n = int(min(P["out_max"], rem // (prof["t_outcome_episode"] * 1.1)))
    if n < P["out_min"]:
        raise SystemExit(f"STOP: only {n} outcome episodes fit")
    gens = {"final": setup(d, OUT / "ckpt" / "hyp_final.pt"), "mid": setup(d, OUT / "ckpt" / "hyp_mid.pt")}
    rows = []; t0 = time.time(); limit = rem - 15
    for i in range(n):
        f = FAMS[i % 4]; k = i // 4; src = "mid" if (k % 4) == 0 else "final"     # 25% replay of the mid-training generator
        ep = FF.train_episode(f, P["out_offset"] + k, 16, 32, ex)
        m, sp, H, hyp = gens[src]
        o = measure(m, sp, H, hyp, ep.support, ep.query, d, base_set("retprobe-out", i, P["n_retprobe"], ex), retlab=base_set("retlab-out", i, P["n_retlab"], ex))
        rows.append({"i": i, "family": f, "generator": src, **strip(o)})
        if time.time() - t0 > limit:
            break
    wj("outcomes.json", {"rows": rows, "n_planned": n, "n_done": len(rows), "wall_s": time.time() - t0}); print("outcomes", len(rows), "of", n)


def tensors(rows):
    S = torch.tensor([r["shared"] for r in rows]).float()
    C = torch.tensor([r["feat"] for r in rows]).float()
    C = torch.cat([C, SP.slot_onehot()[None].expand(len(rows), -1, -1)], -1)
    I = torch.tensor([[r["W_q"][0] - w for w in r["W_q"]] for r in rows])
    dA = torch.tensor([[a - r["acc8_q"][0] for a in r["acc8_q"]] for r in rows])
    dR = torch.tensor([[a - r["retlab_acc8"][0] for a in r["retlab_acc8"]] for r in rows]) if rows[0]["retlab_acc8"] else torch.zeros_like(I)
    return S, C, torch.stack([I, dA, dR], -1).float()


def stage_verifier():
    torch.set_num_threads(4); torch.manual_seed(0)
    R = rj("outcomes.json")["rows"]; S, C, Y = tensors(R); n = len(S)
    mu_c, sd_c = C.reshape(-1, C.shape[-1]).mean(0), C.reshape(-1, C.shape[-1]).std(0).clamp_min(1e-6); mu_s, sd_s = S.mean(0), S.std(0).clamp_min(1e-6)
    Sn, Cn = (S - mu_s) / sd_s, (C - mu_c) / sd_c
    V = SP.Verifier(d_cand=35 + SP.N_CAND); opt = torch.optim.AdamW(V.parameters(), lr=2e-3, weight_decay=1e-4)
    idx = torch.randperm(n); n_tr = int(0.8 * n); tr, ho = idx[:n_tr], idx[n_tr:]; best = (float("inf"), None, -1); log = []

    def loss_fn(mu, lv, y):
        l, parts = SP.verifier_loss(mu, lv, y)
        ce = torch.nn.functional.cross_entropy(mu[..., 0], y[..., 0].argmax(-1))          # best candidate (design 3.2)
        return l + 0.5 * ce, {**parts, "ce": float(ce.detach())}
    for it in range(2000):
        b = tr[torch.randint(0, n_tr, (64,))]
        mu, lv = V(Sn[b], Cn[b]); loss, parts = loss_fn(mu, lv, Y[b]); opt.zero_grad(); loss.backward(); opt.step()
        if it % 50 == 0 or it == 1999:
            with torch.no_grad():
                mh, lh = V(Sn[ho], Cn[ho]); lho, _ = loss_fn(mh, lh, Y[ho])
            log.append({"it": it, "train_loss": float(loss.detach()), "heldout_train_episode_loss": float(lho), **parts})
            if float(lho) < best[0]:
                best = (float(lho), {k: v.clone() for k, v in V.state_dict().items()}, it)
    V.load_state_dict(best[1])
    torch.save({"V": V.state_dict(), "norm": {"mu_c": mu_c, "sd_c": sd_c, "mu_s": mu_s, "sd_s": sd_s}, "early_stop_it": best[2]}, OUT / "verifier.pt")
    wj("verifier_train.json", {"early_stop_it": best[2], "early_stop_loss": best[0], "n_train": n_tr, "n_heldout": n - n_tr, "log": log}); print(best[2], best[0])


# ---------------------------------------------------------------- analysis (CPU)
def spearman(a, b):
    ra, rb = np.argsort(np.argsort(a)), np.argsort(np.argsort(b))
    return float(np.corrcoef(ra, rb)[0, 1]) if np.std(ra) > 0 and np.std(rb) > 0 else 0.0


def auc(scores, labels):
    pos = [s for s, l in zip(scores, labels) if l]; neg = [s for s, l in zip(scores, labels) if not l]
    if not pos or not neg:
        return None
    return float(np.mean([(p > q) + 0.5 * (p == q) for p in pos for q in neg]))


def stage_analyze():
    from srsi_meta.stats import hier_bootstrap, paired_difference
    torch.set_num_threads(4)
    E = rj("eval.json"); prof = rj("profile.json"); tr = rj("train.json"); outc = rj("outcomes.json"); a0 = PC.alpha0()
    ck = torch.load(OUT / "verifier.pt", weights_only=False); V = SP.Verifier(d_cand=35 + SP.N_CAND); V.load_state_dict(ck["V"]); V.eval(); nm = ck["norm"]
    res = {"alpha0": a0}

    def predict(rows):
        S, C, _ = tensors(rows)
        with torch.no_grad():
            mu, lv = V((S - nm["mu_s"]) / nm["sd_s"], (C - nm["mu_c"]) / nm["sd_c"])
        return mu.numpy(), (0.5 * lv).exp().numpy()
    POL = ["no_update", "H1_alone", "C1_alone", "exhaustive", "random_2", "taylor_2", "one_instance_2", "verifier_2", "verifier_only", "oracle"]

    def select(rows, seed):
        mu, sd = predict(rows); rng = np.random.default_rng(seed); out = {p: [] for p in POL}
        for e, r in enumerate(rows):
            pred = {"I_mu": mu[e, :, 0].tolist(), "I_sd": sd[e, :, 0].tolist(), "dA_mu": mu[e, :, 1].tolist(), "dR_mu": mu[e, :, 2].tolist()}
            meas = {k: r[k] for k in ("W_check", "c8_check", "c8_ret", "W_one", "taylor")}
            pp = SP.policies(meas, pred, rng, P["m"], P["delta"])
            I = [r["W_q"][0] - w for w in r["W_q"]]
            for p in POL:
                if p == "H1_alone":
                    k, nf, no = 1, 0, 0
                elif p == "C1_alone":
                    k, nf, no = "C1", 0, 0
                elif p == "oracle":
                    k, nf, no = int(np.argmax(I)), 0, 0
                else:
                    k, nf, no = pp[p]
                out[p].append((k, nf, no))
        return out, mu, sd

    def outcome(r, k):
        if k == "C1":
            return r["C1"]["W_q"], r["C1"]["acc8_q"], r["C1"]["accloop_q"]
        return r["W_q"][k], r["acc8_q"][k], r["accloop_q"][k]
    S_sel, _, _ = select(E["sel"], 1); S_hold, mu_h, sd_h = select(E["hold"], 0)
    H = E["hold"]; W0 = np.array([r["W_q"][0] for r in H]); WH1 = np.array([r["W_q"][1] for r in H])
    pol = {}
    for p in POL:
        sel_acc = np.mean([outcome(r, k)[2] for r, (k, _, _) in zip(E["sel"], S_sel[p])], 0)
        Td = FA.target_depth({str(t + 1): float(a) for t, a in enumerate(sel_acc)}, a0)
        Wp = np.array([outcome(r, k)[0] for r, (k, _, _) in zip(H, S_hold[p])]); A8 = np.array([outcome(r, k)[1] for r, (k, _, _) in zip(H, S_hold[p])])
        AL = np.array([outcome(r, k)[2] for r, (k, _, _) in zip(H, S_hold[p])])
        picks = [k if k == "C1" else NAMES[k] for k, _, _ in S_hold[p]]
        pol[p] = {"total_gain_over_no_update": hier_bootstrap([W0 - Wp]), "incremental_gain_over_H1": hier_bootstrap([WH1 - Wp]),
                  "W_hold": float(Wp.mean()), "dacc8_vs_no_update": hier_bootstrap([A8 - np.array([r["acc8_q"][0] for r in H])]),
                  "acc8_hold": float(A8.mean()), "T_dep_from_sel_half": Td, "acc_at_T_dep_hold": float(AL[:, Td - 1].mean()) if Td else None,
                  "per_episode_acc_at_T_dep": AL[:, Td - 1].tolist() if Td else None,
                  "full_checks_per_episode": float(np.mean([x[1] for x in S_hold[p]])), "one_instance_checks_per_episode": float(np.mean([x[2] for x in S_hold[p]])),
                  "fallback_rate": float(np.mean([k == 0 for k, _, _ in S_hold[p]])) if p not in ("no_update", "C1_alone", "H1_alone", "oracle") else None,
                  "picks": {n: picks.count(n) for n in NAMES + ["C1"] if picks.count(n)}, "_W": Wp.tolist()}
    orc = np.array(pol["oracle"]["_W"])
    for p in POL:
        pol[p]["regret_vs_oracle"] = float(np.mean(np.array(pol[p]["_W"]) - orc))
    cmp = {}
    for a, b in (("verifier_2", "random_2"), ("verifier_2", "taylor_2"), ("verifier_2", "one_instance_2"), ("verifier_2", "exhaustive"), ("verifier_2", "H1_alone"),
                 ("verifier_2", "C1_alone"), ("exhaustive", "H1_alone"), ("exhaustive", "C1_alone"), ("taylor_2", "random_2"), ("verifier_only", "H1_alone"),
                 ("verifier_only", "C1_alone"), ("H1_alone", "C1_alone"), ("oracle", "H1_alone")):
        cmp[f"{a}_minus_{b} (W reduction)"] = paired_difference([np.array(pol[b]["_W"])], [np.array(pol[a]["_W"])])
    res["policies"] = {p: {**{k: v for k, v in pol[p].items() if not k.startswith("_")}, "W_per_episode": pol[p]["_W"]} for p in POL}; res["paired_comparisons"] = cmp
    # ranking metrics (hold)
    It = np.array([[r["W_q"][0] - w for w in r["W_q"]] for r in H])
    sc = {"verifier_mu": mu_h[:, :, 0], "taylor": -np.array([r["taylor"] for r in H]), "one_instance": np.array([[r["W_one"][0] - w for w in r["W_one"]] for r in H]),
          "check4 (actual)": np.array([[r["W_check"][0] - w for w in r["W_check"]] for r in H])}
    rk = {}
    for n_, X in sc.items():
        inc = [spearman(X[e], It[e]) for e in range(len(It))]; exc = [spearman(X[e, 1:], It[e, 1:]) for e in range(len(It))]
        pr = [np.sign(X[e, a] - X[e, b]) == np.sign(It[e, a] - It[e, b]) for e in range(len(It)) for a in range(1, 8) for b in range(a + 1, 8) if abs(It[e, a] - It[e, b]) >= 0.25]
        rk[n_] = {"spearman_incl_no_update_median": float(np.median(inc)), "spearman_excl_no_update_median": float(np.median(exc)),
                  "spearman_excl_no_update_mean_ci": hier_bootstrap([exc]), "pairwise_order_acc_excl_no_update (|dI|>=0.25)": float(np.mean(pr)) if pr else None, "n_pairs": len(pr),
                  "auc_beats_H1 (c2..c7)": auc([X[e, k] for e in range(len(It)) for k in range(2, 8)], [It[e, k] > It[e, 1] for e in range(len(It)) for k in range(2, 8)]),
                  "top1_agreement_with_oracle_excl_no_update": float(np.mean([int(np.argmax(X[e, 1:])) == int(np.argmax(It[e, 1:])) for e in range(len(It))]))}
    res["ranking"] = rk
    # wins, collapse, geometry
    win = [int(np.argmax(It[e])) for e in range(len(It))]
    res["oracle_win_share"] = {NAMES[k]: win.count(k) / len(win) for k in range(8)}
    hyp_win = [res["oracle_win_share"][f"h{k}"] for k in range(1, 7)]
    G = [r["geom"] for r in H]
    res["collapse"] = {"hyp_pairwise_cos_mean": float(np.mean([np.mean(g["hyp_pairwise_cos"]) for g in G])), "hyp_pairwise_cos_min": float(np.min([np.min(g["hyp_pairwise_cos"]) for g in G])),
                       "hyp_cos_to_H1_mean": float(np.mean([np.mean(g["hyp_cos_to_H1"]) for g in G])), "rel_norm_over_tau_mean": np.mean([g["rel_norm_over_tau"] for g in G], 0).tolist(),
                       "functional_spread_W_across_hyp (mean per-episode std)": float(np.mean([np.std(r["W_q"][2:]) for r in H])),
                       "dead_hypotheses (<2% oracle wins)": [f"h{k}" for k in range(1, 7) if hyp_win[k - 1] < 0.02],
                       "training_win_counts": tr["wins"], "per_hyp_W_hold_mean": {NAMES[k]: float(np.mean([r["W_q"][k] for r in H])) for k in range(8)}}
    c = res["collapse"]
    c["directional_collapse (pairwise cos >= 0.99)"] = c["hyp_pairwise_cos_mean"] >= 0.99
    c["functional_collapse (< 2 hypotheses win >= 5%)"] = sum(w >= 0.05 for w in hyp_win) < 2
    # shuffled-support diagnostic (hold)
    sh = {}
    for k in range(1, 8):
        dW = np.array([r["shuffled"]["W_q"][k - 1] - r["W_q"][k] for r in H])
        sh[NAMES[k]] = {"W_shuffled_minus_true": hier_bootstrap([dW]), "edit_cos_true_vs_shuffled_mean": float(np.mean([r["shuffled"]["cos_to_true"][k - 1] for r in H]))}
    ex_sh = []
    for r in H:
        mm = {"W_check": [r["W_check"][0]] + r["shuffled"]["W_check"], "c8_check": [r["c8_check"][0]] + r["shuffled"]["c8_check"], "c8_ret": [r["c8_ret"][0]] + r["shuffled"]["c8_ret"]}
        k = SP.choose(mm, list(range(1, 8)), P["delta"]); ex_sh.append(r["W_q"][0] if k == 0 else r["shuffled"]["W_q"][k - 1])
    sh["exhaustive_with_shuffled_candidates_minus_true (W)"] = paired_difference([np.array(ex_sh)], [np.array(pol["exhaustive"]["_W"])])
    sh["oracle_best_hyp_shuffled_minus_true (W)"] = paired_difference([np.array([min(r["shuffled"]["W_q"][1:]) for r in H])], [np.array([min(r["W_q"][2:]) for r in H])])
    res["shuffled_support"] = sh
    # retention (16 held-out episodes): selected candidate vs no-update on val_ret
    rr = [(e, r) for e, r in enumerate(H) if "val_ret" in r]; ret = {}
    for p in POL:
        d_ = []
        for e, r in rr:
            k = S_hold[p][e][0]; kk = 8 if k == "C1" else k
            d_.append(r["val_ret"][kk]["acc8"] - r["val_ret"][0]["acc8"])
        ret[p] = hier_bootstrap([d_])
    res["retention_val_ret_delta_vs_no_update"] = ret
    res["val_ret_acc8_by_candidate_mean"] = {(NAMES + ["C1"])[k]: float(np.mean([r["val_ret"][k]["acc8"] for _, r in rr])) for k in range(9)}
    # G1-G4 (original definitions)
    v2, r2, ex = pol["verifier_2"], pol["random_2"], pol["exhaustive"]
    g1a = paired_difference([np.array(pol["H1_alone"]["_W"])], [orc])
    g = {"G1": {"oracle_best_of_N_gain_over_H1": g1a, "hyp_win_shares": hyp_win, "n_hyp_win_ge_5pct": int(sum(w >= 0.05 for w in hyp_win)),
                "pass": bool(g1a["mean"] >= 0.15 and g1a["lo"] > 0 and sum(w >= 0.05 for w in hyp_win) >= 3)},
         "G2": {"median_spearman (original: all 8 candidates incl. no-update)": rk["verifier_mu"]["spearman_incl_no_update_median"],
                "regret_ratio_verifier2_over_random2": v2["regret_vs_oracle"] / r2["regret_vs_oracle"] if r2["regret_vs_oracle"] > 0 else None},
         "G3": {"share_of_exhaustive_gain (over no-update)": v2["total_gain_over_no_update"]["mean"] / ex["total_gain_over_no_update"]["mean"],
                "share_of_exhaustive_incremental_gain (over H1; added)": (v2["incremental_gain_over_H1"]["mean"] / ex["incremental_gain_over_H1"]["mean"]) if ex["incremental_gain_over_H1"]["mean"] > 0 else None,
                "verifier2_minus_random2": cmp["verifier_2_minus_random_2 (W reduction)"]},
         "G4": {"dacc8_lower_bound_verifier2": v2["dacc8_vs_no_update"]["lo"], "retention_lower_bound_verifier2": ret["verifier_2"]["lo"], "fallback_rate_verifier2": v2["fallback_rate"]}}
    g["G2"]["pass"] = bool(g["G2"]["median_spearman (original: all 8 candidates incl. no-update)"] >= 0.5 and g["G2"]["regret_ratio_verifier2_over_random2"] is not None and g["G2"]["regret_ratio_verifier2_over_random2"] <= 0.5)
    g["G3"]["pass"] = bool(g["G3"]["share_of_exhaustive_gain (over no-update)"] >= 0.8 and cmp["verifier_2_minus_random_2 (W reduction)"]["lo"] > 0)
    g["G4"]["pass"] = bool(g["G4"]["dacc8_lower_bound_verifier2"] >= -0.01 and g["G4"]["retention_lower_bound_verifier2"] >= -0.02)
    res["G_original"] = g
    # cost and break-even
    fl = prof["flops"]; F_loop = fl["query_loop_per_instance"]
    base = fl["support_pass_12"] + fl["h1_trunk"] + fl["decode_H1"] + fl["decode_6_hyp"]; chk = fl["check_4inst"] + fl["retprobe_16"]
    t = prof; t_base = t["t_support_pass_12"] + t["t_h1_trunk"] + t["t_decode_H1"] + t["t_decode_6_hyp"]; t_chk = t["t_check_4inst"] + t["t_retprobe_16"]
    adapt = {}
    for p in POL:
        if p == "oracle":
            continue
        nf, no = pol[p]["full_checks_per_episode"], pol[p]["one_instance_checks_per_episode"]
        if p == "no_update" or p == "C1_alone":
            f_, l_ = 0.0, 0.0
        elif p == "H1_alone":
            f_ = fl["support_pass_12"] + fl["h1_trunk"] + fl["decode_H1"]; l_ = t["t_support_pass_12"] + t["t_h1_trunk"] + t["t_decode_H1"]
        else:
            vv = p.startswith("verifier"); tt = p.startswith("taylor")
            f_ = base + nf * chk + no * fl["one_instance"]
            l_ = t_base + nf * t_chk + no * t["t_one_instance"] + ((t["t_verifier"] + t["t_cand_features_8"]) if vv else 0) + (t["t_taylor_8"] if tt else 0)
        adapt[p] = {"GFLOPs_per_episode": f_ / 1e9, "latency_s_per_episode": l_, "T_dep": pol[p]["T_dep_from_sel_half"]}
    train_flops = tr["steps"] * fl["wta_step"] + outc["n_done"] * fl["outcome_episode"]
    be = {"F_loop_GFLOPs_per_query_loop": F_loop / 1e9, "one_time_training_GFLOPs (WTA + outcomes; verifier CPU training excluded)": train_flops / 1e9,
          "one_time_training_GPU_s (ledger: train + outcomes)": None, "per_policy": {}}
    for p, a in adapt.items():
        row = {}
        for ref in ("no_update", "H1_alone", "C1_alone"):
            Tr, Tp = adapt[ref]["T_dep"], a["T_dep"]
            dC = (a["GFLOPs_per_episode"] - adapt[ref]["GFLOPs_per_episode"]) * 1e9
            if p == ref:
                continue
            if Tr is None or Tp is None:
                row[f"vs_{ref}"] = {"note": "a T_dep is undefined (target not reached)"}; continue
            dT = Tr - Tp
            if dT > 0:
                nq = max(dC, 0) / (dT * F_loop)
                row[f"vs_{ref}"] = {"dT": dT, "break_even_queries_per_episode": nq,
                                    "episodes_to_amortise_training_at_Q=64": (train_flops / (64 * dT * F_loop - dC) if 64 * dT * F_loop - dC > 0 else None) if p not in ("no_update", "H1_alone", "C1_alone") else None,
                                    "episodes_to_amortise_training_at_Q=1000": (train_flops / (1000 * dT * F_loop - dC) if 1000 * dT * F_loop - dC > 0 else None) if p not in ("no_update", "H1_alone", "C1_alone") else None}
            else:
                row[f"vs_{ref}"] = {"dT": dT, "break_even": "none: no depth saving" if dT == 0 else "none: deeper than reference", "extra_GFLOPs_per_episode": dC / 1e9}
        be["per_policy"][p] = {**a, **row}
    L = json.loads((OUT / "gpu_ledger.json").read_text())
    be["one_time_training_GPU_s (ledger: train + outcomes)"] = sum(r["wall_s"] for r in L["runs"] if r["name"] in ("task7sf:train", "task7sf:outcomes"))
    res["cost_and_break_even"] = be
    res["training"] = {k: tr[k] for k in ("steps", "status", "wall_s", "wins", "H1_unchanged", "n_steps_planned")}
    res["outcomes"] = {"n_done": outc["n_done"], "n_planned": outc["n_planned"]}
    wj("analysis.json", res)
    show = {p: (round(v["total_gain_over_no_update"]["mean"], 3), round(v["incremental_gain_over_H1"]["mean"], 3), v["T_dep_from_sel_half"], v["full_checks_per_episode"], v["picks"]) for p, v in res["policies"].items()}
    print(json.dumps(show, indent=0)); print(json.dumps(res["G_original"], indent=1, default=str)[:3000])


def stage_controls():
    """POST-HOC controls (defined after seeing analyze): is verifier-2's advantage a slot prior? All fitted on the
    TRAINING outcomes only; reported on the held-out validation half."""
    from srsi_meta.stats import paired_difference
    torch.set_num_threads(4); torch.manual_seed(0)
    R = [r for r in rj("outcomes.json")["rows"] if r["generator"] == "final"]; Hh = rj("eval.json")["hold"]
    prior = np.mean([[r["W_q"][0] - w for w in r["W_q"]] for r in R], 0)          # mean training-outcome I per slot
    order = [k for k in np.argsort(-prior) if k != 0]
    res = {"slot_prior_I_train": prior.tolist()}
    W = {"slot_prior_2": [], "best_single_hyp_by_training (no checks)": [], "verifier_noslot_2": [], "verifier_2_rerun": []}
    best_h = int(max(range(2, 8), key=lambda k: prior[k]))
    for r in Hh:
        meas = {k: r[k] for k in ("W_check", "c8_check", "c8_ret")}
        k = SP.choose(meas, order[:2], P["delta"]); W["slot_prior_2"].append(r["W_q"][k])
        W["best_single_hyp_by_training (no checks)"].append(r["W_q"][best_h])
    del W["verifier_2_rerun"]
    # verifier without slot identity (same data, same recipe)
    Rall = rj("outcomes.json")["rows"]; S, C, Y = tensors(Rall); C = C[..., :35]
    mu_c, sd_c = C.reshape(-1, 35).mean(0), C.reshape(-1, 35).std(0).clamp_min(1e-6); mu_s, sd_s = S.mean(0), S.std(0).clamp_min(1e-6)
    V = SP.Verifier(d_cand=35); opt = torch.optim.AdamW(V.parameters(), lr=2e-3, weight_decay=1e-4); n = len(S)
    idx = torch.randperm(n); n_tr = int(0.8 * n); tr, ho = idx[:n_tr], idx[n_tr:]; best = (float("inf"), None, -1)
    Sn, Cn = (S - mu_s) / sd_s, (C - mu_c) / sd_c
    for it in range(2000):
        b = tr[torch.randint(0, n_tr, (64,))]; mu, lv = V(Sn[b], Cn[b]); l, _ = SP.verifier_loss(mu, lv, Y[b])
        l = l + 0.5 * torch.nn.functional.cross_entropy(mu[..., 0], Y[b][..., 0].argmax(-1)); opt.zero_grad(); l.backward(); opt.step()
        if it % 50 == 0:
            with torch.no_grad():
                mh, lh = V(Sn[ho], Cn[ho]); lo, _ = SP.verifier_loss(mh, lh, Y[ho]); lo = lo + 0.5 * torch.nn.functional.cross_entropy(mh[..., 0], Y[ho][..., 0].argmax(-1))
            if float(lo) < best[0]:
                best = (float(lo), {k: v.clone() for k, v in V.state_dict().items()}, it)
    V.load_state_dict(best[1]); Sv, Cv, _ = tensors(Hh); Cv = Cv[..., :35]
    with torch.no_grad():
        mu, lv = V((Sv - mu_s) / sd_s, (Cv - mu_c) / sd_c)
    sd = (0.5 * lv).exp(); rho = []
    for e, r in enumerate(Hh):
        lcb = (mu[e, :, 0] - sd[e, :, 0]).tolist(); top = sorted(range(1, 8), key=lambda k: (-lcb[k], k))[:2]
        k = SP.choose({x: r[x] for x in ("W_check", "c8_check", "c8_ret")}, top, P["delta"]); W["verifier_noslot_2"].append(r["W_q"][k])
        I = [r["W_q"][0] - w for w in r["W_q"]]; rho.append(spearman(mu[e, 1:, 0].tolist(), I[1:]))
    A = rj("analysis.json"); WH1 = np.array([r["W_q"][1] for r in Hh]); Wv2 = np.array(A["policies"]["verifier_2"]["W_per_episode"])
    WC1 = np.array(A["policies"]["C1_alone"]["W_per_episode"])
    res["paired (W reduction)"] = {**{f"verifier_2_minus_{k}": paired_difference([np.array(v)], [Wv2]) for k, v in W.items() if v},
                                   **{f"{k}_minus_C1_alone": paired_difference([WC1], [np.array(v)]) for k, v in W.items() if v}}
    res["verifier_noslot_early_stop_it"] = best[2]; res["verifier_noslot_spearman_excl_no_update_median"] = float(np.median(rho))
    res["incremental_gain_over_H1"] = {k: float(np.mean(WH1 - np.array(v))) for k, v in W.items() if v}
    res["best_single_hyp_by_training"] = NAMES[best_h]
    res["_W"] = {k: v for k, v in W.items() if v}
    wj("controls.json", res); print(json.dumps({k: v for k, v in res.items() if k != "_W"}, indent=1))


def power():
    b = subprocess.run(["pmset", "-g", "batt"], capture_output=True, text=True).stdout
    return "AC Power" in b, b.strip().splitlines()[0] if b.strip() else ""


if __name__ == "__main__":
    OUT.mkdir(exist_ok=True); stage = sys.argv[1]
    cpu_stages = {"tests": stage_tests, "verifier": stage_verifier, "analyze": stage_analyze, "controls": stage_controls}
    gpu_stages = {"profile": stage_profile, "train": stage_train, "eval": stage_eval, "outcomes": stage_outcomes}
    if stage in cpu_stages:
        with CPUBudget(OUT / "cpu_ledger.json", CPU_CAP, f"task7sf:{stage}"):
            cpu_stages[stage]()
    else:
        ac, line = power()
        if not ac:
            raise SystemExit(f"STOP: AC power required ({line})")
        with open(OUT / "power_log.jsonl", "a") as f:
            f.write(json.dumps({"time": time.strftime("%Y-%m-%dT%H:%M:%S"), "stage": stage, "power": line}) + "\n")
        with GPUBudget(OUT / "gpu_ledger.json", GPU_CAP, f"task7sf:{stage}"):
            gpu_stages[stage]()
