"""Phase 13 reachability check (research/rsi_phase13_reach_plan.md; evaluation only). Run with RSI_D=16.

  profile        time one stratum of every write
  run SEED       split a: net (identity map), dir@sel, gp5, gp5M, gp40M, t5 trajectories + poolnet; write cosines to t5
  report         -> results/rsi/p13/reach/report.txt
"""
import json
import os
import sys
import time

import torch
import torch.nn as nn

import p12_lw as L
import p12_lw_analyse as A
import p12_lwx_analyse as XA
import p12_s0 as S
import p12_supp as P
import p13_head as HD

D, ENVS, CLS, SEEDS = L.D, L.ENVS, L.CLS, L.SEEDS
ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "../../results/rsi/p13/reach"))
SPLIT = "a"
ARMS = ("net", "dir", "gp5", "gp5M", "gp40M", "t5")


class GPWriter(nn.Module):
    """Causal: AGOP of GP posterior-mean gradients (p10_geom.gp_grad) at the task's examples; input map identity or from Q(Macc)."""
    def __init__(self, n, use_M, sx):
        super().__init__()
        self.n, self.use_M, self.sx, self.m = n, use_M, sx, None

    def forward(self, xs, ys, g, Mcur, Gnet):
        if self.n == 5:
            x, y = xs, ys
        else:
            j = self.m.j
            x, y = self.sx["xm"][:, j, :self.n], self.sx["ym"][:, j, :self.n]
        Amap = None
        if self.use_M:
            Q = self.m.Qof(Mcur)
            Amap = Q / torch.linalg.eigvalsh(Q)[:, -1].clamp(min=1e-12)[:, None, None]
        gg = L.G.gp_grad(x, y, Amap)
        return L.G.unitF(gg.mT @ gg)


class CosRec(nn.Module):
    """Wraps a writer: records its write per task and the cosine to the true-gradient write t5 of the same task."""
    def __init__(self, inner, sx):
        super().__init__()
        self.inner, self.sx, self.m, self.cos, self.W = inner, sx, None, [], []

    def forward(self, xs, ys, g, Mcur, Gnet):
        Gw = self.inner(xs, ys, g, Mcur, Gnet)
        gt = self.sx["go"][:, self.m.j, :5]
        Gt = L.G.unitF(gt.mT @ gt)
        self.cos.append(((Gw * Gt).sum((-2, -1)) / (Gw.flatten(1).norm(dim=1) * Gt.flatten(1).norm(dim=1)).clamp(min=1e-12)).mean().item())
        self.W.append(Gw.detach())
        return Gw


def inner_for(arm, seed, sx):
    if arm == "net":
        return P.SuppWriter(0.0)
    if arm == "dir":
        return L.load_writer(seed, "dir", HD.dir_step(seed))
    if arm == "t5":
        return HD.PrivWriter("t5", sx)
    return GPWriter(40 if arm == "gp40M" else 5, arm != "gp5", sx)


def run_arm(seed, arm, s, sx):
    inner = inner_for(arm, seed, sx)
    w = CosRec(inner, sx)
    m = L.load_lw(seed, w)
    w.m = m
    if hasattr(inner, "m"):
        inner.m = m
    Ms, _ = L.traj(m, s, "w")
    return HD.rstar(s, Ms), sum(w.cos) / len(w.cos), torch.stack(w.W, 1)


def run(seed):
    out = f"{ROOT}/s{seed}.pt"
    if os.path.exists(out):
        return
    torch.set_num_threads(1)
    t0 = time.process_time()
    net_st = HD.stored(SPLIT, seed, "net")
    res = {"meta": dict(seed=seed, D=D, split=SPLIT, dir_step=HD.dir_step(seed))}
    dsum, dn = 0.0, 0
    for env in ENVS:
        for cls in CLS:
            s = L.eval_streams(cls, SPLIT, env)
            sx = S.streamsx(cls, SPLIT, env)
            HD.check_pairing(s, sx)
            for arm in ARMS:
                e, c, Wt = run_arm(seed, arm, s, sx)
                res[f"{arm}/{env}/{cls}"], res[f"cos/{arm}/{env}/{cls}"] = e, c
                if arm == "net":
                    dd = (e - net_st[f"{L.RSTAR}/{env}/{cls}"]).abs()
                    dsum, dn = dsum + dd.sum().item(), dn + dd.numel()
                    res[f"poolnet/{env}/{cls}"] = HD.rstar(s, S.oracle_mean(s, Wt))
            res[f"sched/{env}/{cls}"] = s["sched"]
        print(time.strftime("%H:%M"), "reach", seed, env, f"{time.process_time() - t0:.0f} cpu-s", flush=True)
    res["meta"]["native_mean_abs"] = dsum / dn
    if dsum / dn > 1e-5:
        raise SystemExit(f"identity-map check FAILED: mean |e - stored net| = {dsum / dn:.2e}")
    res["meta"]["cpu_s"] = time.process_time() - t0
    HD.save(res, out)


def profile():
    torch.set_num_threads(1)
    s = L.eval_streams("quad", SPLIT, "stationary")
    t = time.process_time()
    sx = S.streamsx("quad", SPLIT, "stationary")
    HD.check_pairing(s, sx)
    print(f"streamsx {time.process_time() - t:.1f} cpu-s", flush=True)
    for arm in ARMS:
        t = time.process_time()
        e, c, _ = run_arm(0, arm, s, sx)
        print(f"{arm}: {time.process_time() - t:.1f} cpu-s, e(1-10) {e[..., 0].mean().item():.4f}, cos to t5 {c:.3f}", flush=True)


def report():
    lines = []
    def say(*a):
        s_ = " ".join(str(x) for x in a)
        print(s_, flush=True)
        lines.append(s_)
    say(f"PHASE 13 REACHABILITY (D = {D}, split {SPLIT}, e(1-10), GP R* readout, same network / schedule / readout)")
    for sd in SEEDS:
        r = torch.load(f"{ROOT}/s{sd}.pt", weights_only=True)
        d = {}
        for e in ENVS:
            for c in CLS:
                d[f"sched/{e}/{c}"] = r[f"sched/{e}/{c}"]
                for k in ARMS + ("poolnet",):
                    d[f"{k}/{e}/{c}"] = r[f"{k}/{e}/{c}"][..., 0]
        lv = {k: XA.con(d, k + "/{env}/{cls}", raw=True)[0] for k in ARMS + ("poolnet",)}
        h = XA.con(d, "net/{env}/{cls}", "t5/{env}/{cls}", raw=True)
        say(f"\n  seed {sd} (dir@{r['meta']['dir_step']}; identity map vs stored net mean |delta| {r['meta']['native_mean_abs']:.1e})")
        say("    levels: " + " ".join(f"{k} {v:.4f}" for k, v in lv.items()))
        say(f"    H_priv5 (a) = net - t5 {A.f3(h)}")
        for k in ("dir", "gp5", "gp5M", "gp40M", "poolnet"):
            c = XA.con(d, "net/{env}/{cls}", k + "/{env}/{cls}", raw=True)
            say(f"    net - {k:<7}: {A.f3(c)}   rho = {c[0] / h[0]:+.3f}")
        cos = {k: sum(r[f"cos/{k}/{e}/{c}"] for e in ENVS for c in CLS) / (len(ENVS) * len(CLS)) for k in ARMS}
        say("    write cosine to t5: " + " ".join(f"{k} {v:.3f}" for k, v in cos.items()))
    os.makedirs(ROOT, exist_ok=True)
    open(f"{ROOT}/report.txt", "w").write("\n".join(lines) + "\n")


if __name__ == "__main__":
    cmd = sys.argv[1]
    if cmd == "profile":
        profile()
    elif cmd == "run":
        run(int(sys.argv[2]))
    elif cmd == "report":
        report()
    else:
        raise SystemExit(__doc__)
