"""Phase 12 LW follow-up E: Gate 0 (conditional suppression rule) and alpha headroom. EXPLORATORY, evaluation only
(research/rsi_phase12_gate_plan.md). No training, no architecture change; the registered verdict is unchanged.

  tune SEED          split a (schedules 0-4): standardisation from the network trajectory, 36 + 6 CondSupp configurations
                     -> gate/a/tune_s{seed}.json
  ceval SPLIT SEED   b or c1: the selected CondSupp rule, GP R* and own curves, per-write lambda -> gate/{split}/cond_s{seed}.pt
  alpha SPLIT SEED   b or c1: AlphaWriter alpha in {0, 0.5, 1.5, 2}, GP R* and own curves -> gate/{split}/alpha_s{seed}.pt
"""
import itertools
import json
import os
import sys
import time

import torch
import torch.nn as nn

import p12_lw as L
import p12_lwx as X
import p12_lwx2 as X2
import p12_s0 as S
import p12_s0e as E
import p12_supp as P
import p10_geom as G

D, PROBES, ENVS, CLS, SEEDS = L.D, L.PROBES, L.ENVS, L.CLS, L.SEEDS
GR = f"{L.RL}/gate"
ALPHAS = (0.0, 0.5, 1.5, 2.0)
GRID = list(itertools.product((-1.5, -0.7, 0.0, 0.7), (-1.5, 0.0, 1.5), (-1.5, 0.0, 1.5)))


def feats(Mcur, Gnet):
    lm, V = torch.linalg.eigh(E.sym(Mcur))
    u = V[..., -1]
    r21 = (lm[..., -2].clamp(min=0) / lm[..., -1].clamp(min=1e-12))
    rho = P.quad(P.trnorm(Gnet), u)
    return u, torch.log(r21 + 1e-6), P.logit(rho), lm[..., -1] > 1e-9


class CondSupp(nn.Module):
    def __init__(self, a, b, c, st):
        super().__init__()
        self.a, self.b, self.c, self.st = float(a), float(b), float(c), st
        self.lams = []

    def forward(self, xs, ys, g, Mcur, Gnet):
        u, x1, x2, ok = feats(Mcur, Gnet)
        z = self.a + self.b * (x1 - self.st[0]) / self.st[1] + self.c * (x2 - self.st[2]) / self.st[3]
        lam = -0.5 + 1.5 * torch.sigmoid(z)
        A = torch.eye(D) - lam[..., None, None] * u[..., :, None] * u[..., None, :]
        Gs = A @ Gnet @ A.mT
        ok = ok & (Gs.flatten(-2).norm(dim=-1) > 1e-12)
        self.lams.append(torch.where(ok, lam, torch.zeros_like(lam)))
        return torch.where(ok[:, None, None], G.unitF(Gs), Gnet)


class AlphaWriter(nn.Module):
    """The trained direction writer with its residual scaled by alpha (forward as p12_lw.DirWriter)."""
    def __init__(self, inner, alpha):
        super().__init__()
        self.w, self.alpha = inner, float(alpha)

    def forward(self, x, y, g, Mcur, Gnet):
        w = self.w
        B, n, _ = x.shape
        gh = g / g.square().sum(-1).mean(1).sqrt().clamp(min=1e-9)[:, None, None]
        Mh = L.unit_or_zero(Mcur)
        yb, sd = y.mean(1, keepdim=True), y.std(1, keepdim=True)
        yc = (y - yb) / (sd + 1e-3)
        b = (yc[..., None] * x).mean(1)
        gb = gh.mean(1)
        bx = lambda v: v[:, None].expand(B, n, D)
        bM = (b[:, None] @ Mh)[:, 0]
        V = torch.stack([x, gh, x @ Mh, gh @ Mh, bx(b), bx(bM), bx(gb)], 2)
        gram = (V @ V.mT)[..., w.iu[0], w.iu[1]]
        inv = torch.cat([gram, yc[..., None], sd.expand(B, n)[..., None]], -1)
        ctx = inv.mean(1, keepdim=True).expand_as(inv)
        c = w.mlp(torch.cat([inv, ctx], -1))
        gp = gh + self.alpha * (c[..., None] * V).sum(2)
        return G.unitF(gp.mT @ gp)


def half(s):
    keep = s["sched"] < 5
    N = len(s["sched"])
    return {k: (v[keep] if torch.is_tensor(v) and v.dim() >= 1 and len(v) == N else v) for k, v in s.items()}


def score(seed, writer_fn, eps, streams):
    per = []
    for (env, cls), s in streams.items():
        Ms, _ = L.traj(L.load_lw(seed, writer_fn()), s, "w")
        per.append(S.probe_e(s, Ms, E.readout_fn(L.RSTAR, eps))[..., 0].mean())
    return torch.stack(per).mean().item()


def run_tune(seed):
    out = f"{GR}/a/tune_s{seed}.json"
    if os.path.exists(out):
        return
    torch.set_num_threads(1)
    t0 = time.process_time()
    eps = L.load_lw(seed).log_eps.exp().item()
    streams = {(e, c): half(L.eval_streams(c, "a", e)) for e in ENVS for c in CLS}
    x1s, x2s = [], []                                                                # standardisation from the network trajectory
    for s in streams.values():
        cap = X2.Capture(X2.NetWriter())
        L.traj(L.load_lw(seed, cap), s, "w")
        for Mc, Gn, _ in cap.log:
            _, x1, x2, ok = feats(Mc, Gn)
            x1s.append(x1[ok]), x2s.append(x2[ok])
    x1s, x2s = torch.cat(x1s), torch.cat(x2s)
    st = [x1s.mean().item(), x1s.std().item(), x2s.mean().item(), x2s.std().item()]
    sc = {}
    for cfg in GRID:
        sc[cfg] = score(seed, lambda: CondSupp(*cfg, st), eps, streams)
        print(time.strftime("%H:%M"), "tune", seed, cfg, f"{sc[cfg]:.5f}", flush=True)
    simp = lambda cfg: (sum(v != 0 for v in cfg[1:]), abs(cfg[0]), cfg)
    best1 = min(sc, key=lambda k: (round(sc[k], 5), simp(k)))
    for i in range(3):
        for dlt in (-0.75, 0.75):
            cfg = tuple(round(v + (dlt if j == i else 0.0), 2) for j, v in enumerate(best1))
            if cfg not in sc:
                sc[cfg] = score(seed, lambda: CondSupp(*cfg, st), eps, streams)
                print(time.strftime("%H:%M"), "tune2", seed, cfg, f"{sc[cfg]:.5f}", flush=True)
    best = min(sc, key=lambda k: (round(sc[k], 5), simp(k)))
    net = score(seed, X2.NetWriter, eps, streams)
    dirw = score(seed, lambda: P.writer_for(seed, "dir"), eps, streams)
    res = dict(seed=seed, std=st, scores={str(k): v for k, v in sc.items()}, best1=best1, best=best, net_half=net, dir_half=dirw,
               cpu_s=time.process_time() - t0, exploratory=True)
    json.dump(res, open(out, "w"), indent=1)
    print(time.strftime("%H:%M"), "tune", seed, "best", best, f"{sc[best]:.5f} net {net:.5f} dir {dirw:.5f} {res['cpu_s']:.0f} cpu-s", flush=True)


def mech_file(split, seed):
    return torch.load(f"{P.SR}/{split}/mech_s{seed}.pt", weights_only=True)


def run_ceval(split, seed):
    out = f"{GR}/{split}/cond_s{seed}.pt"
    if os.path.exists(out):
        return
    if split == "c1":
        L.register_conf()
    torch.set_num_threads(1)
    t0 = time.process_time()
    tn = json.load(open(f"{GR}/a/tune_s{seed}.json"))
    m = X.load_net_plain(seed)
    eps = m.log_eps.exp().item()
    mf = mech_file(split, seed)
    res = {"meta": dict(split=split, seed=seed, cfg=tn["best"], std=tn["std"], exploratory=True)}
    chk = 0.0
    for env in ENVS:
        for cls in CLS:
            s = S.streamsx(cls, split, env)
            tag = f"{env}/{cls}"
            if env == ENVS[0] and cls == CLS[0]:                                     # pairing check against follow-up D
                Ms, _ = L.traj(L.load_lw(seed, X2.NetWriter()), s, "w")
                chk = (X.gp_curve(s, Ms, eps) - mf[f"gp|net/{tag}"]).abs().max().item()
            wr = CondSupp(*tn["best"], tn["std"])
            cap = X2.Capture(wr)
            Ms, _ = L.traj(L.load_lw(seed, cap), s, "w")
            res[f"gp|cond/{tag}"], res[f"own|cond/{tag}"] = X.gp_curve(s, Ms, eps), X.own_fresh(m, s, Ms)
            res[f"lam/{tag}"] = torch.stack(wr.lams, 1)                               # [N, 72]
            Mc = torch.stack([x[0] for x in cap.log], 1)
            u1 = torch.linalg.eigh(E.sym(Mc))[1][..., -1]
            res[f"m/{tag}"] = 1 - (s["Ut"][:, :72].mT @ u1[..., None])[..., 0].square().sum(-1)
            for a in ("net", "dir", "supp_t"):
                for lr in ("gp", "own"):
                    res[f"{lr}|{a}/{tag}"] = mf[f"{lr}|{a}/{tag}"]
            for k in ("keff", "r", "sched"):
                res[f"{k}/{tag}"] = mf[f"{k}/{tag}"]
            print(time.strftime("%H:%M"), "ceval", split, seed, tag, f"{time.process_time() - t0:.0f} cpu-s", flush=True)
    res["meta"]["pair_check"] = chk
    assert chk < 1e-5, chk
    res["meta"]["cpu_s"] = time.process_time() - t0
    E.save(res, out)
    print(time.strftime("%H:%M"), "ceval", split, seed, f"{res['meta']['cpu_s']:.0f} cpu-s check {chk:.1e}", flush=True)


def run_alpha(split, seed):
    out = f"{GR}/{split}/alpha_s{seed}.pt"
    if os.path.exists(out):
        return
    if split == "c1":
        L.register_conf()
    torch.set_num_threads(1)
    t0 = time.process_time()
    m = X.load_net_plain(seed)
    eps = m.log_eps.exp().item()
    mf = mech_file(split, seed)
    inner = P.writer_for(seed, "dir")
    res = {"meta": dict(split=split, seed=seed, alphas=(0.0, 0.5, 1.0, 1.5, 2.0), exploratory=True)}
    chk = 0.0
    for env in ENVS:
        for cls in CLS:
            s = S.streamsx(cls, split, env)
            tag = f"{env}/{cls}"
            if env == ENVS[0] and cls == CLS[0]:                                     # alpha = 1 must be the trained writer
                Ms, _ = L.traj(L.load_lw(seed, AlphaWriter(inner, 1.0)), s, "w")
                chk = (X.gp_curve(s, Ms, eps) - mf[f"gp|dir/{tag}"]).abs().max().item()
            for al in ALPHAS:
                Ms, _ = L.traj(L.load_lw(seed, AlphaWriter(inner, al)), s, "w")
                res[f"gp|a{al}/{tag}"], res[f"own|a{al}/{tag}"] = X.gp_curve(s, Ms, eps), X.own_fresh(m, s, Ms)
            for lr in ("gp", "own"):
                res[f"{lr}|a1.0/{tag}"] = mf[f"{lr}|dir/{tag}"]
                res[f"{lr}|net/{tag}"] = mf[f"{lr}|net/{tag}"]
            pi = torch.tensor(PROBES)
            res[f"since/{tag}"], res[f"wid/{tag}"] = s["k"][:, pi], s["wid"][:, pi]
            for k in ("keff", "r", "sched"):
                res[f"{k}/{tag}"] = mf[f"{k}/{tag}"]
            print(time.strftime("%H:%M"), "alpha", split, seed, tag, f"{time.process_time() - t0:.0f} cpu-s", flush=True)
    res["meta"]["a1_check"] = chk
    assert chk < 1e-5, chk
    res["meta"]["cpu_s"] = time.process_time() - t0
    E.save(res, out)
    print(time.strftime("%H:%M"), "alpha", split, seed, f"{res['meta']['cpu_s']:.0f} cpu-s check {chk:.1e}", flush=True)


if __name__ == "__main__":
    for d in ("a", "b", "c1"):
        os.makedirs(f"{GR}/{d}", exist_ok=True)
    cmd = sys.argv[1]
    if cmd == "tune":
        run_tune(int(sys.argv[2]))
    elif cmd == "ceval":
        run_ceval(sys.argv[2], int(sys.argv[3]))
    elif cmd == "alpha":
        run_alpha(sys.argv[2], int(sys.argv[3]))
    else:
        raise SystemExit(__doc__)
