"""Phase 10 geometries (research/rsi_phase10_plan.md section 3). Every geometry is a PSD D x D matrix M per stream, built only from the
48 x 5 history examples (stream order, task boundaries) -- the network arms through the network's own lifetime write, the conventional
arms by conventional estimators. The downstream map and GP are in p10_down.py.

Usage:
  RSI_OUT=<p4 dir> .venv/bin/python p10_geom.py net SEED SET OUT.pt     network arms for one seed on one world set
  RSI_OUT=<p4 dir> .venv/bin/python p10_geom.py conv SET OUT.pt         conventional arms on one world set
  (SET: dev | test | var | trainworld | gen:<level>; test-time choices are read from results/rsi/p10/tuned.json)
"""
import json
import math
import os
import resource
import sys
import time

import torch

import p6_cross as C
import p6_refs as RF
import p6_tasks as W
import p7_model as Q7
import p8b_eval as E
import p10_worlds as WS

R10 = os.path.normpath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "../../results/rsi/p10"))
R7 = os.path.normpath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "../../results/rsi/p7"))
E2 = math.exp(2.0)
EPS_H_GRID = (0.03, 0.1, 0.3, 1.0, 3.0)                     # plus e^2 (A4a) and the learned value (A1)
B3_GRID = [(e, s) for e in (0.03, 0.1, 0.3, 1.0, 3.0, E2) for s in (0.5, 1.0)]
B4_GRID = [(sp, c) for sp in ("plain", "split") for c in (0.0, 0.25, 1.0, 4.0, math.inf)]
B5_GRID = [(md, rk) for md in ("s", "o", "b") for rk in ("full", "r2")]


# ------------------------------------------------------------------------------------------------ helpers
def matpow(M, s):
    ev, V = torch.linalg.eigh(0.5 * (M + M.mT))
    return V @ torch.diag_embed(ev.clamp(min=0) ** s) @ V.mT


def Qeps(M, eps):
    nrm = M.flatten(1).norm(dim=1)[:, None, None]
    return (M + eps * torch.eye(M.shape[-1])) / (nrm + eps)


def unitF(G):
    return G / G.flatten(-2).norm(dim=-1).clamp(min=1e-12)[..., None, None]


# ------------------------------------------------------------------------------------------------ network arms
def weights(seed):
    tr = f"{R7}/pilot/Q7_0/step_005000.pt" if seed == 0 else f"{R7}/rep/Q7_{seed}/step_005000.pt"
    ini = f"{R7}/init/Q7init.pt" if seed == 0 else f"{R7}/rep/init/Q7init_{seed}.pt"
    return torch.load(tr, weights_only=True), torch.load(ini, weights_only=True)


def transplant(tr, ini, P, R, Eps):
    """Prediction mechanism from tr if P else ini; rate network (q_net.*) from tr if R else ini; log_eps from tr if Eps else ini."""
    out = {k: (tr if P else ini)[k].clone() for k in tr}
    for k in tr:
        if k.startswith("q_net."):
            out[k] = (tr if R else ini)[k].clone()
    out["log_eps"] = (tr if Eps else ini)["log_eps"].clone()
    return out


def random_backbone(ini, seed):
    torch.manual_seed(7000 + seed)
    rb = Q7.MultiQ("Q7", None).state_dict()
    out = {k: v.clone() for k, v in ini.items()}
    for k in rb:
        if k.startswith("bb.") or k in ("L0", "log_lam"):
            out[k] = rb[k].clone()
    return out


def net_variants(seed, names, eps_star=None):
    """name -> (state_dict, reset_every_task)."""
    tr, ini = weights(seed)
    V = {}
    for nm in names:
        if nm == "A1":
            V[nm] = (tr, False)
        elif nm == "A2":
            V[nm] = (ini, False)
        elif nm == "A3a":
            V[nm] = (transplant(tr, ini, 1, 0, 1), False)
        elif nm == "A4a":
            V[nm] = (transplant(tr, ini, 1, 1, 0), False)
        elif nm.startswith("A4a@"):
            sd = {k: v.clone() for k, v in tr.items()}
            sd["log_eps"] = torch.tensor(math.log(float(nm[4:])))
            V[nm] = (sd, False)
        elif nm == "A4a*":
            sd = {k: v.clone() for k, v in tr.items()}
            sd["log_eps"] = torch.tensor(math.log(eps_star))
            V[nm] = (sd, False)
        elif nm.startswith("A5:"):                                  # A5:PRE with each of P, R, E in {T, I}
            P, R, Eps = (c == "T" for c in nm[3:6])
            V[nm] = (transplant(tr, ini, P, R, Eps), False)
        elif nm == "A6":
            V[nm] = (random_backbone(ini, seed), False)
        elif nm == "A7":
            V[nm] = (tr, True)
        else:
            raise ValueError(nm)
    return V


@torch.no_grad()
def net_macc(m, t, use, yk="yp_same", reset_every=False):
    Bt, P = len(t["xn"]), t["xp"].shape[1]
    tt = dict(t)
    mk = E.as_tensor_marks(t, Bt)
    width = max(E.NPOS, P + W.NMAX + 1)
    if mk.shape[1] < width:
        mk = torch.cat([mk, torch.zeros(Bt, width - mk.shape[1])], 1)
    tt["marks"] = mk
    R = torch.zeros(Bt, width, dtype=torch.bool)
    if reset_every:
        R[:, 1:P] = True
    old = W.PMAX
    W.PMAX = P
    try:
        st = E.history(m, tt, yk, use, R)
    finally:
        W.PMAX = old
    return C.flush(m, st)["Macc"]


# ------------------------------------------------------------------------------------------------ conventional arms
def gp_grad(X, y, A=None):
    """Gradient (w.r.t. x) of the evidence-weighted mixture GP posterior mean at the task's own inputs. X [B, n, D], y [B, n];
    A [B, D, D] symmetric input map z = x A (None = identity)."""
    Z = X if A is None else X @ A
    n = X.shape[1]
    gs, lv = [], []
    for ell in RF.ELLS:
        Kxx = RF.kern(Z, Z, ell)
        L = torch.linalg.cholesky(Kxx + RF.NOISE ** 2 * torch.eye(n))
        al = torch.cholesky_solve(y[..., None], L)[..., 0]
        lv.append(-0.5 * (y * al).sum(1) - torch.log(torch.diagonal(L, dim1=1, dim2=2)).sum(1))
        k = Kxx * al[:, None, :]
        gs.append(((Z[:, None, :, :] - Z[:, :, None, :]) * k[..., None]).sum(2) / ell ** 2)
    w = torch.softmax(torch.stack(lv, 1), 1)
    gz = (w[:, :, None, None] * torch.stack(gs, 1)).sum(1)
    return gz if A is None else gz @ A.mT


def B1(xp, yp):
    return RF.task_agop(xp, yp).sum(1)


def B2(xp, yp, ev=True):
    Bt, P, n, D = xp.shape
    if ev:
        g = gp_grad(xp.reshape(Bt * P, n, D), yp.reshape(Bt * P, n))
        G = (g.mT @ g).reshape(Bt, P, D, D)
    else:
        G = RF.task_agop(xp, yp)
    return unitF(G).mean(1)


def B3(xp, yp, eps_h, s_h):
    Bt, P, n, D = xp.shape
    Q, Macc = torch.eye(D).expand(Bt, D, D).clone(), torch.zeros(Bt, D, D)
    for t in range(P):
        A = Q / torch.linalg.eigvalsh(Q)[:, -1].clamp(min=1e-12)[:, None, None]
        g = gp_grad(xp[:, t], yp[:, t], A)
        Macc = Macc + (unitF(g.mT @ g) - Macc) / (t + 1)
        Q = Qeps(matpow(Macc, s_h), eps_h)
    return Macc


def B4(xp, yp, split, c):
    D = xp.shape[-1]
    I = torch.eye(D)
    beta = lambda x, y: (y[..., None] * x).mean(-2)                                   # [B, P, D]
    S = lambda x, y: (y[..., None, None] * (x[..., :, None] * x[..., None, :] - I)).mean(-3)   # [B, P, D, D]
    sym = lambda X: 0.5 * (X + X.mT)
    if split == "split":
        h = xp.shape[2] // 2
        xa, ya, xb, yb = xp[:, :, :h], yp[:, :, :h], xp[:, :, h:], yp[:, :, h:]
        b_a, b_b, S_a, S_b = beta(xa, ya), beta(xb, yb), S(xa, ya), S(xb, yb)
        A1 = sym((b_a[..., :, None] * b_b[..., None, :]).sum(1))
        A2 = sym((S_a @ S_b).sum(1))
    else:
        b, Sm = beta(xp, yp), S(xp, yp)
        A1 = (b[..., :, None] * b[..., None, :]).sum(1)
        A2 = (Sm @ Sm).sum(1)
    if c == math.inf:
        M = unitF(A2)
    else:
        M = unitF(A1) + c * unitF(A2)
    return matpow(M, 1.0)                                                             # PSD projection


def _nll(Lm, X, y):
    Z = X @ Lm.mT[:, None]
    d2 = (Z[..., :, None, :] - Z[..., None, :, :]).square().sum(-1)
    n = X.shape[-2]
    K = RF.AMP * torch.exp(-0.5 * d2) + RF.NOISE ** 2 * torch.eye(n)
    L = torch.linalg.cholesky(K)
    al = torch.cholesky_solve(y[..., None], L)[..., 0]
    return 0.5 * (y * al).sum(-1) + torch.log(torch.diagonal(L, dim1=-2, dim2=-1)).sum(-1)   # [B, T]


def _init_L(Bt, D, rank, ell0):
    if rank == "full":
        return (torch.eye(D) / ell0).expand(Bt, D, D).clone()
    g = torch.Generator().manual_seed(1234)
    Qr, _ = torch.linalg.qr(torch.randn(Bt, D, 2, generator=g))
    return Qr.mT / ell0


def B5(xp, yp, mode, rank, steps=20, lr=0.05, bsteps=300):
    Bt, P, n, D = xp.shape
    with torch.enable_grad():
        if mode in ("s", "o"):
            Lm = _init_L(Bt, D, rank, 1.2).requires_grad_(True)
            opt = torch.optim.Adam([Lm], lr=lr)
            for t in range(P):
                for _ in range(steps):
                    sl = slice(t, t + 1) if mode == "s" else slice(0, t + 1)
                    loss = _nll(Lm, xp[:, sl], yp[:, sl]).mean(1).sum()
                    opt.zero_grad()
                    loss.backward()
                    opt.step()
            Lf = Lm.detach()
        else:
            best, obj = None, None
            for ell0 in (0.8, 1.2, 2.0):
                Lm = _init_L(Bt, D, rank, ell0).requires_grad_(True)
                opt = torch.optim.Adam([Lm], lr=lr)
                for _ in range(bsteps):
                    loss = _nll(Lm, xp, yp).mean(1).sum()
                    opt.zero_grad()
                    loss.backward()
                    opt.step()
                with torch.no_grad():
                    f = _nll(Lm, xp, yp).mean(1)
                if best is None:
                    best, obj = Lm.detach().clone(), f
                else:
                    better = f < obj
                    best = torch.where(better[:, None, None], Lm.detach(), best)
                    obj = torch.where(better, f, obj)
            Lf = best
    return matpow(Lf.mT @ Lf, 0.5)


CONV = {"B1": lambda xp, yp: B1(xp, yp), "B2:ev": lambda xp, yp: B2(xp, yp, True), "B2:fix": lambda xp, yp: B2(xp, yp, False)}
for _e, _s in B3_GRID:
    CONV[f"B3:{_e:g},{_s:g}"] = (lambda e, s: lambda xp, yp: B3(xp, yp, e, s))(_e, _s)
for _sp, _c in B4_GRID:
    CONV[f"B4:{_sp},{_c:g}"] = (lambda sp, c: lambda xp, yp: B4(xp, yp, sp, c))(_sp, _c)
for _md, _rk in B5_GRID:
    CONV[f"B5{_md}:{_rk}"] = (lambda md, rk: lambda xp, yp: B5(xp, yp, md, rk))(_md, _rk)
ONE_PASS = ("B1", "B2", "B3", "B3m", "B4", "B5s")


# ------------------------------------------------------------------------------------------------ jobs
def tuned():
    return json.load(open(f"{R10}/tuned.json"))


def net_names(set_name, seed):
    if set_name == "dev":
        return (["A1", "A2", "A3a", "A4a"] + [f"A4a@{v:g}" for v in EPS_H_GRID]
                + ["A5:ITT", "A5:IIT", "A5:ITI", "A5:TII", "A6", "A7"]), None
    eps_star = tuned()["eps_h_star"][str(seed)]
    if set_name == "test":
        return ["A1", "A2", "A3a", "A4a", "A4a*", "A5:ITT", "A5:IIT", "A5:ITI", "A5:TII", "A6", "A7"], eps_star
    if set_name == "bridge":
        return ["A1", "A2"], eps_star
    return ["A1", "A2", "A3a", "A4a", "A4a*"], eps_star


def conv_names(set_name):
    if set_name == "dev":
        return list(CONV)
    if set_name == "trainworld":
        return [k for k in CONV if k.startswith("B3:")]
    tj = tuned()
    names = [tj["config"][f] for f in ("B1", "B2", "B3", "B3m", "B4", "B5s", "B5o")]
    lev = set_name[4:] if set_name.startswith("gen:") else None
    if lev is None or lev.startswith(("r=", "noise=")) or lev == "targets=new":
        names.append(tj["config"]["B5b"])
    return list(dict.fromkeys(names))


def run(kind, seed, set_name, out):
    tag, var, use, classes, kw, r = WS.world_set(set_name)
    N = WS.n_of(set_name)
    res = {"meta": dict(kind=kind, seed=seed, set=set_name, tag=tag, N=N, use=use, classes=list(classes))}
    with WS.setting(**kw):
        if kind == "net":
            names, eps_star = net_names(set_name, seed)
            V = net_variants(seed, names, eps_star)
            res["meta"]["eps_star"] = eps_star
            models = {}
            for nm, (sd, _) in V.items():
                m = Q7.build(f"p7-Q7-{seed}").eval()
                m.load_state_dict(sd)
                models[nm] = m
        else:
            names = conv_names(set_name)
        for cls in classes:
            full = WS.streams_for(set_name, cls)
            for i in range(0, N, C.CH):
                t = {k: (v[i:i + C.CH] if torch.is_tensor(v) else v) for k, v in full.items()}
                hists = [("yp_same", "")] + ([("yp_diff", "@diff")] if set_name == "test" else [])
                for yk, suf in hists:
                    if kind == "net":
                        todo = names if suf == "" else ["A1", "A2"]
                        for nm in todo:
                            t0 = time.process_time()
                            M = net_macc(models[nm], t, use, yk, V[nm][1])
                            res.setdefault(f"time/{nm}{suf}/{cls}", 0.0)
                            res[f"time/{nm}{suf}/{cls}"] += time.process_time() - t0
                            res.setdefault(f"{nm}{suf}/{cls}", []).append(M)
                    else:
                        for nm in names:
                            t0 = time.process_time()
                            M = CONV[nm](t["xp"], t[yk])
                            res.setdefault(f"time/{nm}{suf}/{cls}", 0.0)
                            res[f"time/{nm}{suf}/{cls}"] += time.process_time() - t0
                            res.setdefault(f"{nm}{suf}/{cls}", []).append(M.detach())
            print(set_name, kind, seed, cls, flush=True)
    for k in list(res):
        if isinstance(res[k], list):
            res[k] = torch.cat(res[k])
    res["meta"]["max_rss_mb"] = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 2 ** 20
    os.makedirs(os.path.dirname(os.path.abspath(out)), exist_ok=True)
    torch.save(res, out + ".tmp")
    os.replace(out + ".tmp", out)


if __name__ == "__main__":
    torch.set_num_threads(1)
    a = sys.argv
    if a[1] == "net":
        run("net", int(a[2]), a[3], a[4])
    else:
        run("conv", None, a[2], a[3])
    print("done", a[1:])
