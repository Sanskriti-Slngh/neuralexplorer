"""Phase 11 changing-environment evaluation (research/rsi_phase11_plan.md sections 3-5).

Streams: 72 history tasks (5 examples; families of 4 tasks of training kinds; no marks), world schedule per environment
(stationary | gradual 3 deg/task in a random plane | abrupt: stable periods U{6..24} tasks, fresh world at each change |
recurring: the same change process alternating between two worlds), probes at p = 4, 8, ..., 72: a held-out-class task (10 examples,
16 queries) in the world in force at p, evaluated with the geometry written after p history tasks; the probe never enters the history.
10 schedules x N/10 streams per (environment, class), seeded by p10_worlds.seed10.

Usage:
  .venv/bin/python p11_drift.py net ARM SEED SET OUT.pt      network trajectory (ARM below)
  .venv/bin/python p11_drift.py conv RULE SET OUT.pt         all configurations of one conventional rule (SET tw | dev | test | conf)
ARMs: Q7-drift | Count-drift | Rate-drift (trained on drift streams) | Q7 (Phase 7, stationary) |
      Q7-drift:rmean | Q7-drift:rshuffle | Q7-drift:rate | Q7-drift:eps=V  (evaluation-only interventions / transplants)
"""
import hashlib
import json
import math
import os
import random
import sys
import time

import torch

import p4_tasks as T
import p6_cross as C
import p6_refs as RF
import p6_tasks as W
import p10_geom as G
import p11_model as M11
from p4_eval import learn, read

R11 = os.path.normpath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "../../results/rsi/p11"))
import p2_tasks as _T2
R11 = _T2.result_root("p11", R11)   # Phase 13: D-namespaced
R7 = os.path.normpath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "../../results/rsi/p7"))
ENVS = ("stationary", "gradual", "abrupt", "recurring")
CHANGING = ("gradual", "abrupt", "recurring")
P11, RUN = 72, 4
PROBES = list(range(4, P11 + 1, 4))                      # 18 probe positions
OWN = (24, 48, 72)
D = W.D


def seed10(*names):
    return 3_000_000_000 + int(hashlib.sha256("/".join(names).encode()).hexdigest(), 16) % 1_000_000_000


SETS = {"dev": ("p11-drift-dev", 150, W.HELD), "test": ("p11-drift-test", 300, W.HELD), "conf": ("p11-drift-conf", 300, W.HELD),
        "tw": ("p11-drift-tw", 150, tuple(W.TRAIN))}


# ------------------------------------------------------------------------------------------------ streams
def env_worlds(env, N, g, U0, r):
    T1 = P11 + 1
    if env == "stationary":
        return U0[:, None].expand(N, T1, D, W.RMAX).clone(), torch.zeros(N, T1, dtype=torch.bool)
    if env == "gradual":
        V, _ = torch.linalg.qr(torch.randn(N, D, 2, generator=g))
        A = V[..., :1] @ V[..., 1:].mT - V[..., 1:] @ V[..., :1].mT
        th = 3 * math.pi / 180
        R = torch.linalg.matrix_exp(A[:, None] * (th * torch.arange(T1, dtype=torch.float))[None, :, None, None])
        return R @ U0[:, None], torch.zeros(N, T1, dtype=torch.bool)
    lens = torch.randint(6, 25, (N, 20), generator=g)
    cum = lens.cumsum(1)
    seg = torch.searchsorted(cum, torch.arange(T1).expand(N, T1).contiguous(), right=True)  # [N, T1]
    Un, _ = draw_many(N, 21, g, r)
    Un[:, 0] = U0
    if env == "abrupt":
        Ut = Un.gather(1, seg[..., None, None].expand(N, T1, D, W.RMAX))
    else:
        Ut = torch.where((seg % 2 == 0)[..., None, None], U0[:, None].expand(N, T1, D, W.RMAX), Un[:, 1:2].expand(N, T1, D, W.RMAX))
    change = torch.zeros(N, T1, dtype=torch.bool)
    change[:, 1:] = seg[:, 1:] != seg[:, :-1]
    return Ut, change


def draw_many(N, K, g, r):
    U, _ = W.draw_world(N * K, g, r.repeat_interleave(K))
    return U.view(N, K, D, W.RMAX).clone(), None


def drift_streams1(kind, N, tag, env, j):
    g = torch.Generator().manual_seed(seed10(f"{tag}/{env}/s{j}", kind))
    U0, r = W.draw_world(N, g)
    Ut, change = env_worlds(env, N, g, U0, r)
    xs, ys = [], []
    for f in range(P11 // RUN):
        k = W.TRAIN[int(torch.randint(len(W.TRAIN), (1,), generator=g))]
        Sf = W.draw_family(k, N, g)
        a, w = W.draw_tasks(k, Sf, N, RUN, g)
        for i in range(RUN):
            t = f * RUN + i
            x, y, _ = W.observe(k, Sf, a[:, i:i + 1], w[:, i:i + 1], T.SHORT, g, Ut[:, t], r)
            xs.append(x), ys.append(y)
    xn, yn, xq, yq = [], [], [], []
    for p in PROBES:
        S = W.draw_family(kind, N, g)
        a1, w1 = W.draw_tasks(kind, S, N, 1, g)
        x1, y1, _ = W.observe(kind, S, a1, w1, T.LONG, g, Ut[:, p], r)
        q = torch.randn(N, 1, 16, D, generator=g)
        xn.append(x1[:, 0]), yn.append(y1[:, 0]), xq.append(q[:, 0]), yq.append(W.values(kind, S, a1, w1, q, Ut[:, p], r)[:, 0])
    return dict(xp=torch.cat(xs, 1), yp=torch.cat(ys, 1), xn=torch.stack(xn, 1), yn=torch.stack(yn, 1), xq=torch.stack(xq, 1),
                yq=torch.stack(yq, 1), ids=W.cyc_ids(N, g, P11 + 1), change=change, r=r, Up=Ut[:, PROBES], sched=torch.full((N,), j))


def drift_streams(kind, N, tag, env, n_sched=10):
    parts = [drift_streams1(kind, N // n_sched, tag, env, j) for j in range(n_sched)]
    return {k: torch.cat([p[k] for p in parts]) for k in parts[0]}


# ------------------------------------------------------------------------------------------------ network arms
def ckpt(arm, seed):
    base = arm.split(":")[0]
    if base == "Q7":
        return f"{R7}/pilot/Q7_0/step_005000.pt" if seed == 0 else f"{R7}/rep/Q7_{seed}/step_005000.pt"
    return f"{R11}/train/{base}_{seed}/step_005000.pt"


def build_arm(arm, seed, tuned=None):
    base, *mod = arm.split(":")
    variant = {"Q7": "full", "Q7-drift": "full", "Count-drift": "count", "Rate-drift": "rate"}[base]
    m = M11.MultiQ11(variant).eval()
    sd = torch.load(ckpt(arm, seed), weights_only=True)
    m.load_state_dict(sd)
    for mo in mod:
        if mo == "rate":
            for p in m.q_net[-1].parameters():
                p.data.zero_()
        elif mo.startswith("eps="):
            v = math.exp(2.0) if mo[4:] == "e2" else (tuned["eps_dev"][str(seed)] if mo[4:] == "dev" else float(mo[4:]))
            m.log_eps.data.fill_(math.log(v))
        elif mo == "rmean":
            m.r_mode, m.r_table = "mean", torch.tensor(tuned["r_table"][str(seed)])
        elif mo == "rshuffle":
            m.r_mode, m.r_gen = "shuffle", torch.Generator().manual_seed(4242 + seed)
        else:
            raise ValueError(mo)
    return m


@torch.no_grad()
def net_traj(m, t):
    Bt = len(t["xp"])
    st, Ms, rec, own = None, [], [], {}
    z = torch.zeros(Bt, 1)
    pi = {p: i for i, p in enumerate(PROBES)}
    for j in range(P11 + 1):
        if st is not None:
            m.record = rec
            st = C.flush(m, st)
            m.record = None
            if j in pi:
                Ms.append(st["Macc"])
            if j in OWN:
                i = pi[j]
                own[j] = learn(m, st, t["xn"][:, i], t["yn"][:, i], t["xq"][:, i], t["yq"][:, i], t["ids"][:, j], 0.0, 0.0)
        if j < P11:
            st = read(m, st, t["xp"][:, j], t["yp"][:, j], t["ids"][:, j], z, 0.0)
    N_ = torch.stack([x[0] for x in rec], 1)
    return dict(M=torch.stack(Ms, 1), own=torch.stack([own[p] for p in OWN], 1), r=torch.stack([x[1] for x in rec], 1),
                eta=torch.stack([x[2] for x in rec], 1), N=N_, eps=m.log_eps.exp().item())


# ------------------------------------------------------------------------------------------------ conventional rules
EPS_H, S_H = (0.03, 0.1, 0.3, 1.0, 3.0), (0.5, 1.0)
GRIDS = {
    "R-mean": dict(eps=EPS_H, s=S_H),
    "R-forget": dict(eta=(0.02, 0.05, 0.1, 0.2, 0.3, 0.5), eps=EPS_H, s=S_H),
    "R-sched": dict(eta_min=(0.01, 0.02, 0.05, 0.1, 0.2), alpha=(0.5, 0.75, 1.0), eps=EPS_H, s=S_H),
    "R-adapt": dict(eta_min=(0.01, 0.03, 0.1), eta_max=(0.2, 0.5, 1.0), eps=EPS_H, s=S_H),
    "R-evid": dict(eta_min=(0.01, 0.03, 0.1), eta_max=(0.3, 0.6, 1.0), kappa=(0.1, 0.3, 1.0), eps=EPS_H, s=(1.0,)),
    "R-track": dict(eta=(0.05, 0.1, 0.2, 0.3), eps=EPS_H, s=S_H),
}


def configs(rule, n=30):
    keys = list(GRIDS[rule])
    allc = [dict(zip(keys, v)) for v in __import__("itertools").product(*[GRIDS[rule][k] for k in keys])]
    if len(allc) <= n:
        return allc
    return random.Random(f"p11/{rule}").sample(allc, n)


def evidence(X, y, A):
    Z = X @ A
    lv = []
    n = X.shape[1]
    for ell in RF.ELLS:
        L = torch.linalg.cholesky(RF.kern(Z, Z, ell) + RF.NOISE ** 2 * torch.eye(n))
        al = torch.cholesky_solve(y[..., None], L)[..., 0]
        lv.append(-0.5 * (y * al).sum(1) - torch.log(torch.diagonal(L, dim1=1, dim2=2)).sum(1))
    return torch.logsumexp(torch.stack(lv, 1), 1) - math.log(len(RF.ELLS))


def eigengap_proj(M):
    ev, V = torch.linalg.eigh(M)
    ev, V = ev.flip(-1), V.flip(-1)
    gaps = ev[:, :-1] - ev[:, 1:]
    k = gaps.argmax(1) + 1
    mask = (torch.arange(D)[None] < k[:, None]).float()
    return (V * (ev.clamp(min=0) * mask)[:, None, :]) @ V.mT


def conv_traj(xp, yp, rule, c):
    Bt = len(xp)
    Q, Macc, Ms = torch.eye(D).expand(Bt, D, D).clone(), torch.zeros(Bt, D, D), []
    I = torch.eye(D).expand(Bt, D, D)
    for j in range(P11 + 1):
        if j in PROBES:
            Ms.append(eigengap_proj(Macc) if rule == "R-track" else Macc.clone())
        if j == P11:
            break
        A = Q / torch.linalg.eigvalsh(Q)[:, -1].clamp(min=1e-12)[:, None, None]
        g = G.gp_grad(xp[:, j], yp[:, j], A)
        Gt = G.unitF(g.mT @ g)
        if j == 0:
            eta = torch.ones(Bt)
        elif rule == "R-mean":
            eta = torch.full((Bt,), 1.0 / (j + 1))
        elif rule in ("R-forget", "R-track"):
            eta = torch.full((Bt,), c["eta"])
        elif rule == "R-sched":
            eta = torch.full((Bt,), max(c["eta_min"], (j + 1) ** -c["alpha"]))
        elif rule == "R-adapt":
            cos = (Gt * Macc).sum((1, 2)) / Macc.flatten(1).norm(dim=1).clamp(min=1e-12)
            eta = c["eta_min"] + (c["eta_max"] - c["eta_min"]) * (1 - cos.clamp(0, 1))
        elif rule == "R-evid":
            d = evidence(xp[:, j], yp[:, j], I) - evidence(xp[:, j], yp[:, j], A)
            eta = c["eta_min"] + (c["eta_max"] - c["eta_min"]) * torch.sigmoid(c["kappa"] * d)
        Macc = (1 - eta)[:, None, None] * Macc + eta[:, None, None] * Gt
        Q = G.Qeps(G.matpow(Macc, c["s"]), c["eps"])
    return torch.stack(Ms, 1)


# ------------------------------------------------------------------------------------------------ readouts and probes
def G_native_net(M, eps):
    Q = G.Qeps(M, eps)
    Gm = Q @ Q
    return Gm / torch.linalg.eigvalsh(Gm)[:, -1].clamp(min=1e-12)[:, None, None]


def G_native_conv(M, c):
    Q = G.Qeps(G.matpow(M, c["s"]), c["eps"])
    Gm = Q @ Q
    return Gm / torch.linalg.eigvalsh(Gm)[:, -1].clamp(min=1e-12)[:, None, None]


def G_down(M, eps, s):
    Q = G.Qeps(G.unitF(G.matpow(M, s)), eps)
    Gm = Q @ Q
    return Gm / torch.linalg.eigvalsh(Gm)[:, -1].clamp(min=1e-12)[:, None, None]


def probe_errs(t, Ms, Gfun):
    """Ms [N, 18, D, D] -> errors [N, 18, 11]."""
    return torch.stack([RF.probe_err(t["xn"][:, i], t["yn"][:, i], t["xq"][:, i], t["yq"][:, i], Gfun(Ms[:, i])) for i in range(len(PROBES))], 1)


# ------------------------------------------------------------------------------------------------ jobs
def run_net(arm, seed, set_name, out):
    tag, N, classes = SETS[set_name]
    tuned = json.load(open(f"{R11}/drift_tuned.json")) if (":" in arm and any(x in arm for x in ("rmean", "eps=dev"))) else None
    m = build_arm(arm, seed, tuned)
    res = {"meta": dict(arm=arm, seed=seed, set=set_name, eps=m.log_eps.exp().item())}
    t0 = time.process_time()
    for env in ENVS:
        for cls in classes:
            s = drift_streams(cls, N, tag, env)
            parts = [net_traj(m, {k: v[i:i + 150] for k, v in s.items()}) for i in range(0, N, 150)]
            for k in ("M", "own", "r", "eta", "N"):
                res[f"{k}/{env}/{cls}"] = torch.cat([p[k] for p in parts])
            print(arm, seed, set_name, env, cls, flush=True)
    res["meta"]["cpu_s"] = time.process_time() - t0
    os.makedirs(os.path.dirname(os.path.abspath(out)), exist_ok=True)
    torch.save(res, out + ".tmp")
    os.replace(out + ".tmp", out)


def run_conv(rule, set_name, out):
    tag, N, classes = SETS[set_name]
    if set_name == "tw":
        cfgs = configs(rule)
    else:
        tj = json.load(open(f"{R11}/drift_tuned.json"))
        cfgs = [tj["conv_config"][rule]]
    res = {"meta": dict(rule=rule, set=set_name, configs=cfgs)}
    t0 = time.process_time()
    for env in ENVS:
        for cls in classes:
            s = drift_streams(cls, N, tag, env)
            for ci, c in enumerate(cfgs):
                Ms = torch.cat([conv_traj(s["xp"][i:i + 150], s["yp"][i:i + 150], rule, c) for i in range(0, N, 150)])
                if set_name == "tw":                       # configuration selection only: keep the native-readout score
                    res[f"score/{ci}/{env}/{cls}"] = probe_errs(s, Ms, lambda M_: G_native_conv(M_, c))[..., 1:11].mean().item()
                else:
                    res[f"M/{ci}/{env}/{cls}"] = Ms
        print(rule, set_name, env, flush=True)
    res["meta"]["cpu_s"] = time.process_time() - t0
    os.makedirs(os.path.dirname(os.path.abspath(out)), exist_ok=True)
    torch.save(res, out + ".tmp")
    os.replace(out + ".tmp", out)


if __name__ == "__main__":
    torch.set_num_threads(1)
    a = sys.argv
    if a[1] == "net":
        run_net(a[2], int(a[3]), a[4], a[5])
    elif a[1] == "conv":
        run_conv(a[2], a[3], a[4])
    print("done", a[1:])
