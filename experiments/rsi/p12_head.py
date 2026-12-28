"""Phase 12 headroom study (EXPLORATORY, development worlds only; research/rsi_phase12_headroom_plan.md).

Question: is there achievable headroom for regulating Q7's geometry-update rate eta from experience, beyond the count-based schedule
learned in Phase 11? Everything here is evaluation only: the Phase 11 drift-trained networks (Q7-drift seeds 0-2) are frozen;
only the rate eta used at each task close is replaced by a controller. The predictor, the geometry writer (task AGOP through Q),
eps and the readout are the network's own, identical across controllers.

Controllers (spec strings):
  learned                      the network's own eta (reproduces Phase 11 Q7-drift exactly)
  const:C                      eta = C (every controller uses the network's own first-write eta, about 0.9999)
  floor:F                      eta = max(F, 1 / (N + 1))  (count schedule with a floor)
  oreset:F:C                   ORACLE knows change points: eta = C at the first task of a new world, else max(F, 1 / (k + 1)),
                               k = tasks of the current world already written
  orecall:F:C                  oreset + on return to a previously seen world, the accumulator restarts from the one stored
                               when that world was last left (oracle world identity)
  lrecall                      the network's own eta + the oracle recall (memory without regulation)
  soft:SIG:B:H:TAU:KAP         causal: eta = B + (H - B) sigmoid(KAP (z_SIG - TAU))
  boost:SIG:H:TAU:KAP          causal: eta = eta_net + (H - eta_net) sigmoid(KAP (z_SIG - TAU))
  reset:SIG:F:C:TAU            causal detector: z_SIG > TAU (at most once per 2 tasks) is treated as a change point -> as oreset
Signals (computed at the close of the completed task only, from that task's 5 examples and the lifetime state):
  geo   1 - <G_task, Macc / |Macc|_F>                 geometry disagreement of the new write with the accumulated one
  net   -(logsumexp(ell) - logsumexp(ell_0)) / n      the network's own (tempered) mixture surprise on the task
  err   prequential GP squared error of examples 2-5 under the current geometry (recent prediction error)
  rel   log(err under the current geometry / err under the identity)
  fs    1 - cos(M_fast, M_slow), shadow accumulators of G_task with eta 0.5 and 0.05 (fast vs slow learner disagreement)
  r     fresh-path responsibility (Phase 11's experience signal)
  evid  GP log-evidence of the task under the identity minus under the current geometry (R-evid's statistic; addendum 1)
  nassar:H:KAP:F               causal change-probability controller (Nassar et al. 2010 / BOCPD-style, addendum 1):
                               cp = H e^(KAP evid) / (H e^(KAP evid) + 1 - H); eta = cp + (1 - cp) max(F, 1 / (rl + 1));
                               expected run length rl <- (1 - cp)(rl + 1)
z_SIG = (SIG - mu_N) / sd_N with mu_N, sd_N from the 'learned' run on STATIONARY streams of split a (null calibration).

Environments (72 history tasks, probes every 4 tasks, as Phase 11): stationary, gradual, abrupt, recurring (Phase 11 processes, new
seeds) and three new ones with changing volatility: svs (stable U{16..28} -> volatile U{16..28} with periods U{2..5} -> stable;
fresh worlds), svs-rec (same timing, alternating between two worlds), rec3 (stable periods U{6..24}, each change to one of the
other two of three worlds).

Usage: .venv/bin/python p12_head.py run SEED SPLIT GROUP   (SPLIT a | b; GROUP below)  -> results/rsi/p12/head/SPLIT/sSEED/*.pt
       .venv/bin/python p12_head.py conv SPLIT             conventional rules with Phase 11's dev-tuned configurations
"""
import json
import math
import os
import random
import sys
import time

import torch

import p4_model as PM
import p4_tasks as T
import p6_cross as C
import p6_refs as RF
import p6_tasks as W
import p10_geom as G
import p11_drift as DR
import p11_model as M11
from p4_eval import read

R12 = os.path.normpath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "../../results/rsi/p12"))
import p2_tasks as _T2
R12 = _T2.result_root("p12", R12)   # Phase 13: D-namespaced
ENVS12 = ("stationary", "gradual", "abrupt", "recurring", "svs", "svs-rec", "rec3")
P11ENVS = ("gradual", "abrupt", "recurring")
NEWENVS = ("svs", "svs-rec", "rec3")
SPLITS = {"a": "p12-dev-a", "b": "p12-dev-b"}        # p12-conf is reserved: never generated or evaluated here
N_PER = 40                                          # streams per (environment, class): 10 schedules x 4
P11, PROBES, D, RUN = DR.P11, DR.PROBES, DR.D, DR.RUN
SIGS = ("geo", "net", "err", "rel", "fs", "r")
ALLSIGS = SIGS + ("evid",)                          # 'evid' (addendum 1) is stored after eta and eta_net: record columns 0-5, 6 eta, 7 eta_net, 8 evid
SIGCOL = {s: i for i, s in enumerate(SIGS)} | {"evid": 8}
KW = 25                                             # worlds drawn per stream


# ------------------------------------------------------------------------------------------------ worlds
def segments(env, g):
    """One stream: list of (start task, world index) for env in abrupt | recurring | rec3 | svs | svs-rec."""
    ri = lambda lo, hi: int(torch.randint(lo, hi + 1, (1,), generator=g))
    starts = [0]
    if env in ("abrupt", "recurring", "rec3", "stale", "decoy"):                  # Phase 13: stale / decoy use the abrupt schedule
        while starts[-1] <= P11:
            starts.append(starts[-1] + ri(6, 24))
    else:
        L1, L2 = ri(16, 28), ri(16, 28)
        starts.append(L1)
        while starts[-1] < L1 + L2:
            starts.append(starts[-1] + ri(2, 5))
        starts.append(P11 + 10)
    starts = [s for s in starts if s <= P11]
    worlds = [0]
    for _ in starts[1:]:
        if env in ("abrupt", "svs", "stale", "decoy"):
            worlds.append(len(worlds))
        elif env in ("recurring", "svs-rec"):
            worlds.append(1 - worlds[-1])
        else:
            worlds.append([w for w in (0, 1, 2) if w != worlds[-1]][ri(0, 1)])
    return list(zip(starts, worlds))


def env_worlds12(env, N, g, U0, r):
    """-> Ut [N, T1, D, RMAX], change [N, T1] (task t starts a new world), wid [N, T1], seen [N, T1] (current world visited before
    the current segment), k [N, T1] (tasks of the current world before t in the current segment)."""
    T1 = P11 + 1
    tt = torch.arange(T1)
    if env in ("stationary", "gradual"):
        Ut, _ = DR.env_worlds(env, N, g, U0, r)
        z = torch.zeros(N, T1, dtype=torch.long)
        return Ut, z.bool(), z, z.bool(), tt.expand(N, T1).clone()
    if env == "stale":                                                       # Phase 13 (p13_arms): sequential stale-dominant worlds
        import p13_arms
        Un = p13_arms.stale_worlds(N, g, U0, r, KW)
    else:
        Un, _ = DR.draw_many(N, KW, g, r)
        Un[:, 0] = U0
    wid, change, seen, k = (torch.zeros(N, T1, dtype=torch.long) for _ in range(4))
    for i in range(N):
        segs = segments(env, g)
        visited = set()
        for si, (s0, w) in enumerate(segs):
            s1 = segs[si + 1][0] if si + 1 < len(segs) else T1
            wid[i, s0:s1] = w
            seen[i, s0:s1] = int(w in visited)
            k[i, s0:s1] = torch.arange(s1 - s0)
            if si > 0:
                change[i, s0] = 1
            visited.add(w)
    Ut = Un.gather(1, wid[..., None, None].expand(N, T1, D, W.RMAX))
    return Ut, change.bool(), wid, seen.bool(), k


def streams1(kind, N, tag, env, j):
    """As p11_drift.drift_streams1, with env_worlds12."""
    g = torch.Generator().manual_seed(DR.seed10(f"{tag}/{env}/s{j}", kind))
    U0, r = W.draw_world(N, g)
    Ut, change, wid, seen, k = env_worlds12(env, N, g, U0, r)
    xs, ys = [], []
    uold = None
    if env == "decoy":                                                        # Phase 13: u_old = previous world's first column
        import p13_arms
        uold = torch.zeros(N, P11 + 1, D)
        for t in range(1, P11 + 1):
            uold[:, t] = torch.where(change[:, t:t + 1], Ut[:, t - 1, :, 0], uold[:, t - 1])
    dec = (lambda x_, t_: p13_arms.decoy_term(x_, uold[:, t_])) if uold is not None else (lambda x_, t_: 0.0)
    for f in range(P11 // RUN):
        kk = W.TRAIN[int(torch.randint(len(W.TRAIN), (1,), generator=g))]
        Sf = W.draw_family(kk, N, g)
        a, w = W.draw_tasks(kk, Sf, N, RUN, g)
        for i in range(RUN):
            t = f * RUN + i
            x, y, _ = W.observe(kk, Sf, a[:, i:i + 1], w[:, i:i + 1], T.SHORT, g, Ut[:, t], r)
            xs.append(x), ys.append(y + dec(x, t))
    xn, yn, xq, yq = [], [], [], []
    for p in PROBES:
        S = W.draw_family(kind, N, g)
        a1, w1 = W.draw_tasks(kind, S, N, 1, g)
        x1, y1, _ = W.observe(kind, S, a1, w1, T.LONG, g, Ut[:, p], r)
        q = torch.randn(N, 1, 16, D, generator=g)
        y1 = y1 + dec(x1, p)
        xn.append(x1[:, 0]), yn.append(y1[:, 0]), xq.append(q[:, 0])
        yq.append((W.values(kind, S, a1, w1, q, Ut[:, p], r) + dec(q, p))[:, 0])
    return dict(xp=torch.cat(xs, 1), yp=torch.cat(ys, 1), xn=torch.stack(xn, 1), yn=torch.stack(yn, 1), xq=torch.stack(xq, 1),
                yq=torch.stack(yq, 1), ids=W.cyc_ids(N, g, P11 + 1), change=change, wid=wid, seen=seen, k=k, r=r,
                sched=torch.full((N,), j), Up=Ut[:, PROBES])                      # Up: true subspace at the probes (references only)


_CACHE = {}


def streams(kind, split, env, n_sched=10):
    key = (kind, split, env)
    if key not in _CACHE:
        parts = [streams1(kind, N_PER // n_sched, SPLITS[split], env, j) for j in range(n_sched)]
        _CACHE[key] = {k: torch.cat([p[k] for p in parts]) for k in parts[0]}
    return _CACHE[key]


# ------------------------------------------------------------------------------------------------ signals
def preq_err(x, y, Gm):
    """Prequential GP squared error of examples 2..n given the earlier ones, metric Gm [B, D, D]; evidence-weighted length scales."""
    ev, evec = torch.linalg.eigh(Gm)
    z = x @ (evec @ torch.diag_embed(ev.clamp(min=0).sqrt()) @ evec.mT)
    e = []
    for n in range(1, x.shape[1]):
        mus, levs = zip(*[RF.gp(z[:, :n], y[:, :n], z[:, n:n + 1], ell) for ell in RF.ELLS])
        w = torch.softmax(torch.stack(levs, 1), 1)
        m = (w[:, :, None] * torch.stack(mus, 1)).sum(1)[:, 0]
        e.append((m - y[:, n]).square())
    return torch.stack(e, 1).mean(1)


def cosF(A, B):
    return (A * B).sum((1, 2)) / (A.flatten(1).norm(dim=1) * B.flatten(1).norm(dim=1)).clamp(min=1e-12)


# ------------------------------------------------------------------------------------------------ controlled network
class CtlQ(M11.MultiQ11):
    """MultiQ11 ('full') whose rate at each real task close (inside C.flush) comes from a controller; other close() calls made inside
    forward() are discarded by the caller in these streams (a task's examples never start a new task mid-read), so they leave
    Macc and Q unchanged."""

    def init_state(self, Bt):
        st = super().init_state(Bt)
        st["ell0"] = torch.zeros(Bt, self.M + 1)
        return st

    def begin(self, life, mark, use):
        out = super().begin(life, mark, use)
        out["ell0"] = out["ell"].clone()
        return out

    def start_life(self, Bt, ctl, info, zstats=None):
        self.ctl, self.info, self.zstats, self.flushing = ctl, info, zstats, False
        self.Mf, self.Ms = torch.zeros(Bt, D, D), torch.zeros(Bt, D, D)
        self.bank = torch.zeros(Bt, 3 * KW, D, D)
        self.kdet = torch.zeros(Bt)
        self.last_det = torch.full((Bt,), -10.0)
        self.rl = torch.zeros(Bt)
        self.rec = []

    def close(self, st):
        out = PM.Multi.close(self, st)
        if not self.flushing:
            out.update(Macc=st["Macc"], Q=st["Q"])
            return out
        j, info, Bt = self.j, self.info, len(st["Macc"])
        Gt = self.task_agop(st)
        eta_net, r0 = self.rate(st)
        Mold = st["Macc"]
        first = st["N"] == 0
        # signals of the completed task
        nM = Mold.flatten(1).norm(dim=1)
        geo = torch.where(first, torch.ones(Bt), 1 - (Gt * Mold).sum((1, 2)) / nM.clamp(min=1e-12))
        cnt = st["cnt"].clamp(min=1)
        net = -(torch.logsumexp(st["ell"], 1) - torch.logsumexp(st["ell0"], 1)) / cnt
        n = int(st["cnt"].max())
        x, y = st["xs"][:, :n], st["ys"][:, :n]
        eA = preq_err(x, y, DR.G_native_net(Mold, self.log_eps.exp().item()))
        eI = preq_err(x, y, torch.eye(D).expand(Bt, D, D))
        self.Mf = torch.where(first[:, None, None], Gt, 0.5 * self.Mf + 0.5 * Gt)
        self.Ms = torch.where(first[:, None, None], Gt, 0.95 * self.Ms + 0.05 * Gt)
        A = st["Q"] / torch.linalg.eigvalsh(st["Q"])[:, -1].clamp(min=1e-12)[:, None, None]
        evid = DR.evidence(x, y, torch.eye(D).expand(Bt, D, D)) - DR.evidence(x, y, A)
        sig = dict(geo=geo, net=net, err=eA, rel=torch.log(eA.clamp(min=1e-6) / eI.clamp(min=1e-6)), fs=1 - cosF(self.Mf, self.Ms), r=r0,
                   evid=evid)
        eta, Mold = self.control(st, sig, eta_net, Mold, j, info, first)
        eta = torch.where(first, eta_net, eta).clamp(0, 1)       # the first write is the network's own (about 1) for every controller
        Macc = (1 - eta)[:, None, None] * Mold + eta[:, None, None] * Gt
        on = st["on"] > 0
        Macc = torch.where(on[:, None, None], Macc, st["Macc"])
        if "wid" in info:
            ar = torch.arange(Bt)
            self.bank[ar, info["wid"][:, j]] = Macc
        self.rec.append(torch.stack([sig[s] for s in SIGS] + [eta, eta_net, evid], 1))
        out.update(Macc=Macc, Q=torch.where(on[:, None, None], self.Qof(Macc), st["Q"]))
        return out

    def z(self, s, v, N):
        mu, sd = self.zstats[s]
        i = N.long().clamp(max=len(mu) - 1)
        return (v - mu[i]) / sd[i]

    def control(self, st, sig, eta_net, Mold, j, info, first):
        kind, *a = self.ctl.split(":")
        Bt = len(eta_net)
        N = st["N"]
        if kind == "learned":
            return eta_net, Mold
        if kind == "const":
            return torch.full((Bt,), float(a[0])), Mold
        if kind == "floor":
            return torch.maximum(torch.full((Bt,), float(a[0])), 1 / (N + 1)), Mold
        if kind in ("oreset", "orecall", "lrecall"):
            k = info["k"][:, j].float()
            ch = info["change"][:, j]
            if kind != "oreset":
                ret = ch & info["seen"][:, j]
                Mold = torch.where(ret[:, None, None], self.bank[torch.arange(Bt), info["wid"][:, j]], Mold)
            if kind == "lrecall":
                return eta_net, Mold
            return torch.where(ch, torch.full((Bt,), float(a[1])), torch.maximum(torch.full((Bt,), float(a[0])), 1 / (k + 1))), Mold
        if kind == "soft":
            s, B, H, tau, kap = a[0], *map(float, a[1:])
            return B + (H - B) * torch.sigmoid(kap * (self.z(s, sig[s], N) - tau)), Mold
        if kind == "boost":
            s, H, tau, kap = a[0], *map(float, a[1:])
            return eta_net + (H - eta_net) * torch.sigmoid(kap * (self.z(s, sig[s], N) - tau)), Mold
        if kind == "reset":
            s, F, Cc, tau = a[0], *map(float, a[1:])
            fire = (self.z(s, sig[s], N) > tau) & (j - self.last_det >= 2) & ~first
            self.last_det = torch.where(fire, torch.full_like(self.last_det, j), self.last_det)
            self.kdet = torch.where(fire, torch.zeros(Bt), torch.where(first, torch.zeros(Bt), self.kdet + 1))
            return torch.where(fire, torch.full((Bt,), Cc), torch.maximum(torch.full((Bt,), F), 1 / (self.kdet + 1))), Mold
        if kind == "nassar":
            h, kap, F = map(float, a)
            lr = torch.log(torch.tensor(h)) + kap * sig["evid"]
            cp = torch.sigmoid(lr - torch.log(torch.tensor(1 - h)))
            eta = cp + (1 - cp) * torch.maximum(torch.full((Bt,), F), 1 / (self.rl + 1))
            self.rl = torch.where(first, torch.ones(Bt), (1 - cp) * (self.rl + 1))
            return eta, Mold
        raise ValueError(self.ctl)


def load_net(seed):
    m = CtlQ("full").eval()
    m.load_state_dict(torch.load(DR.ckpt("Q7-drift", seed), weights_only=True))
    return m


@torch.no_grad()
def traj(m, t, ctl, zstats=None):
    Bt = len(t["xp"])
    m.start_life(Bt, ctl, dict(k=t["k"], change=t["change"], seen=t["seen"], wid=t["wid"]), zstats)
    st, Ms = None, []
    z = torch.zeros(Bt, 1)
    pi = set(PROBES)
    for j in range(P11 + 1):
        if st is not None:
            m.flushing, m.j = True, j - 1
            st = C.flush(m, st)
            m.flushing = False
            if j in pi:
                Ms.append(st["Macc"])
        if j < P11:
            st = read(m, st, t["xp"][:, j], t["yp"][:, j], t["ids"][:, j], z, 0.0)
    return torch.stack(Ms, 1), torch.stack(m.rec, 1)            # [Bt, 18, D, D], [Bt, 72, 8]


def probe_summary(t, Ms, Gfun):
    e = DR.probe_errs(t, Ms, Gfun)                                # [N, 18, 11]
    return torch.stack([e[..., 1:11].mean(-1), e[..., 1:4].mean(-1)], -1)   # e(1-10), e(1-3)


def probe_info(t):
    idx = torch.tensor(PROBES)
    return dict(k=t["k"][:, idx], seen=t["seen"][:, idx], change=t["change"])


# ------------------------------------------------------------------------------------------------ groups
CONST = (0.02, 0.05, 0.1, 0.15, 0.2, 0.3, 0.4, 0.5, 0.7)
FLOOR = (0.05, 0.1, 0.2, 0.3, 0.4)
OF = (0.02, 0.05, 0.1, 0.2, 0.3, 0.4)


def causal_grid(n=8):
    out = []
    for s in ALLSIGS:
        rng = random.Random(f"p12/causal/{s}")
        for _ in range(n):
            out.append(f"soft:{s}:{rng.choice((0.05, 0.1, 0.2, 0.3))}:{rng.choice((0.5, 0.7, 1.0))}:{rng.choice((0.5, 1.0, 1.5, 2.0, 3.0))}:{rng.choice((1.0, 3.0))}")
            out.append(f"boost:{s}:{rng.choice((0.5, 0.7, 1.0))}:{rng.choice((0.5, 1.0, 1.5, 2.0, 3.0))}:{rng.choice((1.0, 3.0))}")
            out.append(f"reset:{s}:{rng.choice((0.1, 0.2, 0.3, 0.4))}:{rng.choice((0.5, 0.7, 1.0))}:{rng.choice((1.0, 1.5, 2.0, 3.0))}")
    rng = random.Random("p12/causal/nassar")
    nas = [f"nassar:{h}:{k}:{f}" for h in (0.033, 0.067, 0.125, 0.25) for k in (0.3, 1.0, 3.0) for f in (0.05, 0.1, 0.2, 0.3)]
    return sorted(set(out)) + sorted(rng.sample(nas, 12))


GROUPS = {
    "learned": ["learned"],
    "base": [f"const:{c}" for c in CONST] + [f"floor:{f}" for f in FLOOR],
    "oracle": [f"oreset:{f}:{c}" for f in OF for c in (1.0, 0.6)] + [f"orecall:{f}:{c}" for f in OF for c in (0.3, 1.0)] + ["lrecall"],
    "causal": causal_grid(),
}


def fname(split, seed, ctl):
    return f"{R12}/head/{split}/s{seed}/{ctl.replace(':', '_')}.pt"


def zstats_for(seed):
    """Null calibration: per-N mean / sd of each signal under the network's own rate on stationary streams of split a."""
    f = f"{R12}/head/a/s{seed}/learned.pt"
    rec = torch.cat([torch.load(f, weights_only=False)[f"rec/stationary/{c}"] for c in W.HELD])   # [n, 72, 8]
    out = {}
    for s in ALLSIGS:
        v = rec[..., SIGCOL[s]]
        out[s] = (v.mean(0), v.std(0).clamp(min=1e-4))
    return out


def run(seed, split, group, ctls=None):
    m = load_net(seed)
    eps = m.log_eps.exp().item()
    if ctls is None and "@" in group:                  # chunk i of n of a group: GROUP@i/n
        g, ij = group.split("@")
        i, n = map(int, ij.split("/"))
        ctls = GROUPS[g][i::n]
    for ctl in ctls or GROUPS[group]:
        out = fname(split, seed, ctl)
        if os.path.exists(out):
            continue
        zs = zstats_for(seed) if ctl.split(":")[0] in ("soft", "boost", "reset") else None
        res, t0 = {"meta": dict(ctl=ctl, seed=seed, split=split, eps=eps)}, time.process_time()
        for env in ENVS12:
            for cls in W.HELD:
                s = streams(cls, split, env)
                Ms, rec = traj(m, s, ctl, zs)
                res[f"e/{env}/{cls}"] = probe_summary(s, Ms, lambda M_: DR.G_native_net(M_, eps))
                res[f"rec/{env}/{cls}"] = rec if ctl == "learned" else rec[..., 6:8]
        res["meta"]["cpu_s"] = time.process_time() - t0
        os.makedirs(os.path.dirname(out), exist_ok=True)
        torch.save(res, out + ".tmp")
        os.replace(out + ".tmp", out)
        print(time.strftime("%H:%M"), split, seed, ctl, f"{res['meta']['cpu_s']:.0f} cpu-s", flush=True)


def run_conv(split):
    tj = json.load(open(f"{DR.R11}/drift_tuned.json"))
    for rule in ("R-evid", "R-forget", "R-sched", "R-adapt"):
        out = fname(split, "-", rule)
        if os.path.exists(out):
            continue
        c = tj["conv_config"][rule]
        res = {"meta": dict(ctl=rule, config=c, split=split)}
        for env in ENVS12:
            for cls in W.HELD:
                s = streams(cls, split, env)
                Ms = DR.conv_traj(s["xp"], s["yp"], rule, c)
                res[f"e/{env}/{cls}"] = probe_summary(s, Ms, lambda M_: DR.G_native_conv(M_, c))
        os.makedirs(os.path.dirname(out), exist_ok=True)
        torch.save(res, out + ".tmp")
        os.replace(out + ".tmp", out)
        print(time.strftime("%H:%M"), split, rule, flush=True)


def run_refs(split):
    """Reference rows (no controller): identity metric and the true subspace (oracle geometry), as Phase 11's p11_deval."""
    out = f"{R12}/head/{split}/refs.pt"
    res = {}
    for env in ENVS12:
        for cls in W.HELD:
            s = streams(cls, split, env)
            N = len(s["xp"])
            res[f"identity/{env}/{cls}"] = probe_summary(s, torch.zeros(N, len(PROBES), D, D), lambda M: DR.G_down(M, 1.0, 1.0))
            res[f"oracle/{env}/{cls}"] = probe_summary(s, s["Up"] @ s["Up"].mT, lambda M: DR.G_down(M, 1 / 32, 1.0))
    torch.save(res, out)


def run_info(split):
    out = f"{R12}/head/{split}/info.pt"
    res = {}
    for env in ENVS12:
        for cls in W.HELD:
            s = streams(cls, split, env)
            for k, v in probe_info(s).items():
                res[f"{k}/{env}/{cls}"] = v
            res[f"wid/{env}/{cls}"] = s["wid"]
            res[f"sched/{env}/{cls}"] = s["sched"]
            res[f"rank/{env}/{cls}"] = s["r"]
    os.makedirs(os.path.dirname(out), exist_ok=True)
    torch.save(res, out)


if __name__ == "__main__":
    torch.set_num_threads(1)
    a = sys.argv
    if a[1] == "run":
        run(int(a[2]), a[3], a[4], a[5].split(",") if len(a) > 5 else None)
    elif a[1] == "conv":
        run_conv(a[2])
    elif a[1] == "info":
        run_info(a[2])
    elif a[1] == "refs":
        run_refs(a[2])
    print("done", a[1:])
