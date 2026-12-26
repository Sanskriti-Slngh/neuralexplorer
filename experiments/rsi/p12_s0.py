"""Phase 12 Stage 0, EVALUATION ONLY (approved 2026-12-26; pre-registration research/rsi_phase12_stage0_plan.md).

The Phase 11 drift-trained networks (Q7-drift seeds 0-2) stay frozen. Nothing is trained. The approved architectural modification is
confined to the evaluation controller: a memory of stored geometries (0-A). Results go to results/rsi/p12/s0/.

Splits: a = p12-dev-a (selection), b = p12-dev-b (estimation), c0 = p12-conf-s0 (Stage 0 confirmation, new). p12-conf-s1 is reserved
for a future Stage 1 and is never generated here.

Controllers (spec strings; the existing ones of p12_head / p12_head2 keep their code):
  learned, const:C, floor:F, nassar:H:KAP:F   as p12_head, through a fast path that skips the unused signals (tested identical)
  mem:A:T:I:CR:SIG:TD:TR                      memory of stored geometries on top of the network's own eta (0-A)
      A  allocation of memory slots   o = ORACLE (slot = true world; the slot pointer follows the true world)
                                      c = causal (a new slot when the change detector fires and nothing is retrieved; K = 4 slots, LRU)
      T  retrieval trigger            o = ORACLE (the completed task is the first task of a return to a seen world)
                                      c = causal recognition: best stored slot's log-evidence for the completed task exceeds the
                                          current geometry's by more than TR nats
                                      d = causal change detector fires (z_SIG > TD), whatever the evidence
      I  which memory is retrieved    o = ORACLE (the true world's slot; with A = c the slot most written in the true world)
                                      e = largest evidence; n = most recently active other slot; r = random other slot;
                                      m = equal-weight mix of every stored slot (no choice)
      CR eta at the retrieving close (float, or 'net' for the network's own); SIG evid | geo; TD z threshold; TR margin (nats)
      Candidates are the stored slots other than the one written at the previous close. Retrieval happens at the close of the
      completed task (after observing it): the causal analogue of p12_head2 MODE a. Every other write uses the network's own eta.
      A controller with no 'o' is CAUSAL: it receives a Poison object instead of the stream information, and any access raises.
  omean:rec | omean:nonrec                    ORACLE accumulation (0-B): the geometry is the equal-weight mean of all writes made in
                                              the current true world (earlier visits included); at a change to a world with writes, its
                                              mean is retrieved before the next task. nonrec: the network's writes are computed with
                                              its metric held at the identity (no feedback of the accumulated geometry into the writes)

Usage: .venv/bin/python p12_s0.py JOB ARGS   (see main() at the bottom; job lists in p12_s0_jobs*.txt)
"""
import json
import math
import os
import sys
import time

import torch

import p10_down as DN
import p10_geom as G
import p11_drift as DR
import p12_head as H
import p12_head2 as H2
import p4_model as PM
import p4_tasks as T
import p6_cross as C
import p6_refs as RF
import p6_tasks as W
from p4_eval import read

R0 = f"{H.R12}/s0"
H.SPLITS.setdefault("c0", "p12-conf-s0")
STAGE1_CONF = "p12-conf-s1"                        # reserved for a future Stage 1: never generated
assert STAGE1_CONF not in H.SPLITS.values()
D, P11, PROBES, RUN, KW = H.D, H.P11, H.PROBES, H.RUN, H.KW
ENVS = H.ENVS12
CHG = H2.CHG
RETURNING = H2.RETURNING
NONRET = ("stationary", "gradual", "abrupt", "svs")
K = 4                                              # causal memory slots
FAST = ("learned", "const", "floor", "nassar")
NEW = ("mem", "omean")


class LeakError(RuntimeError):
    pass


class Poison:
    """Given to causal controllers in place of the stream information (true worlds, change points, returns): any use raises."""

    def _no(self, *a, **k):
        raise LeakError("privileged stream information used by a causal controller")

    __getitem__ = __contains__ = __iter__ = __len__ = __bool__ = get = keys = items = values = _no


def is_causal(ctl):
    k, *a = ctl.split(":")
    if k == "mem":
        return "o" not in a[:3]
    return k in FAST or k in ("soft", "boost", "reset")


# ------------------------------------------------------------------------------------------------ controlled network
class S0Q(H2.CtlQ2):
    def start_life(self, Bt, ctl, info, zstats=None, gen_seed=0):
        super().start_life(Bt, ctl, info, zstats)
        self.kind = ctl.split(":")[0]
        self.rec0, self.writes = [], []
        self.nonrec = ctl == "omean:nonrec"
        if self.kind == "mem":
            p = ctl.split(":")
            self.A, self.T, self.I, self.CR, self.SIG = p[1], p[2], p[3], p[4], p[5]
            self.TD = None if p[6] == "-" else float(p[6])
            self.TR = None if p[7] == "-" else float(p[7])
            ns = K if self.A == "c" else 3 * KW
            self.mb = torch.zeros(Bt, ns, D, D)
            self.valid = torch.zeros(Bt, ns, dtype=torch.bool)
            self.last_use = torch.full((Bt, ns), -1.0)
            self.h = torch.zeros(Bt, dtype=torch.long)
            self.lastdet = torch.full((Bt,), -10.0)
            self.gen = torch.Generator().manual_seed(gen_seed)
            if self.A == "c" and self.I == "o":
                self.wcount = torch.zeros(Bt, ns, 3 * KW)           # privileged bookkeeping, used only by this hybrid
        if self.kind == "omean":
            self.wsum, self.wcnt = torch.zeros(Bt, 3 * KW, D, D), torch.zeros(Bt, 3 * KW)

    def close(self, st):
        kind = self.ctl.split(":")[0]
        if kind not in FAST + NEW:
            return super().close(st)
        out = PM.Multi.close(self, st)
        if not self.flushing:
            out.update(Macc=st["Macc"], Q=st["Q"])
            return out
        j, Bt = self.j, len(st["Macc"])
        Gt = self.task_agop(st)
        eta_net, _ = self.rate(st)
        first = st["N"] == 0
        on = st["on"] > 0
        Mcur = st["Macc"]
        if kind in FAST:
            sig = {}
            if kind == "nassar":
                n = int(st["cnt"].max())
                x, y = st["xs"][:, :n], st["ys"][:, :n]
                A = st["Q"] / torch.linalg.eigvalsh(st["Q"])[:, -1].clamp(min=1e-12)[:, None, None]
                sig["evid"] = DR.evidence(x, y, torch.eye(D).expand(Bt, D, D)) - DR.evidence(x, y, A)
            eta, _ = H.CtlQ.control(self, st, sig, eta_net, Mcur, j, None, first)
            eta = torch.where(first, eta_net, eta).clamp(0, 1)
            Macc = (1 - eta)[:, None, None] * Mcur + eta[:, None, None] * Gt
            self.rec0.append(torch.stack([eta, eta_net], 1))
        elif kind == "omean":
            ar = torch.arange(Bt)
            w = self.info["wid"][:, j]
            self.wsum[ar, w] += Gt * on[:, None, None]
            self.wcnt[ar, w] += on.float()
            Macc = self.wsum[ar, w] / self.wcnt[ar, w].clamp(min=1)[:, None, None]
            if j + 1 < self.info["wid"].shape[1]:
                w1 = self.info["wid"][:, j + 1]
                c1 = self.wcnt[ar, w1]
                nxt = (w1 != w) & (c1 > 0)
                Macc = torch.where(nxt[:, None, None], self.wsum[ar, w1] / c1.clamp(min=1)[:, None, None], Macc)
            self.rec0.append(torch.stack([eta_net, eta_net], 1))
            self.writes.append(Gt)
        else:
            Macc, row = self.mem_close(st, Gt, eta_net, first, Mcur, j)
            self.rec0.append(row)
        Macc = torch.where(on[:, None, None], Macc, Mcur)
        Qn = torch.eye(D).expand(Bt, D, D) if self.nonrec else self.Qof(Macc)
        out.update(Macc=Macc, Q=torch.where(on[:, None, None], Qn, st["Q"]))
        return out

    def mem_close(self, st, Gt, eta_net, first, Mcur, j):
        Bt = len(Gt)
        ar = torch.arange(Bt)
        info = self.info
        n = int(st["cnt"].max())
        x, y = st["xs"][:, :n], st["ys"][:, :n]
        anorm = lambda Q: Q / torch.linalg.eigvalsh(Q)[:, -1].clamp(min=1e-12)[:, None, None]
        Acur = anorm(self.Qof(Mcur))
        # causal change detector on the completed task (null calibration of p12_head, split a stationary streams)
        det = torch.zeros(Bt, dtype=torch.bool)
        zs = torch.full((Bt,), float("nan"))
        if self.SIG != "-":
            if self.SIG == "evid":
                s = DR.evidence(x, y, torch.eye(D).expand(Bt, D, D)) - DR.evidence(x, y, Acur)
            else:
                nM = Mcur.flatten(1).norm(dim=1)
                s = torch.where(first, torch.ones(Bt), 1 - (Gt * Mcur).sum((1, 2)) / nM.clamp(min=1e-12))
            zs = self.z(self.SIG, s, st["N"])
            if self.TD is not None:
                det = (zs > self.TD) & (j - self.lastdet >= 2) & ~first
        cand = self.valid.clone()
        cand[ar, self.h] = False
        S = int(self.valid.any(0).nonzero().max()) + 1 if bool(self.valid.any()) else 0
        hascand = cand[:, :S].any(1) if S else torch.zeros(Bt, dtype=torch.bool)
        margin, best = torch.full((Bt,), -math.inf), torch.zeros(Bt, dtype=torch.long)
        if S and (self.T == "c" or self.I == "e"):
            Am = anorm(self.Qof(self.mb[:, :S].reshape(-1, D, D)))
            ev = DR.evidence(x[:, None].expand(Bt, S, n, D).reshape(-1, n, D), y[:, None].expand(Bt, S, n).reshape(-1, n), Am).view(Bt, S)
            ev = torch.where(cand[:, :S], ev, torch.full_like(ev, -math.inf))
            bev, best = ev.max(1)
            margin = bev - DR.evidence(x, y, Acur)
        # trigger
        if self.T == "o":
            trig = info["change"][:, j] & info["seen"][:, j]
        elif self.T == "c":
            trig = hascand & (margin > self.TR) & ~first
        else:
            trig = det & hascand
        # target
        if self.I == "o":
            if self.A == "o":
                tgt = info["wid"][:, j]
            else:
                cnt = torch.where(cand, self.wcount[ar, :, info["wid"][:, j]], torch.zeros(Bt, cand.shape[1]))
                tgt = cnt.argmax(1)
                trig = trig & (cnt.max(1).values > 0)
        elif self.I == "e":
            tgt = best
        elif self.I == "n":
            tgt = torch.where(cand, self.last_use, torch.full_like(self.last_use, -2.0)).argmax(1)
        elif self.I == "r":
            u = torch.rand(Bt, cand.shape[1], generator=self.gen)
            tgt = torch.where(cand, u, torch.full_like(u, -1.0)).argmax(1)
        else:
            tgt = self.h.clone()
        ret = trig & (cand[ar, tgt] | torch.tensor(self.I == "m"))
        if self.I == "m":
            vm = self.valid.float()
            Mret = (self.mb * vm[..., None, None]).sum(1) / vm.sum(1).clamp(min=1)[:, None, None]
        else:
            Mret = self.mb[ar, tgt]
        Mold = torch.where(ret[:, None, None], Mret, Mcur)
        cr = eta_net if self.CR == "net" else torch.full((Bt,), float(self.CR))
        eta = torch.where(ret, cr, eta_net)
        # allocation
        alloc = det & ~ret
        if self.A == "o":
            newh = info["wid"][:, j]
        else:
            free = (~self.valid).float() * 1e6 - self.last_use
            free[ar, self.h] = -math.inf
            slot = free.argmax(1)                                     # an unused slot first, else the least recently used
            newh = torch.where(ret & torch.tensor(self.I != "m"), tgt, torch.where(alloc, slot, self.h))
            newh = torch.where(first, torch.zeros_like(newh), newh)
        Macc = (1 - eta)[:, None, None] * Mold + eta[:, None, None] * Gt
        self.mb[ar, newh] = Macc
        self.valid[ar, newh] = True
        self.last_use[ar, newh] = float(j)
        if self.A == "c" and self.I == "o":
            self.wcount[ar, newh, info["wid"][:, j]] += 1
        self.h = newh
        self.lastdet = torch.where(det, torch.full_like(self.lastdet, float(j)), self.lastdet)
        row = torch.stack([ret.float(), alloc.float(), det.float(), newh.float(), margin.clamp(min=-99), tgt.float(), eta, zs], 1)
        return Macc, row


def load_net(seed):
    m = S0Q("full").eval()
    m.load_state_dict(torch.load(DR.ckpt("Q7-drift", seed), weights_only=True))
    return m


@torch.no_grad()
def traj0(m, t, ctl, zstats=None, gen_seed=0, info=None):
    """As p12_head.traj for any lifetime length; causal controllers receive Poison. -> Ms [Bt, P, D, D], rec0 [Bt, T, c], writes."""
    Bt, T1 = len(t["xp"]), t["xp"].shape[1]
    if info is None:
        info = Poison() if is_causal(ctl) else dict(k=t["k"], change=t["change"], seen=t["seen"], wid=t["wid"])
    m.start_life(Bt, ctl, info, zstats, gen_seed)
    pi = set(t["probes"]) if "probes" in t else set(PROBES)
    st, Ms = None, []
    z = torch.zeros(Bt, 1)
    for j in range(T1 + 1):
        if st is not None:
            m.flushing, m.j = True, j - 1
            st = C.flush(m, st)
            m.flushing = False
            if j in pi:
                Ms.append(st["Macc"])
        if j < T1:
            st = read(m, st, t["xp"][:, j], t["yp"][:, j], t["ids"][:, j], z, 0.0)
    rec = torch.stack(m.rec0, 1) if m.rec0 else torch.stack(m.rec, 1)
    wr = torch.stack(m.writes, 1) if m.writes else None
    return torch.stack(Ms, 1), rec, wr


def probe_e(t, Ms, Gfun):
    """Per-probe e(1-10), e(1-3): [N, P, 2] for any number of probes."""
    e = torch.stack([RF.probe_err(t["xn"][:, i], t["yn"][:, i], t["xq"][:, i], t["yq"][:, i], Gfun(Ms[:, i])) for i in range(Ms.shape[1])], 1)
    return torch.stack([e[..., 1:11].mean(-1), e[..., 1:4].mean(-1)], -1)


# ------------------------------------------------------------------------------------------------ 0-B: extended streams
SMOOTH_SIGMA, SMOOTH_S = 0.3, 256


def true_grad(kk, Sf, a, w, x, U, r, g3=None):
    """Gradient of the noiseless task function at x [N, 1, n, D]. Piecewise-constant families (tree: sign splits; zero gradient almost
    everywhere) use the gradient of the Gaussian-smoothed function (sigma 0.3; antithetic Stein estimate with 256 samples per input,
    projected onto the true subspace, where the smoothed function's gradient lies)."""
    with torch.enable_grad():
        xg = x.detach().clone().requires_grad_(True)
        v = W.values(kk, Sf, a, w, xg, U, r)
        if v.requires_grad:
            g, = torch.autograd.grad(v.sum(), xg)
            return g.detach()
    N, _, n, _ = x.shape
    dl = torch.randn(N, 1, n, SMOOTH_S, D, generator=g3)
    xp = (x[:, :, :, None] + SMOOTH_SIGMA * dl).reshape(N, 1, n * SMOOTH_S, D)
    xm = (x[:, :, :, None] - SMOOTH_SIGMA * dl).reshape(N, 1, n * SMOOTH_S, D)
    df = (W.values(kk, Sf, a, w, xp, U, r) - W.values(kk, Sf, a, w, xm, U, r)).reshape(N, 1, n, SMOOTH_S)
    gs = (df[..., None] * dl).mean(3) / (2 * SMOOTH_SIGMA)
    return W.project(gs, W.proj(U))


def streams1x(kind, N, tag, env, j, n_more=35, n_fresh=64):
    """p12_head.streams1 (identical draws from the stream generator) plus, from an independent generator, 35 more examples of every
    history task, true-function gradients at its 40 observed inputs and at 64 fresh inputs."""
    g = torch.Generator().manual_seed(DR.seed10(f"{tag}/{env}/s{j}", kind))
    g2 = torch.Generator().manual_seed(DR.seed10(f"{tag}/{env}/s{j}/extra", kind))
    g3 = torch.Generator().manual_seed(DR.seed10(f"{tag}/{env}/s{j}/smooth", kind))
    U0, r = W.draw_world(N, g)
    Ut, change, wid, seen, k = H.env_worlds12(env, N, g, U0, r)
    xs, ys, xm, ym, go, gf = [], [], [], [], [], []
    for f in range(P11 // RUN):
        kk = W.TRAIN[int(torch.randint(len(W.TRAIN), (1,), generator=g))]
        Sf = W.draw_family(kk, N, g)
        a, w = W.draw_tasks(kk, Sf, N, RUN, g)
        for i in range(RUN):
            t = f * RUN + i
            ai, wi = a[:, i:i + 1], w[:, i:i + 1]
            x, y, _ = W.observe(kk, Sf, ai, wi, T.SHORT, g, Ut[:, t], r)
            xs.append(x), ys.append(y)
            xe = torch.randn(N, 1, n_more, D, generator=g2)
            ee = torch.randn(N, 1, n_more, generator=g2)
            _, ye, _ = W.observe(kk, Sf, ai, wi, n_more, g2, Ut[:, t], r, x=xe, eps=ee)
            xf = torch.randn(N, 1, n_fresh, D, generator=g2)
            xa = torch.cat([x, xe], 2)
            xm.append(xa), ym.append(torch.cat([y, ye], 2))
            go.append(true_grad(kk, Sf, ai, wi, xa, Ut[:, t], r, g3)), gf.append(true_grad(kk, Sf, ai, wi, xf, Ut[:, t], r, g3))
    xn, yn, xq, yq = [], [], [], []
    for p in PROBES:
        S = W.draw_family(kind, N, g)
        a1, w1 = W.draw_tasks(kind, S, N, 1, g)
        x1, y1, _ = W.observe(kind, S, a1, w1, T.LONG, g, Ut[:, p], r)
        q = torch.randn(N, 1, 16, D, generator=g)
        xn.append(x1[:, 0]), yn.append(y1[:, 0]), xq.append(q[:, 0]), yq.append(W.values(kind, S, a1, w1, q, Ut[:, p], r)[:, 0])
    out = dict(xp=torch.cat(xs, 1), yp=torch.cat(ys, 1), xn=torch.stack(xn, 1), yn=torch.stack(yn, 1), xq=torch.stack(xq, 1),
               yq=torch.stack(yq, 1), ids=W.cyc_ids(N, g, P11 + 1), change=change, wid=wid, seen=seen, k=k, r=r,
               sched=torch.full((N,), j), Up=Ut[:, PROBES])
    out.update(xm=torch.cat(xm, 1), ym=torch.cat(ym, 1), go=torch.cat(go, 1), gf=torch.cat(gf, 1), Ut=Ut)
    return out


_CX = {}


def streamsx(kind, split, env, n_sched=10):
    key = (kind, split, env)
    if key not in _CX:
        parts = [streams1x(kind, H.N_PER // n_sched, H.SPLITS[split], env, j) for j in range(n_sched)]
        _CX[key] = {k: torch.cat([p[k] for p in parts]) for k in parts[0]}
    return _CX[key]


def with_examples(s, n):
    """The stream with n examples per history task (the first 5 are the original ones)."""
    return dict(s, xp=s["xm"][:, :, :n], yp=s["ym"][:, :, :n])


def k_eff(s, probes=PROBES):
    """Tasks already written in the current world (all visits) before each probe: [N, P]."""
    wid = s["wid"]
    return torch.stack([(wid[:, :p] == wid[:, p:p + 1]).sum(1) for p in probes], 1)


def oracle_mean(s, Wt, probes=PROBES):
    """Equal-weight mean of the writes Wt [N, T, D, D] made in the probe's world before the probe; if that world has no writes yet,
    the geometry of the previous world's mean (as omean) -> [N, P, D, D]."""
    wid = s["wid"]
    N = len(wid)
    out, prev = [], torch.zeros(N, D, D)
    for p in probes:
        m = (wid[:, :p] == wid[:, p:p + 1]).float()
        c = m.sum(1)
        M = (Wt[:, :p] * m[..., None, None]).sum(1) / c.clamp(min=1)[:, None, None]
        mp = (wid[:, :p] == wid[:, p - 1:p]).float()
        Mp = (Wt[:, :p] * mp[..., None, None]).sum(1) / mp.sum(1).clamp(min=1)[:, None, None]
        out.append(torch.where((c > 0)[:, None, None], M, Mp))
    return torch.stack(out, 1)


def ideal_writes(s, n_gp=(5, 10, 40), conv=None):
    """Writes [N, T, D, D] of the idealised / conventional writers (unit Frobenius norm, as the network's):
       T5, T10   true-function gradients at the first 5 / 10 observed inputs
       T64       true-function gradients at 64 fresh inputs
       GPn:nr    GP posterior-mean gradient (Phase 10 B3 writer) from n examples, identity map (no recursion)
       GPn:rc    the same through the current oracle-mean geometry, mapped as the conventional rules do (C* = R-evid's eps, s)"""
    out = {}
    go, gf = s["go"], s["gf"]
    agop = lambda g: G.unitF(g.mT @ g)
    out["T5"], out["T10"], out["T64"] = agop(go[:, :, :5]), agop(go[:, :, :10]), agop(gf)
    xm, ym = s["xm"], s["ym"]
    N, Tn = xm.shape[:2]
    for n in n_gp:
        out[f"GP{n}:nr"] = torch.stack([agop(G.gp_grad(xm[:, t, :n], ym[:, t, :n])) for t in range(Tn)], 1)
    if conv is not None:
        wid = s["wid"]
        for n in n_gp:
            wsum, wcnt = torch.zeros(N, 3 * KW, D, D), torch.zeros(N, 3 * KW)
            ar = torch.arange(N)
            M, ws = torch.zeros(N, D, D), []
            for t in range(Tn):
                Q = G.Qeps(G.matpow(M, conv["s"]), conv["eps"]) if t else torch.eye(D).expand(N, D, D)
                A = Q / torch.linalg.eigvalsh(Q)[:, -1].clamp(min=1e-12)[:, None, None]
                Gt = agop(G.gp_grad(xm[:, t, :n], ym[:, t, :n], A))
                ws.append(Gt)
                w = wid[:, t]
                wsum[ar, w] += Gt
                wcnt[ar, w] += 1
                M = wsum[ar, w] / wcnt[ar, w][:, None, None]
                if t + 1 < Tn:
                    w1 = wid[:, t + 1]
                    c1 = wcnt[ar, w1]
                    M = torch.where(((w1 != w) & (c1 > 0))[:, None, None], wsum[ar, w1] / c1.clamp(min=1)[:, None, None], M)
            out[f"GP{n}:rc"] = torch.stack(ws, 1)
    return out


def capture(Gm, Pm):
    """tr(P G) / tr(G): share of the metric's trace inside the true subspace."""
    return (Pm @ Gm).diagonal(dim1=-2, dim2=-1).sum(-1) / Gm.diagonal(dim1=-2, dim2=-1).sum(-1).clamp(min=1e-12)


# ------------------------------------------------------------------------------------------------ 0-C: volatility dose-response
TV = 144
PROBES_V = list(range(4, TV + 1, 4))
HAZ = {"h8": 1 / 8, "h4": 1 / 4, "h2": 1 / 2}
ENVS_V = tuple(f"vol-{h}-{v}" for h in HAZ for v in ("fresh", "rec"))
KWV = 64


def segments_v(env, g):
    """stable U{16..28} -> volatile phase of U{16..48} tasks with a change at its start and per-task change probability h -> a change
    into a final stable world (as svs / svs-rec, longer lifetime). Worlds: fresh (new world each change) or rec (two alternating)."""
    _, h, v = env.split("-")
    ri = lambda lo, hi: int(torch.randint(lo, hi + 1, (1,), generator=g))
    L1, Lv = ri(16, 28), ri(16, 48)
    starts = [0, L1]
    for t in range(L1 + 1, L1 + Lv):
        if float(torch.rand(1, generator=g)) < HAZ[h]:
            starts.append(t)
    starts.append(L1 + Lv)
    worlds = [0]
    for _ in starts[1:]:
        worlds.append(len(worlds) if v == "fresh" else 1 - worlds[-1])
    return list(zip(starts, worlds))


def streams1v(kind, N, tag, env, j):
    g = torch.Generator().manual_seed(DR.seed10(f"{tag}/{env}/s{j}", kind))
    U0, r = W.draw_world(N, g)
    T1 = TV + 1
    Un, _ = DR.draw_many(N, KWV, g, r)
    Un[:, 0] = U0
    wid, change, seen, k = (torch.zeros(N, T1, dtype=torch.long) for _ in range(4))
    for i in range(N):
        segs = segments_v(env, g)
        visited = set()
        for si, (s0, w) in enumerate(segs):
            s1 = segs[si + 1][0] if si + 1 < len(segs) else T1
            wid[i, s0:s1], seen[i, s0:s1], k[i, s0:s1] = w, int(w in visited), torch.arange(s1 - s0)
            change[i, s0] = int(si > 0)
            visited.add(w)
    Ut = Un.gather(1, wid[..., None, None].expand(N, T1, D, W.RMAX))
    xs, ys = [], []
    for f in range(TV // RUN):
        kk = W.TRAIN[int(torch.randint(len(W.TRAIN), (1,), generator=g))]
        Sf = W.draw_family(kk, N, g)
        a, w = W.draw_tasks(kk, Sf, N, RUN, g)
        for i in range(RUN):
            x, y, _ = W.observe(kk, Sf, a[:, i:i + 1], w[:, i:i + 1], T.SHORT, g, Ut[:, f * RUN + i], r)
            xs.append(x), ys.append(y)
    xn, yn, xq, yq = [], [], [], []
    for p in PROBES_V:
        S = W.draw_family(kind, N, g)
        a1, w1 = W.draw_tasks(kind, S, N, 1, g)
        x1, y1, _ = W.observe(kind, S, a1, w1, T.LONG, g, Ut[:, p], r)
        q = torch.randn(N, 1, 16, D, generator=g)
        xn.append(x1[:, 0]), yn.append(y1[:, 0]), xq.append(q[:, 0]), yq.append(W.values(kind, S, a1, w1, q, Ut[:, p], r)[:, 0])
    return dict(xp=torch.cat(xs, 1), yp=torch.cat(ys, 1), xn=torch.stack(xn, 1), yn=torch.stack(yn, 1), xq=torch.stack(xq, 1),
                yq=torch.stack(yq, 1), ids=W.cyc_ids(N, g, T1), change=change.bool(), wid=wid, seen=seen.bool(), k=k, r=r,
                sched=torch.full((N,), j), probes=PROBES_V)


_CV = {}


def streamsv(kind, split, env, n_sched=10):
    key = (kind, split, env)
    if key not in _CV:
        parts = [streams1v(kind, H.N_PER // n_sched, H.SPLITS[split], env, j) for j in range(n_sched)]
        _CV[key] = {k: (torch.cat([p[k] for p in parts]) if torch.is_tensor(parts[0][k]) else parts[0][k]) for k in parts[0]}
    return _CV[key]


# ------------------------------------------------------------------------------------------------ controller sets
SIGS0 = ("evid", "geo")
TDS = (1.0, 2.0, 3.0)
TRS = (0.0, 0.5, 1.0, 2.0)
CRS = ("0", "0.1")
GRID_A = {
    "crec": [f"mem:c:c:e:{cr}:{s}:{td}:{tr}" for s in SIGS0 for td in TDS for tr in TRS for cr in CRS],
    "det-n": [f"mem:c:d:n:{cr}:{s}:{td}:-" for s in SIGS0 for td in TDS for cr in CRS],
    "det-r": [f"mem:c:d:r:{cr}:{s}:{td}:-" for s in SIGS0 for td in TDS for cr in CRS],
    "det-m": [f"mem:c:d:m:{cr}:{s}:{td}:-" for s in SIGS0 for td in TDS for cr in CRS],
}
GRID_C = ["learned", "nassar:0.125:0.3:0.2"] + [f"const:{c}" for c in (0.1, 0.2, 0.3, 0.4, 0.5, 0.7)] + [f"floor:{f}" for f in (0.1, 0.2, 0.3, 0.4)]


def a_specs_b(sel_seed):
    """Split-b / confirmation controllers of 0-A for one seed, from its split-a selection (pre-registered)."""
    c = sel_seed["crec"].split(":")
    cr, sig, td, tr = c[4], c[5], c[6], c[7]
    out = ["learned"]
    for A in "oc":                                                    # the 2 x 2 x 2 factorial (allocation, trigger, identification)
        for T_ in "oc":
            for I in "oe":
                out.append(f"mem:{A}:{T_}:{I}:{cr}:{sig if (A == 'c' or T_ == 'c') else '-'}:{td if A == 'c' else '-'}:{tr if T_ == 'c' else '-'}")
    out += [f"mem:c:c:{I}:{cr}:{sig}:{td}:{tr}" for I in "nrm"]       # matched ablations: recognition trigger, other choice
    out += [sel_seed[f] for f in ("det-n", "det-r", "det-m")]          # tuned simple controls
    out += [f"lrecall2:i:{cr}"]                                        # immediate privileged retrieval (unreachable causally)
    return out


def fname(split, seed, ctl, envs="all"):
    return f"{R0}/{split}/s{seed}/{ctl.replace(':', '_')}@{envs}.pt"


def zstats(seed):
    return H.zstats_for(seed)


def gen_seed(split, seed, env, cls):
    return DR.seed10(f"p12s0/rand/{split}/{env}/{cls}", f"s{seed}")


def run_ctl(seed, split, ctls, envs=ENVS, keep_geom=False, tag="all"):
    m = load_net(seed)
    eps = m.log_eps.exp().item()
    zs = zstats(seed)
    for ctl in ctls:
        out = fname(split, seed, ctl, tag)
        if os.path.exists(out):
            continue
        t0 = time.process_time()
        res = {"meta": dict(ctl=ctl, seed=seed, split=split, eps=eps, envs=list(envs), causal=is_causal(ctl))}
        for env in envs:
            for cls in W.HELD:
                s = H.streams(cls, split, env)
                Ms, rec, _ = traj0(m, s, ctl, zs, gen_seed(split, seed, env, cls))
                res[f"e/{env}/{cls}"] = probe_e(s, Ms, lambda M_: DR.G_native_net(M_, eps))
                res[f"rec/{env}/{cls}"] = rec
                if keep_geom:
                    res[f"M/{env}/{cls}"] = Ms
        res["meta"]["cpu_s"] = time.process_time() - t0
        save(res, out)
        print(time.strftime("%H:%M"), split, seed, ctl, f"{res['meta']['cpu_s']:.0f} cpu-s", flush=True)


def save(res, out):
    os.makedirs(os.path.dirname(out), exist_ok=True)
    torch.save(res, out + ".tmp")
    os.replace(out + ".tmp", out)


def run_b_net(seed, split):
    """0-B network geometries: learned and oracle-mean accumulation, recursive / non-recursive, 5 / 10 examples per task."""
    m = load_net(seed)
    eps = m.log_eps.exp().item()
    for nex in (5, 10):
        for ctl in ("learned", "omean:rec", "omean:nonrec"):
            out = f"{R0}/{split}/s{seed}/B_{ctl.replace(':', '_')}_x{nex}.pt"
            if os.path.exists(out):
                continue
            t0 = time.process_time()
            res = {"meta": dict(ctl=ctl, nex=nex, seed=seed, split=split, eps=eps)}
            for env in ENVS:
                for cls in W.HELD:
                    s = with_examples(streamsx(cls, split, env), nex)
                    Ms, rec, wr = traj0(m, s, ctl)
                    res[f"M/{env}/{cls}"] = Ms
                    res[f"e/{env}/{cls}"] = probe_e(s, Ms, lambda M_: DR.G_native_net(M_, eps))
                    if wr is not None:
                        res[f"W/{env}/{cls}"] = wr
            res["meta"]["cpu_s"] = time.process_time() - t0
            save(res, out)
            print(time.strftime("%H:%M"), "B", split, seed, ctl, nex, f"{res['meta']['cpu_s']:.0f} cpu-s", flush=True)


def run_b_ideal(split):
    """0-B idealised / conventional writers with oracle-mean accumulation (seed-independent) + capture statistics."""
    out = f"{R0}/{split}/B_ideal.pt"
    if os.path.exists(out):
        return
    conv = json.load(open(f"{DR.R11}/drift_tuned.json"))["conv_config"]["R-evid"]
    res, t0 = {}, time.process_time()
    for env in ENVS:
        for cls in W.HELD:
            s = streamsx(cls, split, env)
            wr = ideal_writes(s, conv=conv)
            Pt = s["Ut"][:, :P11] @ s["Ut"][:, :P11].mT
            for name, Wt in wr.items():
                res[f"M:{name}/{env}/{cls}"] = oracle_mean(s, Wt)
                res[f"cap1:{name}/{env}/{cls}"] = capture(Wt, Pt)                       # single writes
            res[f"M:P/{env}/{cls}"] = s["Up"] @ s["Up"].mT
            res[f"keff/{env}/{cls}"] = k_eff(s)
            res[f"Pt/{env}/{cls}"] = Pt
        print(time.strftime("%H:%M"), "B ideal", split, env, flush=True)
    res["meta"] = dict(split=split, cpu_s=time.process_time() - t0, conv=conv)
    save(res, out)


def run_readouts(split, seed):
    """Probe errors of every 0-B geometry under the network's native readout and every Phase 10 downstream readout (DN.DOWN)."""
    out = f"{R0}/{split}/s{seed}/B_readouts.pt"
    if os.path.exists(out):
        return
    eps = load_net(seed).log_eps.exp().item()
    ideal = torch.load(f"{R0}/{split}/B_ideal.pt", weights_only=False)
    geo = {}
    for nex in (5, 10):
        for ctl in ("learned", "omean:rec", "omean:nonrec"):
            r = torch.load(f"{R0}/{split}/s{seed}/B_{ctl.replace(':', '_')}_x{nex}.pt", weights_only=False)
            geo[f"{ctl}:x{nex}"] = {k[2:]: v for k, v in r.items() if k.startswith("M/")}
    names = sorted({k.split("/")[0][2:] for k in ideal if k.startswith("M:")})
    for nm in names:
        geo[nm] = {k.split("/", 1)[1]: v for k, v in ideal.items() if k.startswith(f"M:{nm}/")}
    readouts = {"native": lambda M_: DR.G_native_net(M_, eps)} | {f"d{e:g}:{s_:g}": (lambda e_, s__: lambda M_: DN.down_G(M_, e_, s__))(e, s_) for e, s_ in DN.DOWN}
    readouts["oracle1/32"] = lambda M_: DR.G_down(M_, 1 / 32, 1.0)
    res, t0 = {"meta": dict(split=split, seed=seed, eps=eps)}, time.process_time()
    for env in ENVS:
        for cls in W.HELD:
            s = H.streams(cls, split, env)
            for gname, gd in geo.items():
                for rname, f in readouts.items():
                    if rname == "oracle1/32" and gname != "P":
                        continue
                    res[f"{gname}|{rname}/{env}/{cls}"] = probe_e(s, gd[f"{env}/{cls}"], f)[..., 0]
        print(time.strftime("%H:%M"), "readouts", split, seed, env, flush=True)
    res["meta"]["cpu_s"] = time.process_time() - t0
    save(res, out)


def run_c(seed, split, ctls):
    m = load_net(seed)
    eps = m.log_eps.exp().item()
    for ctl in ctls:
        out = f"{R0}/{split}/s{seed}/C_{ctl.replace(':', '_')}.pt"
        if os.path.exists(out):
            continue
        t0 = time.process_time()
        res = {"meta": dict(ctl=ctl, seed=seed, split=split, eps=eps)}
        for env in ENVS_V:
            for cls in W.HELD:
                s = streamsv(cls, split, env)
                Ms, rec, _ = traj0(m, s, ctl)
                res[f"e/{env}/{cls}"] = probe_e(s, Ms, lambda M_: DR.G_native_net(M_, eps))
                res[f"rec/{env}/{cls}"] = rec
        res["meta"]["cpu_s"] = time.process_time() - t0
        save(res, out)
        print(time.strftime("%H:%M"), "C", split, seed, ctl, f"{res['meta']['cpu_s']:.0f} cpu-s", flush=True)


def run_c_info(split):
    out = f"{R0}/{split}/C_info.pt"
    if os.path.exists(out):
        return
    res = {}
    for env in ENVS_V:
        for cls in W.HELD:
            s = streamsv(cls, split, env)
            for k in ("change", "wid", "seen", "k", "sched"):
                res[f"{k}/{env}/{cls}"] = s[k]
    save(res, out)


def run_d(seed, split):
    """0-D: the split-a selections of the headroom study, frozen, with the ORIGINAL p12_head / p12_head2 code, on p12-conf-s0."""
    sel = json.load(open(f"{H.R12}/head/selected.json"))[str(seed)]
    s2 = json.load(open(f"{H.R12}/head/selected2.json"))
    best = sel["best"]
    causal = best if seed == 0 else {**best, **s2["causal"][str(seed)]}
    ctls = ["learned", best["const"], best["floor"], causal["nassar"], causal["soft:evid"], best["oreset"]]
    m = H2.load_net(seed)
    eps = m.log_eps.exp().item()
    zs = H.zstats_for(seed)
    jobs = [(c, ENVS) for c in ctls] + [(c, (e,)) for e, c in sel["envbest"].items()] + \
           [(s2["opiece"][e]["ctl"], (e,)) for e in CHG]
    for ctl, envs in jobs:
        tag = "all" if len(envs) > 1 else envs[0]
        out = f"{R0}/{split}/s{seed}/D_{ctl.replace(':', '_')}@{tag}.pt"
        if os.path.exists(out):
            continue
        t0 = time.process_time()
        res = {"meta": dict(ctl=ctl, seed=seed, split=split, envs=list(envs), code="p12_head2.CtlQ2 (unchanged)")}
        for env in envs:
            for cls in W.HELD:
                s = H.streams(cls, split, env)
                Ms, rec = H.traj(m, s, ctl, zs if ctl.split(":")[0] in ("soft", "boost", "reset") else None)
                res[f"e/{env}/{cls}"] = H.probe_summary(s, Ms, lambda M_: DR.G_native_net(M_, eps))
        res["meta"]["cpu_s"] = time.process_time() - t0
        save(res, out)
        print(time.strftime("%H:%M"), "D", split, seed, ctl, tag, f"{res['meta']['cpu_s']:.0f} cpu-s", flush=True)


def run_info(split):
    out = f"{R0}/{split}/info.pt"
    if os.path.exists(out):
        return
    res = {}
    for env in ENVS:
        for cls in W.HELD:
            s = H.streams(cls, split, env)
            for k in ("change", "wid", "seen", "k", "sched"):
                res[f"{k}/{env}/{cls}"] = s[k]
    save(res, out)


def run_refs(split):
    out = f"{R0}/{split}/refs.pt"
    if os.path.exists(out):
        return
    res = {}
    for env in ENVS:
        for cls in W.HELD:
            s = H.streams(cls, split, env)
            N = len(s["xp"])
            res[f"identity/{env}/{cls}"] = probe_e(s, torch.zeros(N, len(PROBES), D, D), lambda M: DR.G_down(M, 1.0, 1.0))
            res[f"oracle/{env}/{cls}"] = probe_e(s, s["Up"] @ s["Up"].mT, lambda M: DR.G_down(M, 1 / 32, 1.0))
    save(res, out)


if __name__ == "__main__":
    torch.set_num_threads(1)
    a = sys.argv
    job = a[1]
    if job == "agrid":                       # agrid SEED FAMILY [i/n]   split a selection grid of 0-A
        fam = GRID_A[a[3]]
        if len(a) > 4:
            i, n = map(int, a[4].split("/"))
            fam = fam[i::n]
        run_ctl(int(a[2]), "a", fam)
    elif job == "actl":                      # actl SEED SPLIT CTL[,CTL]
        run_ctl(int(a[2]), a[3], a[4].split(","))
    elif job == "bnet":                      # bnet SEED SPLIT
        run_b_net(int(a[2]), a[3])
    elif job == "bideal":
        run_b_ideal(a[2])
    elif job == "readouts":
        run_readouts(a[3], int(a[2]))
    elif job == "c":                         # c SEED SPLIT CTL[,CTL]
        run_c(int(a[2]), a[3], a[4].split(","))
    elif job == "cinfo":
        run_c_info(a[2])
    elif job == "d":
        run_d(int(a[2]), a[3])
    elif job == "info":
        run_info(a[2])
    elif job == "refs":
        run_refs(a[2])
    else:
        raise SystemExit(f"unknown job {job}")
    print("done", a[1:])
