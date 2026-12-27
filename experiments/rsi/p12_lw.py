"""Phase 12 learned geometry writer (LW), approved 2026-12-26. Plan: research/rsi_phase12_lw_plan.md.

A small learned residual writer replaces the Q7-drift network's per-task geometry write G_task. Everything else is frozen: the
predictor (backbone, bank, editors), the rate network q_net (eta) and the recursion strength eps (log_eps, Q = (Macc + eps I) /
(|Macc|_F + eps)). The writer is trained only through future-task prediction error, with no true gradients, hidden subspaces or
environment identities as supervision. Its inputs are the task's 5 labelled examples, the existing geometry Macc and the network's
own per-example prediction gradients g_i (the gradients its native write is built from).

Writers (both O(D)-equivariant, so they cannot memorise world coordinates):
  dir  (the experiment)  per-example corrected gradients g_i' = g_i/rms + sum_b c_ib v_ib, where v_ib are 7 vectors built from
       the inputs (x_i, g_i, M x_i, M g_i, b, M b, mean g; b = mean_j yc_j x_j, M = unitF(Macc)) and c_ib come from an MLP on
       rotation invariants (Gram entries, standardised y). Write = unitF(sum_i g_i' g_i'^T). This can change the directions.
  rw   (control)  reweights the eigen-directions of the network's own write: G' = unitF(U diag(lam * exp(h)) U^T), with
       Gnet = U diag(lam) U^T and h_k from an MLP on per-direction invariants. The directions cannot change.
Untrained-writer control: the same writer at its initialisation (last layer scaled by 0.1), never trained.

Training objective: future-task prediction error of the downstream GP that every evaluation uses, with the fixed Stage 0-E readout
R* = d0.125:0.5. After task t is written, the geometry M_t is scored on task t+1, a history task of a training family the writer has
not yet seen: GP prediction error on 16 query points after 1..10 examples (its 5 stored examples plus 5 more drawn from the same
function), averaged. The labels of future tasks are the only supervision. The gradient reaches the writer through the
accumulation M_t = (1 - eta_t) M_{t-1} + eta_t G'_t (eta detached: the rate network is frozen). The network's own learning in later
tasks runs in the writer-modified geometry (the recursion is realised in the forward pass) but is not differentiated through.

Usage:
  .venv/bin/python p12_lw.py profile SEED KIND                          time training steps and one evaluation
  .venv/bin/python p12_lw.py train SEED KIND STEPS                      -> results/rsi/p12/lw/train/{KIND}_{SEED}/
  .venv/bin/python p12_lw.py eval SEED SPLIT ARM[,ARM...]               -> results/rsi/p12/lw/{SPLIT}/s{SEED}/{ARM}.pt
  .venv/bin/python p12_lw.py dec SPLIT                                  item-6 corrected decomposition -> {SPLIT}/dec.pt
ARMs: net | dir@STEP | rw@STEP | dir-ns@STEP (writer, the network's recorded eta schedule) | wqp:0.5 (Stage 0-E rule) |
      dirdiag@STEP (review item 6, evaluation-only, split b: trained dir writer with off-diagonal components in the original write's
      eigenbasis removed). Confirmation (c1) writer evaluations verify the checkpoint SHA-256 against frozen.json first.
"""
import hashlib
import json
import math
import os
import sys
import time

import torch
import torch.nn as nn
import torch.nn.functional as F

import p4_model as PM
import p4_tasks as T
import p6_cross as C
import p6_refs as RF
import p6_tasks as W
import p10_down as DN
import p10_geom as G
import p12_head as H
import p12_s0 as S
import p12_s0e as E
from p2_tasks import ERR_NORM, NOISE
from p4_eval import read

RL = f"{H.R12}/lw"
D, P11, PROBES, RUN = S.D, S.P11, S.PROBES, S.RUN
ENVS, CLS, SEEDS = S.ENVS, W.HELD, (0, 1, 2)
TRAIN_TAG = "p12-lw-train"
CONF_TAG = "p12-conf-s1"                 # reserved independent confirmation worlds: registered only by confirm()
RSTAR = "d0.125:0.5"                     # Stage 0-E R* (selected on split a for every seed); fixed for every arm
EPS_R, S_R = 0.125, 0.5
N_EXTRA, N_Q = 5, 16
PER_ENV = 6                              # training streams per environment per step (42 per step)
LR, CLIP, CK_EVERY = 2e-3, 1.0, 250


# ------------------------------------------------------------------------------------------------ writers
def tri(n):
    return torch.triu_indices(n, n)


class DirWriter(nn.Module):
    NV = 7

    def __init__(self, seed, hid=64, init_scale=0.1):
        super().__init__()
        gen = torch.Generator().manual_seed(1_000 + seed)
        self.iu = tri(self.NV)
        ni = 2 * (len(self.iu[0]) + 2)
        self.mlp = nn.Sequential(nn.Linear(ni, hid), nn.GELU(), nn.Linear(hid, hid), nn.GELU(), nn.Linear(hid, self.NV))
        init_params(self, gen, init_scale)

    def forward(self, x, y, g, Mcur, Gnet):
        B, n, _ = x.shape
        gh = g / g.square().sum(-1).mean(1).sqrt().clamp(min=1e-9)[:, None, None]
        Mh = unit_or_zero(Mcur)
        yb, sd = y.mean(1, keepdim=True), y.std(1, keepdim=True)
        yc = (y - yb) / (sd + 1e-3)
        b = (yc[..., None] * x).mean(1)                                       # [B, D]
        gb = gh.mean(1)
        bx = lambda v: v[:, None].expand(B, n, D)
        bM = (b[:, None] @ Mh)[:, 0]
        V = torch.stack([x, gh, x @ Mh, gh @ Mh, bx(b), bx(bM), bx(gb)], 2)   # [B, n, 7, D]
        gram = (V @ V.mT)[..., self.iu[0], self.iu[1]]                       # [B, n, 28]
        inv = torch.cat([gram, yc[..., None], sd.expand(B, n)[..., None]], -1)
        ctx = inv.mean(1, keepdim=True).expand_as(inv)
        c = self.mlp(torch.cat([inv, ctx], -1))                               # [B, n, 7]
        gp = gh + (c[..., None] * V).sum(2)
        return G.unitF(gp.mT @ gp)


class RwWriter(nn.Module):
    NF = 5

    def __init__(self, seed, hid=64, init_scale=0.1):
        super().__init__()
        gen = torch.Generator().manual_seed(2_000 + seed)
        self.mlp = nn.Sequential(nn.Linear(2 * self.NF, hid), nn.GELU(), nn.Linear(hid, hid), nn.GELU(), nn.Linear(hid, 1))
        init_params(self, gen, init_scale)

    def forward(self, x, y, g, Mcur, Gnet):
        lam, U = torch.linalg.eigh(0.5 * (Gnet + Gnet.mT))                     # Gnet is detached input: no gradient through eigh
        lam = lam.clamp(min=0)
        Mh = unit_or_zero(Mcur)
        gh = g / g.square().sum(-1).mean(1).sqrt().clamp(min=1e-9)[:, None, None]
        yc = (y - y.mean(1, keepdim=True)) / (y.std(1, keepdim=True) + 1e-3)
        px, pg = x @ U, gh @ U                                                # coordinates in the eigenbasis [B, n, D]
        f = torch.stack([lam, (U * (Mh @ U)).sum(1), px.square().mean(1), (yc[..., None] * px).mean(1).square(),
                         pg.square().mean(1)], -1)                           # [B, D, 5]
        h = self.mlp(torch.cat([f, f.mean(1, keepdim=True).expand_as(f)], -1))[..., 0].clamp(-6, 6)
        return G.unitF(U @ torch.diag_embed(lam * h.exp()) @ U.mT)


WRITERS = {"dir": DirWriter, "rw": RwWriter}


class DiagAblate(nn.Module):
    """Evaluation-only directional ablation (review item 6): the trained writer's write with its off-diagonal components in the
    eigenbasis of the original network write removed, then renormalised. Same trained architecture, no direction changes."""

    def __init__(self, writer):
        super().__init__()
        self.inner = writer

    def forward(self, x, y, g, Mcur, Gnet):
        Gw = self.inner(x, y, g, Mcur, Gnet)
        _, U = torch.linalg.eigh(0.5 * (Gnet + Gnet.mT))
        dg = torch.diagonal(U.mT @ Gw @ U, dim1=-2, dim2=-1).clamp(min=0)
        return G.unitF(U @ torch.diag_embed(dg) @ U.mT)


def init_params(mod, gen, init_scale):
    for m in mod.modules():
        if isinstance(m, nn.Linear):
            bound = 1 / math.sqrt(m.in_features)
            m.weight.data = (torch.rand(m.weight.shape, generator=gen) * 2 - 1) * bound
            m.bias.data = (torch.rand(m.bias.shape, generator=gen) * 2 - 1) * bound
    last = [m for m in mod.modules() if isinstance(m, nn.Linear)][-1]
    last.weight.data *= init_scale
    last.bias.data *= init_scale


def unit_or_zero(M):
    n = M.flatten(1).norm(dim=1)[:, None, None]
    return torch.where(n > 1e-12, M / n.clamp(min=1e-12), torch.zeros_like(M))


# ------------------------------------------------------------------------------------------------ network with a writer
class LW(E.EQ):
    """mode 'net': the original network (Stage 0-E 'learned' path, bit-identical). mode 'w': the writer replaces G_task."""

    def start_life(self, Bt, mode, info, zstats=None, gen_seed=0):
        super().start_life(Bt, "learned", info, zstats, gen_seed)
        self.wmode = mode
        self.Md, self.Mlist, self.Gwl = torch.zeros(Bt, D, D), [], []

    def close(self, st):
        if self.wmode == "net":
            return super().close(st)
        out = PM.Multi.close(self, st)
        if not self.flushing:
            out.update(Macc=st["Macc"], Q=st["Q"])
            return out
        g, msk = self.ex_grads(st)
        n = int(st["cnt"].max())
        gm = g * msk[..., None]
        Gnet = G.unitF(gm.mT @ gm)
        eta_net, _ = self.rate(st)
        eta = eta_net.clamp(0, 1) if self.ns is None else self.ns[:, self.j]
        on = st["on"] > 0
        with torch.set_grad_enabled(self.train_w):
            Mcur = self.Md if self.train_w else st["Macc"]
            Gw = self.writer(st["xs"][:, :n], st["ys"][:, :n], g[:, :n], Mcur, Gnet)
            Md = (1 - eta)[:, None, None] * Mcur + eta[:, None, None] * Gw
            Md = torch.where(on[:, None, None], Md, Mcur)
        self.Md = Md
        if self.train_w:
            self.Mlist.append(Md)
            self.Gwl.append(Gw)
        Macc = Md.detach()
        self.writes.append(Gw.detach())
        self.etas.append(torch.where(on, eta, torch.zeros_like(eta)))
        out.update(Macc=Macc, Q=torch.where(on[:, None, None], self.Qof(Macc), st["Q"]))
        return out


def load_lw(seed, writer=None, ns=None):
    m = LW("full").eval()
    m.load_state_dict(torch.load(S.DR.ckpt("Q7-drift", seed), weights_only=True))
    for p in m.parameters():
        p.requires_grad_(False)
    m.writer, m.ns, m.train_w = writer, ns, False
    return m


def traj(m, s, mode, train=False):
    """-> Ms at the probes [N, 18, D, D] (detached) and, when training, the differentiable geometry after every task."""
    Bt, T1 = s["xp"].shape[:2]
    m.start_life(Bt, mode, S.Poison())
    m.train_w = train
    st, Ms = None, []
    z = torch.zeros(Bt, 1)
    with torch.no_grad():
        for j in range(T1 + 1):
            if st is not None:
                m.flushing, m.j = True, j - 1
                st = C.flush(m, st)
                m.flushing = False
                if j in PROBES:
                    Ms.append(st["Macc"])
            if j < T1:
                st = read(m, st, s["xp"][:, j], s["yp"][:, j], s["ids"][:, j], z, 0.0)
    return torch.stack(Ms, 1), m.Mlist


# ------------------------------------------------------------------------------------------------ differentiable readout and GP
class SqrtPSD(torch.autograd.Function):
    """Matrix square root of a symmetric PSD matrix: forward exactly as p10_geom.matpow(., 0.5); backward by the Daleckii-Krein
    formula with the sqrt divided difference 1 / (sqrt(l_i) + sqrt(l_j)), finite at repeated eigenvalues (capped at 1 / FLOOR)."""
    FLOOR = 1e-3

    @staticmethod
    def forward(ctx, A):
        lam, U = torch.linalg.eigh(0.5 * (A + A.mT))
        f = lam.clamp(min=0).sqrt()
        ctx.save_for_backward(U, f)
        return U @ torch.diag_embed(f) @ U.mT

    @staticmethod
    def backward(ctx, gY):
        U, f = ctx.saved_tensors
        Lm = 1.0 / (f[..., :, None] + f[..., None, :]).clamp(min=SqrtPSD.FLOOR)
        gs = U.mT @ (0.5 * (gY + gY.mT)) @ U
        return U @ (Lm * gs) @ U.mT


def rstar_diff(M):
    """DN.down_G(M, 0.125, 0.5), differentiable."""
    A = G.unitF(0.5 * (M + M.mT))
    Mh = G.unitF(SqrtPSD.apply(A))
    Q = G.Qeps(Mh, EPS_R)
    Gm = Q @ Q
    return Gm / torch.linalg.eigvalsh(Gm)[:, -1].clamp(min=1e-12)[:, None, None]


def kern_G(A, B, Gm, ell):
    d = A[:, :, None] - B[:, None]                                            # [N, a, b, D]
    sq = ((d @ Gm[:, None]) * d).sum(-1)
    return RF.AMP * torch.exp(-0.5 * sq / ell ** 2)


def gp_err_diff(xn, yn, xq, yq, Gm):
    """RF.probe_err with the metric applied as a quadratic form (no matrix square root): errors after 0..n examples [N, n+1]."""
    out = [(yq.square().mean(1) / ERR_NORM)]
    for n in range(1, xn.shape[1] + 1):
        X, y = xn[:, :n], yn[:, :n]
        mus, levs = [], []
        for ell in RF.ELLS:
            K = kern_G(X, X, Gm, ell) + NOISE ** 2 * torch.eye(n)
            L = torch.linalg.cholesky(K)
            al = torch.cholesky_solve(y[..., None], L)[..., 0]
            levs.append(-0.5 * (y * al).sum(1) - torch.log(torch.diagonal(L, dim1=1, dim2=2)).sum(1))
            mus.append((kern_G(xq, X, Gm, ell) @ al[..., None])[..., 0])
        w = torch.softmax(torch.stack(levs, 1), 1)
        m = (w[:, :, None] * torch.stack(mus, 1)).sum(1)
        out.append((m - yq).square().mean(1) / ERR_NORM)
    return torch.stack(out, 1)


def lw_loss(Mlist, s):
    """Future-task loss: geometry after tasks 1..71 scored on tasks 2..72 (e(1-10) of the GP with readout R*)."""
    Md = torch.stack(Mlist[:-1], 1)                                           # [B, 71, D, D]
    B, T_ = Md.shape[:2]
    Gm = rstar_diff(Md.flatten(0, 1))
    xe, ye = s["xe"][:, 1:].flatten(0, 1), s["ye"][:, 1:].flatten(0, 1)
    xq, yq = s["xq"][:, 1:].flatten(0, 1), s["yq"][:, 1:].flatten(0, 1)
    e = gp_err_diff(xe, ye, xq, yq, Gm)
    return e[:, 1:].mean()


# ------------------------------------------------------------------------------------------------ training streams (no probes)
def streams_train1(N, tag, env, j):
    g = torch.Generator().manual_seed(S.DR.seed10(f"{tag}/{env}/s{j}", "train"))
    g2 = torch.Generator().manual_seed(S.DR.seed10(f"{tag}/{env}/s{j}/extra", "train"))
    U0, r = W.draw_world(N, g)
    Ut, change, wid, seen, k = H.env_worlds12(env, N, g, U0, r)
    xs, ys, xe, ye, xq, yq = [], [], [], [], [], []
    for f in range(P11 // RUN):
        kk = W.TRAIN[int(torch.randint(len(W.TRAIN), (1,), generator=g))]
        Sf = W.draw_family(kk, N, g)
        a, w = W.draw_tasks(kk, Sf, N, RUN, g)
        for i in range(RUN):
            t = f * RUN + i
            ai, wi = a[:, i:i + 1], w[:, i:i + 1]
            x, y, _ = W.observe(kk, Sf, ai, wi, T.SHORT, g, Ut[:, t], r)
            x2 = torch.randn(N, 1, N_EXTRA, D, generator=g2)
            e2 = torch.randn(N, 1, N_EXTRA, generator=g2)
            _, y2, _ = W.observe(kk, Sf, ai, wi, N_EXTRA, g2, Ut[:, t], r, x=x2, eps=e2)
            q = torch.randn(N, 1, N_Q, D, generator=g2)
            xs.append(x), ys.append(y)
            xe.append(torch.cat([x, x2], 2)), ye.append(torch.cat([y, y2], 2))
            xq.append(q), yq.append(W.values(kk, Sf, ai, wi, q, Ut[:, t], r))
    return dict(xp=torch.cat(xs, 1), yp=torch.cat(ys, 1), ids=W.cyc_ids(N, g, P11 + 1), xe=torch.cat(xe, 1), ye=torch.cat(ye, 1),
                xq=torch.cat(xq, 1), yq=torch.cat(yq, 1))


def train_batch(seed, step):
    parts = [streams_train1(PER_ENV, f"{TRAIN_TAG}/{seed}/{step}", env, 0) for env in ENVS]
    return {k: torch.cat([p[k] for p in parts]) for k in parts[0]}


# ------------------------------------------------------------------------------------------------ train
def tdir(seed, kind):
    return f"{RL}/train/{kind}_{seed}"


def train(seed, kind, steps):
    torch.set_num_threads(1)
    out = tdir(seed, kind)
    os.makedirs(out, exist_ok=True)
    wr = WRITERS[kind](seed)
    m = load_lw(seed, wr)
    net_sd = {k: v.clone() for k, v in m.state_dict().items() if not k.startswith("writer.")}
    torch.save(wr.state_dict(), f"{out}/step_000000.pt")
    opt = torch.optim.Adam(wr.parameters(), lr=LR)
    log, t0 = [], time.process_time()
    for step in range(1, steps + 1):
        s = train_batch(seed, step)
        _, Ml = traj(m, s, "w", train=True)
        loss = lw_loss(Ml, s)
        opt.zero_grad()
        loss.backward()
        gn = torch.nn.utils.clip_grad_norm_(wr.parameters(), CLIP).item()
        opt.step()
        log.append(dict(step=step, loss=loss.item(), gnorm=gn))
        if step % 25 == 0:
            print(time.strftime("%H:%M"), kind, seed, step, f"loss {sum(l['loss'] for l in log[-25:]) / 25:.4f}", f"g {gn:.3f}",
                  f"{time.process_time() - t0:.0f} cpu-s", flush=True)
        if step % CK_EVERY == 0 or step == steps:
            torch.save(wr.state_dict(), f"{out}/step_{step:06d}.pt")
    for k, v in m.state_dict().items():                                       # the network is frozen: verify it is unchanged
        if not k.startswith("writer."):
            assert torch.equal(v, net_sd[k]), k
    json.dump(dict(seed=seed, kind=kind, steps=steps, lr=LR, per_env=PER_ENV, cpu_s=time.process_time() - t0, log=log,
                   network_unchanged=True), open(f"{out}/done.json", "w"))


# ------------------------------------------------------------------------------------------------ evaluation
def load_writer(seed, kind, step, verify=False):
    path = f"{tdir(seed, kind)}/step_{step:06d}.pt"
    if verify:
        verify_ckpt(seed, kind, step, path)
    wr = WRITERS[kind](seed)
    wr.load_state_dict(torch.load(path, weights_only=True))
    return wr.eval()


class HashMismatch(RuntimeError):
    pass


def verify_ckpt(seed, kind, step, path):
    """Review item 1: before every confirmation evaluation, the checkpoint must be one frozen in frozen.json with the same SHA-256."""
    fz = json.load(open(f"{RL}/frozen.json"))
    key = path.split("/lw/")[1]
    if step not in (0, fz["selected"][str(seed)][kind]):
        raise HashMismatch(f"{key}: step {step} is not a frozen selection")
    if key not in fz["sha256"] or fz["sha256"][key] != sha(path):
        raise HashMismatch(f"{key}: SHA-256 does not match frozen.json")


def eval_streams(cls, split, env):
    return H.streams(cls, split, env)


def fname_eval(split, seed, arm):
    return f"{RL}/{split}/s{seed}/{arm.replace(':', '_').replace('@', '_')}.pt"


def run_eval(seed, split, arms):
    if split == "c1":
        register_conf()
    eps = None
    for arm in arms:
        out = fname_eval(split, seed, arm)
        if os.path.exists(out):
            continue
        t0 = time.process_time()
        res = {"meta": dict(seed=seed, split=split, arm=arm, readouts=[RSTAR, "native"])}
        base, _, step = arm.partition("@")
        for env in ENVS:
            ns_all = None
            if base == "dir-ns":
                ns_all = torch.load(E.fname_net(split, seed, 5), weights_only=True) if split != "c1" else None
            for cls in CLS:
                s = eval_streams(cls, split, env)
                if base == "net":
                    m = load_lw(seed)
                    Ms, _ = traj(m, s, "net")
                elif base.startswith("wqp") or base == "wpow:2":
                    m = E.load_net(seed)
                    Ms, _, _ = S.traj0(m, s, f"wr:{base}", info=S.Poison())
                else:
                    kind = "dir" if base in ("dir-ns", "dirdiag") else base
                    if base == "dirdiag":
                        assert split in ("a", "b"), "the directional ablation is an evaluation-only analysis on split b"
                    ns = None
                    if base == "dir-ns":
                        ns = ns_all[f"eta/{env}/{cls}"] if ns_all is not None else net_etas(seed, s)
                    wr = load_writer(seed, kind, int(step), verify=(split == "c1"))
                    if base == "dirdiag":
                        wr = DiagAblate(wr)
                    m = load_lw(seed, wr, ns)
                    Ms, _ = traj(m, s, "w")
                eps = m.log_eps.exp().item()
                res[f"M/{env}/{cls}"] = Ms
                for nm in (RSTAR, "native"):
                    res[f"{nm}/{env}/{cls}"] = S.probe_e(s, Ms, E.readout_fn(nm, eps))
                res[f"keff/{env}/{cls}"], res[f"r/{env}/{cls}"] = S.k_eff(s), s["r"]
                res[f"sched/{env}/{cls}"], res[f"pchange/{env}/{cls}"] = s["sched"], s["change"][:, PROBES]
                pi = torch.tensor(PROBES)                                     # review item 3: recovery since the latest change
                res[f"since/{env}/{cls}"], res[f"ret/{env}/{cls}"] = s["k"][:, pi], s["seen"][:, pi]
                res[f"afterchg/{env}/{cls}"] = s["change"].long().cumsum(1)[:, pi] > 0
        res["meta"]["cpu_s"] = time.process_time() - t0
        E.save(res, out)
        print(time.strftime("%H:%M"), "eval", split, seed, arm, f"{res['meta']['cpu_s']:.0f} cpu-s", flush=True)


def net_etas(seed, s):
    m = load_lw(seed)
    traj(m, s, "net")
    return torch.stack(m.etas, 1)


def register_conf():
    """The reserved confirmation worlds are generated only after the design and checkpoints are frozen."""
    fz = f"{RL}/frozen.json"
    assert os.path.exists(fz), "confirmation worlds are locked until frozen.json exists"
    H.SPLITS["c1"] = CONF_TAG


def sha(path):
    return hashlib.sha256(open(path, "rb").read()).hexdigest()


# ------------------------------------------------------------------------------------------------ section 6: corrected decomposition
DEC_RO = (RSTAR, "d1:1")                  # fixed readouts: the same for every geometry and every cell
DEC_TAU = 0.05


def rand_psd(N, P, rank, seed):
    g = torch.Generator().manual_seed(seed)
    A = torch.randn(N, P, D, rank, generator=g)
    return G.unitF(A @ A.mT)


def run_dec(split):
    """Evaluation only. Decomposition cells for the network geometry (N5-NS, seeds 0-2), the identity and random geometries, with
    fixed readouts. -> {RL}/{split}/dec.pt with errors e(1-10) [N, 18] per geometry | cell | readout / env / class."""
    out = f"{RL}/{split}/dec.pt"
    if os.path.exists(out):
        return
    assert split in ("b", "c0")
    t0 = time.process_time()
    res = {"meta": dict(split=split, readouts=DEC_RO, tau=DEC_TAU, cells=E.DEC_CELLS)}
    nets = {sd: torch.load(E.fname_net(split, sd, 5), weights_only=True) for sd in SEEDS}
    for ie, env in enumerate(ENVS):
        for ic, cls in enumerate(CLS):
            s = H.streams(cls, split, env)
            N = len(s["xp"])
            Pn = s["Up"] @ s["Up"].mT
            geoms = {f"net{sd}": nets[sd][f"M/{env}/{cls}"] for sd in SEEDS}
            geoms["I"] = torch.eye(D).expand(N, len(PROBES), D, D).clone()
            geoms["rand4"] = rand_psd(N, len(PROBES), 4, 7_000 + 10 * ie + ic)
            geoms["rand2"] = rand_psd(N, len(PROBES), 2, 8_000 + 10 * ie + ic)
            for gname, X in geoms.items():
                Xn = G.unitF(E.sym(X))
                res[f"off|{gname}/{env}/{cls}"] = 1 - (Pn * Xn).sum((-1, -2)) / torch.diagonal(Xn, dim1=-2, dim2=-1).sum(-1).clamp(min=1e-12)
                for c in E.DEC_CELLS:
                    Xc = X if c == "" else (Pn if c == "OMW" else E.correct(X, Pn, c, DEC_TAU))
                    for ro in DEC_RO:
                        res[f"{gname}|{c}|{ro}/{env}/{cls}"] = S.probe_e(s, Xc, E.readout_fn(ro, None))[..., 0]
            res[f"keff/{env}/{cls}"], res[f"r/{env}/{cls}"], res[f"sched/{env}/{cls}"] = S.k_eff(s), s["r"], s["sched"]
    res["meta"]["cpu_s"] = time.process_time() - t0
    E.save(res, out)
    print(time.strftime("%H:%M"), "dec", split, f"{res['meta']['cpu_s']:.0f} cpu-s", flush=True)


# ------------------------------------------------------------------------------------------------ profile
def profile(seed, kind):
    torch.set_num_threads(1)
    t0 = time.process_time()
    s = train_batch(seed, 10 ** 6)
    tg = time.process_time() - t0
    wr = WRITERS[kind](seed)
    m = load_lw(seed, wr)
    opt = torch.optim.Adam(wr.parameters(), lr=LR)
    ts = []
    for _ in range(3):
        t1 = time.process_time()
        _, Ml = traj(m, s, "w", train=True)
        t2 = time.process_time()
        loss = lw_loss(Ml, s)
        t3 = time.process_time()
        opt.zero_grad()
        loss.backward()
        opt.step()
        ts.append((t2 - t1, t3 - t2, time.process_time() - t3))
    gn = sum(p.grad.norm() ** 2 for p in wr.parameters()).sqrt().item()
    print(f"batch gen {tg:.2f}s; traj / loss / backward per step:", [f"{a:.2f}/{b:.2f}/{c:.2f}" for a, b, c in ts], "loss", loss.item(),
          "grad", gn)
    t4 = time.process_time()
    se = eval_streams(CLS[0], "a", ENVS[0])
    t5 = time.process_time()
    m.train_w = False
    Ms, _ = traj(m, se, "w")
    t6 = time.process_time()
    S.probe_e(se, Ms, E.readout_fn(RSTAR, m.log_eps.exp().item()))
    print(f"eval streams {t5 - t4:.2f}s, traj {t6 - t5:.2f}s, probes {time.process_time() - t6:.2f}s per (env, class)")


if __name__ == "__main__":
    a = sys.argv
    if a[1] == "profile":
        profile(int(a[2]), a[3])
    elif a[1] == "train":
        train(int(a[2]), a[3], int(a[4]))
    elif a[1] == "eval":
        run_eval(int(a[2]), a[3], a[4].split(","))
    elif a[1] == "dec":
        run_dec(a[2])
    else:
        raise SystemExit(__doc__)
