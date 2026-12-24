"""Phase 7 model (research/rsi_phase7_plan.md): the Phase 4-6 bank (p4_model.Multi, mode bankAI) plus a lifetime-written input metric Q.

Lifetime state gains Macc [D, D] (an accumulated, normalised input-gradient outer product) and Q [D, D] (symmetric, Q = I at the start
of every lifetime). Every path's features become phi(Q x): the fresh learner and every slot learn every later task in the geometry
the network itself has written. No gradient update happens inside a lifetime; Q changes only through the network's own write at each
task end:
  1. G_task = sum over the task's stored examples of g g^T, g = d prediction / d x (the responsibility-weighted mixture of the
     paths' posterior predictions, through Q and the backbone; first-order, detached, like the adapter gradient). Normalised to
     unit Frobenius norm.
  2. Macc <- (1 - eta) Macc + eta G_task, eta = sigmoid(logit(1 / (N + 1)) + q_net(context)): a running mean at initialisation,
     with a learned, state-dependent rate (context: task count, fresh-learner responsibility; the slot editor's ctx features).
  3. Q = (Macc + eps I) / (|Macc|_F + eps), eps = exp(log_eps) learned (init e^2: Q starts close to I). Macc = 0 gives Q = I.
Meta-parameters (q_net, log_eps) are trained by the outer loop only, like every other editor.

Modes: Q7 (accumulating, as above); Q7r (ablation: Macc is replaced by the last task's G_task at every write, so Q never holds more than
one task; eta = 1); N7 is plain bankAI (no Q) trained on the Phase 7 streams. Arch names: p7-Q7-SEED, p7-Q7r-SEED, p7-N7-SEED.
"""
import math

import torch
import torch.nn as nn
import torch.nn.functional as F

import p4_model as PM
from p2_tasks import D, IDS
from p3_model import ID0, MARK, USE, X, Y

FEAT, HID, R, SCR = PM.FEAT, PM.HID, PM.R, PM.SCR


class MultiQ(PM.Multi):
    def __init__(self, qmode, seed=None):
        super().__init__("bankAI", seed)
        assert qmode in ("Q7", "Q7r")
        self.qmode = qmode
        self.q_net = nn.Sequential(nn.Linear(6, 16), nn.GELU(), nn.Linear(16, 1))
        nn.init.zeros_(self.q_net[-1].weight), nn.init.zeros_(self.q_net[-1].bias)
        self.log_eps = nn.Parameter(torch.tensor(2.0))

    # ------------------------------------------------------------------ Q
    def Qof(self, Macc):
        eps = self.log_eps.exp()
        nrm = Macc.flatten(1).norm(dim=1)[:, None, None]
        return (Macc + eps * torch.eye(D)) / (nrm + eps)

    def phi(self, x, A, B, Q=None):
        if Q is not None:
            sh = x.shape
            x = (x.reshape(sh[0], -1, D) @ Q).reshape(sh)          # Q symmetric
        return super().phi(x, A, B)

    def init_state(self, Bt):
        st = super().init_state(Bt)
        st.update(Macc=torch.zeros(Bt, D, D), Q=torch.eye(D).expand(Bt, D, D).clone(), Qt=torch.eye(D).expand(Bt, D, D).clone())
        return st

    def begin(self, life, mark, use):
        out = super().begin(life, mark, use)
        out["Qt"] = life["Q"]
        return out

    def task_agop(self, st):
        """Normalised input-gradient outer product of the mixed posterior prediction on the task's stored examples (detached)."""
        with torch.enable_grad():
            x = st["xs"].detach().requires_grad_(True)               # [Bt, SCR, D]
            f = self.phi(x, st["Ab"].detach(), st["Bb"].detach(), st["Qt"].detach())   # [Bt, M+1, SCR, F]
            p = (f * st["v"].detach()[:, :, None]).sum(-1) + self.base(f)
            w = torch.softmax(st["ell"].detach(), 1)[:, :, None]
            m = (torch.arange(SCR)[None] < st["cnt"][:, None]).float()
            pred = ((w * p).sum(1) * m).sum()
            g, = torch.autograd.grad(pred, x)
        G = (g[..., :, None] * g[..., None, :]).sum(1)                # [Bt, D, D]
        return (G / G.flatten(1).norm(dim=1).clamp(min=1e-9)[:, None, None]).detach()

    def close(self, st):
        out = super().close(st)
        on = st["on"] > 0
        G = self.task_agop(st)
        if self.qmode == "Q7":
            r0 = torch.softmax(st["ell"], 1)[:, :1]
            c = self.ctx(st["N"][:, None] + 1, r0, st["N"])            # [Bt, 1, 6]
            base = torch.logit((1.0 / (st["N"] + 1)).clamp(1e-4, 1 - 1e-4))
            eta = torch.sigmoid(base + self.q_net(c)[:, 0, 0])
            Macc = (1 - eta)[:, None, None] * st["Macc"] + eta[:, None, None] * G
        else:
            Macc = G
        Macc = torch.where(on[:, None, None], Macc, st["Macc"])
        out.update(Macc=Macc, Q=torch.where(on[:, None, None], self.Qof(Macc), st["Q"]))
        return out

    # ------------------------------------------------------------------ as Multi, with Q (task state Qt) in every feature map
    def adapter_grad(self, st):
        with torch.enable_grad():
            A = st["Ab"].detach().requires_grad_(True)
            B = st["Bb"].detach().requires_grad_(True)
            f = self.phi(st["xs"].detach(), A, B, st["Qt"].detach())
            m = (torch.arange(SCR)[None] < st["cnt"][:, None]).float()
            mu_all = torch.cat([torch.zeros_like(st["mu"][:, :1]), st["mu"]], 1).detach()
            Sig_all = st["Pj"].detach()
            pred = (f * mu_all[:, :, None]).sum(-1) + self.base(f).detach()
            K = f @ Sig_all @ f.mT + self.log_lam.exp().detach() * torch.eye(SCR)
            K = K * (m[:, None, :, None] * m[:, None, None, :]) + torch.eye(SCR) * (1 - m[:, None, :, None] * m[:, None, None, :])
            e = (st["ys"].detach()[:, None] - pred) * m[:, None]
            nll = 0.5 * (e[..., None] * torch.linalg.solve(K, e[..., None])).sum() + 0.5 * torch.logdet(K).sum()
            gA, gB = torch.autograd.grad(nll, (A, B))
        return gA.detach(), gB.detach()

    def predict(self, st, xq, ell):
        f = self.phi(xq, st["Ab"], st["Bb"], st["Qt"])
        p = (f * st["v"][:, :, None]).sum(-1) + self.base(f)
        w = torch.softmax(ell, 1)[:, :, None]
        return (w * p).sum(1)

    def forward(self, demos, queries, state=None):
        """p4_model.Multi.forward with Q in the knowledge write's features; otherwise identical (fix_qmark False, as in Phases 5-6)."""
        Bt, N = demos.shape[0], demos.shape[1]
        st = self.init_state(Bt) if state is None else dict(state)
        if state is None:
            st.update(self.begin(st, torch.zeros(Bt), torch.zeros(Bt)))
        preds = []
        lam = self.log_lam.exp()
        for t in range(N + 1):
            q = queries[:, t]
            same = ((q[..., ID0:ID0 + IDS] * st["cur"][:, None]).sum(-1) > 0.5) & (st["on"][:, None] > 0)
            pc = self.predict(st, q[..., X], st["ell"])
            life = self.close(st)
            mk, us = q[:, 0, MARK], q[:, 0, USE]
            nb = self.begin(dict(st, **life), mk, us)
            pn = self.predict(nb, q[..., X], nb["ell"])
            preds.append(torch.where(same, pc, pn))
            if t == N:
                break
            d = demos[:, t]
            ids = d[:, ID0:ID0 + IDS]
            new = ((ids * st["cur"]).sum(-1) < 0.5) | (st["on"] < 0.5)
            beg = self.begin(dict(st, **life), d[:, MARK], d[:, USE])
            for k, val in list(life.items()) + list(beg.items()):
                st[k] = torch.where(new.view(-1, *[1] * (val.dim() - 1)), val, st[k])
            st["cur"], st["on"] = ids, torch.ones_like(st["on"])
            x, y = d[:, X], d[:, Y]
            f = self.phi(x[:, None], st["Ab"], st["Bb"], st["Qt"])[:, :, 0]
            base = self.base(f)
            e = y[:, None] - base - (st["v"] * f).sum(-1)
            Pt = (st["Pj"] @ f[..., None])[..., 0] - (st["C"] @ (st["C"].mT @ f[..., None]))[..., 0]
            s = lam + (f * Pt).sum(-1)
            st["ell"] = st["ell"] + self.kappa * (-0.5 * (e.square() / s + s.log()))
            st["v"] = st["v"] + (e / s)[..., None] * Pt
            slot = F.one_hot(st["cnt"].long().clamp(max=SCR - 1), SCR).float() * (st["cnt"] < SCR).float()[:, None]
            st["C"] = st["C"] + (Pt / s.sqrt()[..., None])[..., None] * slot[:, None, None, :]
            st["xs"] = st["xs"] + slot[..., None] * x[:, None]
            st["ys"] = st["ys"] + slot * y[:, None]
            st["cnt"] = st["cnt"] + 1
        return torch.stack(preds, 1), st


def build(arch):
    p = arch.split("-")
    assert p[0] == "p7", arch
    if p[1] == "N7":
        return PM.Multi("bankAI", int(p[2]))
    return MultiQ(p[1], int(p[2]))


def q_capture(st, U, key="Macc"):
    """|X U|^2 / |X|^2 per stream for X = the written input-gradient content Macc (primary, independent of eps) or X = Q (secondary).
    Isotropic X gives r / D; X inside U gives 1. Macc = 0 (nothing written) gives 0 / 0 -> reported as r / D."""
    X = st[key]
    tot = X.square().sum((1, 2))
    r = (U.square().sum(1) > 0).float().sum(1)
    return torch.where(tot > 1e-12, (X @ U).square().sum((1, 2)) / tot.clamp(min=1e-12), r / X.shape[-1])
