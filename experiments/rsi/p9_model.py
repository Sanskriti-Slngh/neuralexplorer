"""Phase 9 Branch A models (research/rsi_phase9_plan.md): Q7 (input metric Q and its update unchanged) plus a gate on how much the
accumulated bank influences learning of the current task.

The bank's influence on a task is the weight of its slot paths against the network's fresh path in the task's mixture prediction (and
in the task-end write, which uses the same responsibilities). The gate sets that weight through a per-stream log-odds offset for the
fresh path, recomputed causally after every observation, so a decision can change as evidence arrives inside a task:
    ell_eff = ell + [b, 0, ..., 0]        (ell: the model's own path log-weights, prior + accumulated evidence)

Gate inputs (all causal; no family identity, boundary markers, task counts, future labels or subspace information):
    lam   accumulated log-likelihood ratio, fresh path vs the bank's slot mixture, over the current task's observations so far
    sur   that ratio for the latest observation alone
    cnt   number of observations in the current task (nfeat)
    dis   squared disagreement between the fresh path's and the bank's predictions of the latest observation (before it was seen)
    lsv0  log predictive variance of the fresh path at the latest observation; lsvb: the bank's (responsibility-weighted)
    plam  lam at the end of the previous task;  pr0: the fresh path's final responsibility in the previous task
Log-likelihoods are Gaussian predictive: -0.5 (e^2 / s + log s), e, s the path's residual and predictive variance before the update.

gmode
  none     b = 0: the matched ungated Q7 (identical to p7_model.MultiQ, Q7 mode)
  learned  b = gate_net(features), a 10 -> 16 -> 1 MLP, last layer zero-initialised (identical to `none` at initialisation)
  conv     conventional evidence-based gate (Bayesian two-hypothesis changepoint test, hand-designed, nothing learned):
           P(current task is from a new family | its observations) = sigmoid(logit(H) + lam), prior H = 1/6 (the training streams'
           mean switch hazard); the fresh path gets that probability, the bank's slots share the rest in their own relative weights:
           ell_eff = [log p, log(1 - p) + log_softmax(ell[1:])]
Evaluation-only intervention: model.clamp = c replaces b (learned, none) or the log-odds (conv) by the constant c.
Arch names: p9-U-SEED (none), p9-LG-SEED (learned), p9-CG-SEED (conv).
"""
import math

import torch
import torch.nn as nn
import torch.nn.functional as F

import p7_model as Q7
from p3_model import ID0, MARK, USE, X, Y, nfeat
from p2_tasks import IDS

SCR = Q7.SCR
H_CONV = 1.0 / 6.0
NG = 10
TASK_KEYS = ("lam", "sur", "dis", "lsv0", "lsvb", "gb")


class MultiQG(Q7.MultiQ):
    def __init__(self, gmode, seed=None):
        super().__init__("Q7", seed)
        assert gmode in ("none", "learned", "conv")
        self.gmode = gmode
        self.clamp = None
        if gmode == "learned":
            self.gate_net = nn.Sequential(nn.Linear(NG, 16), nn.GELU(), nn.Linear(16, 1))
            nn.init.zeros_(self.gate_net[-1].weight), nn.init.zeros_(self.gate_net[-1].bias)

    # ------------------------------------------------------------------ gate
    def gate_features(self, st):
        t = lambda a: torch.tanh(a / 4)
        return torch.stack([t(st["lam"]), t(st["sur"]), *nfeat(st["cnt"]).unbind(-1), torch.tanh(st["dis"]),
                            t(st["lsv0"]), t(st["lsvb"]), t(st["plam"]), st["pr0"], torch.ones_like(st["lam"])], -1).detach()

    def gate_value(self, st):
        if self.gmode == "learned":
            return self.gate_net(self.gate_features(st))[:, 0]
        if self.gmode == "conv":
            return math.log(H_CONV / (1 - H_CONV)) + st["lam"].detach()
        return torch.zeros_like(st["lam"])

    def eff(self, st):
        gb = st["gb"] if self.clamp is None else torch.full_like(st["gb"], float(self.clamp))
        ell = st["ell"]
        if self.gmode == "conv":
            return torch.cat([F.logsigmoid(gb)[:, None], F.logsigmoid(-gb)[:, None] + torch.log_softmax(ell[:, 1:], 1)], 1)
        if self.gmode == "none" and self.clamp is None:
            return ell
        return ell + F.pad(gb[:, None], (0, ell.shape[1] - 1))

    # ------------------------------------------------------------------ state
    def init_state(self, Bt):
        st = super().init_state(Bt)
        z = lambda: torch.zeros(Bt)
        st.update(plam=z(), pr0=z(), **{k: z() for k in TASK_KEYS})
        return st

    def begin(self, life, mark, use):
        out = super().begin(life, mark, use)
        Bt = len(mark)
        out.update({k: torch.zeros(Bt) for k in TASK_KEYS})
        out["gb"] = self.gate_value(dict(life, **out))
        return out

    def close(self, st):
        e = self.eff(st)
        out = super().close(dict(st, ell=e))
        on = st["on"] > 0
        out.update(plam=torch.where(on, st["lam"], st["plam"]), pr0=torch.where(on, torch.softmax(e, 1)[:, 0], st["pr0"]))
        return out

    # ------------------------------------------------------------------ as MultiQ.forward, with the gated weights and the gate's evidence
    def forward(self, demos, queries, state=None):
        Bt, N = demos.shape[0], demos.shape[1]
        st = self.init_state(Bt) if state is None else dict(state)
        if state is None:
            st.update(self.begin(st, torch.zeros(Bt), torch.zeros(Bt)))
        preds = []
        lam = self.log_lam.exp()
        for t in range(N + 1):
            q = queries[:, t]
            same = ((q[..., ID0:ID0 + IDS] * st["cur"][:, None]).sum(-1) > 0.5) & (st["on"][:, None] > 0)
            pc = self.predict(st, q[..., X], self.eff(st))
            life = self.close(st)
            mk, us = q[:, 0, MARK], q[:, 0, USE]
            nb = self.begin(dict(st, **life), mk, us)
            pn = self.predict(nb, q[..., X], self.eff(nb))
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
            # gate evidence for this observation, from the predictions made before it was seen
            with torch.no_grad():
                ll = -0.5 * (e.square() / s + s.log())
                ws = torch.log_softmax(st["ell"][:, 1:], 1)
                llb = torch.logsumexp(ws + ll[:, 1:], 1)
                pj = y[:, None] - e
                st["sur"] = ll[:, 0] - llb
                st["lam"] = st["lam"] + st["sur"]
                st["dis"] = (pj[:, 0] - (ws.exp() * pj[:, 1:]).sum(1)).square()
                st["lsv0"] = s[:, 0].log()
                st["lsvb"] = (ws.exp() * s[:, 1:].log()).sum(1)
            st["ell"] = st["ell"] + self.kappa * (-0.5 * (e.square() / s + s.log()))
            st["v"] = st["v"] + (e / s)[..., None] * Pt
            slot = F.one_hot(st["cnt"].long().clamp(max=SCR - 1), SCR).float() * (st["cnt"] < SCR).float()[:, None]
            st["C"] = st["C"] + (Pt / s.sqrt()[..., None])[..., None] * slot[:, None, None, :]
            st["xs"] = st["xs"] + slot[..., None] * x[:, None]
            st["ys"] = st["ys"] + slot * y[:, None]
            st["cnt"] = st["cnt"] + 1
            st["gb"] = self.gate_value(st)
        return torch.stack(preds, 1), st


def build(arch):
    p = arch.split("-")
    if p[0] == "p7":
        return Q7.build(arch)
    assert p[0] == "p9", arch
    return MultiQG({"U": "none", "LG": "learned", "CG": "conv"}[p[1]], int(p[2]))
