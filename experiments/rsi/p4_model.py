"""Phase 4 multi-strategy models. One class, so that MoS, OM and the bank share compute and memory by construction.

Every model: a frozen backbone phi(x; Delta) = [x, tanh((W + Delta) x + b)] (32 features); M = 4 strategy slots plus a fresh learner.
Inside a task, M + 1 recursive-least-squares learners run side by side (slot j: its own features via its rank-2 adapter Delta_j =
A_j B_j^T, its own prior mean mu_j and covariance Sig_j); the prediction mixes them by their evidence and a prior over slots.

Modes:
  mos       Mixture of strategies: slots (adapters, priors) are meta-learned parameters, fixed during a lifetime. A family memory
            carries the slot weights across tasks (sticky, reset at an announced switch). Selects; never writes.
  om        Conventional online mixture, after Jerfel et al. 2019: slots are lifetime state, written at each task end by closed-form
            responsibility-weighted Bayesian updates with 1/n rates; the adapter by one plain gradient step on the task's negative log
            evidence; a new cluster (the fresh learner winning) is written into the least-used slot; CRP prior with a learned
            concentration plus stickiness. Hyperparameters are meta-learned. No neural editor.
  bank      Step B: as om, but every write goes through a learned editor network: rates from the slot's own counts and the task's
            responsibility (self-set), corrections to the prior write, a learned transform of the adapter gradient, and a learned
            allocation threshold. At initialisation it equals om.
  bank1     bank with M = 1.          bankfix   bank whose adapters are never written (features fixed).
Arch names: p4-MODE-SEED (seed selects the frozen backbone).
Diagnostic fixes (after Phase 4; the plain modes above are unchanged): a suffix A and/or I on om, bank, bank1, bankfix, e.g. bankAI.
  A  allocation: a slot is replaced only when the soft allocation exceeds 0.5 (straight-through gradient); before, the oldest slot was
     replaced at every task end because sigmoid(.) > 0 always.
  I  adapter initialisation: the fresh path's adapter is (A = 0, B = Bf), Bf random and meta-learned, so the backbone's output is
     unchanged but dL/dA is not zero; slots start lifetimes at (A = 0, B0 random); a new slot starts from the fresh path's adapter,
     the point where its gradient was taken. Before, the fresh path had A = B = 0 (both gradients zero).
"""
import math
import os

import torch
import torch.nn as nn
import torch.nn.functional as F

from p2_tasks import D, IDS, result_root
from p3_model import ID0, LINK, MARK, USE, X, Y, Backbone, nfeat

HERE = os.path.dirname(os.path.abspath(__file__))
P4 = result_root("p4", os.environ.get("RSI_OUT") or os.path.normpath(os.path.join(HERE, "../../results/rsi/p4")))   # Phase 13: D-namespaced
FEAT, HID, R, SCR = D + 28, 28, 2, 12   # Phase 13: FEAT = D + 28 (32 at D = 4, unchanged)


def load_backbone(bb, seed):
    path = f"{P4}/backbone_{seed}.pt"
    if os.path.exists(path):
        s = torch.load(path, weights_only=True)
        bb.load_state_dict(s["bb"])
        return s
    return None


class Multi(nn.Module):
    # Bug found in review (2026-12-23): at a task boundary the next task's zero-shot prediction was begun with query 0's
    # family marker q[:, 0, MARK], which is the CURRENT (old) task's marker, not the new task's (query 1). Evaluation is not
    # affected (its queries carry the probe task's own marker); training's boundary-weighted query is. Default False keeps
    # every earlier run reproducible; set True (class or instance) for the corrected behaviour. See test_p5_review.py.
    fix_qmark = False

    def __init__(self, mode, seed=None):
        super().__init__()
        base = next(b for b in ("bankfix", "bank1", "bank", "om", "mos") if mode.startswith(b))
        rest = mode[len(base):]
        assert set(rest) <= {"A", "I"} and (not rest or base != "mos"), mode
        self.mode, self.fix_alloc, self.fix_init = base, "A" in rest, "I" in rest
        mode = base
        self.M = 1 if mode == "bank1" else 4
        self.bb = Backbone()
        s = load_backbone(self.bb, seed) if seed is not None else None
        for p in self.bb.parameters():
            p.requires_grad_(False)
        Fd, M = FEAT, self.M
        self.L0 = nn.Parameter(s["L0"].clone() if s else torch.eye(Fd) * 0.5)
        self.log_lam = nn.Parameter(s["log_lam"].clone() if s else torch.tensor(math.log(0.05)))
        self.kappa = nn.Parameter(torch.tensor(1.0))
        # slot initial values: meta-learned (MoS keeps them; om/bank start every lifetime from them)
        self.A0 = nn.Parameter(0.01 * torch.randn(M, HID, R))
        self.B0 = nn.Parameter(0.01 * torch.randn(M, D, R))
        if self.fix_init:  # one factor zero, the other random: output unchanged, gradient not zero
            self.A0 = nn.Parameter(torch.zeros(M, HID, R))
            self.B0 = nn.Parameter(0.5 * torch.randn(M, D, R))
            self.Bf = nn.Parameter(0.5 * torch.randn(D, R))
        self.mu0 = nn.Parameter(torch.zeros(M, Fd))
        self.Lj = nn.Parameter((s["L0"].clone() if s else torch.eye(Fd) * 0.5).expand(M, Fd, Fd).clone())
        # mixing prior: stickiness and CRP concentration (om, bank) or fixed logits (mos)
        self.stick = nn.Parameter(torch.tensor(2.0))
        self.log_alpha = nn.Parameter(torch.tensor(0.0))
        self.prior_logit = nn.Parameter(torch.zeros(M + 1))
        self.mark_w = nn.Parameter(torch.tensor(-4.0))
        self.feat_lr = nn.Parameter(torch.tensor(math.log(0.05)))
        # editor networks (bank only); last layers zero, so the bank starts as om
        ne = 6
        self.rate_net = nn.Sequential(nn.Linear(ne, 32), nn.GELU(), nn.Linear(32, 2))
        self.dir_net = nn.Sequential(nn.Linear(Fd + ne, 64), nn.GELU(), nn.Linear(64, Fd))
        self.grad_net = nn.Sequential(nn.Linear(HID * R + D * R + ne, 128), nn.GELU(), nn.Linear(128, HID * R + D * R))
        self.alloc_net = nn.Sequential(nn.Linear(ne, 16), nn.GELU(), nn.Linear(16, 1))
        for m in (self.rate_net[-1], self.dir_net[-1], self.grad_net[-1], self.alloc_net[-1]):
            nn.init.zeros_(m.weight), nn.init.zeros_(m.bias)
        if mode not in ("bank", "bank1", "bankfix"):
            for net in (self.rate_net, self.dir_net, self.grad_net, self.alloc_net):
                for p in net.parameters():
                    p.requires_grad_(False)

    # ------------------------------------------------------------------ helpers
    def P(self, L):
        return L @ L.mT + 1e-3 * torch.eye(L.shape[-1])

    def phi(self, x, A, B):
        """x [Bt, ..., D]; A [Bt, J, HID, R], B [Bt, J, D, R] -> features [Bt, J, ..., F]."""
        W, b = self.bb.hid.weight, self.bb.hid.bias
        xs = x.reshape(x.shape[0], 1, -1, D)
        pre = xs @ W.T + b + (xs @ B) @ A.mT                      # [Bt, J, n, HID]
        f = torch.cat([xs.expand(-1, A.shape[1], -1, -1), torch.tanh(pre)], -1)
        return f.reshape(x.shape[0], A.shape[1], *x.shape[1:-1], FEAT)

    def base(self, f):
        return self.bb.base(f)[..., 0]

    def init_state(self, Bt):
        M, Fd = self.M, FEAT
        z = lambda *s: torch.zeros(Bt, *s)
        st = dict(cur=z(IDS), on=z(), A=self.A0.expand(Bt, -1, -1, -1).clone(), B=self.B0.expand(Bt, -1, -1, -1).clone(),
                  mu=self.mu0.expand(Bt, -1, -1).clone(), Sig=self.P(self.Lj).expand(Bt, -1, -1, -1).clone(), n=z(M) + 1.0, age=z(M),
                  logpi=z(M + 1), N=z())
        st.update(v=z(M + 1, Fd), C=z(M + 1, Fd, SCR), Pj=z(M + 1, Fd, Fd), ell=z(M + 1), cnt=z(), xs=z(SCR, D), ys=z(SCR),
                  Ab=z(M + 1, HID, R), Bb=z(M + 1, D, R))
        return st

    def ctx(self, n, r, N):
        Nn = N.view(-1, *[1] * (n.dim() - 1)).expand_as(n)
        return torch.stack([*nfeat(n).unbind(-1), r, *nfeat(Nn).unbind(-1), torch.ones_like(n)], -1)

    def slot_prior_logits(self, st, mark, use):
        """Log prior over (fresh, slot 1..M) for a new task."""
        if self.mode == "mos":
            sticky = st["logpi"]
            base = self.prior_logit.expand_as(sticky)
        else:
            crp = torch.cat([self.log_alpha.expand(len(mark), 1), st["n"].log()], 1)
            base = crp - torch.logsumexp(crp, 1, keepdim=True)
            sticky = st["logpi"]
        announced = (mark * use)[:, None]
        w = torch.sigmoid(self.stick + self.mark_w * announced) * (st["N"][:, None] > 0)  # a previous task exists (same as on > 0 in a stream)
        return torch.logaddexp(torch.log(w + 1e-6) + sticky, torch.log(1 - w + 1e-6) + base)

    # ------------------------------------------------------------------ task end: writes
    def close(self, st):
        """Strategy writes at a task's end; returns the new lifetime state (slots, counts, sticky weights)."""
        on = st["on"] > 0
        r = torch.softmax(st["ell"], 1)                           # responsibilities, [Bt, M+1]
        out = dict(A=st["A"], B=st["B"], mu=st["mu"], Sig=st["Sig"], n=st["n"], age=st["age"], N=st["N"], logpi=st["logpi"])
        if self.mode == "mos":
            out["logpi"] = torch.where(on[:, None], torch.log(r + 1e-6), st["logpi"])
            out["N"] = st["N"] + on.float()
            return out
        M = self.M
        Pend = st["Pj"] - st["C"] @ st["C"].mT                     # posterior covariance per path
        v = st["v"]
        # allocation: the fresh learner's share goes to the least-used slot
        a_thr = torch.zeros_like(r[:, 0])
        if self.mode.startswith("bank"):
            a_thr = self.alloc_net(self.ctx(st["n"].min(1).values, r[:, 0], st["N"])[:, None])[:, 0, 0]
        alloc = torch.sigmoid(12 * (r[:, 0] - 0.5) + a_thr)       # soft "new cluster"
        oldest = F.one_hot(st["age"].argmax(1), M).float()
        if self.fix_alloc:  # replace only on a clear "new cluster"; straight-through so the threshold still learns
            h = (alloc > 0.5).float()
            new_slot = oldest * (h + alloc - alloc.detach())[:, None]
            hard = oldest * h[:, None] > 0.5
        else:
            new_slot = oldest * alloc[:, None]
            hard = new_slot > 0
        rs = r[:, 1:] * (1 - new_slot) + new_slot                  # weight of this task in each slot's update
        keep = 1 - new_slot                                         # a newly allocated slot forgets its old content
        n_eff = st["n"] * keep + 1e-3
        vs = torch.where(hard[..., None], v[:, :1].expand(-1, M, -1), v[:, 1:])
        Ps = torch.where(hard[..., None, None], Pend[:, :1].expand(-1, M, -1, -1), Pend[:, 1:])
        mu0 = torch.where(hard[..., None], torch.zeros_like(st["mu"]), st["mu"])
        Sig0 = torch.where(hard[..., None, None], self.P(self.L0).expand_as(st["Sig"]), st["Sig"])
        eta = rs / (n_eff + rs)                                    # 1/n rates (om)
        eta_m = eta
        d = vs - mu0
        if self.mode.startswith("bank"):
            c = self.ctx(n_eff, rs, st["N"])
            o = self.rate_net(c)
            eta = torch.sigmoid(torch.logit(eta.clamp(1e-4, 1 - 1e-4)) + o[..., 0]) * (rs > 1e-3)
            eta_m = torch.sigmoid(torch.logit(eta_m.clamp(1e-4, 1 - 1e-4)) + o[..., 1]) * (rs > 1e-3)
            d = d + self.dir_net(torch.cat([d, c], -1))
        tgt = d[..., :, None] * d[..., None, :] + Ps
        Sig = (1 - eta)[..., None, None] * Sig0 + eta[..., None, None] * tgt
        nrm = Sig.flatten(2).norm(dim=2).clamp(min=1e-9)
        Sig = Sig * (200.0 / nrm).clamp(max=1.0)[..., None, None]
        mu = mu0 + eta_m[..., None] * (vs - mu0)
        A, B = st["A"], st["B"]
        if self.mode in ("om", "bank", "bank1"):
            gA, gB = self.adapter_grad(st)
            gA = torch.where(hard[..., None, None], gA[:, :1].expand_as(gA[:, 1:]), gA[:, 1:])
            gB = torch.where(hard[..., None, None], gB[:, :1].expand_as(gB[:, 1:]), gB[:, 1:])
            a_new, b_new = (st["Ab"][:, :1], st["Bb"][:, :1]) if self.fix_init else (self.A0[None], self.B0[None])
            A0 = torch.where(hard[..., None, None], a_new.expand_as(A), A)
            B0 = torch.where(hard[..., None, None], b_new.expand_as(B), B)
            step = self.feat_lr.exp() * rs
            dA, dB = -step[..., None, None] * gA, -step[..., None, None] * gB
            if self.mode.startswith("bank"):
                g = torch.cat([gA.flatten(2), gB.flatten(2), self.ctx(n_eff, rs, st["N"])], -1)
                o = self.grad_net(g)
                dA = dA - step[..., None, None] * o[..., :HID * R].view_as(gA)
                dB = dB - step[..., None, None] * o[..., HID * R:].view_as(gB)
            A, B = A0 + dA, B0 + dB
        logpi = torch.log(torch.cat([r[:, :1] * 0 + 1e-6, rs], 1) + 1e-6)
        upd = lambda new, old: torch.where(on.view(-1, *[1] * (new.dim() - 1)), new, old)
        out.update(A=upd(A, st["A"]), B=upd(B, st["B"]), mu=upd(mu, st["mu"]), Sig=upd(Sig, st["Sig"]),
                   n=upd(n_eff + rs, st["n"]), age=upd((st["age"] + 1) * (1 - rs.clamp(max=1)), st["age"]),
                   N=st["N"] + on.float(), logpi=upd(logpi, st["logpi"]))
        return out

    def adapter_grad(self, st):
        """First-order gradient of each path's negative log evidence on the task's examples w.r.t. its adapter (detached)."""
        with torch.enable_grad():
            A = st["Ab"].detach().requires_grad_(True)
            B = st["Bb"].detach().requires_grad_(True)
            f = self.phi(st["xs"].detach(), A, B)                  # [Bt, M+1, SCR, F]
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

    # ------------------------------------------------------------------ forward
    def begin(self, life, mark, use):
        """Per-task state for every path from the lifetime state."""
        Bt = len(mark)
        A = torch.cat([torch.zeros(Bt, 1, HID, R), life["A"]], 1)
        bf = self.Bf.expand(Bt, 1, D, R) if self.fix_init else torch.zeros(Bt, 1, D, R)
        Bm = torch.cat([bf, life["B"]], 1)
        mu = torch.cat([torch.zeros(Bt, 1, FEAT), life["mu"]], 1)
        Pj = torch.cat([self.P(self.L0).expand(Bt, 1, FEAT, FEAT), life["Sig"]], 1)
        if self.mode == "mos":  # fixed library
            A = torch.cat([A[:, :1], self.A0.expand(Bt, -1, -1, -1)], 1)
            Bm = torch.cat([Bm[:, :1], self.B0.expand(Bt, -1, -1, -1)], 1)
            mu = torch.cat([mu[:, :1], self.mu0.expand(Bt, -1, -1)], 1)
            Pj = torch.cat([Pj[:, :1], self.P(self.Lj).expand(Bt, -1, -1, -1)], 1)
        return dict(Ab=A, Bb=Bm, v=mu.clone(), Pj=Pj, C=torch.zeros(Bt, self.M + 1, FEAT, SCR),
                    ell=self.slot_prior_logits(life, mark, use), cnt=torch.zeros(Bt), xs=torch.zeros(Bt, SCR, D), ys=torch.zeros(Bt, SCR))

    def predict(self, st, xq, ell):
        f = self.phi(xq, st["Ab"], st["Bb"])                      # [Bt, M+1, Q, F]
        p = (f * st["v"][:, :, None]).sum(-1) + self.base(f)
        w = torch.softmax(ell, 1)[:, :, None]
        return (w * p).sum(1)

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
            pc = self.predict(st, q[..., X], st["ell"])
            life = self.close(st)  # one end-of-task write per position, shared by the queries and the next example
            if self.fix_qmark:  # marker of the first query that belongs to a new task (see fix_qmark)
                j = (~same).float().argmax(1)
                ar = torch.arange(Bt)
                mk, us = q[ar, j, MARK], q[ar, j, USE]
            else:  # original behaviour, used by every run up to 2026-12-23: query 0's marker (the current task's)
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
            # knowledge write on every path (RLS in its own features)
            x, y = d[:, X], d[:, Y]
            f = self.phi(x[:, None], st["Ab"], st["Bb"])[:, :, 0]  # [Bt, M+1, F]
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
    return Multi(p[1], int(p[2]))
