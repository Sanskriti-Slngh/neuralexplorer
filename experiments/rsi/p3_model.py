"""Phase 3: the split-memory self-editor, its ablations, and the simple alternatives that share its backbone.

Same interface as fwp.Learner, so p2_train, p2_eval and p2_rules work unchanged:
    preds, state = model(demos [B, N, D_IN], queries [B, N+1, Q, D_IN], state=None)

Architecture names (the number is the seed whose frozen backbone is loaded):
    sp-full-S     full model: knowledge memory, strategy memory with self-set rates, evidence gate, slow store
    sp-gate-S     L4: no slow store
    sp-rate-S     L3: no gate
    sp-const-S    L2: strategy memory written at a constant learned rate, no gate
    sp-fixed-S    L1 = B2: fixed learned editor, no strategy memory
    sp-shared-S   side ablation: like full, but no separate knowledge mean; a task starts from a learned readout of the
                  strategy memory (v0 = Sig_f rho), so the strategy memory feeds the prediction directly
    sp-hand       B6: hand-coded empirical Bayes on raw inputs (nothing learned)
    lora-MODE-S-LR-STEPS   B1: plain gradient steps on the adapter (MODE reset|carry|mark)

Memory, per stream:
  knowledge  v (the task's rank-1 LoRA factor, F floats), mu (the family's mean factor), RLS scratch for the task
  strategy   Sig_f (current family's preconditioner, F x F), Sig_s (whole stream's), n and N (task counts), gate logit
The backbone's adapted layer is u = (W + a v^T) phi(x) with a fixed, so the prediction is base(x) + v . phi(x).
Strategy memory never enters a prediction directly: it only sets how v is written.
"""
import math
import os

import torch
import torch.nn as nn
import torch.nn.functional as F

from p2_tasks import D, IDS, result_root

HERE = os.path.dirname(os.path.abspath(__file__))
P3 = os.environ.get("RSI_OUT") or os.path.normpath(os.path.join(HERE, "../../results/rsi/p3"))
P3 = result_root("p4", P3)   # Phase 13: D != 4 -> results/rsi/p13/d{D}/p4 (backbones), regardless of RSI_OUT
FEAT, SCRATCH, CAP = D + 28, 12, 200.0  # Phase 13: D + 28 keeps the 28 hidden tanh features at every D (32 at D = 4, unchanged);  # SCRATCH 8 in Phase 3 (tasks of at most 6 examples); 12 for Phase 4
X, Y, ID0, MARK, USE, LINK = slice(0, D), D, D + 2, D + 2 + IDS, D + 3 + IDS, D + 4 + IDS


def nfeat(n):
    return torch.stack([1 / (n + 1), torch.log1p(n) / 3], -1)


class Backbone(nn.Module):
    """phi(x) = [x, tanh(W x + b)] and a base prediction. Pretrained on single unrelated tasks, then frozen."""

    def __init__(self, raw=False):
        super().__init__()
        self.raw = raw
        self.F = D if raw else FEAT
        if not raw:
            self.hid = nn.Linear(D, FEAT - D)
            self.base = nn.Linear(FEAT, 1)

    def phi(self, x):
        return x if self.raw else torch.cat([x, torch.tanh(self.hid(x))], -1)

    def out(self, f):
        return f.new_zeros(f.shape[:-1]) if self.raw else self.base(f)[..., 0]


class Split(nn.Module):
    def __init__(self, variant, seed=None, overrides=()):
        super().__init__()
        self.v = variant
        self.ov = set(overrides)  # evaluation-time diagnostics only: hrate, tau1, noedit (see build)
        hand = variant == "hand"
        self.bb = Backbone(raw=hand)
        Fd = self.bb.F
        self.has_sig = variant in ("const", "rate", "gate", "full", "hand", "shared")
        self.has_rate = variant in ("rate", "gate", "full", "hand", "shared")
        self.has_gate = variant in ("gate", "full", "hand", "shared")
        self.has_slow = variant in ("full", "hand", "shared")
        self.rho = nn.Parameter(torch.zeros(Fd), requires_grad=variant == "shared")
        # persistent learning strategy, meta-learned: base preconditioner, noise level, editor networks
        self.L0 = nn.Parameter(torch.eye(Fd) * (1.0 if hand else 0.5))
        self.log_lam = nn.Parameter(torch.tensor(math.log(0.01 if hand else 0.05)))
        self.kappa = nn.Parameter(torch.tensor(1.0))
        self.tau = nn.Parameter(torch.tensor(1.0))
        n_in = Fd + 2 + 3 + 2 + 1
        self.edit = nn.Sequential(nn.Linear(n_in, 64), nn.GELU(), nn.Linear(64, 64), nn.GELU(), nn.Linear(64, Fd + 1))
        self.dir = nn.Sequential(nn.Linear(Fd + 2, 64), nn.GELU(), nn.Linear(64, Fd))
        for m in (self.edit[-1], self.dir[-1]):
            nn.init.zeros_(m.weight), nn.init.zeros_(m.bias)
        # rates: sigmoid(bias + w . nfeat); w is zero at the start, so every variant begins with constant rates
        self.rate_b = nn.Parameter(torch.full((3,), -1.0))   # eta (Sig_f), eta' (mu), eta_s (Sig_s)
        self.rate_w = nn.Parameter(torch.zeros(3, 2), requires_grad=self.has_rate)
        self.gate_b = nn.Parameter(torch.tensor(2.0))
        self.gate_w = nn.Parameter(torch.zeros(4))           # mark*use, use, linked, mark*use*linked (no strategy state)
        self.omega_b = nn.Parameter(torch.tensor(-3.0))
        self.omega_w = nn.Parameter(torch.zeros(3))          # linked, nfeat(N)
        if hand:
            for p in self.parameters():
                p.requires_grad_(False)
        if seed is not None and not hand:
            path = f"{P3}/backbone_{seed}.pt"
            if os.path.exists(path):
                s = torch.load(path, weights_only=True)
                self.bb.load_state_dict(s["bb"]), self.L0.data.copy_(s["L0"]), self.log_lam.data.copy_(s["log_lam"])
            for p in self.bb.parameters():
                p.requires_grad_(False)

    # ------------------------------------------------------------------ pieces
    def P0(self):
        return self.L0 @ self.L0.T + 1e-3 * torch.eye(self.L0.shape[0])

    def rates(self, n, N):
        if self.v == "hand" or "hrate" in self.ov:
            return 1 / (n + 2), 1 / (n + 2), 1 / (N + 2)
        f = torch.stack([nfeat(n), nfeat(n), nfeat(N)], -2)  # [B, 3, 2]
        r = torch.sigmoid(self.rate_b + (f * self.rate_w).sum(-1))
        return r[:, 0], r[:, 1], r[:, 2]

    def gate_prior(self, mark, use, linked, n):
        """Logit of P(same family) at the start of a task, before any of its examples. It reads only the marks, so the
        prediction before a task's first example, base + sigmoid(prior) * mu . phi, depends on knowledge (mu) and not
        on the strategy memory. (The hand-coded learner also uses n > 0, which is not part of that claim.)"""
        if not self.has_gate:
            return None
        if self.v == "hand":
            g = torch.where(use > 0.5, torch.where(mark > 0.5, 1e-3, 1 - 1e-3), torch.full_like(use, 0.8))
            return torch.where(n > 0, torch.logit(g), torch.full_like(n, 9.0))
        f = torch.stack([mark * use, use, linked, mark * use * linked], -1)
        return self.gate_b + (f * self.gate_w).sum(-1)

    def omega(self, linked, N):
        if not self.has_slow:
            return torch.zeros_like(N)
        if self.v == "hand":
            return linked
        return torch.sigmoid(self.omega_b + (torch.cat([linked[:, None], nfeat(N)], -1) * self.omega_w).sum(-1))

    def clip(self, S):
        nrm = S.flatten(1).norm(dim=1).clamp(min=1e-9)
        return S * (CAP / nrm).clamp(max=1.0)[:, None, None]

    # ------------------------------------------------------------------ state
    def init_state(self, B):
        Fd, P0 = self.bb.F, self.P0()
        z = lambda *s: P0.new_zeros(B, *s)
        st = dict(cur=z(IDS), on=z(), mu=z(Fd), n=z(), N=z(), Sf=P0.expand(B, Fd, Fd).clone(), Ss=P0.expand(B, Fd, Fd).clone(),
                  l=z(), cnt=z())
        for p in "fa":
            st[f"v{p}"], st[f"C{p}"], st[f"P{p}"] = z(Fd), z(Fd, SCRATCH), P0.expand(B, Fd, Fd).clone()
        return st

    def close(self, st, linked):
        """Family-level state after the current task ends (strategy write and knowledge write)."""
        n, N, mu = st["n"], st["N"], st["mu"]
        if self.v == "shared":
            mu = (st["Sf"] @ self.rho[:, None])[..., 0]
        eta, eta_m, eta_s = self.rates(n, N)
        Pend = lambda p: st[f"P{p}"] - st[f"C{p}"] @ st[f"C{p}"].mT
        vf, Pf = st["vf"], Pend("f")
        d = vf - mu
        if "noedit" not in self.ov:
            d = d + self.dir(torch.cat([d, nfeat(n)], -1))
        tau = 1.0 if "tau1" in self.ov else self.tau
        on = st["on"][:, None]
        if self.has_sig:
            tgt = d[:, :, None] * d[:, None, :] + tau * Pf
            Sf_c = (1 - eta)[:, None, None] * st["Sf"] + eta[:, None, None] * tgt
        else:
            Sf_c = st["Sf"]
        mu_c = mu + eta_m[:, None] * (vf - mu)
        n_c = n + 1
        if self.has_gate:
            g = torch.sigmoid(st["l"])
            va, Pa = st["va"], Pend("a")
            e1, em1, _ = self.rates(torch.zeros_like(n), N)
            Pi = st["Pa"]  # the new-family prior this task used
            Sf_n = (1 - e1)[:, None, None] * Pi + e1[:, None, None] * (va[:, :, None] * va[:, None, :] + tau * Pa)
            mu_n, n_n = em1[:, None] * va, torch.ones_like(n)
            G = g[:, None, None]
            Sf_c, mu_c, n_c = G * Sf_c + (1 - G) * Sf_n, g[:, None] * mu_c + (1 - g[:, None]) * mu_n, g * n_c + (1 - g) * n_n
            vm, Pm = g[:, None] * vf + (1 - g[:, None]) * va, G * Pf + (1 - G) * Pa
        else:
            vm, Pm = vf, Pf
        Ss = st["Ss"]
        if self.has_slow:
            Ss = (1 - eta_s)[:, None, None] * Ss + eta_s[:, None, None] * (vm[:, :, None] * vm[:, None, :] + tau * Pm)
        o = on[..., None]
        if self.v == "shared":  # no separate mean: the start of a task is read out of the strategy memory
            mu_c = (self.clip(Sf_c) @ self.rho[:, None])[..., 0]
        return dict(Sf=torch.where(o > 0, self.clip(Sf_c), st["Sf"]), mu=torch.where(on > 0, mu_c, mu),
                    n=torch.where(on[:, 0] > 0, n_c, n), N=torch.where(on[:, 0] > 0, N + 1, N),
                    Ss=torch.where(o > 0, self.clip(Ss), st["Ss"]))

    def begin(self, fam, mark, use, linked):
        """Priors of a new task from the family-level state."""
        om = self.omega(linked, fam["N"])[:, None, None]
        Pi = (1 - om) * self.P0() + om * fam["Ss"]
        return dict(Pf=fam["Sf"], Pa=Pi, vf=fam["mu"], va=torch.zeros_like(fam["mu"]), l=self.gate_prior(mark, use, linked, fam["n"]))

    # ------------------------------------------------------------------ forward
    def predict_next(self, st, mark, use, linked, phi, base):
        """Prediction for a task that has not started: [B, Q]."""
        fam = self.close(st, linked)
        mu = (fam["mu"][:, None, :] * phi).sum(-1)
        if not self.has_gate:
            return base + mu
        lp = self.gate_prior(mark.flatten(), use.flatten(), linked.flatten(),
                             fam["n"][:, None].expand(mark.shape).flatten()).view(mark.shape)
        return base + torch.sigmoid(lp) * mu

    def predict_cur(self, st, phi, base):
        pf = base + (st["vf"][:, None] * phi).sum(-1)
        if not self.has_gate:
            return pf
        g = torch.sigmoid(st["l"])[:, None]
        return g * pf + (1 - g) * (base + (st["va"][:, None] * phi).sum(-1))

    def rls(self, st, p, phi, y, ctx):
        """One knowledge write on path p ('f' or 'a'). Returns the new tensors and the example's log evidence."""
        v, C, P, cnt = st[f"v{p}"], st[f"C{p}"], st[f"P{p}"], st["cnt"]
        lam = self.log_lam.exp()
        base = self.bb.out(phi)
        e = y - base - (v * phi).sum(-1)
        Pt = lambda b: (P @ b[..., None])[..., 0] - (C @ (C.mT @ b[..., None]))[..., 0]
        s = lam + (phi * Pt(phi)).sum(-1)
        logp = -0.5 * (e.square() / s + s.log())
        o = self.edit(torch.cat([phi, e[:, None], s.log()[:, None], ctx], -1))
        if "noedit" in self.ov:
            o = torch.zeros_like(o)
        b = phi + o[:, :-1]
        alpha = o[:, -1].exp()
        Pb = Pt(b)
        sb = lam + (b * Pb).sum(-1)
        v = v + (alpha * e / sb)[:, None] * Pb
        col = Pb / sb.sqrt()[:, None]
        slot = F.one_hot(cnt.long().clamp(max=SCRATCH - 1), SCRATCH).float() * (cnt < SCRATCH).float()[:, None]
        C = C + col[:, :, None] * slot[:, None, :]
        return v, C, logp

    def forward(self, demos, queries, state=None):
        B, N = demos.shape[0], demos.shape[1]
        st = self.init_state(B) if state is None else dict(state)
        preds = []
        for t in range(N + 1):
            q = queries[:, t]
            phi_q = self.bb.phi(q[..., X])
            base_q = self.bb.out(phi_q)
            same = ((q[..., ID0:ID0 + IDS] * st["cur"][:, None]).sum(-1) > 0.5) & (st["on"][:, None] > 0)
            nxt = self.predict_next(st, q[..., MARK], q[..., USE], q[..., LINK], phi_q, base_q)
            preds.append(torch.where(same, self.predict_cur(st, phi_q, base_q), nxt))
            if t == N:
                break
            d = demos[:, t]
            ids, mark, use, linked = d[:, ID0:ID0 + IDS], d[:, MARK], d[:, USE], d[:, LINK]
            new = ((ids * st["cur"]).sum(-1) < 0.5) | (st["on"] < 0.5)
            fam = self.close(st, linked)
            beg = self.begin(fam, mark, use, linked)
            m1, m2, m3 = new[:, None], new[:, None, None], new
            for k in ("Sf", "Ss"):
                st[k] = torch.where(m2, fam[k], st[k])
            for k in ("mu",):
                st[k] = torch.where(m1, fam[k], st[k])
            for k in ("n", "N"):
                st[k] = torch.where(m3, fam[k], st[k])
            for p in "fa":
                st[f"P{p}"] = torch.where(m2, beg[f"P{p}"], st[f"P{p}"])
                st[f"v{p}"] = torch.where(m1, beg[f"v{p}"], st[f"v{p}"])
                st[f"C{p}"] = torch.where(m2, torch.zeros_like(st[f"C{p}"]), st[f"C{p}"])
            if self.has_gate:
                st["l"] = torch.where(m3, beg["l"], st["l"])
            st["cnt"] = torch.where(m3, torch.zeros_like(st["cnt"]), st["cnt"])
            st["cur"], st["on"] = ids, torch.ones_like(st["on"])
            phi = self.bb.phi(d[:, X])
            ctx = torch.cat([torch.stack([mark, use, linked], -1), nfeat(st["n"]), (st["cnt"] / 6)[:, None]], -1)
            st["vf"], st["Cf"], lf = self.rls(st, "f", phi, d[:, Y], ctx)
            if self.has_gate:
                st["va"], st["Ca"], la = self.rls(st, "a", phi, d[:, Y], ctx)
                st["l"] = st["l"] + self.kappa * (lf - la)
            st["cnt"] = st["cnt"] + 1
        return torch.stack(preds, 1), st


class Lora(nn.Module):
    """B1: the same frozen backbone and rank-1 adapter, written by plain gradient steps on the task's examples so far.
    mode: reset (each task starts at zero), carry (starts where the last task ended), mark (carry, but reset at an announced switch)."""

    def __init__(self, mode, seed, lr, steps):
        super().__init__()
        self.mode, self.lr, self.steps = mode, lr, steps
        self.bb = Backbone()
        s = torch.load(f"{P3}/backbone_{seed}.pt", weights_only=True)
        self.bb.load_state_dict(s["bb"])

    def init_state(self, B):
        z = lambda *s: torch.zeros(B, *s)
        return dict(cur=z(IDS), on=z(), v=z(FEAT), v0=z(FEAT), xs=z(SCRATCH, FEAT), ys=z(SCRATCH), cnt=z())

    def fit(self, v0, xs, ys, cnt):
        m = (torch.arange(SCRATCH)[None] < cnt[:, None]).float()
        v = v0
        for _ in range(self.steps):
            e = (xs * v[:, None]).sum(-1) + self.bb.out(xs) - ys
            v = v - self.lr * ((m * e)[..., None] * xs).sum(1) / m.sum(1).clamp(min=1)[:, None]
        return v

    def forward(self, demos, queries, state=None):
        B, N = demos.shape[0], demos.shape[1]
        st = self.init_state(B) if state is None else dict(state)
        preds = []
        for t in range(N + 1):
            q = queries[:, t]
            phi_q = self.bb.phi(q[..., X])
            base_q = self.bb.out(phi_q)
            same = ((q[..., ID0:ID0 + IDS] * st["cur"][:, None]).sum(-1) > 0.5) & (st["on"][:, None] > 0)
            start = st["v"] if self.mode != "reset" else torch.zeros_like(st["v"])
            start = start[:, None].expand(-1, q.shape[1], -1)
            if self.mode == "mark":
                start = torch.where(((q[..., MARK] * q[..., USE]) > 0.5)[..., None], torch.zeros_like(start), start)
            pv = torch.where(same[..., None], st["v"][:, None].expand_as(start), start)
            preds.append(base_q + (pv * phi_q).sum(-1))
            if t == N:
                break
            d = demos[:, t]
            ids = d[:, ID0:ID0 + IDS]
            new = ((ids * st["cur"]).sum(-1) < 0.5) | (st["on"] < 0.5)
            v0 = torch.zeros_like(st["v"]) if self.mode == "reset" else st["v"]
            if self.mode == "mark":
                v0 = torch.where(((d[:, MARK] * d[:, USE]) > 0.5)[:, None], torch.zeros_like(v0), v0)
            st["v0"] = torch.where(new[:, None], v0, st["v0"])
            st["cnt"] = torch.where(new, torch.zeros_like(st["cnt"]), st["cnt"])
            st["xs"] = torch.where(new[:, None, None], torch.zeros_like(st["xs"]), st["xs"])
            slot = F.one_hot(st["cnt"].long().clamp(max=SCRATCH - 1), SCRATCH).float()
            st["xs"] = st["xs"] + slot[..., None] * self.bb.phi(d[:, X])[:, None]
            st["ys"] = torch.where(new[:, None], torch.zeros_like(st["ys"]), st["ys"]) + slot * d[:, Y][:, None]
            st["cnt"] = st["cnt"] + 1
            st["v"] = self.fit(st["v0"], st["xs"], st["ys"], st["cnt"])
            st["cur"], st["on"] = ids, torch.ones_like(st["on"])
        return torch.stack(preds, 1), st


def build(arch):
    """arch[+override...]: overrides are evaluation-time diagnostics on a trained model (no effect on training)."""
    arch, *ov = arch.split("+")
    p = arch.split("-")
    if p[0] == "lora":
        return Lora(p[1], int(p[2]), float(p[3]), int(p[4]))
    if p[1] == "hand":
        return Split("hand")
    return Split(p[1], int(p[2]), ov)
