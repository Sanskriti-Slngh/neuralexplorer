"""Phase 5 Part 1: Bayesian references with matched meta-training knowledge (no learned model involved).

Usage: .venv/bin/python p5_bayes.py KIND OUT.pt [N_STREAMS [K [SWEEPS [FIRST]]]]
On N_STREAMS streams (from FIRST) of p5_tasks.long_within(KIND, 500) (the streams the models are evaluated on), after n = 0, 1, 4, 8, 12,
25, 50, 100 tasks, the probe-task error curve (error after 0..10 probe examples on 16 query points, / D) of:
  B_train  Bayes-optimal under the TRAINING prior: the family is one of the 5 training kinds (1/5 each) with its generator's
           structure prior; task weights integrated exactly (Bayesian linear regression given the structure). This is what perfect
           meta-training on the Phase 4 training distribution would know. Optimal on training kinds; on development kinds it is
           the optimal learner of a misspecified prior (performance on held-out families, not an optimum).
  B_kind   the same with the TRUE kind's generator as prior (development kinds: knows more than meta-training provides; an upper
           bound for them, not a target).
  told     exact Bayes knowing the family's structure (the privileged oracle). Every Bayes learner is >= told in expectation.
  post_kind  posterior probability of each training kind (B_train).
  exact_tree  (KIND = tree only) exact enumeration of all 64 depth-2 skeletons: the validation of the particle method.
Method: per kind, sequential Monte Carlo over the structure (K particles per kind and stream): reweight by each task's exact evidence,
systematic resampling when the effective sample size falls below K/2, then SWEEPS sweeps of MCMC on the whole history
(continuous structures: preconditioned Crank-Nicolson on standard-normal latents, which leaves the prior invariant, step adapted to
20-40% acceptance; trees: one split coordinate redrawn per proposal). Kinds are combined by their SMC evidence estimates.
"""
import math
import os
import sys

import torch

import p4_tasks as T
import p5_tasks as Q
from p2_tasks import D, NOISE
from p4_refs import components, mixture_curve

POINTS = (0, 1, 4, 8, 12, 25, 50, 100)
VAR = NOISE ** 2
CH = 10
torch.set_num_threads(1)
DIM = {"relu": 15, "relu-wide": 25, "sine": 5, "sine-two": 10, "line": 4, "plane": 8, "tree": 3}


def make_S(kind, th):
    N = th.shape[0]
    if kind in ("relu", "relu-wide"):
        h = 3 if kind == "relu" else 5
        return {"W": th[:, :h * D].reshape(N, h, D), "b": 0.5 * th[:, h * D:]}
    if kind in ("sine", "sine-two"):
        c = 1 if kind == "sine" else 2
        z = th.reshape(N, c, D + 1)
        u = z[..., :D] / z[..., :D].norm(dim=-1, keepdim=True) * (0.5 + 0.5 * (1 + torch.erf(z[..., D:] / math.sqrt(2))))
        return {"u": u[:, 0] if c == 1 else u}
    if kind == "line":
        return {"P": (th / th.norm(dim=-1, keepdim=True))[:, :, None]}
    if kind == "plane":
        q, _ = torch.linalg.qr(th.reshape(N, D, 2))
        return {"P": q}
    if kind == "tree":
        return {"coord": th, "depth": 2}
    raise ValueError(kind)


def prior_draw(kind, N, g):
    if kind == "tree":
        return torch.randint(D, (N, 3), generator=g)
    return torch.randn(N, DIM[kind], generator=g)


def evidence(F, y, s2):
    """Log evidence of y [.., k] under y = F a + noise, a ~ N(0, s2 I); F [.., k, p]. p x p form (p <= 5)."""
    p = F.shape[-1]
    A = F.mT @ F / VAR + torch.eye(p) / s2
    L = torch.linalg.cholesky(A)
    b = (F.mT @ y[..., None])[..., 0] / VAR
    z = torch.linalg.solve_triangular(L, b[..., None], upper=False)[..., 0]
    k = y.shape[-1]
    return (-0.5 * y.square().sum(-1) / VAR + 0.5 * z.square().sum(-1) - torch.log(torch.diagonal(L, dim1=-2, dim2=-1)).sum(-1)
            - 0.5 * p * math.log(s2) - 0.5 * k * math.log(VAR) - 0.5 * k * math.log(2 * math.pi))


def post_mean(F, y, s2):
    p = F.shape[-1]
    A = F.mT @ F / VAR + torch.eye(p) / s2
    return torch.linalg.solve(A, (F.mT @ y[..., None]) / VAR)[..., 0]


class Pop:
    """SMC population of one kind for S streams x K particles."""

    def __init__(self, kind, S, K, sweeps, g):
        self.kind, self.S, self.K, self.sweeps, self.g = kind, S, K, sweeps, g
        self.s2 = T.scale(kind) ** 2
        self.th = prior_draw(kind, S * K, g)
        self.lw = torch.zeros(S, K)
        self.ll = torch.zeros(S, K)          # history log likelihood of each particle
        self.logZ = torch.zeros(S)
        self.beta = torch.full((S, 1), 0.3)
        self.acc = []

    def feats(self, th, x):
        """x [S, ..., D] -> [S, K, ..., p] for particles th [S*K, d]."""
        xs = x[:, None].expand(self.S, self.K, *x.shape[1:]).reshape(self.S * self.K, *x.shape[1:])
        f = T.features(self.kind, make_S(self.kind, th), xs)
        return f.reshape(self.S, self.K, *f.shape[1:])

    def hist_ll(self, th, x, y):
        """x [S, n, 5, D], y [S, n, 5] -> [S, K]"""
        if x.shape[1] == 0:
            return torch.zeros(self.S, self.K)
        F = self.feats(th, x)
        return evidence(F, y[:, None].expand(-1, self.K, -1, -1), self.s2).sum(-1)

    def step(self, x, y, xh, yh):
        """Absorb one task (x [S, 5, D], y [S, 5]); xh, yh: the whole history including it, for MCMC."""
        e = evidence(self.feats(self.th, x), y[:, None].expand(-1, self.K, -1), self.s2)
        self.logZ = self.logZ + torch.logsumexp(self.lw + e, 1) - torch.logsumexp(self.lw, 1)
        self.lw, self.ll = self.lw + e, self.ll + e
        self.th, self.lw, self.ll, _ = self.rejuvenate(self.th, self.lw, self.ll, (), lambda th: (self.hist_ll(th, xh, yh), ()))

    def rejuvenate(self, th, lw, ll, extra, target):
        """If ESS < K/2: systematic resampling, then MCMC sweeps on target(th) -> (log likelihood [S, K], extra tensors [S, K])."""
        w = torch.softmax(lw, 1)
        need = 1.0 / w.square().sum(1) < self.K / 2
        if not need.any():
            return th, lw, ll, extra
        u = (torch.rand(self.S, 1, generator=self.g) + torch.arange(self.K)[None]) / self.K
        idx = torch.searchsorted(w.cumsum(1).contiguous(), u.contiguous()).clamp(max=self.K - 1)
        idx = torch.where(need[:, None], idx, torch.arange(self.K)[None].expand(self.S, -1))
        th = th[(torch.arange(self.S)[:, None] * self.K + idx).flatten()]
        ll, extra = ll.gather(1, idx), tuple(e.gather(1, idx) for e in extra)
        lw = torch.where(need[:, None], torch.zeros_like(lw), lw)
        for _ in range(self.sweeps):
            if self.kind == "tree":
                prop = th.clone()
                j = torch.randint(3, (len(prop),), generator=self.g)
                prop[torch.arange(len(prop)), j] = torch.randint(D, (len(prop),), generator=self.g)
            else:
                b = self.beta.expand(-1, self.K).reshape(-1, 1)
                prop = torch.sqrt(1 - b ** 2) * th + b * torch.randn(th.shape, generator=self.g)
            llp, exp_ = target(prop)
            a = (torch.rand(self.S, self.K, generator=self.g).log() < (llp - ll)) & need[:, None]
            th = torch.where(a.reshape(-1, 1), prop, th)
            ll = torch.where(a, llp, ll)
            extra = tuple(torch.where(a, e1, e0) for e0, e1 in zip(extra, exp_))
            rate = a.float().sum(1, keepdim=True) / self.K
            self.acc.append(rate[need].mean().item())
            if self.kind != "tree":
                upd = torch.where(rate > 0.4, self.beta * 1.3, torch.where(rate < 0.2, self.beta / 1.5, self.beta)).clamp(1e-3, 1.0)
                self.beta = torch.where(need[:, None], upd, self.beta)
        return th, lw, ll, extra

    def probe_terms(self, xn, yn, xq, xh, yh):
        """Per probe count k = 0..10: (log p(first k probe examples | history) [S], posterior-mean prediction [S, 16]).
        The probe examples are absorbed one at a time like the history (they share one task's weights, so the likelihood is the
        joint evidence of the first k), with resampling and MCMC on history + probe; the population itself is left unchanged."""
        th, lw, llh = self.th, torch.log_softmax(self.lw, 1), self.ll
        beta = self.beta.clone()
        evp, logC, out = torch.zeros(self.S, self.K), torch.zeros(self.S), []
        for k in range(T.LONG + 1):
            if k:
                evk = evidence(self.feats(th, xn[:, :k]), yn[:, None, :k].expand(-1, self.K, -1), self.s2)
                inc = evk - evp
                logC = logC + torch.logsumexp(lw + inc, 1) - torch.logsumexp(lw, 1)
                lw = lw + inc
                kk = k

                def target(p):
                    h = self.hist_ll(p, xh, yh)
                    e = evidence(self.feats(p, xn[:, :kk]), yn[:, None, :kk].expand(-1, self.K, -1), self.s2)
                    return h + e, (h, e)
                th, lw, tot, (llh, evp) = self.rejuvenate(th, lw, llh + evk, (llh, evk), target)
            Fn, Fq = self.feats(th, xn[:, :k]), self.feats(th, xq)
            mu = post_mean(Fn, yn[:, None, :k].expand(-1, self.K, -1), self.s2)
            pred = (Fq @ mu[..., None])[..., 0]
            out.append((logC.clone(), (torch.softmax(lw, 1)[..., None] * pred).sum(1)))
        self.beta = beta
        return out


def combine(terms, logp, yq):
    """terms: {kind: probe_terms}; logp {kind: [S] log prior + log evidence}. Error curve [S, 11] of the kind-averaged predictor."""
    kinds = list(terms)
    errs = []
    for k in range(T.LONG + 1):
        lw = torch.stack([logp[c] + terms[c][k][0] for c in kinds], 1)
        w = torch.softmax(lw, 1)
        pred = sum(w[:, i, None] * terms[c][k][1] for i, c in enumerate(kinds))
        errs.append((pred - yq).square().mean(1) / D)
    return torch.stack(errs, 1)


def exact_tree(x, y, xn, yn, xq, yq, n):
    """Exact Bayes over all 64 depth-2 skeletons given the first n tasks."""
    grid = torch.cartesian_prod(*[torch.arange(D)] * 3)                       # [64, 3]
    S = len(x)
    s2 = T.scale("tree") ** 2
    th = grid[None].expand(S, -1, -1).reshape(-1, 3)
    feats = lambda xx: T.features("tree", make_S("tree", th), xx[:, None].expand(S, 64, *xx.shape[1:]).reshape(S * 64, *xx.shape[1:])).reshape(S, 64, *xx.shape[1:-1], 4)
    lp = evidence(feats(x[:, :n]), y[:, None, :n].expand(-1, 64, -1, -1), s2).sum(-1) if n else torch.zeros(S, 64)
    Fn, Fq = feats(xn), feats(xq)
    errs = []
    for k in range(T.LONG + 1):
        yk = yn[:, None, :k].expand(-1, 64, -1)
        w = torch.softmax(lp + evidence(Fn[:, :, :k], yk, s2), 1)
        pred = (w[..., None] * (Fq @ post_mean(Fn[:, :, :k], yk, s2)[..., None])[..., 0]).sum(1)
        errs.append((pred - yq).square().mean(1) / D)
    return torch.stack(errs, 1)


def run(kind, NS, K, sweeps, seed=0, first=0):
    full = Q.long_within(kind, 500)
    pops_kinds = list(T.TRAIN) + ([kind] if kind not in T.TRAIN else [])
    res = {f"B_train": [], "B_kind": [], "told": [], "post_kind": [], "acc": [], "exact_tree": []}
    for i in range(first, first + NS, CH):
        j = min(first + NS, i + CH)
        sl = lambda v: v[i:j]
        x, y, xn, yn, xq, yq = (sl(full[k]) for k in ("x", "y", "xn", "yn", "xq", "yq"))
        S = j - i
        g = torch.Generator().manual_seed(1000 * seed + i)
        pops = {c: Pop(c, S, K, sweeps, g) for c in pops_kinds}
        bt, bk, pk = [], [], []
        for n in range(max(POINTS) + 1):
            if n in POINTS:
                terms = {c: p.probe_terms(xn, yn, xq, x[:, :n], y[:, :n]) for c, p in pops.items()}
                prior = {c: p.logZ + math.log(1 / len(T.TRAIN)) for c, p in pops.items() if c in T.TRAIN}
                bt.append(combine({c: terms[c] for c in prior}, prior, yq))
                bk.append(combine({kind: terms[kind]}, {kind: torch.zeros(S)}, yq))
                pk.append(torch.softmax(torch.stack([prior[c] for c in T.TRAIN], 1), 1))
            if n < max(POINTS):
                for p in pops.values():
                    p.step(x[:, n], y[:, n], x[:, :n + 1], y[:, :n + 1])
        res["B_train"].append(torch.stack(bt, 1)), res["B_kind"].append(torch.stack(bk, 1)), res["post_kind"].append(torch.stack(pk, 1))
        res["acc"].append({c: (sum(p.acc) / max(1, len(p.acc))) for c, p in pops.items()})
        Sd = {k2: (v[i:j] if torch.is_tensor(v) else v) for k2, v in full["S"].items()} if "parts" not in full["S"] else None
        if Sd is not None:
            res["told"].append(mixture_curve(components(kind, Sd), xn, yn, xq, yq))
        if kind == "tree":
            res["exact_tree"].append(torch.stack([exact_tree(x, y, xn, yn, xq, yq, n) for n in POINTS], 1))
        print(kind, f"streams {j}/{first + NS}", "B_kind early", [round(v, 3) for v in res["B_kind"][-1][..., 1:4].mean((0, 2)).tolist()], flush=True)
    out = {k: (torch.cat(v) if v and torch.is_tensor(v[0]) else v) for k, v in res.items()}
    out.update(points=POINTS, kind=kind, N=NS, first=first, K=K, sweeps=sweeps)
    return out


if __name__ == "__main__":
    kind, out = sys.argv[1], sys.argv[2]
    NS = int(sys.argv[3]) if len(sys.argv) > 3 else 200
    K = int(sys.argv[4]) if len(sys.argv) > 4 else 1024
    sweeps = int(sys.argv[5]) if len(sys.argv) > 5 else 4
    first = int(sys.argv[6]) if len(sys.argv) > 6 else 0
    r = run(kind, NS, K, sweeps, first=first)
    os.makedirs(os.path.dirname(out), exist_ok=True)
    torch.save(r, out + ".tmp")
    os.replace(out + ".tmp", out)
    print("done", kind)
