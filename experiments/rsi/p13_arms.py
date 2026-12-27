"""Phase 13 I1: the remaining arms and environments of research/rsi_phase13_plan.md. Implemented and smoke-tested only; nothing
here has been trained or evaluated at scale.

Environments (p12_head.env_worlds12 / streams1 dispatch here for env in MISLEAD):
  stale   abrupt schedule; at each change the new world drops the previous world's FIRST column and keeps the rest, plus one fresh
          direction orthogonal to the previous subspace (rank 1: a fresh direction orthogonal to the old one). A previously useful
          direction becomes irrelevant.
  decoy   abrupt schedule with independent worlds; after the first change the target also contains a * sin(omega * u_old^T x), u_old
          = the previous world's first column: about 30% of the true gradient energy and about 5% of the target variance
          (calibrate_decoy, Monte Carlo on the training classes, fixed seed).

Learned writers (registered in p12_lw.WRITERS, trained by p12_lw.train like dir/rw):
  dirng   the direction writer without gradient inputs (vectors x, Mx, b, Mb; no label-free gradient terms)
  dirny   the direction writer without label inputs (vectors x, g, Mx, Mg, mean g; no b, Mb, y statistics)
  fwp     a generic gated fast-weight writer: keys k_i = MLP([x_i, y_i, M x_i]) in R^D, write unitF(sum k k^T); no gradient input
  fixm    one static learned PSD matrix (fixed meta-learned metric; ignores the task)
  lam     the writer's inputs, one scalar output per task: learned strength along the dominant direction (M0-motivated)

Conventional rules (own pipelines, no network; same probe protocol):
  metagrad_traj   online meta-gradient metric (Denevi-style): per task, projected gradient step on the task's leave-one-out GP error
  fact_traj       FACT-RFM adapted to our Gaussian-kernel GP: F = sum_ij a_i a_j k_ij dx_ij dx_ij^T / ell^2 (the kernel data-fit
                  gradient w.r.t. the metric), write unitF(((F M)(F M)^T)^{1/4}) (the paper's PSD symmetrisation). ADAPTED: the paper
                  states the kernel case for inner-product kernels only (arXiv 2507.05644, Prop. 5.1); verify before use.

Conditional suppression, continuously optimised:
  CondSupp2       lambda = -0.5 + 1.5 sigmoid(theta . phi), phi = [1, z(log l2/l1), z(logit rho1), z(log preq-error ratio M vs I),
                  z(tasks since the last write where the identity beat the current metric)]; per-row state resets on an empty geometry
  cma_es          a small (mu/mu_w, lambda)-CMA-ES for theta (numpy only)
"""
import math

import numpy as np
import torch
import torch.nn as nn

import p10_geom as G
import p12_lw as L
import p12_s0e as E
import p12_supp as P
import p6_refs as RF
import p6_tasks as W

D = L.D
MISLEAD = ("stale", "decoy")


# ------------------------------------------------------------------------------------------------ environments
def stale_worlds(N, g, U0, r, K):
    """K sequential worlds [N, K, D, RMAX]: world w drops world w-1's first column, shifts the rest left, adds a fresh direction
    orthogonal to world w-1's subspace in column r-1."""
    RM = W.RMAX
    Un = torch.zeros(N, K, D, RM)
    Un[:, 0] = U0
    cols = torch.arange(RM)[None, :]
    for w in range(1, K):
        prev = Un[:, w - 1]
        v = torch.randn(N, D, generator=g)
        v = v - (prev @ (prev.mT @ v[..., None]))[..., 0]                    # orthogonal to the previous subspace
        v = v / v.norm(dim=-1, keepdim=True).clamp(min=1e-12)
        shifted = torch.cat([prev[..., 1:], torch.zeros(N, D, 1)], -1)        # drop column 0
        new = torch.where((cols == (r - 1)[:, None])[:, None, :], v[..., None].expand(N, D, RM), shifted)
        Un[:, w] = new * (cols < r[:, None]).float()[:, None, :]
    return Un


DECOY = {}


def calibrate_decoy(var_frac=0.05, grad_frac=0.30, n=4000, seed=97_531):
    """a, omega so that Var(a sin(omega z)) = var_frac * E[y^2] (= 4) and the decoy's gradient energy is grad_frac of the total, given
    the mean true-gradient energy G0 of the training classes (Monte Carlo, fixed seed; cached per D)."""
    if D in DECOY:
        return DECOY[D]
    import p12_s0 as S
    g = torch.Generator().manual_seed(seed)
    tot = []
    for kk in W.TRAIN:
        U, r = W.draw_world(n, g)
        Sf = W.draw_family(kk, n, g)
        a, w = W.draw_tasks(kk, Sf, n, 1, g)
        x = torch.randn(n, 1, 16, D, generator=g)
        gr = S.true_grad(kk, Sf, a, w, x, U, r)
        tot.append(gr.square().sum(-1).mean())
    G0 = torch.stack(tot).mean().item()
    a = math.sqrt(2 * var_frac * 4.0)                                         # Var(a sin(omega z)) ~ a^2 / 2 for omega >~ 1.5
    omega = math.sqrt(grad_frac / (1 - grad_frac) * G0 / (a * a / 2))        # E[(a omega cos)^2] ~ a^2 omega^2 / 2
    DECOY[D] = (a, omega, G0)
    return DECOY[D]


def decoy_term(x, u_old):
    """x [N, T?, n, D], u_old [N, D] (zero = no decoy) -> [N, T?, n]."""
    a, om, _ = calibrate_decoy()
    z = (x * u_old.view(u_old.shape[0], *([1] * (x.dim() - 2)), D)).sum(-1)
    on = (u_old.norm(dim=-1) > 0).float().view(-1, *([1] * (x.dim() - 2)))
    return on * a * torch.sin(om * z)


# ------------------------------------------------------------------------------------------------ learned writers
def _common(x, y, g, Mcur):
    B, n, _ = x.shape
    gh = g / g.square().sum(-1).mean(1).sqrt().clamp(min=1e-9)[:, None, None]
    Mh = L.unit_or_zero(Mcur)
    yb, sd = y.mean(1, keepdim=True), y.std(1, keepdim=True)
    yc = (y - yb) / (sd + 1e-3)
    b = (yc[..., None] * x).mean(1)
    bx = lambda v: v[:, None].expand(B, n, D)
    return dict(x=x, g=gh, Mx=x @ Mh, Mg=gh @ Mh, b=bx(b), Mb=bx((b[:, None] @ Mh)[:, 0]), gb=bx(gh.mean(1)), yc=yc, sd=sd)


class MaskedDirWriter(nn.Module):
    """The direction writer's architecture restricted to a subset of its vectors (and, without labels, of its scalar inputs)."""
    SETS = {"dirng": ("x", "Mx", "b", "Mb"), "dirny": ("x", "g", "Mx", "Mg", "gb")}

    def __init__(self, seed, kind, hid=64, init_scale=0.1):
        super().__init__()
        gen = torch.Generator().manual_seed(3_000 + seed + (0 if kind == "dirng" else 500))
        self.kind, self.vec = kind, self.SETS[kind]
        nv = len(self.vec)
        self.iu = L.tri(nv)
        self.use_y = kind != "dirny"
        ni = 2 * (len(self.iu[0]) + (2 if self.use_y else 0))
        self.mlp = nn.Sequential(nn.Linear(ni, hid), nn.GELU(), nn.Linear(hid, hid), nn.GELU(), nn.Linear(hid, nv))
        L.init_params(self, gen, init_scale)

    def forward(self, x, y, g, Mcur, Gnet):
        c_ = _common(x, y, g, Mcur)
        B, n, _ = x.shape
        V = torch.stack([c_[k] for k in self.vec], 2)
        inv = (V @ V.mT)[..., self.iu[0], self.iu[1]]
        if self.use_y:
            inv = torch.cat([inv, c_["yc"][..., None], c_["sd"].expand(B, n)[..., None]], -1)
        c = self.mlp(torch.cat([inv, inv.mean(1, keepdim=True).expand_as(inv)], -1))
        base = c_["g"] if "g" in self.vec else 0.0                            # dirng has no gradient term to correct
        gp = base + (c[..., None] * V).sum(2)
        return G.unitF(gp.mT @ gp)


class FWPWriter(nn.Module):
    """Generic learned outer-product writer (no rotation equivariance, no gradient input): k_i = MLP([x_i, y_i, M x_i])."""
    def __init__(self, seed, hid=64, init_scale=0.1):
        super().__init__()
        gen = torch.Generator().manual_seed(4_000 + seed)
        self.mlp = nn.Sequential(nn.Linear(2 * D + 1, hid), nn.GELU(), nn.Linear(hid, hid), nn.GELU(), nn.Linear(hid, D))
        L.init_params(self, gen, init_scale)
        with torch.no_grad():                                                 # start near an isotropic write
            self.mlp[-1].bias.normal_(0, 1, generator=gen)

    def forward(self, x, y, g, Mcur, Gnet):
        c_ = _common(x, y, g, Mcur)
        k = self.mlp(torch.cat([x, c_["yc"][..., None], c_["Mx"]], -1))
        return G.unitF(k.mT @ k + 1e-6 * torch.eye(D))


class ConstWriter(nn.Module):
    """A single static learned PSD matrix (fixed meta-learned metric)."""
    def __init__(self, seed, init_scale=0.1):
        super().__init__()
        gen = torch.Generator().manual_seed(5_000 + seed)
        self.Lm = nn.Parameter(torch.eye(D) + init_scale * torch.randn(D, D, generator=gen))

    def forward(self, x, y, g, Mcur, Gnet):
        Gm = self.Lm @ self.Lm.T + 1e-6 * torch.eye(D)
        return G.unitF(Gm).expand(x.shape[0], D, D)


class LamWriter(nn.Module):
    """M0-motivated ablation: the direction writer's inputs and invariants, but ONE output per task: a congruence factor along the
    dominant direction u of Mcur, Gw = unitF(C Gnet C), C = I + (exp(z / 2) - 1) u u^T (z < 0 suppresses, z > 0 sharpens; z = 0 is
    the network). Tests whether the writer's useful content is a learned scalar control of the dominant direction (M0: matched_u1
    retains 83-113% of the gain)."""
    def __init__(self, seed, hid=64, init_scale=0.1):
        super().__init__()
        gen = torch.Generator().manual_seed(6_000 + seed)
        self.iu = L.tri(7)
        ni = 2 * (len(self.iu[0]) + 2)
        self.mlp = nn.Sequential(nn.Linear(ni, hid), nn.GELU(), nn.Linear(hid, hid), nn.GELU(), nn.Linear(hid, 1))
        L.init_params(self, gen, init_scale)

    def forward(self, x, y, g, Mcur, Gnet):
        c_ = _common(x, y, g, Mcur)
        B, n, _ = x.shape
        V = torch.stack([c_[k] for k in ("x", "g", "Mx", "Mg", "b", "Mb", "gb")], 2)
        inv = torch.cat([(V @ V.mT)[..., self.iu[0], self.iu[1]], c_["yc"][..., None], c_["sd"].expand(B, n)[..., None]], -1)
        z = self.mlp(torch.cat([inv, inv.mean(1, keepdim=True).expand_as(inv)], -1)).mean(1)[:, 0]   # one scalar per task
        lm, Vm = torch.linalg.eigh(E.sym(Mcur))
        u, ok = Vm[..., -1], lm[..., -1] > 1e-9
        C = torch.eye(D) + (torch.exp(z / 2) - 1)[:, None, None] * u[..., :, None] * u[..., None, :]
        return torch.where(ok[:, None, None], G.unitF(C @ Gnet @ C.mT), Gnet)


L.WRITERS.update(dirng=lambda seed: MaskedDirWriter(seed, "dirng"), dirny=lambda seed: MaskedDirWriter(seed, "dirny"),
                 fwp=FWPWriter, fixm=ConstWriter, lam=LamWriter)


# ------------------------------------------------------------------------------------------------ conventional rules
def _gp_alpha(Z, y, ell):
    n = Z.shape[1]
    K = RF.kern(Z, Z, ell)
    Lc = torch.linalg.cholesky(K + RF.NOISE ** 2 * torch.eye(n))
    al = torch.cholesky_solve(y[..., None], Lc)[..., 0]
    lev = -0.5 * (y * al).sum(1) - torch.log(torch.diagonal(Lc, dim1=1, dim2=2)).sum(1)
    return K, al, lev


def loo_err(X, y, A):
    """Differentiable leave-one-out GP squared error of the task's examples under the input map z = x A (evidence-weighted ells,
    weights detached)."""
    Z = X @ A
    n = X.shape[1]
    errs = []
    for i in range(n):
        keep = [j for j in range(n) if j != i]
        Zt, yt, zq = Z[:, keep], y[:, keep], Z[:, i:i + 1]
        mus, levs = [], []
        for ell in RF.ELLS:
            K, al, lev = _gp_alpha(Zt, yt, ell)
            mus.append((RF.kern(zq, Zt, ell) @ al[..., None])[:, 0, 0]), levs.append(lev)
        w = torch.softmax(torch.stack(levs, 1).detach(), 1)
        errs.append(((w * torch.stack(mus, 1)).sum(1) - y[:, i]).square())
    return torch.stack(errs, 1).mean(1)


def _probe_set(P11, PROBES):
    return set(PROBES), P11


def metagrad_traj(xp, yp, lr, P11=None, PROBES=None):
    """Online meta-gradient metric: A (input map, lambda_max = 1) <- PSD-project(A - lr * normalised grad of the task's LOO error).
    Returns the metric A^2 at the probes [N, P, D, D]."""
    P11 = P11 or L.P11
    PROBES = PROBES or L.PROBES
    Bt = len(xp)
    A, Ms = torch.eye(D).expand(Bt, D, D).clone(), []
    for j in range(P11 + 1):
        if j in PROBES:
            Ms.append(A @ A)
        if j == P11:
            break
        Av = A.clone().requires_grad_(True)
        with torch.enable_grad():
            loss = loo_err(xp[:, j], yp[:, j], Av).sum()
            gA, = torch.autograd.grad(loss, Av)
        gA = E.sym(gA)
        gA = gA / gA.flatten(1).norm(dim=1).clamp(min=1e-12)[:, None, None]
        lam, V = torch.linalg.eigh(E.sym(A - lr * gA))
        lam = lam.clamp(min=0)
        A = V @ torch.diag_embed(lam / lam[:, -1:].clamp(min=1e-12)) @ V.mT
    return torch.stack(Ms, 1)


def fact_matrix(X, y, A):
    """Kernel data-fit gradient w.r.t. the metric (x-space), evidence-weighted over ells: sum_ij a_i a_j k_ij dx dx^T / ell^2."""
    Z = X @ A
    dX = X[:, :, None, :] - X[:, None, :, :]                                 # [B, n, n, D]
    Fs, levs = [], []
    for ell in RF.ELLS:
        K, al, lev = _gp_alpha(Z, y, ell)
        wgt = al[:, :, None] * al[:, None, :] * K / ell ** 2
        Fs.append(torch.einsum("bij,bijd,bije->bde", wgt, dX, dX)), levs.append(lev)
    w = torch.softmax(torch.stack(levs, 1), 1)
    return (w[:, :, None, None] * torch.stack(Fs, 1)).sum(1)


def psd_root(Mx, p):
    lam, V = torch.linalg.eigh(E.sym(Mx))
    return V @ torch.diag_embed(lam.clamp(min=0) ** p) @ V.mT


def fact_traj(xp, yp, eta_min, alpha, s=1.0, eps=0.3, P11=None, PROBES=None):
    """FACT-RFM adapted (see module docstring): Macc <- (1 - eta) Macc + eta * unitF(((F Macc)(F Macc)^T)^{1/4}), first write
    unitF(psd(F)); the metric map A follows as in conv_traj (Qeps of Macc^s). Returns Macc at the probes."""
    P11 = P11 or L.P11
    PROBES = PROBES or L.PROBES
    Bt = len(xp)
    Q, Macc, Ms = torch.eye(D).expand(Bt, D, D).clone(), torch.zeros(Bt, D, D), []
    for j in range(P11 + 1):
        if j in PROBES:
            Ms.append(Macc.clone())
        if j == P11:
            break
        A = Q / torch.linalg.eigvalsh(Q)[:, -1].clamp(min=1e-12)[:, None, None]
        F = fact_matrix(xp[:, j], yp[:, j], A)
        if j == 0:
            Gt, eta = G.unitF(psd_root(F, 1.0) + 1e-9 * torch.eye(D)), torch.ones(Bt)
        else:
            FM = F @ Macc
            Gt = G.unitF(psd_root(FM @ FM.mT, 0.25) + 1e-9 * torch.eye(D))
            eta = torch.full((Bt,), max(eta_min, (j + 1) ** -alpha))
        Macc = (1 - eta)[:, None, None] * Macc + eta[:, None, None] * Gt
        Q = G.Qeps(G.matpow(Macc, s), eps)
    return torch.stack(Ms, 1)


# ------------------------------------------------------------------------------------------------ conditional suppression (continuous)
class CondSupp2(nn.Module):
    NF = 5

    def __init__(self, theta, std):
        super().__init__()
        self.theta, self.std = torch.as_tensor(theta, dtype=torch.float), std   # std: [(mean, sd)] for features 1..4
        self.since = None

    def forward(self, xs, ys, g, Mcur, Gnet):
        B = Mcur.shape[0]
        lm, V = torch.linalg.eigh(E.sym(Mcur))
        u, ok = V[..., -1], lm[..., -1] > 1e-9
        if self.since is None or len(self.since) != B:
            self.since = torch.zeros(B)
        self.since = torch.where(ok, self.since, torch.zeros_like(self.since))   # new lifetime (empty geometry): reset
        A = L.unit_or_zero(Mcur) + 1e-3 * torch.eye(D)
        import p12_head as H
        ratio = torch.log(H.preq_err(xs, ys, A).clamp(min=1e-6) / H.preq_err(xs, ys, torch.eye(D).expand(B, D, D)).clamp(min=1e-6))
        self.since = torch.where(ratio > 0, torch.zeros_like(self.since), self.since + 1)
        f = [torch.log(lm[..., -2].clamp(min=0) / lm[..., -1].clamp(min=1e-12) + 1e-6), P.logit(P.quad(P.trnorm(Gnet), u)), ratio,
             torch.log1p(self.since)]
        z = self.theta[0] + sum(self.theta[i + 1] * (f[i] - self.std[i][0]) / self.std[i][1] for i in range(4))
        lam = -0.5 + 1.5 * torch.sigmoid(z)
        Aa = torch.eye(D) - lam[..., None, None] * u[..., :, None] * u[..., None, :]
        Gs = Aa @ Gnet @ Aa.mT
        ok = ok & (Gs.flatten(-2).norm(dim=-1) > 1e-12)
        return torch.where(ok[:, None, None], G.unitF(Gs), Gnet)


def cma_es(f, x0, sigma0, budget, seed=0):
    """Minimise f: R^n -> R with a basic (mu/mu_w, lambda)-CMA-ES (Hansen's defaults). Returns (best x, best f, history)."""
    rng = np.random.default_rng(seed)
    n = len(x0)
    lam = 4 + int(3 * math.log(n))
    mu = lam // 2
    w = np.log(mu + 0.5) - np.log(np.arange(1, mu + 1))
    w /= w.sum()
    mueff = 1 / (w ** 2).sum()
    cc, cs = (4 + mueff / n) / (n + 4 + 2 * mueff / n), (mueff + 2) / (n + mueff + 5)
    c1 = 2 / ((n + 1.3) ** 2 + mueff)
    cmu = min(1 - c1, 2 * (mueff - 2 + 1 / mueff) / ((n + 2) ** 2 + mueff))
    damps = 1 + 2 * max(0, math.sqrt((mueff - 1) / (n + 1)) - 1) + cs
    chiN = math.sqrt(n) * (1 - 1 / (4 * n) + 1 / (21 * n * n))
    m, sigma = np.asarray(x0, float), sigma0
    C, pc, ps = np.eye(n), np.zeros(n), np.zeros(n)
    best, fbest, hist, evals = m.copy(), f(m), [], 1
    hist.append((m.tolist(), fbest))
    while evals + lam <= budget:
        Bm, Dm = np.linalg.eigh(C)[1], np.sqrt(np.maximum(np.linalg.eigh(C)[0], 1e-20))
        zs = rng.standard_normal((lam, n))
        ys = zs @ np.diag(Dm) @ Bm.T
        xs = m + sigma * ys
        fs = np.array([f(x) for x in xs])
        evals += lam
        for x, fx in zip(xs, fs):
            hist.append((x.tolist(), float(fx)))
            if fx < fbest:
                best, fbest = x.copy(), float(fx)
        idx = np.argsort(fs)[:mu]
        yw = (w[:, None] * ys[idx]).sum(0)
        m = m + sigma * yw
        Cih = Bm @ np.diag(1 / Dm) @ Bm.T
        ps = (1 - cs) * ps + math.sqrt(cs * (2 - cs) * mueff) * (Cih @ yw)
        hs = np.linalg.norm(ps) / math.sqrt(1 - (1 - cs) ** (2 * evals / lam)) < (1.4 + 2 / (n + 1)) * chiN
        pc = (1 - cc) * pc + hs * math.sqrt(cc * (2 - cc) * mueff) * yw
        C = (1 - c1 - cmu) * C + c1 * (np.outer(pc, pc) + (not hs) * cc * (2 - cc) * C) + cmu * (w[:, None, None] * np.einsum("ki,kj->kij", ys[idx], ys[idx])).sum(0)
        sigma *= math.exp((cs / damps) * (np.linalg.norm(ps) / chiN - 1))
    return best, fbest, hist
