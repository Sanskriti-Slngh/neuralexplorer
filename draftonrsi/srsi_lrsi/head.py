"""Improvement head H_psi (design §3.2) and the learner-side observation that feeds it.

`observe(model, task)` uses ONLY the LearnerTask (demos without the reserved one; test inputs). It returns:
- the adapted fast state e_tau;
- trajectory features before adaptation (phi0) and after it (e_tau);
- the gradient of the demonstration loss for each editable matrix (trunk at e_tau; phi0 at e = phi0);
- the fast-state change e_tau - phi0 and the adaptation losses.

`ImprovementHead(obs, history)` proposes a persistent low-rank edit (A_l, B_l) for each editable matrix (8 trunk + phi0):
- Perceiver latents per (matrix, rank) cross-attend over the task tokens plus that matrix's gradient tokens; then one
  self-attention over all latents;
- each latent emits one A row and one B column through a free head (B scale 0 at init: the first edit is exactly zero) plus a
  gradient-span part (coefficients on the matrix's top-r gradient singular vectors; B coefficients zero at init);
- per-matrix step scale; safety cap ||BA||_F <= cap * ||W||_F (binding logged).
Modes:
- traj: every input;
- notraj: no trajectory tokens of either kind;
- final: trajectory tokens of the final step only;
- const: no task input (learned constant tokens, no gradient-span part), i.e. the universal-edit control U.
"""
from __future__ import annotations

import hashlib
import math

import torch
import torch.nn.functional as F
from torch import nn

from srsi_lrsi.fast_state import _batch, adapt, ds_loss
from srsi_lrsi.trajectory import N_SCAL, featurise

MODES = ("traj", "notraj", "final", "const")
N_HIST, HIST_DIM = 8, 4   # history row: log proposal norm, V1 provisional flag, probation commit(+1)/revert(-1), position


def _grads(model, task, e_tau, device):
    """Dense gradient of the (unaugmented) demonstration loss w.r.t. each editable matrix."""
    x, y = _batch(model, list(task.demos), device)
    mats = model.editable()
    trunk_w = [m.base.weight for _, m in mats[:-1]]
    req = [w.requires_grad for w in trunk_w]
    for w in trunk_w:
        w.requires_grad_(True)
    try:
        loss, _ = ds_loss(model, e_tau, x, y)
        g_trunk = torch.autograd.grad(loss, trunk_w)
    finally:
        for w, r in zip(trunk_w, req):
            w.requires_grad_(r)
    e0 = model.phi0.value.detach().clone().requires_grad_(True)
    loss0, _ = ds_loss(model, e0, x, y)
    (g_phi,) = torch.autograd.grad(loss0, [e0])
    return [g.detach() for g in g_trunk] + [g_phi.detach()]


def observe(model, task, K=32, seed=0, device="cpu"):
    """Learner-side only: LearnerTask -> (e_tau, adapt_log, obs)."""
    e_tau, alog = adapt(model, task.demos, K=K, seed=seed, device=device)
    phi0 = model.phi0.value.detach()
    obs = {"traj0": featurise(model, phi0, task, 0, device), "traj1": featurise(model, e_tau, task, 1, device),
           "grads": _grads(model, task, e_tau, device), "de": (e_tau - phi0).detach(),
           "loss": torch.tensor([alog["loss"][0], alog["loss"][-1]], device=device)}
    return e_tau, alog, obs


def digest_inputs(obs, history):
    """sha256 over every tensor the head receives (non-interference tests)."""
    h = hashlib.sha256()
    for k in ("traj0", "traj1"):
        for kk in sorted(obs[k]):
            h.update(obs[k][kk].detach().cpu().contiguous().numpy().tobytes())
    for g in obs["grads"]:
        h.update(g.detach().cpu().contiguous().numpy().tobytes())
    h.update(obs["de"].cpu().contiguous().numpy().tobytes()); h.update(obs["loss"].cpu().numpy().tobytes())
    h.update(history.detach().cpu().contiguous().numpy().tobytes())
    return h.hexdigest()


class XAttn(nn.Module):
    def __init__(self, d, heads=4):
        super().__init__()
        self.att = nn.MultiheadAttention(d, heads, batch_first=True)
        self.lq, self.lk, self.l2 = nn.LayerNorm(d), nn.LayerNorm(d), nn.LayerNorm(d)
        self.mlp = nn.Sequential(nn.Linear(d, 4 * d), nn.GELU(), nn.Linear(4 * d, d))

    def forward(self, q, kv):
        k = self.lk(kv)
        q = q + self.att(self.lq(q), k, k, need_weights=False)[0]
        return q + self.mlp(self.l2(q))


class ImprovementHead(nn.Module):
    def __init__(self, model, mode="traj", d_h=64, rank=4, cap=0.05, step0=1e-2, seed=0):
        super().__init__()
        assert mode in MODES
        g = torch.random.fork_rng(); g.__enter__()
        try:
            torch.manual_seed(seed)
            self.mode, self.r, self.cap = mode, rank, cap
            self.shapes = [tuple(m.base.weight.shape) for _, m in model.editable()]   # (out, in)
            n, d = len(self.shapes), model.c.d
            self.n = n
            self.traj = nn.Linear(N_SCAL + 2 * d, d_h)
            self.step_emb = nn.Embedding(model.c.n_sup, d_h)
            self.kind_emb = nn.Embedding(4, d_h)                         # (kind, phase)
            self.de = nn.Linear(d, d_h)
            self.loss_tok = nn.Linear(2, d_h)
            self.hist = nn.Linear(HIST_DIM, d_h)
            self.row = nn.ModuleList([nn.Linear(i, d_h) for _, i in self.shapes])   # gradient right singular vectors (in)
            self.col = nn.ModuleList([nn.Linear(o, d_h) for o, _ in self.shapes])   # left singular vectors (out)
            self.sig = nn.Linear(1, d_h)
            self.const_tok = nn.Parameter(torch.randn(n, 1, d_h) * 0.02)
            self.Z0 = nn.Parameter(torch.randn(n, rank, d_h) * 0.02)
            self.mat_emb = nn.Parameter(torch.randn(n, d_h) * 0.02)
            self.cross = nn.ModuleList([XAttn(d_h), XAttn(d_h)])
            self.sa_ln = nn.LayerNorm(d_h)
            self.sa = nn.MultiheadAttention(d_h, 4, batch_first=True)
            self.pre = nn.Sequential(nn.LayerNorm(d_h), nn.Linear(d_h, d_h), nn.GELU(), nn.Linear(d_h, d_h))
            self.free_A = nn.ModuleList([nn.Linear(d_h, i, bias=False) for _, i in self.shapes])
            self.free_B = nn.ModuleList([nn.Linear(d_h, o, bias=False) for o, _ in self.shapes])
            for (o, i), fa, fb in zip(self.shapes, self.free_A, self.free_B):
                nn.init.normal_(fa.weight, std=0.5 / math.sqrt(d_h + i * rank)); nn.init.normal_(fb.weight, std=0.5 / math.sqrt(d_h + o * rank))
            self.cA = nn.Linear(d_h, rank)
            self.cB = nn.Linear(d_h, rank)
            nn.init.zeros_(self.cB.weight); nn.init.zeros_(self.cB.bias)
            self.s_B = nn.Parameter(torch.zeros(n))                      # free-head B scale: zero, so the first edit is 0
            self.log_step = nn.Parameter(torch.full((n,), math.log(step0)))
        finally:
            g.__exit__(None, None, None)

    # ------------------------------------------------------------ tokens
    def _traj_tokens(self, t):
        keep = torch.ones_like(t["step"], dtype=torch.bool)
        if self.mode == "final":
            keep = t["step"] == t["step"].max()
        x = torch.cat([t["scal"], t["zH"], t["zL"]], -1)[keep]
        return self.traj(x) + self.step_emb(t["step"][keep]) + self.kind_emb(2 * t["kind"][keep] + t["phase"][keep])

    def _svd(self, G):
        U, S, Vh = torch.linalg.svd(G.float(), full_matrices=False)
        r = min(self.r, S.shape[0])
        s = S[:r] / (S[:1].clamp_min(1e-30))
        return U[:, :r], s, Vh[:r]

    def forward(self, obs, history):
        """-> (A list [r, in], B list [out, r], info). history: [N_HIST, HIST_DIM]."""
        dev = self.Z0.device
        if self.mode == "const":
            glob = None
            per = [self.const_tok[l] for l in range(self.n)]
            svds = None
        else:
            toks = []
            if self.mode != "notraj":
                toks += [self._traj_tokens(obs["traj0"]), self._traj_tokens(obs["traj1"])]
            toks += [self.de(obs["de"]), self.loss_tok(obs["loss"].view(1, 2)), self.hist(history)]
            glob = torch.cat(toks, 0)
            svds = [self._svd(G) for G in obs["grads"]]
            per = []
            for l, (U, s, Vh) in enumerate(svds):
                gt = torch.cat([self.row[l](Vh) + self.sig(s[:, None]), self.col[l](U.T) + self.sig(s[:, None])], 0)
                per.append(torch.cat([glob, gt], 0))
        lat = self.Z0 + self.mat_emb[:, None, :]
        outs = []
        for l in range(self.n):
            q = lat[l:l + 1]
            for blk in self.cross:
                q = blk(q, per[l][None])
            outs.append(q[0])
        Z = torch.stack(outs)                                            # [n, r, d_h]
        y = self.sa_ln(Z.reshape(1, -1, Z.shape[-1]))
        Z = Z + self.sa(y, y, y, need_weights=False)[0].reshape(Z.shape)
        H = self.pre(Z)
        H = H / H.norm(dim=-1, keepdim=True).clamp_min(1e-12)
        A, B, bound = [], [], []
        for l, (o, i) in enumerate(self.shapes):
            h = H[l]                                                     # [r, d_h]
            a = self.free_A[l](h)                                        # [r, in]
            b = self.s_B[l] * self.free_B[l](h)                          # [r, out]
            if svds is not None:
                U, s, Vh = svds[l]
                k = s.shape[0]
                a = a + self.cA(h)[:, :k] @ Vh                           # span of gradient right singular vectors
                b = b + self.cB(h)[:, :k] @ (U * s).T                    # span of (scaled) left singular vectors
            b = b * self.log_step[l].exp()
            Bm = b.T                                                     # [out, r]
            dW = Bm @ a
            W = self._wnorm[l] if hasattr(self, "_wnorm") else 1.0
            nrm = torch.sqrt((dW * dW).sum() + 1e-30)                     # finite gradient at an exactly-zero edit
            scale = torch.clamp(self.cap * W / (nrm + 1e-30), max=1.0)
            bound.append(bool(scale < 1.0))
            sq = scale.sqrt()
            A.append(a * sq); B.append(Bm * sq)
        return A, B, {"bound": bound}

    def set_weight_norms(self, model):
        self._wnorm = [float(m.base.weight.detach().norm()) for _, m in model.editable()]
        self._wnorm = [w if w > 0 else 1.0 for w in self._wnorm]


def flat_edit(A, B):
    """The dense edit as one vector (diversity metrics)."""
    return torch.cat([(b.detach().cpu().double() @ a.detach().cpu().double()).reshape(-1) for a, b in zip(A, B)])   # CPU: MPS has no float64
