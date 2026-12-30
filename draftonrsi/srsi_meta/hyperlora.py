"""Task 7H-B: a structured LoRA hypernetwork H1 (TASK7HA_DESIGN.md section 3).

Structure from Doc-to-LoRA's HyperLoRA (Perceiver aggregator; r learned latent queries per edited matrix; per-matrix
residual-MLP pre-head; heads mapping EACH latent to a full row of A and a full column of B; scaler_B = 0 at init so the
first generated edit is exactly zero). Conditioning from MEND's gradient decomposition: for every editable linear map,
the support gradient is sum_i delta_i u_i^T over (instance, token, loop), so the token set {(u_i, delta_i)} carries the
gradient exactly, plus the activations themselves.

Input modes (all share the architecture):
    full    (u, delta) tokens + loop / matrix embeddings + a global support-context token (losses by loop, exact rates,
            pooled state, task statistics)
    ud      (u, delta) tokens, NO global context
    u       u tokens only (delta zeroed), no context: activation-only (D2L-like)
    gonly   GRADIENT-ONLY: tokens are the rows and columns of the aggregated support gradient G_l = sum_i delta_i u_i^T;
            no per-token activations, no context
    const   no episode-dependent input at all: one learned constant token per matrix (the support is never read)
The generated edit B_l A_l is projected onto the unchanged trust region ||dW_l|| <= tau ||W_l|| of srsi_meta.edits.
No Adam-like update equation is involved.
"""
from __future__ import annotations

import math
import time

import torch
import torch.nn as nn
import torch.nn.functional as F

from srsi_meta import flood_adapt as FA
from srsi_meta.adapt import Capture, adaptation_lock, loss_parts, task_stats

MODES = ("full", "ud", "u", "gonly", "const")


# ---------------------------------------------------------------- support features (detached)
def support_features(model, space, support, dev, need_tokens=True):
    """One support forward + backward at the unedited network (multi-depth support loss). Returns per matrix the
    masked token sets U_l [N, d_in], D_l [N, d_out] (padding removed; loop index per token), the exact dense support
    gradient G_l = dL/d(dW_l) [d_out, d_in] from autograd, and the global context (support representation, task stats).
    Every returned tensor is detached: no meta-gradient flows through the features."""
    FA.check_pairs(support)
    b = FA.batch_of([g for g, _ in support], [y for _, y in support], dev)
    Dz = [torch.zeros(o, i, device=dev, dtype=space.dtype, requires_grad=True) for o, i in space.shapes]
    with adaptation_lock():
        space.apply({"D": Dz})
        try:
            with Capture(space, keep_graph=False) as cap:
                outs, h = FA.run_loops(model, b, FA.T_MAX, range(1, FA.T_MAX + 1))
                L, _ = FA.per_loop_losses(outs, b, range(1, FA.T_MAX + 1))
                loss = FA.multi_depth(L)
                G = torch.autograd.grad(loss, Dz)
        finally:
            space.clear()
    with torch.no_grad():
        rep = FA.support_rep(model, outs, b, h, L)
        _, lc, ls = loss_parts(outs[FA.T_MAX], b)
        stats, _ = task_stats(outs[FA.T_MAX], b, lc, ls, None)
    valid = b["valid"].reshape(-1)
    out = {"G": [g.detach() for g in G], "context": torch.cat([rep.mean(0), rep.std(0, unbiased=False), stats.to(rep.dtype)]).detach(),
           "support_loss": float(loss.detach()), "n_calls": [len(cap.u[l]) for l in range(space.n)]}
    if need_tokens:
        U, D, T = [], [], []
        for l in range(space.n):
            o, i = space.shapes[l]
            us = [u.reshape(-1, i)[valid] for u in cap.u[l]]
            ds = [d.reshape(-1, o)[valid] for d in reversed(cap.d[l])]        # hooks fire in reverse call (loop) order
            U.append(torch.cat(us)); D.append(torch.cat(ds))
            T.append(torch.cat([torch.full((len(x),), t, device=dev, dtype=torch.long) for t, x in enumerate(us)]))
        out.update({"U": U, "D": D, "loop": T})
    return out


def reconstruct_gradient(feats):
    """sum_i delta_i u_i^T from the captured token pairs (must equal feats["G"])."""
    return [D.T @ U for U, D in zip(feats["U"], feats["D"])]


# ---------------------------------------------------------------- the network
class _XAttn(nn.Module):
    def __init__(self, d, heads):
        super().__init__()
        self.h = heads; self.lq, self.lk = nn.LayerNorm(d), nn.LayerNorm(d)
        self.q, self.kv, self.o = nn.Linear(d, d), nn.Linear(d, 2 * d), nn.Linear(d, d)
        self.ln2 = nn.LayerNorm(d); self.mlp = nn.Sequential(nn.Linear(d, 4 * d), nn.GELU(), nn.Linear(4 * d, d))

    def forward(self, x, ctx):
        """x [n_q, d] latents; ctx [n_k, d] tokens."""
        d = x.shape[-1]; hd = d // self.h
        q = self.q(self.lq(x)).view(-1, self.h, hd).transpose(0, 1)
        k, v = self.kv(self.lk(ctx)).view(-1, 2, self.h, hd).permute(1, 2, 0, 3)
        a = F.scaled_dot_product_attention(q[None], k[None], v[None])[0].transpose(0, 1).reshape(-1, d)
        x = x + self.o(a)
        return x + self.mlp(self.ln2(x))


class _ResMLP(nn.Module):
    def __init__(self, d):
        super().__init__()
        self.ln = nn.LayerNorm(d); self.f = nn.Sequential(nn.Linear(d, 2 * d), nn.GELU(), nn.Linear(2 * d, d))

    def forward(self, x):
        return x + self.f(self.ln(x))


class HyperLoRA(nn.Module):
    def __init__(self, space, mode="full", d_h=128, heads=4, n_cross=2, self_attn=True, n_pre=2, ctx_dim=2 * FA.REP_DIM + 8, n_loops=FA.T_MAX):
        super().__init__()
        assert mode in MODES
        self.mode, self.self_attn_on, self.r, self.n = mode, bool(self_attn), space.rank, space.n
        self.shapes = space.shapes
        self.latents = nn.Parameter(torch.randn(space.n, space.rank, d_h) * 0.02)
        self.mat_emb = nn.Parameter(torch.randn(space.n, d_h) * 0.02)
        if mode in ("full", "ud", "u"):
            self.P_u = nn.ModuleList([nn.Linear(i, d_h, bias=False) for _, i in space.shapes])
            self.loop_emb = nn.Embedding(n_loops, d_h)
            self.scal = nn.Linear(2, d_h)
        if mode in ("full", "ud"):
            self.P_d = nn.ModuleList([nn.Linear(o, d_h, bias=False) for o, _ in space.shapes])
        if mode == "full":
            self.ctx = nn.Sequential(nn.Linear(ctx_dim, d_h), nn.GELU(), nn.Linear(d_h, d_h))
        if mode == "gonly":
            self.P_row = nn.ModuleList([nn.Linear(i, d_h, bias=False) for _, i in space.shapes])   # rows of G (one per output unit)
            self.P_col = nn.ModuleList([nn.Linear(o, d_h, bias=False) for o, _ in space.shapes])   # columns of G (one per input unit)
            self.type_emb = nn.Parameter(torch.randn(2, d_h) * 0.02); self.g_scal = nn.Linear(1, d_h)
        if mode == "const":
            self.const_tok = nn.Parameter(torch.randn(space.n, 1, d_h) * 0.02)
        self.tok_ln = nn.LayerNorm(d_h)
        self.cross = nn.ModuleList([_XAttn(d_h, heads) for _ in range(n_cross)])
        self.sa_ln = nn.LayerNorm(d_h); self.sa = nn.MultiheadAttention(d_h, heads, batch_first=True) if self_attn else None
        self.pre = nn.ModuleList([nn.Sequential(*[_ResMLP(d_h) for _ in range(n_pre)]) for _ in range(space.n)])
        self.heads = nn.ParameterList()
        for o, i in space.shapes:                                           # D2L _bias_hyper_init-style scale
            self.heads.append(nn.Parameter(torch.randn(i + o, d_h) * (0.5 / math.sqrt(d_h + (i + o) * space.rank))))
        self.bias_A = nn.ParameterList([nn.Parameter(torch.randn(space.rank, i) * (0.2 / math.sqrt(i * space.rank))) for _, i in space.shapes])
        self.s_A = nn.Parameter(torch.ones(space.n)); self.s_B = nn.Parameter(torch.zeros(space.n))   # scaler_B = 0: first edit is zero
        self.to(device=space.dev, dtype=space.dtype)

    def n_params(self):
        return sum(p.numel() for p in self.parameters())

    @staticmethod
    def _rms(x):
        return x.pow(2).mean().clamp_min(1e-30).sqrt()

    def tokens(self, l, feats):
        if self.mode == "const":
            return self.const_tok[l]
        if self.mode == "gonly":
            G = feats["G"][l]; s = self._rms(G); Gn = G / s
            rows = self.P_row[l](Gn) + self.type_emb[0]; cols = self.P_col[l](Gn.T) + self.type_emb[1]
            t = torch.cat([rows, cols]) + self.mat_emb[l] + self.g_scal(torch.log(s).reshape(1, 1))
            return self.tok_ln(t)
        U = feats["U"][l]; su = self._rms(U)
        t = self.P_u[l](U / su) + self.loop_emb(feats["loop"][l]) + self.mat_emb[l]
        if self.mode in ("full", "ud"):
            D = feats["D"][l]; sd = self._rms(D)
            t = t + self.P_d[l](D / sd)
            sc = torch.stack([torch.log(su), torch.log(sd)])
        else:
            sc = torch.stack([torch.log(su), torch.zeros_like(su)])
        t = self.tok_ln(t + self.scal(sc))
        if self.mode == "full":
            c = feats["context"]; c = torch.sign(c) * torch.log1p(c.abs())
            t = torch.cat([t, self.ctx(c)[None]])
        return t

    def forward(self, feats):
        lat = [self.latents[l] + self.mat_emb[l] for l in range(self.n)]
        toks = [self.tokens(l, feats) for l in range(self.n)]
        for blk in self.cross:
            lat = [blk(lat[l], toks[l]) for l in range(self.n)]
        Z = torch.stack(lat)                                                # [n, r, d_h]
        if self.sa is not None:
            x = self.sa_ln(Z.reshape(1, -1, Z.shape[-1]))
            Z = Z + self.sa(x, x, x, need_weights=False)[0].reshape(Z.shape)
        A, B = [], []
        for l, (o, i) in enumerate(self.shapes):
            hz = self.pre[l](Z[l]); hz = hz / hz.norm(dim=-1, keepdim=True).clamp_min(1e-12)
            ab = hz @ self.heads[l].T                                      # [r, i + o]: each latent -> one A row + one B column
            A.append(self.s_A[l] * ab[:, :i] + self.bias_A[l])
            B.append((self.s_B[l] * ab[:, i:]).T)                          # [o, r]
        return {"A": A, "B": B}


def hyper_edit(H, model, space, support, dev, tau=0.1):
    """(projected edit state, log). The support is read only by support_features (never for H.mode == 'const')."""
    t0 = time.time(); lg = {"fwd": 0, "bwd": 0}
    if H.mode == "const":
        feats = None
    else:
        feats = support_features(model, space, support, dev, need_tokens=H.mode != "gonly"); lg["fwd"] = lg["bwd"] = 1
    st = space.project(H(feats), tau)
    lg["s"] = time.time() - t0; lg["saturated"] = list(getattr(space, "last_saturated", []))
    return st, lg
