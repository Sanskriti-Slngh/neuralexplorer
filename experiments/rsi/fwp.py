"""Small sequence learners for E3: SRWM, DeltaNet and a Transformer, all on CPU.

SRWM and DeltaNet follow IDSIA/modern-srwm (MIT licence, (c) 2021 Kazuki Irie), whose kernels are
CUDA only. test_rsi.py checks this port against tensors produced by the authors' own reference loop.

Common interface:
    preds, states = model(demos [B, N, d_in], queries [B, N+1, Q, d_in], state=None)
preds[:, n] answers queries[:, n] after n demos. Answering a query never changes the state.
"""
import math

import torch
import torch.nn as nn
import torch.nn.functional as F


class FF(nn.Module):
    def __init__(self, dim, mult=2):
        super().__init__()
        self.ln, self.a, self.b = nn.LayerNorm(dim), nn.Linear(dim, mult * dim), nn.Linear(mult * dim, dim)

    def forward(self, x):
        return x + self.b(self.a(self.ln(x)).relu())


def srwm_step(W, x, E):
    """One self-modification. W: [BH, E, 3E+4] = [W_y | W_q | W_k | w_b], x: [BH, 1, E]."""
    y, q, k, b = (x @ W).split((E, E, E, 4), 2)
    k, q, b = k.softmax(-1), q.softmax(-1), b.sigmoid()
    rate = torch.cat([b[..., :1].expand(-1, -1, E), b[..., 1:2].expand(-1, -1, E),
                      b[..., 2:3].expand(-1, -1, E), b[..., 3:].expand(-1, -1, 4)], 2)
    return y, W + k.mT @ (rate * (q @ W - k @ W))


class SRWM(nn.Module):
    """Every weight of the layer, including those that decide the updates, is rewritten each step."""

    def __init__(self, dim, heads):
        super().__init__()
        E = dim // heads
        self.H, self.E = heads, E
        W = torch.randn(heads, E, 3 * E + 4) / math.sqrt(E)
        W[..., 3 * E:] -= 1.0  # beta_init in the official code
        self.W = nn.Parameter(W)
        self.ln, self.out = nn.LayerNorm(dim), nn.Linear(dim, dim, bias=False)

    def init_state(self, B):
        return self.W.expand(B, *self.W.shape).flatten(0, 1)

    def forward(self, h, hq, W):
        B, N, Q, D = h.shape[0], h.shape[1], hq.shape[2], h.shape[2]
        x = h.view(B, N, self.H, self.E).transpose(1, 2).flatten(0, 1)
        xq = hq.view(B, N + 1, Q, self.H, self.E).permute(0, 3, 1, 2, 4).flatten(0, 1)
        ys, yq = [], [xq[:, 0] @ W[..., :self.E]]
        for n in range(N):
            y, W = srwm_step(W, x[:, n:n + 1], self.E)
            ys.append(y)
            yq.append(xq[:, n + 1] @ W[..., :self.E])
        y = torch.cat([W.new_zeros(W.shape[0], 0, self.E)] + ys, 1).view(B, self.H, N, self.E).transpose(1, 2).reshape(B, N, D)
        yq = torch.stack(yq, 1).view(B, self.H, N + 1, Q, self.E).permute(0, 2, 3, 1, 4).reshape(hq.shape)
        return self.ln(h) + self.out(y), self.ln(hq) + self.out(yq), W


class Delta(nn.Module):
    """DeltaNet: fixed slow weights choose keys, values and rates for one fast weight matrix."""

    def __init__(self, dim, heads):
        super().__init__()
        self.H, self.E = heads, dim // heads
        self.slow = nn.Linear(dim, heads * (3 * self.E + 1), bias=False)
        self.ln, self.out = nn.LayerNorm(dim), nn.Linear(dim, dim, bias=False)

    def init_state(self, B):
        return self.slow.weight.new_zeros(B * self.H, self.E, self.E)

    def forward(self, h, hq, W):
        B, N, Q, D = h.shape[0], h.shape[1], hq.shape[2], h.shape[2]
        s = self.slow(self.ln(h)).view(B, N, self.H, 3 * self.E + 1).transpose(1, 2).flatten(0, 1)
        q, k, v, b = s.split((self.E, self.E, self.E, 1), 2)
        sq = self.slow(self.ln(hq)).view(B, N + 1, Q, self.H, -1).permute(0, 3, 1, 2, 4).flatten(0, 1)
        phi = lambda a: (F.elu(a) + 1) / (F.elu(a) + 1).sum(-1, keepdim=True)
        q, k, b, qq = phi(q), phi(k), b.sigmoid(), phi(sq[..., :self.E])
        ys, yq = [], [qq[:, 0] @ W]
        for n in range(N):
            kn = k[:, n:n + 1]
            W = W + kn.mT @ (b[:, n:n + 1] * (v[:, n:n + 1] - kn @ W))
            ys.append(q[:, n:n + 1] @ W)
            yq.append(qq[:, n + 1] @ W)
        y = torch.cat([W.new_zeros(W.shape[0], 0, self.E)] + ys, 1).view(B, self.H, N, self.E).transpose(1, 2).reshape(B, N, D)
        yq = torch.stack(yq, 1).view(B, self.H, N + 1, Q, self.E).permute(0, 2, 3, 1, 4).reshape(hq.shape)
        return h + self.out(y), hq + self.out(yq), W


class GDelta(nn.Module):
    """Gated DeltaNet (Yang, Kautz and Hatamizadeh, ICLR 2025): DeltaNet plus a data-dependent decay of the whole
    fast weight matrix, W <- alpha_t W (I - beta k k^T) + beta v k^T. Phase 3 baseline B4."""

    def __init__(self, dim, heads):
        super().__init__()
        self.H, self.E = heads, dim // heads
        self.slow = nn.Linear(dim, heads * (3 * self.E + 2), bias=True)
        nn.init.zeros_(self.slow.bias)
        with torch.no_grad():  # decay starts near 1 (keep everything), as in the paper's initialisation spirit
            self.slow.bias.view(heads, 3 * self.E + 2)[:, -1] = 4.0
        self.ln, self.out = nn.LayerNorm(dim), nn.Linear(dim, dim, bias=False)

    def init_state(self, B):
        return self.slow.weight.new_zeros(B * self.H, self.E, self.E)

    def forward(self, h, hq, W):
        B, N, Q, D = h.shape[0], h.shape[1], hq.shape[2], h.shape[2]
        s = self.slow(self.ln(h)).view(B, N, self.H, 3 * self.E + 2).transpose(1, 2).flatten(0, 1)
        q, k, v, b, a = s.split((self.E, self.E, self.E, 1, 1), 2)
        sq = self.slow(self.ln(hq)).view(B, N + 1, Q, self.H, -1).permute(0, 3, 1, 2, 4).flatten(0, 1)
        phi = lambda x: (F.elu(x) + 1) / (F.elu(x) + 1).sum(-1, keepdim=True)
        q, k, b, a, qq = phi(q), phi(k), b.sigmoid(), a.sigmoid(), phi(sq[..., :self.E])
        ys, yq = [], [qq[:, 0] @ W]
        for n in range(N):
            kn = k[:, n:n + 1]
            W = a[:, n:n + 1] * W
            W = W + kn.mT @ (b[:, n:n + 1] * (v[:, n:n + 1] - kn @ W))
            ys.append(q[:, n:n + 1] @ W)
            yq.append(qq[:, n + 1] @ W)
        y = torch.cat([W.new_zeros(W.shape[0], 0, self.E)] + ys, 1).view(B, self.H, N, self.E).transpose(1, 2).reshape(B, N, D)
        yq = torch.stack(yq, 1).view(B, self.H, N + 1, Q, self.E).permute(0, 2, 3, 1, 4).reshape(hq.shape)
        return h + self.out(y), hq + self.out(yq), W


class Attn(nn.Module):
    """Causal attention. The state is every earlier demo's input to this layer, so it grows.

    No position embedding: the order of examples within a task carries no information."""

    def __init__(self, dim, heads):
        super().__init__()
        self.H = heads
        self.qkv, self.ln, self.out = nn.Linear(dim, 3 * dim, bias=False), nn.LayerNorm(dim), nn.Linear(dim, dim, bias=False)

    def init_state(self, B):
        return self.out.weight.new_zeros(B, 0, self.out.in_features)

    def forward(self, h, hq, past):
        B, N, Q, D = h.shape[0], h.shape[1], hq.shape[2], h.shape[2]
        P, ctx, qs = past.shape[1], torch.cat([past, h], 1), hq.reshape(B, (N + 1) * Q, D)
        split = lambda a: a.view(B, -1, self.H, D // self.H).transpose(1, 2)
        q, k, v = (split(a) for a in self.qkv(self.ln(torch.cat([ctx, qs], 1))).chunk(3, -1))
        M, S = P + N, (N + 1) * Q
        seen = torch.cat([torch.arange(P, M) + 1, P + torch.arange(N + 1).repeat_interleave(Q)])
        mask = torch.arange(M)[None] < seen[:, None]
        mask = torch.cat([mask, torch.zeros(N + S, S, dtype=torch.bool)], 1)
        mask[N:, M:] = torch.eye(S, dtype=torch.bool)  # a query sees itself and earlier demos only
        a = F.scaled_dot_product_attention(q[:, :, P:], k, v, attn_mask=mask)
        a = self.out(a.transpose(1, 2).reshape(B, N + S, D))
        return h + a[:, :N], hq + a[:, N:].view(hq.shape), ctx


class Learner(nn.Module):
    def __init__(self, arch, d_in, dim=64, heads=4, layers=2):
        super().__init__()
        cell = {"srwm": SRWM, "delta": Delta, "tf": Attn, "gdelta": GDelta}[arch]
        self.inp = nn.Linear(d_in, dim)
        self.mix = nn.ModuleList(cell(dim, heads) for _ in range(layers))
        self.ff = nn.ModuleList(FF(dim) for _ in range(layers))
        self.head = nn.Sequential(nn.LayerNorm(dim), nn.Linear(dim, 1))

    def init_state(self, B):
        return [m.init_state(B) for m in self.mix]

    def forward(self, demos, queries, state=None):
        state = self.init_state(demos.shape[0]) if state is None else state
        h, hq, new = self.inp(demos), self.inp(queries), []
        for m, f, s in zip(self.mix, self.ff, state):
            h, hq, s = m(h, hq, s)
            h, hq = f(h), f(hq)
            new.append(s)
        return self.head(hq)[..., 0], new
