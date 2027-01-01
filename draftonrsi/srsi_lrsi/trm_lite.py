"""TRM-lite: the looped base reasoner of the looped-RSI design (reports/LOOPED_RSI_DESIGN.md §3.1).

Ported from TinyRecursiveModels (github.com/SamsungSAILMontreal/TinyRecursiveModels: models/recursive_reasoning/trm.py and
models/layers.py), which carries this notice:

    MIT License. Copyright (c) 2025. Samsung Electronics Co., Ltd. All Rights Reserved.
    Permission is hereby granted, free of charge, to any person obtaining a copy of this software and associated documentation
    files (the "Software"), to deal in the Software without restriction, including without limitation the rights to use, copy,
    modify, merge, publish, distribute, sublicense, and/or sell copies of the Software, and to permit persons to whom the Software
    is furnished to do so, subject to the following conditions: The above copyright notice and this permission notice shall be
    included in all copies or substantial portions of the Software. THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND.

Kept from TRM:
- one weight-shared L_level of 2 post-norm blocks (attention + SwiGLU, RMSNorm, 1D RoPE);
- the latent z_L / answer z_H recursion: H_cycles - 1 cycles without gradient, then one with gradient;
- the deep-supervision step carrying detached (z_H, z_L);
- the Q-halt head (BCE on correctness);
- input embedding scaled by sqrt(d); fixed truncated-normal initial states.

Changed:
- no sparse puzzle-ID table: the per-task prefix is supplied by the caller (srsi_lrsi.fast_state). Its persistent initialisation
  phi0 lives here as an editable "matrix", so that edits to it are ledgered and exactly revertible;
- every trunk matrix is an `Editable` wrapper exposing `.base.weight` (srsi_persist.versioning.VersionStore merges edits there);
- each step returns a StepRecord for trajectory capture, without changing the computation;
- no einops, pydantic or flash-attention dependency; float32.
"""
from __future__ import annotations

import math
from dataclasses import dataclass

import torch
import torch.nn.functional as F
from torch import nn

PAD, EOS, COLOR0 = 0, 1, 2
VOCAB = 12


@dataclass
class TRMConfig:
    side: int = 11              # grid side including the EOS border (ARC-Mini: max 10 -> 11; ARC-AGI-1: 31)
    d: int = 128
    heads: int = 4
    expansion: float = 4.0
    n_layers: int = 2
    H_cycles: int = 2
    L_cycles: int = 2
    n_sup: int = 4              # deep-supervision steps ("loops")
    emb_len: int = 16
    rope_theta: float = 10000.0
    eps: float = 1e-5

    @property
    def seq(self):
        return self.side * self.side


def _trunc(t, std):
    with torch.no_grad():
        nn.init.trunc_normal_(t, std=std, a=-2 * std, b=2 * std)
    return t


class Editable(nn.Module):
    """y = x W^T with W = `base.weight`. Persistent edits are merged into base.weight by the ledger (exact, hashed)."""

    def __init__(self, n_in, n_out):
        super().__init__()
        self.base = nn.Linear(n_in, n_out, bias=False)
        _trunc(self.base.weight, 1.0 / math.sqrt(n_in))

    def forward(self, x):
        return F.linear(x, self.base.weight)


class Phi0(nn.Module):
    """The persistent initialisation of the per-task prefix, as an editable [emb_len, d] matrix."""

    def __init__(self, emb_len, d):
        super().__init__()
        self.base = nn.Linear(d, emb_len, bias=False)
        with torch.no_grad():
            self.base.weight.zero_()            # TRM initialises puzzle embeddings to zero

    @property
    def value(self):
        return self.base.weight


def rms_norm(x, eps):
    return x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + eps)


def _swiglu_inter(d, expansion):
    inter = round(expansion * d * 2 / 3)
    return ((inter + 255) // 256) * 256


class Rotary(nn.Module):
    def __init__(self, dim, n, base):
        super().__init__()
        inv = 1.0 / (base ** (torch.arange(0, dim, 2, dtype=torch.float32) / dim))
        f = torch.outer(torch.arange(n, dtype=torch.float32), inv)
        emb = torch.cat((f, f), dim=-1)
        self.register_buffer("cos", emb.cos(), persistent=False)
        self.register_buffer("sin", emb.sin(), persistent=False)


def _rot_half(x):
    a, b = x.chunk(2, dim=-1)
    return torch.cat((-b, a), dim=-1)


class Block(nn.Module):
    def __init__(self, c: TRMConfig):
        super().__init__()
        self.c, self.hd = c, c.d // c.heads
        self.qkv = Editable(c.d, 3 * c.d)
        self.o = Editable(c.d, c.d)
        inter = _swiglu_inter(c.d, c.expansion)
        self.gate_up = Editable(c.d, 2 * inter)
        self.down = Editable(inter, c.d)

    def forward(self, x, rot: Rotary, cs=None):
        B, L, _ = x.shape
        q, k, v = self.qkv(x).view(B, L, 3, self.c.heads, self.hd).unbind(2)
        cos, sin = (rot.cos[:L, None, :], rot.sin[:L, None, :]) if cs is None else cs
        q, k = q * cos + _rot_half(q) * sin, k * cos + _rot_half(k) * sin
        a = F.scaled_dot_product_attention(q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2))
        x = rms_norm(x + self.o(a.transpose(1, 2).reshape(B, L, -1)), self.c.eps)
        g, u = self.gate_up(x).chunk(2, dim=-1)
        return rms_norm(x + self.down(F.silu(g) * u), self.c.eps)


@dataclass
class StepRecord:
    logits: torch.Tensor        # [B, seq, VOCAB]
    q_halt: torch.Tensor        # [B]
    zH: torch.Tensor            # [B, d] pooled over grid positions
    zL: torch.Tensor            # [B, d]


class TRMLite(nn.Module):
    def __init__(self, c: TRMConfig, seed: int = 0):
        super().__init__()
        g = torch.random.fork_rng(); g.__enter__()
        try:
            torch.manual_seed(seed)
            self.c = c
            self.embed = nn.Embedding(VOCAB, c.d)
            _trunc(self.embed.weight, 1.0 / math.sqrt(c.d))
            self.lm_head = nn.Linear(c.d, VOCAB, bias=False)
            _trunc(self.lm_head.weight, 1.0 / math.sqrt(c.d))
            self.q_head = nn.Linear(c.d, 2)
            with torch.no_grad():
                self.q_head.weight.zero_(); self.q_head.bias.fill_(-5.0)
            self.blocks = nn.ModuleList([Block(c) for _ in range(c.n_layers)])
            self.phi0 = Phi0(c.emb_len, c.d)
            self.rot = Rotary(c.d // c.heads, c.seq + c.emb_len, c.rope_theta)
            self.register_buffer("H_init", _trunc(torch.empty(c.d), 1.0))
            self.register_buffer("L_init", _trunc(torch.empty(c.d), 1.0))
        finally:
            g.__exit__(None, None, None)

    # ------------------------------------------------------------ the editable persistent matrices (ledger order)
    def editable(self):
        """[(name, module)] of every persistent matrix: 8 trunk matrices, then phi0."""
        out = []
        for i, b in enumerate(self.blocks):
            out += [(f"blocks.{i}.{n}", getattr(b, n)) for n in ("qkv", "o", "gate_up", "down")]
        return out + [("phi0", self.phi0)]

    def trunk(self):
        return self.editable()[:-1]

    # ------------------------------------------------------------ recursion
    def _level(self, h, inj, cs=None):
        h = h + inj
        for b in self.blocks:
            h = b(h, self.rot, cs)
        return h

    def rope_at(self, pos):
        """(cos, sin) at explicit position ids [L] (shared by the batch). Bucketed grids (srsi_lrsi.v2) keep the positions their
        cells have on the full side x side canvas, so a trunk trained on the full canvas sees the same positional relations."""
        return self.rot.cos[pos][:, None, :], self.rot.sin[pos][:, None, :]

    def init_carry(self, B, device, L=None):
        L = L or (self.c.seq + self.c.emb_len)
        return (self.H_init.to(device).expand(B, L, -1).clone(), self.L_init.to(device).expand(B, L, -1).clone())

    def embed_inputs(self, tokens, prefix):
        """tokens [B, seq] (long); prefix [B, emb_len, d] or [emb_len, d]."""
        e = self.embed(tokens)
        if prefix.dim() == 2:
            prefix = prefix.expand(tokens.shape[0], -1, -1)
        return math.sqrt(self.c.d) * torch.cat([prefix, e], dim=1)

    def step(self, carry, inj, cs=None, detach=True, straight_through=False):
        """One deep-supervision step (TRM inner forward): H_cycles - 1 cycles without gradient, then one with gradient.
        cs: optional (cos, sin) from rope_at (bucketed sequences); None = positions 0..L-1 (unchanged behaviour).
        detach=False returns the carry with its graph (the loop-pilot arm A1 backpropagates across two steps).
        straight_through=True passes the gradient across this step's no-gradient cycles to the incoming carry as the identity
        (the one-step gradient approximation TRM already uses within a step); forward values are unchanged."""
        zH, zL = carry
        zH_in, zL_in = zH, zL
        with torch.no_grad():
            for _ in range(self.c.H_cycles - 1):
                for _ in range(self.c.L_cycles):
                    zL = self._level(zL, zH + inj, cs)
                zH = self._level(zH, zL, cs)
        if straight_through and (zH_in.requires_grad or zL_in.requires_grad):
            zH = zH + (zH_in - zH_in.detach())
            zL = zL + (zL_in - zL_in.detach())
        for _ in range(self.c.L_cycles):
            zL = self._level(zL, zH + inj, cs)
        zH = self._level(zH, zL, cs)
        E = self.c.emb_len
        rec = StepRecord(logits=self.lm_head(zH[:, E:]), q_halt=self.q_head(zH[:, 0])[:, 0],
                         zH=zH[:, E:].mean(1), zL=zL[:, E:].mean(1))
        return ((zH.detach(), zL.detach()) if detach else (zH, zL)), rec

    def forward(self, tokens, prefix, n_steps=None):
        return self.run(tokens, prefix, n_steps)

    def run(self, tokens, prefix, n_steps=None, pos=None):
        """All deep-supervision steps -> [StepRecord]. Gradients flow within each step (carry detached), as in TRM.
        pos: optional position ids [emb_len + tokens.shape[1]] (bucketed sequences)."""
        inj = self.embed_inputs(tokens, prefix)
        cs = None if pos is None else self.rope_at(pos)
        carry = self.init_carry(tokens.shape[0], tokens.device, inj.shape[1])
        recs = []
        for _ in range(n_steps or self.c.n_sup):
            carry, r = self.step(carry, inj, cs)
            recs.append(r)
        return recs


# ---------------------------------------------------------------- grid encoding (TRM's ARC layout: EOS row and column)
def encode_grid(g, side):
    """Grid (h x w, colours 0..9) -> [side*side] tokens: colours + 2, an EOS row/column after the grid, PAD elsewhere."""
    import numpy as np
    g = np.asarray(g)
    h, w = g.shape
    if h >= side or w >= side:
        raise ValueError(f"grid {h}x{w} does not fit side {side}")
    t = np.full((side, side), PAD, dtype=np.int64)
    t[:h, :w] = g + COLOR0
    t[h, :w + 1] = EOS
    t[:h + 1, w] = EOS
    return t.reshape(-1)


def decode_grid(tokens, side):
    """Predicted token map -> grid (None if no valid EOS frame). The output size is read from the first EOS on row 0 / col 0."""
    import numpy as np
    t = np.asarray(tokens).reshape(side, side)
    row0 = np.where(t[0] == EOS)[0]
    col0 = np.where(t[:, 0] == EOS)[0]
    if len(row0) == 0 or len(col0) == 0:
        return None
    w, h = int(row0[0]), int(col0[0])
    if w == 0 or h == 0:
        return None
    body = t[:h, :w]
    if (body < COLOR0).any():
        return None
    return (body - COLOR0).astype(np.int8)
