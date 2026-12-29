"""Looped reasoning backbone (Task 2).

Every grid cell is a token. A token's embedding is
    colour (0-9, 10 = output-canvas cell, 11 = size token) + role + pair id + fixed 2D position.
Roles: 0 demo input, 1 demo output, 2 query input, 3 output canvas, 4 size token.
Pair ids: 0..5 for demonstrations, 6 for the query.

The position code is factorised and parameter-free: half the channels are a sinusoid of
the row and half a sinusoid of the column, defined for any index < MAX_POS. Unseen grid
sizes up to 30x30 therefore need no new parameters.

Reasoning: h_0 = 0; for t = 1..T: h_t = B2(B1(u_t)). The two pre-norm blocks are the same modules
at every loop (weights shared), and the input is re-injected every loop. The block input u_t
depends on ModelConfig.recurrence (Task 5D-R; default "original" = the Task 2-5B model):
  A "original"  u_t = h_{t-1} + x
  B "norm"      u_t = RMSNorm(h_{t-1} + x)
  C "gated"     u_t = RMSNorm(h_{t-1} + g_t * x),  g_t = 2 sigmoid(w . [rms(h_{t-1}); rms(x)] + b)
                one bounded scalar per token in (0, 2); w = 0, b = 0 at init, so g = 1 and C starts
                as exactly B. rms() is parameter-free RMS normalisation of the gate's inputs.
A single shared head reads h_t after any loop:
  * size token  -> output height and width (30-way each)
  * canvas cells -> colour (10-way), non-autoregressively, for every cell of a C x C canvas
The predicted grid is the canvas cropped to the predicted size.

Every linear layer in the reasoning block is an AdaptableLinear: by default a plain linear
layer, but it accepts an optional low-rank delta (A, B, scale) so later stages can modify
the block without changing the architecture.
"""
from __future__ import annotations

import math
from dataclasses import asdict, dataclass

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint

N_COLOURS, CANVAS_TOKEN, SIZE_TOKEN, PAD_TOKEN = 10, 10, 11, 12
ROLE_DEMO_IN, ROLE_DEMO_OUT, ROLE_QUERY_IN, ROLE_CANVAS, ROLE_SIZE = range(5)
QUERY_PAIR = 6
MAX_SIDE = 30
MAX_POS = 64
EXTENT_INIT_SEED = 12345
RECURRENCE_INIT_SEED = 23456
RECURRENCES = ("original", "norm", "gated")
RMS_EPS = 1e-6
OP_INIT_SEED = 54321


@dataclass
class ModelConfig:
    d_model: int = 128
    n_heads: int = 4
    d_ffn: int = 512
    n_blocks: int = 2
    max_loops: int = 16
    dropout: float = 0.0
    checkpoint_loops: bool = False
    dim_aware: bool = False   # opt-in extent encoding (Task 5B review); off = the unchanged 409k model
    recurrence: str = "original"   # "original" (A) | "norm" (B) | "gated" (C); Task 5D-R
    n_ops: int = 0            # opt-in operation-conditioning token (Task 5D curriculum scaffolding); 0 = off


def sinusoid(n: int, dim: int) -> torch.Tensor:
    pos = torch.arange(n, dtype=torch.float32)[:, None]
    freq = torch.exp(torch.arange(0, dim, 2, dtype=torch.float32) * (-math.log(100.0) / dim))
    pe = torch.zeros(n, dim)
    pe[:, 0::2] = torch.sin(pos * freq)
    pe[:, 1::2] = torch.cos(pos * freq)
    return pe


class AdaptableLinear(nn.Module):
    """y = x W^T + b (+ scale * (x A^T) B^T when a low-rank delta is attached)."""

    def __init__(self, d_in, d_out, bias=True):
        super().__init__()
        self.base = nn.Linear(d_in, d_out, bias=bias)
        self.delta = None  # (A [r, d_in], B [d_out, r], scale)

    def set_delta(self, A=None, B=None, scale=1.0):
        self.delta = None if A is None else (A, B, scale)

    def forward(self, x):
        y = self.base(x)
        if self.delta is not None:
            A, B, s = self.delta
            y = y + s * F.linear(F.linear(x, A), B)
        return y


class Block(nn.Module):
    def __init__(self, cfg: ModelConfig):
        super().__init__()
        d = cfg.d_model
        self.h = cfg.n_heads
        self.ln1, self.ln2 = nn.LayerNorm(d), nn.LayerNorm(d)
        self.qkv = AdaptableLinear(d, 3 * d)
        self.proj = AdaptableLinear(d, d)
        self.ff1 = AdaptableLinear(d, cfg.d_ffn)
        self.ff2 = AdaptableLinear(cfg.d_ffn, d)
        self.drop = nn.Dropout(cfg.dropout)

    def forward(self, x, attn_mask):
        B, L, D = x.shape
        q, k, v = self.qkv(self.ln1(x)).view(B, L, 3, self.h, D // self.h).permute(2, 0, 3, 1, 4)
        a = F.scaled_dot_product_attention(q, k, v, attn_mask=attn_mask)
        x = x + self.drop(self.proj(a.transpose(1, 2).reshape(B, L, D)))
        x = x + self.drop(self.ff2(F.gelu(self.ff1(self.ln2(x)))))
        return x


class LoopedReasoner(nn.Module):
    def __init__(self, cfg: ModelConfig = ModelConfig()):
        super().__init__()
        self.cfg = cfg
        d = cfg.d_model
        self.colour = nn.Embedding(PAD_TOKEN + 1, d)
        self.role = nn.Embedding(5, d)
        self.pair = nn.Embedding(7, d)
        half = d // 2
        self.register_buffer("pe_row", sinusoid(MAX_POS, half), persistent=False)
        self.register_buffer("pe_col", sinusoid(MAX_POS, d - half), persistent=False)
        self.blocks = nn.ModuleList([Block(cfg) for _ in range(cfg.n_blocks)])
        self.ln_f = nn.LayerNorm(d)
        self.cell_head = nn.Linear(d, N_COLOURS)
        self.h_head = nn.Linear(d, MAX_SIDE)
        self.w_head = nn.Linear(d, MAX_SIDE)
        assert cfg.recurrence in RECURRENCES, cfg.recurrence
        if cfg.recurrence != "original":
            # Built after every shared module, in a forked RNG with its own seed: shared parameters
            # and the global RNG stream are identical to the original model built from the same seed.
            with torch.random.fork_rng(devices=[]):
                torch.manual_seed(RECURRENCE_INIT_SEED)
                self.rec_norm = nn.RMSNorm(d, eps=RMS_EPS)            # weight = 1 at init (+d params)
                if cfg.recurrence == "gated":
                    self.gate = nn.Linear(2 * d, 1)                   # +2d+1 params
                    nn.init.zeros_(self.gate.weight); nn.init.zeros_(self.gate.bias)
        if cfg.n_ops:
            # One learned embedding per operation, used as the WHOLE embedding of a single extra
            # conditioning token (no position, colour, role or pair term). Built in a forked RNG with
            # its own seed, so all shared parameters equal the original model's from the same seed.
            with torch.random.fork_rng(devices=[]):
                torch.manual_seed(OP_INIT_SEED)
                self.op_embed = nn.Embedding(cfg.n_ops, d)
        if cfg.dim_aware:
            # Learned projection of the fixed sinusoids of (H-1-r, W-1-c) for visible grid tokens
            # (d x d, no bias: +d^2 parameters). Built LAST and inside a forked RNG with its own seed,
            # so every shared parameter, and the global RNG state afterwards, are identical to the
            # original model built from the same seed.
            with torch.random.fork_rng(devices=[]):
                torch.manual_seed(EXTENT_INIT_SEED)
                self.extent = nn.Linear(d, d, bias=False)
                nn.init.normal_(self.extent.weight, std=0.02)

    # ------------------------------------------------------------------ low-rank hooks
    def adaptable_linears(self) -> dict:
        return {n: m for n, m in self.named_modules() if isinstance(m, AdaptableLinear)}

    def clear_deltas(self):
        for m in self.adaptable_linears().values():
            m.set_delta(None)

    # ------------------------------------------------------------------ forward
    def embed(self, batch):
        cell = (batch["role"] != ROLE_SIZE).float()[..., None]
        pos = torch.cat([self.pe_row[batch["row"]], self.pe_col[batch["col"]]], -1) * cell
        x = self.colour(batch["colour"]) + self.role(batch["role"]) + self.pair(batch["pair"]) + pos
        if self.cfg.dim_aware:
            if "rrow" not in batch:
                raise KeyError("dim_aware model needs collate(..., dim_aware=True) batches (rrow / rcol missing)")
            rr, rc = batch["rrow"], batch["rcol"]
            known = ((rr >= 0) & (rc >= 0) & batch["valid"]).float()[..., None]
            ext = torch.cat([self.pe_row[rr.clamp_min(0)], self.pe_col[rc.clamp_min(0)]], -1)
            x = x + self.extent(ext) * known
        if "op_mask" in batch:
            if "rule_vec" in batch:
                # Task 5E: a continuous rule vector [B, d] (from a demonstration encoder) fills the
                # conditioning-token slot instead of op_embed[op]; no operation id is used.
                if "op" in batch:
                    raise KeyError("a batch carries either rule_vec or op, never both")
                v = batch["rule_vec"][:, None, :].expand_as(x)
            else:
                if not self.cfg.n_ops:
                    raise KeyError("batch has an operation token but the model has n_ops = 0")
                v = self.op_embed(batch["op"])
            x = torch.where(batch["op_mask"][..., None], v, x)
        return x

    def read(self, h, batch, canvas_side):
        """Shared prediction head: (cell logits [B, C, C, 10], h logits [B, 30], w logits [B, 30])."""
        z = self.ln_f(h)
        B = z.shape[0]
        cells = self.cell_head(z[batch["canvas_mask"]]).view(B, canvas_side, canvas_side, N_COLOURS)
        s = z[batch["size_mask"]]
        return cells, self.h_head(s), self.w_head(s)

    def forward(self, batch, n_loops: int, read_at=None):
        """Returns {loop t: (cell_logits, h_logits, w_logits)} for t in read_at (default: n_loops)."""
        assert 1 <= n_loops <= self.cfg.max_loops
        read_at = sorted(set(read_at or [n_loops]))
        x = self.embed(batch)
        keep = batch["valid"]  # [B, L] True for real tokens
        attn_mask = keep[:, None, None, :]
        C = batch["canvas_side"]
        h = torch.zeros_like(x)
        outs = {}
        for t in range(1, n_loops + 1):
            if self.cfg.checkpoint_loops and self.training:
                h = checkpoint(self._loop, h, x, attn_mask, use_reentrant=False)
            else:
                h = self._loop(h, x, attn_mask)
            if t in read_at:
                outs[t] = self.read(h, batch, C)
        return outs

    def block_input(self, h, x):
        """(u_t, g_t): the block input for state h = h_{t-1}, and the gate (None unless 'gated')."""
        r = self.cfg.recurrence
        if r == "original":
            return h + x, None
        if r == "norm":
            return self.rec_norm(h + x), None
        d = x.shape[-1]
        z = self.gate(torch.cat([F.rms_norm(h, (d,), eps=RMS_EPS), F.rms_norm(x, (d,), eps=RMS_EPS)], -1))
        g = 2.0 * torch.sigmoid(z)                                    # [B, L, 1], bounded in (0, 2)
        return self.rec_norm(h + g * x), g

    def _loop(self, h, x, attn_mask):
        h, _ = self.block_input(h, x)
        for blk in self.blocks:
            h = blk(h, attn_mask)
        return h

    def config_dict(self):
        return asdict(self.cfg)


def count_parameters(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters())


@torch.no_grad()
def decode(cells, hl, wl, canvas_side):
    """Predicted grids (list of int8 numpy arrays) from one head read-out."""
    hl = hl[:, :canvas_side]; wl = wl[:, :canvas_side]
    H = hl.argmax(-1) + 1; W = wl.argmax(-1) + 1
    col = cells.argmax(-1)
    return [col[i, :H[i], :W[i]].to("cpu").numpy().astype("int8") for i in range(col.shape[0])], H, W
