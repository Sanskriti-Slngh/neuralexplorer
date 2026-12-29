"""Task 5E: demonstration encoder -> continuous latent rule token for the looped backbone.

DemoEncoder reads ONLY the paired demonstrations (input grid, output grid) of an episode. Every
cell is a token: colour + role (demo input / demo output) + pair index + fixed 2D sinusoid of
(row, col); a learned [RULE] token attends to all of them through n_blocks pre-norm Transformer
blocks (the backbone's Block class, at a smaller width). The [RULE] token's final state is
projected to the backbone width: r = W ln(h_rule) + b, an unconstrained continuous vector (no
softmax, no classification, no selection among existing operation embeddings).
The pair index lets attention align each output with ITS input, so the encoder can use pairing.

RuleInducer = DemoEncoder + backbone. The backbone sees the query, the output canvas, the size
token and ONE conditioning token whose embedding is r (model.embed's rule_vec path) - the slot
the Task 5D operation token used. Neither part receives an operation id, the query target or
generator metadata. Targets are used only by the loss.
"""
from __future__ import annotations

import numpy as np
import torch
import torch.nn as nn

from srsi_model.data import collate
from srsi_model.model import Block, ModelConfig, sinusoid

ROLE_IN, ROLE_OUT, ROLE_RULE = 0, 1, 2
RULE_COLOUR = 10
MAX_PAIRS = 6


class DemoEncoder(nn.Module):
    def __init__(self, d_out=128, d=64, n_heads=4, d_ffn=128, n_blocks=2, max_pos=64):
        super().__init__()
        self.d = d
        self.colour = nn.Embedding(11, d)
        self.role = nn.Embedding(3, d)
        self.pair = nn.Embedding(MAX_PAIRS + 1, d)
        self.register_buffer("pe_row", sinusoid(max_pos, d // 2), persistent=False)
        self.register_buffer("pe_col", sinusoid(max_pos, d - d // 2), persistent=False)
        cfg = ModelConfig(d_model=d, n_heads=n_heads, d_ffn=d_ffn)
        self.blocks = nn.ModuleList([Block(cfg) for _ in range(n_blocks)])
        self.ln = nn.LayerNorm(d)
        self.out = nn.Linear(d, d_out)

    @staticmethod
    def tokens(demos):
        """Token arrays (colour, row, col, role, pair) for one episode: [RULE] first, then each pair."""
        cols, rows, cs, roles, pairs = [np.array([RULE_COLOUR])], [np.array([0])], [np.array([0])], [np.array([ROLE_RULE])], [np.array([MAX_PAIRS])]
        for j, (a, b) in enumerate(demos):
            for g, ro in ((a, ROLE_IN), (b, ROLE_OUT)):
                h, w = g.shape
                r, c = np.divmod(np.arange(h * w), w)
                cols.append(g.reshape(-1).astype(np.int64)); rows.append(r); cs.append(c)
                roles.append(np.full(h * w, ro)); pairs.append(np.full(h * w, j))
        return [np.concatenate(x).astype(np.int64) for x in (cols, rows, cs, roles, pairs)]

    def forward(self, demos_list, device):
        toks = [self.tokens(dm) for dm in demos_list]
        B, L = len(toks), max(len(t[0]) for t in toks)
        arr = np.zeros((5, B, L), np.int64); valid = np.zeros((B, L), bool)
        for i, t in enumerate(toks):
            n = len(t[0]); arr[:, i, :n] = np.stack(t); valid[i, :n] = True
        col, row, cc, role, pair = (torch.from_numpy(a).to(device) for a in arr)
        valid = torch.from_numpy(valid).to(device)
        is_cell = (role != ROLE_RULE).float()[..., None]
        x = self.colour(col) + self.role(role) + self.pair(pair) + torch.cat([self.pe_row[row], self.pe_col[cc]], -1) * is_cell
        mask = valid[:, None, None, :]
        for blk in self.blocks:
            x = blk(x, mask)
        return self.out(self.ln(x[:, 0]))


class RuleInducer(nn.Module):
    def __init__(self, backbone, encoder):
        super().__init__()
        self.backbone, self.encoder = backbone, encoder

    def make_batch(self, samples, canvas_side, device, demos_override=None):
        """samples: (uid, k, demos, query, target|None). The backbone batch has NO demonstrations;
        the conditioning slot is filled with the encoder's rule vector."""
        demos = [s[2] for s in samples] if demos_override is None else demos_override
        b = collate([(s[0], s[1], (), s[3], s[4]) for s in samples], canvas_side, device, ops=[0] * len(samples))
        del b["op"]                                                     # the placeholder id is never used
        b["rule_vec"] = self.encoder(demos, device)
        return b

    def forward(self, samples, n_loops, canvas_side, device, read_at=None, demos_override=None):
        b = self.make_batch(samples, canvas_side, device, demos_override)
        return self.backbone(b, n_loops, read_at=read_at), b
