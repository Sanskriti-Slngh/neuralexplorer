"""Tokenisation and batching. Works on model-visible Episode objects; targets (when given)
come only from ARCData.training_targets() for trainable partitions."""
from __future__ import annotations

import numpy as np
import torch

from srsi_model.model import (CANVAS_TOKEN, PAD_TOKEN, QUERY_PAIR, ROLE_CANVAS, ROLE_DEMO_IN, ROLE_DEMO_OUT,
                              ROLE_QUERY_IN, ROLE_SIZE, SIZE_TOKEN)


def episode_samples(ep, targets=None):
    """One sample per query: (uid, query index, demos, query grid, target or None)."""
    out = []
    for k, q in enumerate(ep.queries):
        out.append((ep.uid, k, ep.demos, q, None if targets is None else targets[k]))
    return out


UNKNOWN_EXTENT = -1


def tokens_for(demos, query, canvas_side, dim_aware=False):
    """Token arrays for one sample: colour, row, col, role, pair (int64, length L).

    dim_aware=True (opt-in, review of Task 5B; not used by any trained model) also returns
    rrow, rcol: each VISIBLE grid token's distance to its own grid's bottom / right edge,
    H-1-r and W-1-c, so (r + rrow + 1, c + rcol + 1) = that grid's (H, W). Canvas and size
    tokens get UNKNOWN_EXTENT: the output canvas is a fixed C x C, so nothing about the target's
    dimensions enters the input."""
    cols, rows, cs, roles, pairs, rr, rc = [], [], [], [], [], [], []

    def add(g, role, pair, visible=True):
        h, w = g.shape
        r, c = np.divmod(np.arange(h * w), w)
        cols.append(g.reshape(-1).astype(np.int64)); rows.append(r); cs.append(c)
        roles.append(np.full(h * w, role)); pairs.append(np.full(h * w, pair))
        rr.append(h - 1 - r if visible else np.full(h * w, UNKNOWN_EXTENT))
        rc.append(w - 1 - c if visible else np.full(h * w, UNKNOWN_EXTENT))

    for j, (a, b) in enumerate(demos):
        add(a, ROLE_DEMO_IN, j); add(b, ROLE_DEMO_OUT, j)
    add(query, ROLE_QUERY_IN, QUERY_PAIR)
    add(np.full((canvas_side, canvas_side), CANVAS_TOKEN), ROLE_CANVAS, QUERY_PAIR, visible=False)
    cols.append(np.array([SIZE_TOKEN])); rows.append(np.array([0])); cs.append(np.array([0]))
    roles.append(np.array([ROLE_SIZE])); pairs.append(np.array([QUERY_PAIR]))
    rr.append(np.array([UNKNOWN_EXTENT])); rc.append(np.array([UNKNOWN_EXTENT]))
    base = (cols, rows, cs, roles, pairs) + ((rr, rc) if dim_aware else ())
    return [np.concatenate(x).astype(np.int64) for x in base]


def collate(samples, canvas_side, device, dim_aware=False, ops=None):
    """Pad a list of samples into a batch. Padding tokens are masked out of attention.

    ops (opt-in, Task 5D): one operation id per sample, or None for "no operation token". A given
    id adds ONE extra token after the sample's size token; its embedding is the model's op_embed
    (it carries no position). The token never counts as canvas or size."""
    toks = [tokens_for(d, q, canvas_side, dim_aware) for _, _, d, q, _ in samples]
    if ops is not None and len(ops) != len(samples):
        raise ValueError("ops must give one entry per sample")
    L = max(len(t[0]) for t in toks) + (1 if ops is not None and any(o is not None for o in ops) else 0)
    B = len(samples)
    colour = np.full((B, L), PAD_TOKEN, np.int64)
    row = np.zeros((B, L), np.int64); col = np.zeros((B, L), np.int64)
    role = np.full((B, L), ROLE_SIZE, np.int64); pair = np.zeros((B, L), np.int64)
    valid = np.zeros((B, L), bool)
    if dim_aware:
        rrow = np.full((B, L), UNKNOWN_EXTENT, np.int64); rcol = np.full((B, L), UNKNOWN_EXTENT, np.int64)
    for i, (c, r, k, ro, p, *rx) in enumerate(toks):
        n = len(c)
        colour[i, :n], row[i, :n], col[i, :n], role[i, :n], pair[i, :n] = c, r, k, ro, p
        if dim_aware:
            rrow[i, :n], rcol[i, :n] = rx
        valid[i, :n] = True
    has_op = ops is not None and any(o is not None for o in ops)
    if has_op:
        op_mask = np.zeros((B, L), bool); op_id = np.zeros((B, L), np.int64)
        for i, o in enumerate(ops):
            if o is not None:
                n = len(toks[i][0])
                colour[i, n], role[i, n], pair[i, n], valid[i, n] = PAD_TOKEN, ROLE_QUERY_IN, QUERY_PAIR, True
                op_mask[i, n], op_id[i, n] = True, int(o)
    role_pad = role.copy(); role_pad[~valid] = ROLE_DEMO_IN  # padded slots never count as canvas/size
    batch = {k: torch.from_numpy(v).to(device) for k, v in
             dict(colour=colour, row=row, col=col, role=role_pad, pair=pair, valid=valid).items()}
    if dim_aware:
        batch["rrow"] = torch.from_numpy(rrow).to(device); batch["rcol"] = torch.from_numpy(rcol).to(device)
    if has_op:
        batch["op_mask"] = torch.from_numpy(op_mask).to(device); batch["op"] = torch.from_numpy(op_id).to(device)
    batch["canvas_mask"] = (batch["role"] == ROLE_CANVAS) & batch["valid"]
    batch["size_mask"] = (batch["role"] == ROLE_SIZE) & batch["valid"]
    batch["canvas_side"] = canvas_side
    batch["n_tokens"] = int(valid.sum())
    if samples[0][4] is not None:
        tgt = np.full((B, canvas_side, canvas_side), -100, np.int64)
        H = np.zeros(B, np.int64); W = np.zeros(B, np.int64)
        for i, (*_, y) in enumerate(samples):
            h, w = y.shape
            if h > canvas_side or w > canvas_side:
                raise ValueError(f"target {y.shape} exceeds canvas {canvas_side}")
            tgt[i, :h, :w] = y; H[i], W[i] = h, w
        batch["target_cells"] = torch.from_numpy(tgt).to(device)
        batch["target_h"] = torch.from_numpy(H - 1).to(device)
        batch["target_w"] = torch.from_numpy(W - 1).to(device)
    return batch


def sample_length(s, canvas_side):
    _, _, demos, q, _ = s
    return sum(a.size + b.size for a, b in demos) + q.size + canvas_side * canvas_side + 1


def token_budget_batches(samples, canvas_side, max_tokens, rng=None, max_batch=64):
    """Group samples of similar length so each padded batch stays under max_tokens."""
    idx = sorted(range(len(samples)), key=lambda i: sample_length(samples[i], canvas_side))
    batches, cur, cur_max = [], [], 0
    for i in idx:
        L = sample_length(samples[i], canvas_side)
        if cur and (max(cur_max, L) * (len(cur) + 1) > max_tokens or len(cur) >= max_batch):
            batches.append(cur); cur, cur_max = [], 0
        cur.append(i); cur_max = max(cur_max, L)
    if cur:
        batches.append(cur)
    if rng is not None:
        rng.shuffle(batches)
    return batches
