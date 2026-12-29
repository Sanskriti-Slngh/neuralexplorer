"""Adaptive-computation tools for the frozen looped backbone (Task 3). The backbone is unchanged.

* loop_features(): runs the frozen backbone loop by loop and returns, after every loop t,
  the prediction and a causal feature vector built only from loops <= t:
    scalars  t/16; size-head max-prob and entropy (H, W); cell max-prob mean/min, mean entropy,
             fraction of cells with max-prob < 0.9 and < 0.5 (inside the predicted grid);
             change vs loop t-1 and t-2 (fraction of cells changed, dims changed);
             stability run length (consecutive loops with an identical predicted grid);
             relative change of the hidden state ||h_t - h_{t-1}|| / ||h_t||
    latents  final-norm hidden state of the size token (128) and mean over canvas tokens (128)
* HaltingHead: a small MLP over those features that outputs a halting probability.
* run_early_exit(): real early exit. After each loop, samples whose policy says stop are
  decoded and removed from the active batch, so later loops run on fewer samples.
"""
from __future__ import annotations

import math

import numpy as np
import torch
import torch.nn as nn

from srsi_model.model import MAX_SIDE

N_SCALAR = 16
N_LATENT = 256
N_FEAT = N_SCALAR + N_LATENT


def _entropy(p):
    return -(p * torch.log(p.clamp_min(1e-9))).sum(-1)


class _Tracker:
    """Per-sample causal state for change and stability features."""

    def __init__(self, B, C, device):
        self.prev = [None, None]  # (grid tensor [B,C,C] masked, H, W) at t-1 and t-2
        self.run = torch.zeros(B, device=device)
        self.h_prev = None


@torch.no_grad()
def step_features(model, h, batch, t, tracker):
    """Read the shared head on state h (after loop t) and build features. Returns
    (feat [B, N_FEAT] float32, grid canvas [B,C,C] long, H [B], W [B]) using loops <= t only."""
    C = batch["canvas_side"]
    z = model.ln_f(h)
    B = z.shape[0]
    cells = model.cell_head(z[batch["canvas_mask"]]).view(B, C, C, -1)
    s = z[batch["size_mask"]]
    hl, wl = model.h_head(s)[:, :C], model.w_head(s)[:, :C]
    ph, pw, pc = hl.softmax(-1), wl.softmax(-1), cells.softmax(-1)
    H = ph.argmax(-1); W = pw.argmax(-1)                    # size - 1
    grid = pc.argmax(-1)                                     # [B, C, C]
    r = torch.arange(C, device=h.device)
    inside = (r[None, :, None] <= H[:, None, None]) & (r[None, None, :] <= W[:, None, None])
    n_in = inside.sum((1, 2)).clamp_min(1).float()
    mp = pc.max(-1).values
    ent = _entropy(pc)
    mp_in = torch.where(inside, mp, torch.ones_like(mp))
    feats = [torch.full((B,), t / 16.0, device=h.device),
             ph.max(-1).values, pw.max(-1).values, _entropy(ph) / math.log(C), _entropy(pw) / math.log(C),
             (mp * inside).sum((1, 2)) / n_in, mp_in.amin((1, 2)), (ent * inside).sum((1, 2)) / n_in / math.log(10),
             ((mp < 0.9) & inside).sum((1, 2)) / n_in, ((mp < 0.5) & inside).sum((1, 2)) / n_in]
    masked = torch.where(inside, grid, torch.full_like(grid, -1))
    for prev in tracker.prev:  # change vs t-1, t-2
        if prev is None:
            feats += [torch.ones(B, device=h.device), torch.ones(B, device=h.device)]
        else:
            pg, pH, pW = prev
            diff = (pg != masked) & (inside | (pg >= 0))
            feats += [diff.sum((1, 2)).float() / n_in, ((pH != H) | (pW != W)).float()]
    same = torch.zeros(B, dtype=torch.bool, device=h.device) if tracker.prev[0] is None else \
        ((tracker.prev[0][0] == masked).all(-1).all(-1) & (tracker.prev[0][1] == H) & (tracker.prev[0][2] == W))
    tracker.run = torch.where(same, tracker.run + 1, torch.ones_like(tracker.run))
    feats.append(tracker.run / 16.0)
    if tracker.h_prev is None:
        feats.append(torch.ones(B, device=h.device))
    else:
        valid = batch["valid"][..., None].float()
        num = ((h - tracker.h_prev) * valid).pow(2).sum((1, 2)).sqrt()
        den = (h * valid).pow(2).sum((1, 2)).sqrt().clamp_min(1e-6)
        feats.append(num / den)
    tracker.h_prev = h
    tracker.prev = [(masked, H, W), tracker.prev[0]]
    canvas_mean = (z * batch["canvas_mask"][..., None]).sum(1) / batch["canvas_mask"].sum(1, keepdim=True)
    scal = torch.stack(feats, 1)
    assert scal.shape[1] == N_SCALAR, scal.shape
    feat = torch.cat([scal, s, canvas_mean], 1).float()
    return feat, grid, H + 1, W + 1


@torch.no_grad()
def loop_features(model, batch, n_loops=16):
    """All-loop pass returning, per loop t: features, canvas, H, W (each computed causally)."""
    x = model.embed(batch)
    mask = batch["valid"][:, None, None, :]
    h = torch.zeros_like(x)
    tr = _Tracker(x.shape[0], batch["canvas_side"], x.device)
    out = []
    for t in range(1, n_loops + 1):
        h = model._loop(h, x, mask)
        out.append(step_features(model, h, batch, t, tr))
    return out


class HaltingHead(nn.Module):
    def __init__(self, n_in=N_FEAT, hidden=64):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(n_in, hidden), nn.GELU(), nn.Linear(hidden, hidden), nn.GELU(), nn.Linear(hidden, 1))
        self.register_buffer("mu", torch.zeros(n_in)); self.register_buffer("sd", torch.ones(n_in))

    def forward(self, f):
        return torch.sigmoid(self.net((f - self.mu) / self.sd)).squeeze(-1)


def expected_utility_loss(h, correct, lam):
    """Correctness-compute objective. h, correct: [N, 16]. The policy stops at loop t with
    probability pi_t = h_t * prod_{u<t} (1 - h_u), and is forced to stop at 16. Utility of stopping
    at t = correct_t - lam * t / 16. Stopping early on a wrong answer forfeits the reward a later
    correct loop would earn, so premature incorrect stops are penalised."""
    N, T = h.shape
    h = h.clone(); h[:, -1] = 1.0
    surv = torch.cumprod(torch.cat([torch.ones(N, 1, device=h.device), 1 - h[:, :-1]], 1), 1)
    pi = h * surv
    t = torch.arange(1, T + 1, device=h.device, dtype=h.dtype) / T
    util = correct - lam * t[None, :]
    return -(pi * util).sum(1).mean(), (pi * torch.arange(1, T + 1, device=h.device)).sum(1).mean()


@torch.no_grad()
def run_early_exit(model, batch, policy, max_loops=16):
    """Real early exit. policy(t, feat) -> bool tensor [B_active] (stop now). Returns per-sample
    (stop loop, canvas grid at stop, H, W). Stopped samples leave the batch, so the remaining
    loops run on fewer sequences."""
    x = model.embed(batch)
    B = x.shape[0]
    idx = torch.arange(B, device=x.device)
    valid = batch["valid"]
    h = torch.zeros_like(x)
    sub = dict(batch)
    tr = _Tracker(B, batch["canvas_side"], x.device)
    stop_t = torch.zeros(B, dtype=torch.long, device=x.device)
    C = batch["canvas_side"]
    grids = torch.zeros(B, C, C, dtype=torch.long, device=x.device)
    Hs = torch.zeros(B, dtype=torch.long, device=x.device); Ws = torch.zeros_like(Hs)
    for t in range(1, max_loops + 1):
        h = model._loop(h, x, valid[:, None, None, :])
        feat, grid, H, W = step_features(model, h, sub, t, tr)
        stop = policy(t, feat, idx) if t < max_loops else torch.ones(len(idx), dtype=torch.bool, device=x.device)
        if stop.any():
            g = idx[stop]
            stop_t[g] = t; grids[g] = grid[stop]; Hs[g] = H[stop]; Ws[g] = W[stop]
            keep = ~stop
            if not keep.any():
                break
            idx, h, x, valid = idx[keep], h[keep], x[keep], valid[keep]
            sub = {k: (v[keep] if torch.is_tensor(v) and v.dim() > 0 and v.shape[0] == len(keep) else v) for k, v in sub.items()}
            tr.run = tr.run[keep]; tr.h_prev = tr.h_prev[keep]
            tr.prev = [None if p is None else (p[0][keep], p[1][keep], p[2][keep]) for p in tr.prev]
    return stop_t, grids, Hs, Ws


def decode_grid(grid, H, W):
    return grid[:int(H), :int(W)].cpu().numpy().astype(np.int8)


assert MAX_SIDE == 30
