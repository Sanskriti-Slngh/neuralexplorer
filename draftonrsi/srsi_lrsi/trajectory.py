"""Trajectory capture and featurisation (S0 plan §3.4). The forward pass is unchanged: capture only reads StepRecords.

For each demonstration (target known: it is the learner's own data) and each test input (no target), and each step t:
  scalars: err_rate, 9 pooled 3x3 region errors, conf on right cells, conf on wrong cells, mean conf, mean entropy,
           fraction of cells changed since step t-1, q_halt, has_target
  vectors: pooled z_H, pooled z_L
Inputs here are a LearnerTask's demos (reserved demonstration already removed) and test inputs, nothing else.
"""
from __future__ import annotations

import numpy as np
import torch
import torch.nn.functional as F

from srsi_lrsi.trm_lite import encode_grid

N_SCAL = 17


@torch.no_grad()
def capture(model, e, task, device="cpu"):
    """-> list of per-input lists of StepRecords: demos first, then test inputs."""
    s = model.c.side
    grids = [x for x, _ in task.demos] + list(task.test_inputs)
    x = torch.tensor(np.stack([encode_grid(g, s) for g in grids]), device=device)
    recs = model.run(x, e)
    return recs, len(task.demos)


@torch.no_grad()
def featurise(model, e, task, phase, device="cpu"):
    """-> dict(scal [N, N_SCAL], zH [N, d], zL [N, d], step [N], kind [N] (0 demo, 1 test), phase [N])."""
    s = model.c.side
    recs, n_demo = capture(model, e, task, device)
    n_in = recs[0].logits.shape[0]
    tgt = torch.tensor(np.stack([encode_grid(y, s) for _, y in task.demos]), device=device) if n_demo else None
    scal, zH, zL, step, kind = [], [], [], [], []
    prev = None
    for t, r in enumerate(recs):
        p = r.logits.softmax(-1)                                         # [n_in, seq, V]
        conf, pred = p.max(-1)
        ent = -(p.clamp_min(1e-12).log() * p).sum(-1)
        changed = (pred != prev).float().mean(-1) if prev is not None else torch.zeros(n_in, device=device)
        prev = pred
        for i in range(n_in):
            f = torch.zeros(N_SCAL, device=device)
            if i < n_demo:
                err = (pred[i] != tgt[i]).float()
                f[0] = err.mean()
                f[1:10] = F.adaptive_avg_pool2d(err.view(1, 1, s, s), 3).reshape(-1)
                right = err == 0
                f[10] = conf[i][right].mean() if right.any() else 0.0
                f[11] = conf[i][~right].mean() if (~right).any() else 0.0
                f[16] = 1.0
            f[12] = conf[i].mean(); f[13] = ent[i].mean(); f[14] = changed[i]; f[15] = r.q_halt[i]
            scal.append(f); zH.append(r.zH[i]); zL.append(r.zL[i]); step.append(t); kind.append(0 if i < n_demo else 1)
    n = len(scal)
    return {"scal": torch.stack(scal), "zH": torch.stack(zH), "zL": torch.stack(zL),
            "step": torch.tensor(step, device=device), "kind": torch.tensor(kind, device=device),
            "phase": torch.full((n,), int(phase), device=device)}
