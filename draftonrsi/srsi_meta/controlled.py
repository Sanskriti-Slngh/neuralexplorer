"""Controlled positive-learning environment with a KNOWN, ATTAINABLE low-rank solution (Task 6B correction 4).

Teacher = the frozen model with the hidden rank-4 edit
    Delta*(z) = c(z) * sum_j z_j b_j a_j^T   on TARGET,   z ~ N(0, I_4) per task,
with fixed unit vectors a_j (rows of A*) and b_j (columns of B*) and c(z) chosen so that
||Delta*(z)||_F = rel * ||W||_F with rel < tau: the solution lies INSIDE the trust region (v1 of this task
used a fixed scale whose solution was ~2 ||W|| - outside the 0.1 ||W|| trust region - and is reported as
such). TARGET = encoder.blocks.0.qkv, the matrix most sensitive to trust-region-sized edits (probe). A task asks the student to reproduce the
teacher's outputs (its decoded grids are the targets) on fresh familiar-rule episodes. The solution is
attainable in the edit space: A = A*, B = s * B* diag(z) on that matrix (zero elsewhere) reproduces the
teacher exactly (verified). A good update rule should infer z from the support gradients.
"""
from __future__ import annotations

import numpy as np
import torch

from scripts import task5f as F5
from scripts.task5e import CANVAS, DEPTH
from srsi_meta.adapt import to_samples
from srsi_model.model import decode

TARGET = "encoder.blocks.0.qkv"


class Teacher:
    def __init__(self, space, rel=0.08, seed=0):
        self.space, self.rel = space, float(rel)
        self.l = space.names.index(TARGET)
        o, i = space.shapes[self.l]
        g = torch.Generator().manual_seed(1000 + seed)
        a = torch.randn(4, i, generator=g); self.Astar = (a / a.norm(dim=1, keepdim=True)).to(space.dev, space.dtype)
        b = torch.randn(o, 4, generator=g); self.Bstar = (b / b.norm(dim=0, keepdim=True)).to(space.dev, space.dtype)

    def state(self, z):
        st = self.space.zeros()
        st["A"][self.l] = self.Astar.clone()
        B = self.Bstar * torch.as_tensor(z, device=self.space.dev, dtype=self.space.dtype)[None, :]
        c = self.rel * self.space.wnorm[self.l] / float((B @ self.Astar).norm())
        st["B"][self.l] = c * B
        return st

    def dense(self, z):
        st = self.state(z)
        return st["B"][self.l] @ st["A"][self.l]

    @torch.no_grad()
    def label(self, ind, z, eps, dev):
        self.space.apply(self.state(z))
        s = to_samples(eps)
        outs, _ = ind([(*x[:4], None) for x in s], DEPTH, CANVAS, dev, read_at=[DEPTH])
        grids, _, _ = decode(*outs[DEPTH], CANVAS)
        self.space.clear()
        return [dict(e, target=g.astype(np.int8)) for e, g in zip(eps, grids)]


def familiar_inputs(rng, n, exclude):
    eps, seen = [], set(exclude)
    while len(eps) < n:
        e = F5.make_single(rng, frozenset(seen), int(rng.integers(0, 4)))
        eps.append(e); seen |= {F5._ghash(x) for x in e["xs"]} | {F5._ghash(e["query"])}
    return eps, seen


def controlled_task(teacher, ind, dev, seed, n_S=8, n_Q=16, exclude=frozenset()):
    rng = F5._rng("6b-controlled", seed)
    z = rng.standard_normal(4)
    S, seen = familiar_inputs(rng, n_S, exclude)
    Q, _ = familiar_inputs(rng, n_Q, seen)
    return {"z": z.tolist(), "support": teacher.label(ind, z, S, dev), "eval": teacher.label(ind, z, Q, dev), "ret": []}
