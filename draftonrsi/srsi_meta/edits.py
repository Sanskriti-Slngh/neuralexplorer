"""Task-local edit space: rank-4 (or dense, for baselines B1/B2) edits of every AdaptableLinear of a RuleInducer.

ΔW_l = B_l A_l with A_l in R^{4 x in} (fixed seeded initial A0_l, identical for every method and task) and
B_l in R^{out x 4} (zero at the start), applied through the existing AdaptableLinear.set_delta hook. Dense edits
use set_delta(I_in, D_l), i.e. y += D_l x. Edits are task-local: reset() / clear() remove them.
"""
from __future__ import annotations

import torch

from srsi_model.model import AdaptableLinear

RANK = 4


class EditSpace:
    def __init__(self, inducer, rank=RANK, seed=0):
        self.mods = [(n, m) for n, m in inducer.named_modules() if isinstance(m, AdaptableLinear)]
        self.names = [n for n, _ in self.mods]
        self.shapes = [(m.base.out_features, m.base.in_features) for _, m in self.mods]
        self.dev = next(inducer.parameters()).device
        self.dtype = next(inducer.parameters()).dtype
        self.wnorm = [float(m.base.weight.detach().norm()) for _, m in self.mods]
        g = torch.Generator().manual_seed(seed)
        self.A0, self.Psi = [], []
        for o, i in self.shapes:
            bound = 1.0 / i ** 0.5
            self.A0.append(((torch.rand(rank, i, generator=g) * 2 - 1) * bound).to(self.dev, self.dtype))
            q, _ = torch.linalg.qr(torch.randn(o, rank, generator=g))
            self.Psi.append(q.to(self.dev, self.dtype))
        self.rank = rank

    @property
    def n(self):
        return len(self.mods)

    def n_coords(self):
        return sum(self.rank * i + o * self.rank for o, i in self.shapes)

    # ------------------------------------------------------------ states
    def zeros(self):
        return {"A": [a.clone() for a in self.A0], "B": [torch.zeros(o, self.rank, device=self.dev, dtype=self.dtype) for o, _ in self.shapes]}

    def dense_zeros(self):
        return {"D": [torch.zeros(o, i, device=self.dev, dtype=self.dtype) for o, i in self.shapes]}

    def apply(self, st):
        if "D" in st:
            for (_, m), D, (o, i) in zip(self.mods, st["D"], self.shapes):
                m.set_delta(torch.eye(i, device=self.dev, dtype=self.dtype), D, 1.0)
        else:
            for (_, m), A, B in zip(self.mods, st["A"], st["B"]):
                m.set_delta(A, B, 1.0)

    def clear(self):
        for _, m in self.mods:
            m.set_delta(None)

    def active(self):
        return any(m.delta is not None for _, m in self.mods)

    # ------------------------------------------------------------ norms and the trust region
    @staticmethod
    def fro2(A, B):
        """||B A||_F^2 = tr((B^T B)(A A^T)) without forming B A."""
        return torch.trace((B.T @ B) @ (A @ A.T))

    def rel_norms(self, st):
        if "D" in st:
            return [D.norm() / w for D, w in zip(st["D"], self.wnorm)]
        return [self.fro2(A, B).clamp_min(0).sqrt() / w for A, B, w in zip(st["A"], st["B"], self.wnorm)]

    def project(self, st, tau):
        """Differentiable trust region: ||ΔW_l||_F <= tau * ||W_l||_F (B, or D, rescaled by 1 / max(1, rho))."""
        if tau is None:
            return st
        rel = self.rel_norms(st)
        self.last_saturated = [bool(r.detach() > tau) for r in rel]      # diagnostic: which matrices hit the trust region
        if "D" in st:
            return {"D": [D / torch.clamp(r / tau, min=1.0) for D, r in zip(st["D"], rel)]}
        return {"A": st["A"], "B": [B / torch.clamp(r / tau, min=1.0) for B, r in zip(st["B"], rel)]}

    def dense(self, st):
        return st["D"] if "D" in st else [B @ A for A, B in zip(st["A"], st["B"])]

    def tensors(self, st):
        return st["D"] if "D" in st else st["A"] + st["B"]

    def from_tensors(self, st_like, ts):
        if "D" in st_like:
            return {"D": list(ts)}
        n = self.n
        return {"A": list(ts[:n]), "B": list(ts[n:])}

    def slot_layout(self, dense=False):
        """[(slot id, matrix index, factor, shape)] in the order of tensors(); slot = 2 l (A) / 2 l + 1 (B)."""
        if dense:
            return [(2 * l, l, "D", s) for l, s in enumerate(self.shapes)]
        return [(2 * l, l, "A", (self.rank, s[1])) for l, s in enumerate(self.shapes)] + \
               [(2 * l + 1, l, "B", (s[0], self.rank)) for l, s in enumerate(self.shapes)]
