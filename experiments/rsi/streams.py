"""Linear function-learning streams. Every task is y = w.x + noise, with E|w|^2 = d.

A family fixes the structure that tasks in one stream share:
  mean      w = centre + small deviation        experience improves the starting prediction
  subspace  w = U z, U a random r-dim subspace  experience improves sample efficiency only
  none      w ~ N(0, I)                         nothing to learn across tasks
"""
import math

import torch

KINDS = ("mean", "subspace", "none")
SPREAD = 0.3  # size of the within-family deviation for `mean`
NOISE = 0.1


class Family:
    """A batch of B independent families of one kind."""

    def __init__(self, kind, B, d, r, gen):
        self.kind, self.B, self.d, self.r, self.gen = kind, B, d, r, gen
        if kind == "mean":
            self.centre = math.sqrt(1 - SPREAD**2) * torch.randn(B, d, generator=gen)
        if kind == "subspace":
            self.U = torch.linalg.qr(torch.randn(B, d, r, generator=gen))[0]

    def tasks(self, n):
        """n tasks per family: [B, n, d]"""
        z = lambda k: torch.randn(self.B, n, k, generator=self.gen)
        if self.kind == "mean":
            return self.centre[:, None] + SPREAD * z(self.d)
        if self.kind == "subspace":
            return math.sqrt(self.d / self.r) * z(self.r) @ self.U.mT
        return z(self.d)

    def deviations(self, n):
        """Probe functions f for the matched-headroom test: what this family varies over,
        scaled to the size of a full task so that every kind has the same headroom."""
        if self.kind == "mean":
            return torch.randn(self.B, n, self.d, generator=self.gen)
        return self.tasks(n)


def examples(w, k, gen, noise=NOISE):
    """k examples of each task. w: [..., d] -> x [..., k, d], y [..., k]"""
    x = torch.randn(*w.shape[:-1], k, w.shape[-1], generator=gen)
    y = (x @ w[..., None])[..., 0]
    return x, y + noise * torch.randn(y.shape, generator=gen)
