"""Conventional update rules as pure functions (Task 6B; baselines B1-B4 and the generator's base term).

Every operation mirrors torch.nn.utils.clip_grad_norm_ and torch.optim.AdamW(foreach=False, weight_decay=0)
(torch 2.x _single_tensor_adam), in the same order, so that the generator at initialisation reproduces
LoRA-Adam bit-for-bit (tests/test_task6b_equivalence.py). All functions are differentiable.
"""
from __future__ import annotations

import math

import torch

BETAS, EPS, CLIP = (0.9, 0.95), 1e-8, 1.0


def clip(grads, max_norm=CLIP):
    """Exactly torch.nn.utils.clip_grad_norm_ (non-foreach): returns (clipped grads, total norm)."""
    norms = [torch.linalg.vector_norm(g, 2.0) for g in grads]
    total = torch.linalg.vector_norm(torch.stack(norms), 2.0)
    coef = torch.clamp(max_norm / (total + 1e-6), max=1.0)
    return [g * coef for g in grads], total


def adam_moments(m, v, g, t, betas=BETAS):
    """exp_avg.lerp_(g, 1 - b1); exp_avg_sq.mul_(b2).addcmul_(g, g, value=1 - b2)."""
    b1, b2 = betas
    m = torch.lerp(m, g, 1 - b1)
    v = torch.addcmul(v * b2, g, g, value=1 - b2)
    return m, v


def adam_denom(v, t, betas=BETAS, eps=EPS):
    """(denom, bias_correction1): denom = sqrt(v) / sqrt(1 - b2^t) + eps, exactly as torch orders it."""
    b1, b2 = betas
    return v.sqrt() / math.sqrt(1 - b2 ** t) + eps, 1 - b1 ** t


class SGD:
    name = "sgd"

    def __init__(self, lr, clip_norm=CLIP):
        self.lr, self.clip_norm = lr, clip_norm

    def init(self, ts):
        return {"t": 0}

    def step(self, ts, grads, state, **_):
        g, _ = clip(grads, self.clip_norm)
        return [p - self.lr * gi for p, gi in zip(ts, g)], {"t": state["t"] + 1}


class Adam:
    """AdamW(weight_decay = 0) with global-norm clipping before the moments."""
    name = "adam"

    def __init__(self, lr, betas=BETAS, eps=EPS, clip_norm=CLIP):
        self.lr, self.betas, self.eps, self.clip_norm = lr, betas, eps, clip_norm

    def init(self, ts):
        return {"t": 0, "m": [torch.zeros_like(p) for p in ts], "v": [torch.zeros_like(p) for p in ts]}

    def step(self, ts, grads, state, **_):
        g, _ = clip(grads, self.clip_norm)
        t = state["t"] + 1; out, ms, vs = [], [], []
        for p, gi, m, v in zip(ts, g, state["m"], state["v"]):
            m, v = adam_moments(m, v, gi, t, self.betas)
            denom, bc1 = adam_denom(v, t, self.betas, self.eps)
            out.append(torch.addcdiv(p, m, denom, value=-(self.lr / bc1)))   # == param.addcdiv_(m, denom, value=-lr/bc1)
            ms.append(m); vs.append(v)
        return out, {"t": t, "m": ms, "v": vs}


def floor_steps(K, t_method, t_baseline):
    """Baseline steps under a fixed wall-clock budget: FLOOR (never more time than the method; correction 7)."""
    return max(0, math.floor(K * t_method / t_baseline))
