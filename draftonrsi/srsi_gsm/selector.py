"""Strategy selectors (TASK10_DESIGN.md section 3.4). Input: a diagnosis feature vector (support-only). Output: a strategy.

LearnedSelector: per-strategy Bayesian ridge regression of the observed outcome (selection-set gain, generator side) on
standardised features; choice by posterior mean (greedy) or Thompson sampling. 'none' has utility 0, so the selector
chooses no change when every predicted gain is <= 0. Its hyperparameters live in `hyper` (modifiable state); `frozen`
stops all updates (the frozen-selector control).
"""
from __future__ import annotations

import copy

import numpy as np

STRATS = ("weights", "learning", "execution", "tools", "workspace")
CHOICES = STRATS + ("none",)


class FixedSelector:
    def __init__(self, strategy):
        self.strategy = strategy

    def choose(self, f, rng=None):
        return self.strategy

    def update(self, *a, **k):
        return None


class RoundRobinSelector:
    """Fixed schedule: weights, learning, execution, tools, workspace, weights, ..."""

    def __init__(self, allowed=STRATS):
        self.allowed, self.i = tuple(allowed), 0

    def choose(self, f, rng=None):
        s = self.allowed[self.i % len(self.allowed)]; self.i += 1; return s

    def update(self, *a, **k):
        return None


class ShuffledReportSelector:
    """Control: the inner selector receives ANOTHER episode's diagnosis vector (drawn from a fixed bank), not this one's."""

    def __init__(self, inner, bank, seed=0):
        self.inner, self.bank, self.rng = inner, [b for b in bank], np.random.default_rng(seed)

    def choose(self, f, rng=None):
        return self.inner.choose(self.bank[int(self.rng.integers(len(self.bank)))], rng)

    def update(self, f, s, y):
        return self.inner.update(f, s, y)


class RandomSelector:
    def __init__(self, include_none=False):
        self.opts = CHOICES if include_none else STRATS

    def choose(self, f, rng):
        return self.opts[int(rng.integers(len(self.opts)))]

    def update(self, *a, **k):
        return None


class LearnedSelector:
    def __init__(self, n_feat, lam=1.0, nu=0.5, thompson=False, frozen=False):
        self.hyper = {"lam": float(lam), "nu": float(nu), "thompson": bool(thompson)}
        self.frozen, self.n = frozen, n_feat
        self.mu, self.sd = np.zeros(n_feat), np.ones(n_feat)
        self.A = {s: self.hyper["lam"] * np.eye(n_feat + 1) for s in STRATS}
        self.b = {s: np.zeros(n_feat + 1) for s in STRATS}
        self.n_obs = {s: 0 for s in STRATS}

    def set_standardisation(self, F):
        F = np.asarray(F); self.mu, self.sd = F.mean(0), F.std(0) + 1e-6

    def _z(self, f):
        return np.append((np.asarray(f) - self.mu) / self.sd, 1.0)

    def predict(self, f):
        z = self._z(f)
        return {s: float(np.linalg.solve(self.A[s], self.b[s]) @ z) for s in STRATS}

    def choose(self, f, rng=None):
        z = self._z(f); scores = {}
        for s in STRATS:
            m = np.linalg.solve(self.A[s], self.b[s])
            if self.hyper["thompson"] and rng is not None:
                m = rng.multivariate_normal(m, self.hyper["nu"] ** 2 * np.linalg.inv(self.A[s]))
            scores[s] = float(m @ z)
        best = max(scores, key=scores.get)
        return best if scores[best] > 0 else "none"

    def set_lam(self, lam):
        """Exact change of the ridge prior: A_s = lam I + sum z z^T."""
        d = float(lam) - self.hyper["lam"]
        for s in STRATS:
            self.A[s] = self.A[s] + d * np.eye(self.A[s].shape[0])
        self.hyper["lam"] = float(lam)

    def choose_among(self, f, allowed, rng=None):
        z = self._z(f); scores = {}
        for s in allowed:
            m = np.linalg.solve(self.A[s], self.b[s])
            if self.hyper["thompson"] and rng is not None:
                m = rng.multivariate_normal(m, self.hyper["nu"] ** 2 * np.linalg.inv(self.A[s]))
            scores[s] = float(m @ z)
        best = max(scores, key=scores.get)
        return best if scores[best] > 0 else "none"

    def update(self, f, s, y):
        if self.frozen or s not in STRATS:
            return
        z = self._z(f); self.A[s] += np.outer(z, z); self.b[s] += y * z; self.n_obs[s] += 1

    def fit(self, F, Y):
        """Full-information fit: F [n, d] features, Y [n, 5] outcome per strategy (Stage-4 offline diagnostic)."""
        self.set_standardisation(F)
        for f, y in zip(F, Y):
            for j, s in enumerate(STRATS):
                self.update(f, s, float(y[j]))

    def state(self):
        return {"hyper": copy.deepcopy(self.hyper), "A": {k: v.copy() for k, v in self.A.items()}, "b": {k: v.copy() for k, v in self.b.items()},
                "mu": self.mu.copy(), "sd": self.sd.copy()}
