"""Value model (docs/UNIFIED_GENERATOR_DESIGN.md §4.5): predicted practice gain of a candidate, with uncertainty.
Bayesian linear regression (Task 10 selector.py mathematics) on features of (state, candidate):
  state features (gen.state), candidate features derived from DESCRIPTORS (tags, kind, hooks, declared cost; hashed operator key, so
  a newly certified operator slots in and shares strength with similar ones), argument features, check features (when measured),
  and optionally a reduced hidden state of the backbone.
Ranking for measured checks and submission uses the LOWER confidence bound (7SF verifier-2); a Thompson sample is used only to explore
on the practice pool. Trained on PRACTICE outcomes only (§4.6): sealed verifier verdicts never reach it."""
import hashlib
import math

import numpy as np

from ..ops.descriptor import HOOKS, KINDS
from .state import N_FEATURES

N_HASH = 32
N_TAG = 8                       # tags are hashed: no category name is built into the model
N_HIDDEN = 32
N_CAND = N_HASH + N_TAG + len(KINDS) + len(HOOKS) + 4
DIM = 1 + N_FEATURES + N_CAND + N_HIDDEN


def _h(key, n=N_HASH):
    return int(hashlib.sha256(key.encode()).hexdigest(), 16) % n


def candidate_features(changes, registry, system, hidden=None):
    """changes: [(key, args)], or [] for no change."""
    x = np.zeros(N_CAND, np.float32)
    for key, args in changes:
        d = registry.descriptor(key)
        x[_h(key)] += 1
        for t in d.tags:
            x[N_HASH + _h("tag/" + t, N_TAG)] += 1
        x[N_HASH + N_TAG + KINDS.index(d.kind)] += 1
        for hk in d.acts_on:
            x[N_HASH + N_TAG + len(KINDS) + HOOKS.index(hk)] += 1
        base = N_HASH + N_TAG + len(KINDS) + len(HOOKS)
        x[base] += math.log1p(sum(float(v) for v in d.cost.values()))
        if d.kind == "setting":
            _, impl = registry.runtime(key)
            old, new = system[impl["family"]][impl["setting"]], args["value"]
            if isinstance(new, (int, float)) and not isinstance(new, bool) and isinstance(old, (int, float)) and old and new:
                x[base + 1] += math.log(abs(new) / abs(old)) if (new > 0) == (old > 0) else 0.0
            else:
                x[base + 2] += 1.0
        elif "eta" in args:
            x[base + 1] += math.log(args["eta"] / 1e-3)
        elif "k" in args:
            x[base + 1] += args["k"] / 6
    x[-1] = float(len(changes) == 0)
    return x


def features(state_features, cand, hidden=None, proj=None):
    """proj: a [d, N_HIDDEN] matrix, or (P, mu) for a centred projection (principal components fitted on practice data, Step 5 T3)."""
    h = np.zeros(N_HIDDEN, np.float32)
    if hidden is not None and proj is not None:
        P, mu = proj if isinstance(proj, tuple) else (proj, 0.0)
        h = np.tanh((np.asarray(hidden, np.float32) - mu) @ P)
    return np.concatenate([[1.0], state_features, cand, h]).astype(np.float64)


class BayesRidge:
    """y ~ N(w.x, noise^2), w ~ N(0, prior^2 I). Rank-1 updates; exact posterior."""

    def __init__(self, dim=DIM, prior=0.05, noise=0.03):
        self.A = np.eye(dim) / prior ** 2
        self.b = np.zeros(dim)
        self.noise, self.n = noise, 0

    def update(self, x, y):
        self.A += np.outer(x, x) / self.noise ** 2
        self.b += x * y / self.noise ** 2
        self.n += 1

    def predict(self, x):
        S = np.linalg.inv(self.A)
        mu = S @ self.b
        return float(mu @ x), float(math.sqrt(max(0.0, x @ S @ x) + self.noise ** 2))

    def lcb(self, x, z=1.0):
        m, s = self.predict(x)
        return m - z * s

    def thompson(self, x, rng):
        S = np.linalg.inv(self.A)
        w = rng.multivariate_normal(S @ self.b, S)
        return float(w @ x)

    def state_dict(self):
        return {"A": self.A.tolist(), "b": self.b.tolist(), "noise": self.noise, "n": self.n}

    @classmethod
    def from_dict(cls, d):
        m = cls(len(d["b"]))
        m.A, m.b, m.noise, m.n = np.array(d["A"]), np.array(d["b"]), d["noise"], d["n"]
        return m


def hidden_projection(d_model, seed=0):
    return (np.random.default_rng(seed).standard_normal((d_model, N_HIDDEN)) / math.sqrt(d_model)).astype(np.float32)
