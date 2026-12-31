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
N_ARG = 24                      # (operator, argument, categorical value) hashed: distinct interventions get distinct features (review fix)
N_HIDDEN = 32
N_CAND = N_HASH + N_TAG + len(KINDS) + len(HOOKS) + 4 + N_ARG
STATE_IDX = (0, 1, 2, 3, 4, 12, 13, 15)        # state summary used in interactions: the 5 measures, slips, cut-off, final loss
N_TYPE = N_HASH + N_TAG + len(KINDS) + 4       # candidate type used in interactions: operator, tags, kind, argument magnitudes, no-change
N_INTER = len(STATE_IDX) * N_TYPE
DIM = 1 + N_FEATURES + N_CAND + N_INTER + N_HIDDEN


def _h(key, n=N_HASH):
    return int(hashlib.sha256(key.encode()).hexdigest(), 16) % n


def candidate_features(changes, registry, system, hidden=None):
    """changes: [(key, args)], or [] for no change."""
    x = np.zeros(N_CAND, np.float32)
    base = N_HASH + N_TAG + len(KINDS) + len(HOOKS)
    for key, args in changes:
        d = registry.descriptor(key)
        x[_h(key)] += 1
        for t in d.tags:
            x[N_HASH + _h("tag/" + t, N_TAG)] += 1
        x[N_HASH + N_TAG + KINDS.index(d.kind)] += 1
        for hk in d.acts_on:
            x[N_HASH + N_TAG + len(KINDS) + HOOKS.index(hk)] += 1
        x[base] += math.log1p(sum(float(v) for v in d.cost.values()))
        if d.kind == "setting":
            _, impl = registry.runtime(key)
            old, new = system[impl["family"]][impl["setting"]], args["value"]
            if isinstance(new, (int, float)) and not isinstance(new, bool) and isinstance(old, (int, float)) and old and new:
                x[base + 1] += math.log(abs(new) / abs(old)) if (new > 0) == (old > 0) else 0.0
            else:
                x[base + 2] += 1.0
        else:                                   # every argument: numeric ones normalised by their declared range, categorical ones hashed
            for an, av in args.items():
                p = d.params.get(an)
                if p is None:
                    continue
                if p.type in ("float", "int") and isinstance(av, (int, float)) and not isinstance(av, bool):
                    lo, hi = (math.log(p.lo), math.log(p.hi)) if p.log and p.lo > 0 else (p.lo, p.hi)
                    v = math.log(av) if p.log and p.lo > 0 and av > 0 else av
                    x[base + 1] += (v - lo) / (hi - lo) - 0.5 if hi > lo else 0.0
                else:
                    x[N_CAND - N_ARG + _h(f"{key}/{an}/{av}", N_ARG)] += 1
        if d.kind == "setting":
            v = args["value"]
            if isinstance(v, bool) or not isinstance(v, (int, float)):   # categorical setting values are hashed too
                x[N_CAND - N_ARG + _h(f"{key}/value/{v}", N_ARG)] += 1
    x[base + 3] = float(len(changes) == 0)
    return x


def _type(cand):
    """The candidate's type block (operator key, tags, kind, argument magnitudes, no-change) for state x candidate interactions. The
    operator key is needed: hashed tags alone can collide, and then two different operators get the same interactions."""
    return np.concatenate([cand[:N_HASH + N_TAG + len(KINDS)], cand[N_HASH + N_TAG + len(KINDS) + len(HOOKS):N_HASH + N_TAG + len(KINDS) + len(HOOKS) + 4]])


def features(state_features, cand, hidden=None, proj=None):
    """proj: a [d, N_HIDDEN] matrix, or (P, mu) for a centred projection (principal components fitted on practice data, Step 5 T3)."""
    h = np.zeros(N_HIDDEN, np.float32)
    if hidden is not None and proj is not None:
        P, mu = proj if isinstance(proj, tuple) else (proj, 0.0)
        h = np.tanh((np.asarray(hidden, np.float32) - mu) @ P)
    s = np.asarray(state_features, np.float64)
    inter = np.outer(np.tanh(s[list(STATE_IDX)]), _type(cand)).reshape(-1)   # state-CONDITIONED scoring (review fix): without these
    return np.concatenate([[1.0], s, cand, inter, h]).astype(np.float64)    # terms, state features cancel when comparing candidates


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

    def sample(self, rng):
        """ONE posterior draw of the weights, to score every candidate of a decision consistently (review fix)."""
        S = np.linalg.inv(self.A)
        return rng.multivariate_normal(S @ self.b, S)

    def thompson(self, x, rng, w=None):
        w = self.sample(rng) if w is None else w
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
