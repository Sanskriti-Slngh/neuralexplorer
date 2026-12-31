"""Generators and baselines for the integrated experiment (results/modelrsi/step5_pilot/PREREG.md). All return the unified interface:
propose(system, runs, log, seed) -> {"ranked": [candidate], "generator_cost"}; a candidate = {"changes", "system", "source", ...}.

  RandomSearch      random legal level-1 changes from the registry (the search floor)
  SuccessiveHalving conventional search: a pool of random candidates, short-run probes for all, full checks for the best
                    (implemented in improve_budget through `probe_first`)
  FixedBundle       one known-good bundle (replay 0.5, 64 kept, checker), the constant-edit baseline
  NumericOnly       ARC lineage, no language model: registry candidates and gradient-informed weight operators, ranked by a value
                    model on numeric state and descriptor features only (Bayesian, learns from practice outcomes)
  (reasoning-only and combined generators are gen.unified.UnifiedGenerator with different switches; legacy is generator.ModelGenerator
   wrapped by LegacyAdapter)
Generator cost is in the evaluator's units (evaluate.MS_GEN per generated token, MS_TRAIN per trained token) so every arm is charged alike."""
import copy
import json
import random

import numpy as np

from ..ops.registry import edit_for
from .state import build_state
from .value import BayesRidge, candidate_features, features
from .zoo import sample_value

MS_GEN = 2.1


def _legal(registry, system, changes):
    try:
        return registry.apply(system, edit_for(system, changes))
    except Exception:
        return None


def random_candidates(registry, system, rng, n, weight_ops=True):
    ops = [d for d in registry.view() if d.kind == "setting" and d.name not in ("weights.train", "execution.max_fixes")]
    out, seen = [], set()
    for _ in range(20 * n):
        if len(out) >= n:
            break
        d = rng.choice(ops)
        ch = [(d.key, {"value": sample_value(d, rng)})]
        sig = json.dumps(ch, sort_keys=True)
        s = _legal(registry, system, ch) if sig not in seen else None
        if s is not None:
            seen.add(sig); out.append({"changes": ch, "system": s, "source": "random"})
    if weight_ops:
        for k, args in weight_candidates(registry, rng):
            s = _legal(registry, system, [(k, args)])
            if s is not None:
                out.append({"changes": [(k, args)], "system": s, "source": "weight_operator"})
    return out


def weight_candidates(registry, rng):
    keys = {d.key for d in registry.view()}
    c = [("weights.adam_steps@1", {"k": rng.choice((1, 2, 3))}),
         ("weights.direction_step@1", {"direction": rng.choice(("adam", "grad", "proj")), "scope": rng.choice(("early", "middle", "late", "all")),
                                       "modules": rng.choice(("attn", "mlp", "all")), "eta": float(f"{10 ** rng.uniform(-4, -2.5):.2g}"), "opt_state": "keep"})]
    c += [(k, {"gain": rng.choice((0.5, 1.0, 1.5)), "scope": "all", "modules": "all"}) for k in sorted(keys) if k.startswith("weights.residual_step@")]
    return c


class RandomSearch:
    def __init__(self, registry, n=8):
        self.R, self.n = registry, n

    def propose(self, system, runs, log, seed, probes=None):
        rng = random.Random(f"random/{seed}")
        return {"ranked": [{"changes": [], "system": system, "source": "none"}] + random_candidates(self.R, system, rng, self.n), "generator_cost": 0.0}


class FixedBundle:
    BUNDLE = [("memory.replay@1", {"value": 0.5}), ("memory.per_concept@1", {"value": 64}), ("execution.check@1", {"value": "arithmetic"})]

    def __init__(self, registry):
        self.R = registry

    def propose(self, system, runs, log, seed, probes=None):
        ch = [c for c in self.BUNDLE if _legal(self.R, system, [c]) is not None]
        s = _legal(self.R, system, ch) if ch else None
        return {"ranked": [{"changes": [], "system": system, "source": "none"}] + ([{"changes": ch, "system": s, "source": "bundle"}] if s else []), "generator_cost": 0.0}


class NumericOnly:
    """No language model. Candidates: random registry changes + gradient-informed weight operators; ranked by a Bayesian value model on
    numeric state features and descriptor features (lower confidence bound); learns from practice outcomes (role must be practice)."""

    def __init__(self, registry, n=12, value=None, explore=0.25):
        self.R, self.n, self.value, self.explore = registry, n, value or BayesRidge(), explore

    def propose(self, system, runs, log, seed, probes=None):
        from .unified import _seed
        rng, nrng = random.Random(f"numeric/{seed}"), np.random.default_rng(_seed("numeric", seed))
        state = build_state(runs, system)
        cands = [{"changes": [], "system": system, "source": "none"}] + random_candidates(self.R, system, rng, self.n)
        for c in cands:
            c["x"] = features(state.features, candidate_features(c["changes"], self.R, system))
            c["mean"], c["sd"] = self.value.predict(c["x"])
            c["lcb"], c["state_features"] = c["mean"] - c["sd"], state.features.tolist()
        w = self.value.sample(nrng) if nrng.random() < self.explore else None   # one posterior draw per decision
        key = (lambda c: self.value.thompson(c["x"], nrng, w)) if w is not None else (lambda c: c["lcb"])
        ranked = sorted(cands, key=key, reverse=True)
        return {"ranked": [{k: v for k, v in c.items() if k != "x"} | {"features": c["x"].tolist()} for c in ranked], "generator_cost": 0.0}

    def learn(self, candidate, outcome, role):
        if role != "practice":
            raise ValueError("only practice outcomes may be learned from")
        self.value.update(np.asarray(candidate["features"]), outcome)


class LegacyAdapter:
    """generator.ModelGenerator (the original menu generator) in the ranked interface: its single proposal, plus no change."""

    def __init__(self, legacy, registry):
        self.g, self.R = legacy, registry

    def propose(self, system, runs, log, seed, probes=None):
        x = self.g.propose(system, [{**r, "scores": r["scores"]} for r in runs], [], seed)
        out = [{"changes": [], "system": system, "source": "none"}]
        if x.get("path"):
            k = f"{x['path']}@1"
            s = _legal(self.R, system, [(k, {"value": x["value"]})])
            if s is not None:
                out.insert(0, {"changes": [(k, {"value": x["value"]})], "system": s, "source": "legacy"})
        gen = sum(len(t) for t in x.get("replies", [])) / 4               # the legacy server returns texts only: about 4 characters per token
        pre = len(x.get("prompt", "")) / 4 * len(x.get("replies", []) or [1])  # its prompt is prefilled once per draft
        return {"ranked": out, "generator_cost": (MS_GEN * gen + (1.05 / 3) * pre) / 1000, "cost_note": "legacy: tokens estimated from characters"}


class TPE:
    """Conventional optimisation baseline: a tree-structured Parzen estimator (TPE, Bergstra et al. 2011) over the same level-1
    operator space, with no learned priors and no language model. Each round: sample a pool of random legal candidates, encode each as
    (operator, normalised argument), score by l(x)/g(x) where l and g are kernel densities over the encodings of the best gamma share and
    the rest of the candidates evaluated so far on this learner; propose the best-scoring ones. Cold start: random, until min_obs."""

    def __init__(self, registry, pool=48, gamma=0.25, min_obs=3, bw=0.15):
        self.R, self.pool, self.gamma, self.min_obs, self.bw, self.obs = registry, pool, gamma, min_obs, bw, []
        self.keys = sorted(d.key for d in registry.view())

    def _enc(self, changes):
        x = np.zeros(2 * len(self.keys))
        for k, a in changes:
            i = self.keys.index(k) if k in self.keys else None
            if i is None:
                continue
            x[2 * i] = 1.0
            d = self.R.descriptor(k)
            p = next(iter(d.params.values()), None)
            v = next(iter(a.values()), None)
            if p is not None and p.type in ("float", "int") and isinstance(v, (int, float)):
                lo, hi = (np.log(p.lo), np.log(p.hi)) if p.log and p.lo > 0 else (p.lo, p.hi)
                vv = np.log(v) if p.log and p.lo > 0 and v > 0 else v
                x[2 * i + 1] = (vv - lo) / (hi - lo) if hi > lo else 0.0
            elif p is not None and p.type == "choice":
                x[2 * i + 1] = p.choices.index(v) / max(1, len(p.choices) - 1) if v in p.choices else 0.0
        return x

    def _density(self, X, x):
        if not len(X):
            return 1e-12
        d2 = ((np.asarray(X) - x) ** 2).sum(1)
        return float(np.mean(np.exp(-d2 / (2 * self.bw ** 2)))) + 1e-12

    def propose(self, system, runs, log, seed, probes=None):
        rng = random.Random(f"tpe/{seed}")
        cands = random_candidates(self.R, system, rng, self.pool)
        if len(self.obs) >= self.min_obs:
            ys = sorted(y for _, y in self.obs)
            cut = ys[-max(1, int(np.ceil(self.gamma * len(ys))))]          # the best gamma share counts as "good"
            good = [x for x, y in self.obs if y >= cut]
            bad = [x for x, y in self.obs if y < cut]
            for c in cands:
                e = self._enc(c["changes"])
                c["tpe"] = self._density(good, e) / self._density(bad, e)
            cands.sort(key=lambda c: -c["tpe"])
        return {"ranked": cands + [{"changes": [], "system": system, "source": "none"}], "generator_cost": 0.0}

    def learn(self, candidate, outcome, role):
        if role != "practice":
            raise ValueError("only practice outcomes may be learned from")
        if candidate["changes"]:
            self.obs.append((self._enc(candidate["changes"]), outcome))
