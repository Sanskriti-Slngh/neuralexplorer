"""Learner zoo for Step 5 training data (results/modelrsi/step5/README.md): varied learners drawn from the operator registry's own ranges,
so states, numeric snapshots, futures and hindsight targets cover healthy and faulty learning. Deterministic by seed; practice pools only."""
import copy
import math
import random

from ..ops.registry import edit_for
from ..verify.spec import BASE, digest

SKIP = ("weights.train", "execution.max_fixes")       # no-training learners and checker internals add nothing to learn from


def sample_value(desc, rng):
    p = desc.params["value"]
    if p.type == "choice":
        return rng.choice(p.choices)
    if p.type == "int":
        return rng.randint(int(p.lo), int(p.hi))
    if p.log:
        return float(f"{math.exp(rng.uniform(math.log(p.lo), math.log(p.hi))):.3g}")
    return float(f"{rng.uniform(p.lo, p.hi):.3g}")


def zoo_learner(i, registry, base=None, n_changes=(1, 3)):
    """Learner i: the base system with 1-3 random legal setting changes (registry-checked). -> (system, changes)."""
    rng = random.Random(f"zoo/{i}")
    s = copy.deepcopy(base or BASE)
    ops = [d for d in registry.view() if d.kind == "setting" and d.name not in SKIP]
    changes = []
    for _ in range(rng.randint(*n_changes)):
        for _ in range(20):
            d = rng.choice(ops)
            v = sample_value(d, rng)
            try:
                s2 = registry.apply(s, edit_for(s, [(d.key, {"value": v})]))
            except Exception:
                continue
            s, changes = s2, changes + [(d.key, {"value": v})]
            break
    return s, changes


def healthy(registry):
    """H2's healthy learner (replay 0.5, 64 kept per concept, arithmetic checker), rebuilt through the registry."""
    s = copy.deepcopy(BASE)
    for k, v in (("memory.replay@1", 0.5), ("memory.per_concept@1", 64), ("execution.check@1", "arithmetic")):
        s = registry.apply(s, edit_for(s, [(k, {"value": v})]))
    return s


def zoo(n, registry, start=0):
    """Even learners start from BASE, odd ones from the healthy learner."""
    h = healthy(registry)
    return [(i, *zoo_learner(i, registry, base=None if i % 2 == 0 else h)) for i in range(start, start + n)]
