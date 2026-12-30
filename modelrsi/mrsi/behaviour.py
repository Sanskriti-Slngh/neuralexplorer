"""Behavioural identity of a concept, whatever its parameters or names look like."""
import hashlib
import json
import random


def behaviour(c, probes=150):
    """Large kinds: the set of components. Small kinds: answers on fixed probe problems."""
    if c.kind in ("ops", "pipe", "kit"):
        key = [c.rule.get("m"), sorted(json.dumps(x) for x in c.rule.get("ops") or c.rule["prims"])]
    else:
        rng, names = random.Random(0), c.names
        c.names = ["aa"] * len(names)
        ex = [c.sample(rng, "ood" if i % 2 else "iid") for i in range(probes)]
        c.names = names
        key = [[e.prompt, str(e.answer)] for e in ex]
    return c.kind + "/" + hashlib.sha256(json.dumps(key).encode()).hexdigest()[:16]


def pick_new(family, kind, start, used, make_concept):
    """First train-split seed from `start` whose behaviour is not in `used`; adds it to `used`."""
    s = start
    while True:
        b = behaviour(make_concept(family, "train", s, kind))
        if b not in used:
            used.add(b)
            return s
        s += 1


def h1_behaviours(make_concept, kinds):
    """Everything H1 trained on: timing, learning-rate and stream concepts."""
    used = {behaviour(make_concept(f, "train", s, k)) for f, k in kinds for s in (100, 200)}
    for s in (0, 1, 3):
        ks = kinds[:]
        random.Random(f"order/{s}").shuffle(ks)
        used |= {behaviour(make_concept(f, "train", 300 + 10 * s + i, k)) for i, (f, k) in enumerate(ks)}
    return used
