"""Task environment v3 (results/modelrsi/env_v2/investigation/REPORT.md). v2 (tasks2.py, splits_v2.json) is frozen and unchanged.

v3 keeps v2's kinds, scoring (valid working is primary), repairs and splitting method, and changes only what made v2's difficulty
check fail:
  dp      v1's ranges restored for w (1-4) and c (1-6); a small added constant d 0-3 (v2: 0-7) so that each split keeps >= 25
          behaviours; lists 4-6 familiar, 7-8 long. Every problem still needs the look-back.
  digits  training shows 1 and 2 nested applications; long = 3. Composition is trained, so long tests extending it.
  seq     familiar 3-5 terms, long 6: one step beyond the training range (v2: 3-4 vs 6-7).
  graph   familiar 5-6 nodes, long 7 (v2: 8): a smaller step beyond training.
  ops, pipe, kit   unchanged (ops already trains 1-2 operations and tests 3).
Own namespaces ("v3/..."), own split file (splits_v3.json, built by scripts/env3_splits.py with v2's procedure), own fingerprints."""
import functools
import json
import os
import random

from . import tasks2 as V2
from .tasks import SPLITS, make_names, rand_list

SPLIT_FILE = os.path.join(os.path.dirname(__file__), "splits_v3.json")
NODES, MODES, Reject, Example, fmt_prompt = V2.NODES, V2.MODES, V2.Reject, V2.Example, V2.fmt_prompt
_split_of = V2._split_of


@functools.lru_cache(None)
def split_table():
    return json.load(open(SPLIT_FILE))


def forced(kind, comps):
    return "train" if sorted(comps) in split_table()["v1_used"].get(kind, []) else None


class V3:
    """Mixin: v3 fingerprints and v3 split table."""

    def fingerprint(self):
        return f"v3/{self.family}/{self.kind}/{json.dumps(self.rule, sort_keys=True)}"

    @classmethod
    def split_rule(cls, rule):
        if cls.kind in SMALL:
            return split_table()["small"][cls.kind].get(json.dumps(rule, sort_keys=True))
        return super().split_rule(rule)


class MathOps(V3, V2.MathOps):
    @classmethod
    def split_rule(cls, r):
        return forced(cls.kind, cls.components(r)) or _split_of([cls.kind, sorted(cls.components(r))])


class MathSeq(V3, V2.MathSeq):
    def draw(self, rng, structure):
        return [rng.randint(0, 19), rng.randint(0, 19), 6 if structure == "long" else rng.choice((3, 4, 5))]


class MathDigits(V3, V2.MathDigits):
    def draw(self, rng, structure):
        return [rng.randint(11, 499), 3 if structure == "long" else rng.choice((1, 2))]

    def body(self, x):
        n = self.names[0]
        return f"Compute {''.join(n + '(' for _ in range(x[1]))}{x[0]}{')' * x[1]}."   # depth 1: n(x), 2: n(n(x)), 3: n(n(n(x)))


class AlgoDP(V3, V2.AlgoDP):
    @staticmethod
    def rules():
        return [{"gap": g, "w": w, "c": c, "d": d, "agg": a} for g in (2, 3, 4) for w in range(1, 5) for c in range(1, 7) for d in range(4) for a in ("max", "min")]

    def draw(self, rng, structure):
        return rand_list(rng, *((7, 8) if structure == "long" else (4, 6)))


class AlgoGraph(V3, V2.AlgoGraph):
    def draw(self, rng, structure):
        n = 7 if structure == "long" else rng.choice((5, 6))
        nodes, edges = rng.sample(range(1, NODES + 1), n), set()
        for i in range(1, n):
            edges.add(tuple(sorted((nodes[i], nodes[rng.randrange(i)]))))
        for _ in range(n // 3):
            edges.add(tuple(sorted(rng.sample(nodes, 2))))
        edges = sorted(edges)
        rng.shuffle(edges)
        return [[list(e) for e in edges], rng.choice(nodes)]


class AlgoPipe(V3, V2.AlgoPipe):
    @classmethod
    def split_rule(cls, rule):
        return V2.AlgoPipe.split_rule.__func__(cls, rule)


class Kit(V3, V2.Kit):
    @classmethod
    def split_rule(cls, rule):
        return V2.Kit.split_rule.__func__(cls, rule)


KINDS = {"math": (MathOps, MathSeq, MathDigits), "algo": (AlgoPipe, AlgoGraph, AlgoDP), "code": (Kit,)}
FAMILIES = tuple(KINDS)
BY_KIND = {c.kind: c for v in KINDS.values() for c in v}
SMALL = V2.SMALL
_probe_sig = V2._probe_sig


@functools.lru_cache(None)
def _small_rules(kind, split):
    return [json.loads(r) for r, s in sorted(split_table()["small"][kind].items()) if s == split]


def make_concept(family, split, seed, kind, taken=()):
    """Deterministic concept. `taken`: invented names already used in the same stream."""
    assert split in SPLITS, split
    cls, rng = BY_KIND[kind], random.Random(f"v3/{family}/{split}/{seed}/{kind}")
    assert cls.family == family
    while True:
        rule = rng.choice(_small_rules(kind, split)) if kind in SMALL else cls.sample_rule(rng)
        if kind in SMALL or (cls.split_rule(rule) == split and cls.usable(rule)):
            break
    names = make_names(rng, cls.n_names)
    while set(names) & set(taken):
        names = make_names(rng, cls.n_names)
    return cls(json.loads(json.dumps(rule)), names)


def make_stream(split, seed, specs):
    out, taken = [], set()
    for f, k, s in specs:
        c = make_concept(f, split, s, k, tuple(sorted(taken)))
        taken |= set(c.names)
        out.append(c)
    return out


_unique = V2._unique


def make_data(c, seed, n_train, n_iid, n_ood):
    """-> train, familiar tests, unseen tests (as v2, v3 namespaces). Unseen tests are half `pair`, half `long` where both exist."""
    fp, keys = c.fingerprint() + "/".join(c.names), set()
    rng = lambda s: random.Random(f"v3/{s}/{seed}/{fp}")
    iid = _unique(c, n_iid, rng("iid"), "iid", keys)
    kinds = c.structures[1:]
    ood = [e for i, s in enumerate(kinds) for e in _unique(c, n_ood // len(kinds) + (i < n_ood % len(kinds)), rng(s), s, keys)]
    ban = {e.check["last"] for e in iid} if c.kind == "ops" else ()
    return _unique(c, n_train, rng("train"), "train" if c.kind == "kit" else "iid", keys, ban), iid, ood
