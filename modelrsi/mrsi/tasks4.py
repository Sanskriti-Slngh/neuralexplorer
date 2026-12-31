"""Task environment v4 (results/modelrsi/env_v4/PREREG.md): v3 WITHOUT dynamic programming. v1, v2 and v3 are frozen and unchanged.

v3 failed its difficulty check (results/modelrsi/env_v3/difficulty/verdict.json): D4, with 67 of the 119 lucky right answers from DP, and D1.
v4 removes DP and changes nothing else: every remaining kind (ops, seq, digits, pipe, graph, kit) has exactly v3's rules, problem
generators, scoring and split table (splits_v3.json, reused unchanged; its sha256 is checked by the v4 audit). The algo family keeps
pipelines and graph traversal.
Fresh randomness: own namespaces ("v4/...") for fingerprints, concepts and data, so no v4 concept or problem repeats a v3 draw by seed."""
import json
import random

from . import tasks3 as T3
from .tasks import SPLITS, make_names

SPLIT_FILE = T3.SPLIT_FILE
NODES, MODES, Reject, Example, fmt_prompt = T3.NODES, T3.MODES, T3.Reject, T3.Example, T3.fmt_prompt
split_table, forced, _unique, _probe_sig = T3.split_table, T3.forced, T3._unique, T3._probe_sig


class V4:
    """Mixin: v4 fingerprints (rules, generators and splits are v3's)."""

    def fingerprint(self):
        return f"v4/{self.family}/{self.kind}/{json.dumps(self.rule, sort_keys=True)}"


class MathOps(V4, T3.MathOps): pass
class MathSeq(V4, T3.MathSeq): pass
class MathDigits(V4, T3.MathDigits): pass
class AlgoPipe(V4, T3.AlgoPipe): pass
class AlgoGraph(V4, T3.AlgoGraph): pass
class Kit(V4, T3.Kit): pass


KINDS = {"math": (MathOps, MathSeq, MathDigits), "algo": (AlgoPipe, AlgoGraph), "code": (Kit,)}
FAMILIES = tuple(KINDS)
BY_KIND = {c.kind: c for v in KINDS.values() for c in v}
SMALL = tuple(k for k in T3.SMALL if k in BY_KIND)          # seq, digits, graph


def _small_rules(kind, split):
    return T3._small_rules(kind, split)


def make_concept(family, split, seed, kind, taken=()):
    """Deterministic concept. `taken`: invented names already used in the same stream."""
    assert split in SPLITS, split
    cls, rng = BY_KIND[kind], random.Random(f"v4/{family}/{split}/{seed}/{kind}")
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


def make_data(c, seed, n_train, n_iid, n_ood):
    """-> train, familiar tests, unseen tests (as v3, v4 namespaces). Unseen tests are half `pair`, half `long` where both exist."""
    fp, keys = c.fingerprint() + "/".join(c.names), set()
    rng = lambda s: random.Random(f"v4/{s}/{seed}/{fp}")
    iid = _unique(c, n_iid, rng("iid"), "iid", keys)
    kinds = c.structures[1:]
    ood = [e for i, s in enumerate(kinds) for e in _unique(c, n_ood // len(kinds) + (i < n_ood % len(kinds)), rng(s), s, keys)]
    ban = {e.check["last"] for e in iid} if c.kind == "ops" else ()
    return _unique(c, n_train, rng("train"), "train" if c.kind == "kit" else "iid", keys, ban), iid, ood
