"""System descriptions, typed edits and the operator registry.

A system is plain data: {family: {setting: value}}. An edit applies a registered operator. New operators can be added
at run time, so today's settings-only edits are a starting set and not a limit of the interface."""
import copy
import hashlib
import json
import math
from dataclasses import asdict, dataclass

FAMILIES = ("weights", "memory", "execution", "learning", "generator")
LEVEL = {"weights": "solver", "memory": "solver", "execution": "solver", "learning": "learning", "generator": "generator"}  # fixed
# What the verifier measures; an edit must name the one it aims at. `learning` is scored with a fixed answering procedure, `performance` with
# the system's own, so better execution cannot pass for better learning.
METRICS = ("learning", "performance", "process", "transfer", "retention")


class EditError(ValueError):
    pass


def num(lo, hi, kind=float):
    def check(v):
        ok = isinstance(v, (int, float) if kind is float else int) and not isinstance(v, bool)
        return ok and math.isfinite(v) and lo <= v <= hi
    return check


def one_of(*xs):
    return lambda v: any(type(v) is type(x) and v == x for x in xs)


# {category: {setting: (default, check)}}. Verifier, budgets, data pools and acceptance rules are in no category, so no edit can reach them.
SETTINGS = {
    "weights": {
        "train": (True, one_of(True, False)), "rank": (8, num(1, 8, int)), "adapter": (None, lambda v: v is None or isinstance(v, str)),
        "lr": (1e-3, num(1e-6, 1e-1)), "warmup": (4, num(1, 24, int)), "decay": ("none", one_of("none", "linear", "cosine")),
        "optimizer": ("adam", one_of("adam", "sgd")), "b1": (0.9, num(0, 0.99)), "clip": (1.0, num(0.01, 100)),
        "keep_optimizer": (False, one_of(True, False))},
    "memory": {
        "replay": (0.0, num(0, 0.875)), "per_concept": (0, num(0, 64, int)), "replay_rule": ("uniform", one_of("uniform", "by_concept", "hardest")),
        "select": ("random", one_of("random", "hardest", "least_used")),
        "retrieve": (0, num(0, 32, int)), "retrieve_rule": ("similar", one_of("similar", "random"))},
    "execution": {
        "check": ("none", one_of("none", "arithmetic")), "max_fixes": (8, num(1, 16, int)), "max_tokens": (224, num(16, 512, int)),
        "samples": (1, num(1, 8, int)), "retries": (0, num(0, 4, int))},
    "learning": {
        "loss": ("uniform", one_of("uniform", "high_loss")), "replay_weight": (1.0, num(0.1, 10)), "batch": (8, num(2, 8, int)),
        "order": ("arrival", one_of("arrival", "short_first"))},
    "generator": {
        "diagnose": ("scores", one_of("scores", "signals", "signals_and_probes")), "explore": ("free", one_of("free", "balanced", "by_outcome")),
        "candidates": (1, num(1, 8, int)), "history": (0, num(0, 16, int)), "temperature": (0.7, num(0, 1.5)),
        "notes": ("", lambda v: isinstance(v, str) and len(v) <= 300 and v.isprintable())},
}
SCHEMA = {f: {k: c for k, (_, c) in v.items()} for f, v in SETTINGS.items()}
BASE = {f: {k: d for k, (d, _) in v.items()} for f, v in SETTINGS.items()}


def digest(obj):
    return hashlib.sha256(json.dumps(obj, sort_keys=True, allow_nan=False).encode()).hexdigest()


def validate_system(s):
    """The settings families exactly as before, plus an optional `components` list (mrsi/ops: operator instances at runtime hooks).
    A system without components has the same form and the same hash as before."""
    if not isinstance(s, dict) or set(s) - {"components"} != set(SCHEMA):
        raise EditError("wrong families")
    if "components" in s:
        c = s["components"]
        if not (isinstance(c, list) and c and all(isinstance(x, dict) and set(x) == {"op", "args"} and isinstance(x["op"], str) and "@" in x["op"]
                                                  and isinstance(x["args"], dict) for x in c) and len({x["op"] for x in c}) == len(c)):
            raise EditError("malformed components")
    for f, fields in SCHEMA.items():
        if not isinstance(s[f], dict) or set(s[f]) != set(fields):
            raise EditError(f"{f}: wrong settings")
        for k, check in fields.items():
            if not check(s[f][k]):
                raise EditError(f"{f}.{k}: illegal value {s[f][k]!r}")


@dataclass(frozen=True)
class Edit:
    family: str
    op: str                 # "name@version" of a registered operator
    payload: dict
    parent: str             # hash of the system it modifies
    goal: str = "learning"  # the measurement it should improve; the others must not get worse
    targets: tuple = ()     # failure signals it should reduce
    predicted: float = 0.0  # expected gain
    max_cost: float = 1.0   # allowed compute relative to the parent

    @staticmethod
    def parse(d):
        try:
            e = Edit(**{**d, "targets": tuple(d.get("targets", ()))})
        except TypeError as x:
            raise EditError(str(x))
        ok = (isinstance(e.op, str) and isinstance(e.family, str) and isinstance(e.payload, dict) and e.goal in METRICS and num(-1, 1)(e.predicted)
              and num(0, 10)(e.max_cost) and all(isinstance(t, str) for t in e.targets))
        if not ok:
            raise EditError("malformed edit")
        return e

    def as_dict(self):
        return asdict(self)


class Registry:
    """Operators are pure functions (system, payload) -> system. Every application is checked: it may change only its own
    family, must be repeatable, and must give a legal system.

    `built`: {family: settings with working code}. Any other setting may not be changed, so an edit can never appear to be
    tested while doing nothing. None: no restriction (synthetic tests)."""

    def __init__(self, built=None):
        self.ops, self.built = {}, built
        for f in FAMILIES:
            self.add(f"set_{f}", f, 1, self._setter(f))

    @staticmethod
    def _setter(family):
        def fn(system, payload):
            if not payload or set(payload) - set(system[family]):
                raise EditError(f"{family}: unknown or missing setting")
            system[family].update(payload)
            return system
        return fn

    def add(self, name, family, version, fn):
        key = f"{name}@{version}"
        if family not in FAMILIES or key in self.ops:
            raise EditError(f"cannot register {key}")
        self.ops[key] = (family, fn)
        return key

    def apply(self, system, edit):
        if edit.op not in self.ops:
            raise EditError(f"unknown operator {edit.op}")
        family, fn = self.ops[edit.op]
        if edit.family != family:
            raise EditError(f"{edit.op} belongs to {family}, not {edit.family}")
        if edit.parent != digest(system):
            raise EditError("parent is not the current system")
        new, again = (fn(copy.deepcopy(system), copy.deepcopy(edit.payload)) for _ in range(2))
        validate_system(new)
        if digest(new) != digest(again):
            raise EditError("operator is not repeatable")
        if any(digest(new[f]) != digest(system[f]) for f in FAMILIES if f != family):
            raise EditError("operator changed another family")
        if digest(new) == digest(system):
            raise EditError("no change")
        todo = [k for k in new[family] if new[family][k] != system[family][k] and self.built is not None and k not in self.built.get(family, ())]
        if todo:
            raise EditError(f"{family}.{todo[0]} is not built yet")
        return new
