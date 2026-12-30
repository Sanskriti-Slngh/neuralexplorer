"""System descriptions, typed edits and the operator registry.

A system is plain data: {family: {setting: value}}. An edit applies a registered operator. New operators can be added
at run time, so today's settings-only edits are a starting set and not a limit of the interface."""
import copy
import hashlib
import json
import math
from dataclasses import asdict, dataclass

FAMILIES = ("weights", "workspace", "memory", "execution", "tools", "learning", "generator")
LEVEL = {"weights": "solver", "workspace": "solver", "memory": "solver", "execution": "solver", "tools": "solver",
         "learning": "learning", "generator": "generator"}  # fixed table; a proposer cannot choose its own label


class EditError(ValueError):
    pass


def num(lo, hi, kind=float):
    def check(v):
        ok = isinstance(v, (int, float) if kind is float else int) and not isinstance(v, bool)
        return ok and math.isfinite(v) and lo <= v <= hi
    return check


def one_of(*xs):
    return lambda v: any(type(v) is type(x) and v == x for x in xs)


SCHEMA = {
    "weights": {"train": one_of(True, False), "rank": num(1, 64, int), "adapter": lambda v: v is None or isinstance(v, str)},
    "workspace": {"layout": one_of("plain")},
    "memory": {"k": num(0, 32, int), "rule": one_of("similar", "random")},
    "execution": {"max_tokens": num(16, 512, int), "samples": num(1, 16, int), "retries": num(0, 4, int)},
    "tools": {"arithmetic": one_of(True, False)},
    "learning": {"lr": num(1e-6, 1e-1), "replay": num(0, 1), "per_concept": num(0, 64, int)},
    "generator": {"exploration": one_of("balanced")},
}
BASE = {
    "weights": {"train": True, "rank": 8, "adapter": None}, "workspace": {"layout": "plain"},
    "memory": {"k": 0, "rule": "similar"}, "execution": {"max_tokens": 224, "samples": 1, "retries": 0},
    "tools": {"arithmetic": False}, "learning": {"lr": 1e-3, "replay": 0.0, "per_concept": 0},
    "generator": {"exploration": "balanced"},
}


def digest(obj):
    return hashlib.sha256(json.dumps(obj, sort_keys=True, allow_nan=False).encode()).hexdigest()


def validate_system(s):
    if not isinstance(s, dict) or set(s) != set(SCHEMA):
        raise EditError("wrong families")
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
    targets: tuple = ()     # failure signals it should reduce
    predicted: float = 0.0  # expected gain
    max_cost: float = 1.0   # allowed compute relative to the parent

    @staticmethod
    def parse(d):
        try:
            e = Edit(**{**d, "targets": tuple(d.get("targets", ()))})
        except TypeError as x:
            raise EditError(str(x))
        ok = (isinstance(e.op, str) and isinstance(e.family, str) and isinstance(e.payload, dict) and num(-1, 1)(e.predicted)
              and num(0, 10)(e.max_cost) and all(isinstance(t, str) for t in e.targets))
        if not ok:
            raise EditError("malformed edit")
        return e

    def as_dict(self):
        return asdict(self)


class Registry:
    """Operators are pure functions (system, payload) -> system. Every application is checked: it may change only its own
    family, must be repeatable, and must give a legal system."""

    def __init__(self):
        self.ops = {}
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
        return new
