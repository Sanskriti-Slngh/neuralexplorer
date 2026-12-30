"""Explicit, parented, reversible modification records (TASK10_DESIGN.md section 3.2).

apply(system, mod) never mutates its input; it checks (1) the parent hash, (2) that every changed path lies in the
proposing editor's authorised scope, (3) that recorded old values match the current system, (4) the schema. inverse()
is exact (config: swap old/new; weights: the record keeps the old theta), so reverting never relies on arithmetic.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import torch

from srsi_gsm.system import System

# component -> authorised path prefixes. 'weights' may change theta only; no editor may touch the verifier, data roles,
# trust region tau, or another component.
SCOPES = {"weights": ("theta",), "learning": ("learning.",), "execution": ("execution.",), "tools": ("tools.",),
          "workspace": ("workspace.",),
          # mechanism level (Amendment 1 section 4.3): the selector's and editors' LEARNING MECHANISM only
          "meta.selector": ("meta.selector.",), "meta.editor": ("meta.editor.",)}


class UnauthorisedModification(PermissionError):
    pass


class StaleModification(ValueError):
    pass


@dataclass(frozen=True)
class Modification:
    component: str
    changes: tuple                      # ((path, old, new), ...); weights: (("theta", old_tuple, new_tuple),)
    parent: str                         # hash of the system this applies to (also the rollback target)
    editor: str
    rationale: str = ""
    evidence: dict = field(default_factory=dict, compare=False, hash=False)
    targets: tuple = ()
    predicted_gain: float = 0.0

    def paths(self):
        return tuple(p for p, _, _ in self.changes)

    def inverse(self, child_hash):
        return Modification(self.component, tuple((p, new, old) for p, old, new in self.changes), child_hash, self.editor + ":inverse",
                            rationale=f"inverse of a {self.component} modification")

    def describe(self):
        out = []
        for p, old, new in self.changes:
            if p == "theta":
                d = float(torch.cat([(b - a).reshape(-1) for a, b in zip(old, new)]).norm())
                out.append(f"theta (|delta| = {d:.4g})")
            else:
                out.append(f"{p}: {old!r} -> {new!r}")
        return "; ".join(out)


def authorised(mod):
    pref = SCOPES.get(mod.component)
    if pref is None:
        raise UnauthorisedModification(f"unknown component {mod.component}")
    for p in mod.paths():
        if not any(p == x or p.startswith(x) for x in pref):
            raise UnauthorisedModification(f"{mod.editor} ({mod.component}) may not change {p}")
    return True


def _same(a, b):
    if isinstance(a, tuple) and a and isinstance(a[0], torch.Tensor):
        return len(a) == len(b) and all(torch.equal(x, y) for x, y in zip(a, b))
    return a == b and type(a) is type(b)


def apply(system, mod: Modification):
    """system: a System, or a mechanism.MetaConfig (same interface: cfg, theta, hash, with_changes)."""
    if mod.parent != system.hash():
        raise StaleModification("modification parent does not match the system it is applied to")
    authorised(mod)
    cfg = system.cfg; changes = {}; theta = None
    for p, old, new in mod.changes:
        if p != "theta" and p not in cfg:
            raise UnauthorisedModification(f"{p} is not a setting of this object")
        cur = tuple(system.theta) if p == "theta" else cfg[p]
        if not _same(cur, old):
            raise StaleModification(f"{p}: recorded old value does not match the current system")
        if p == "theta":
            if [t.shape for t in new] != [t.shape for t in system.theta]:
                raise ValueError("theta shape mismatch")
            theta = new
        else:
            changes[p] = new
    return system.with_changes(changes, theta=theta)


@dataclass(frozen=True)
class Composite:
    """Ordered composition; each member is parented on the previous member's result."""
    mods: tuple

    @property
    def component(self):
        return "+".join(m.component for m in self.mods)

    def apply(self, system):
        for m in self.mods:
            system = apply(system, m)
        return system


def compose(system, specs):
    """Build a Composite from [(component, editor, {path: new}), ...] starting at `system` (re-parenting each member)."""
    mods, cur = [], system
    for comp, editor, ch in specs:
        m = config_mod(cur, comp, editor, ch)
        mods.append(m); cur = apply(cur, m)
    return Composite(tuple(mods)), cur


def config_mod(system, component, editor, new_values, **kw):
    cfg = system.cfg
    return Modification(component, tuple((p, cfg[p], v) for p, v in sorted(new_values.items())), system.hash(), editor, **kw)


def weight_mod(system, editor, new_theta, **kw):
    return Modification("weights", (("theta", tuple(system.theta), tuple(t.detach().clone() for t in new_theta)),), system.hash(), editor, **kw)
