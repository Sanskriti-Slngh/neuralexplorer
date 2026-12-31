"""How components run (docs/UNIFIED_GENERATOR_DESIGN.md §9.4). The learner calls `Components` at its hooks; each component gets a
`Ctx` with a narrow interface and a resource budget taken from its descriptor, and may do nothing else.

  - Resource bounds: a component may call `ctx.update()` at most cost["extra_updates"] times and `ctx.grads()` at most
    cost["grad_calls"] times per invocation; more raises ResourceExceeded (the run fails, so the system is rejected).
  - Isolation: Ctx exposes the learner's own training state only (pool, history, adapter, optimiser state, memory examples). It holds
    no path, file handle, verifier or evaluation data. Built-in operators are experimenter code; generator-written code is not
    executable at all (level 3 is not enabled).
  - Record: every application is logged (operator, hook, step, norms and sha256 of any weight delta), so a run shows exactly what ran."""
import hashlib

import numpy as np


class ResourceExceeded(RuntimeError):
    pass


class Ctx:
    def __init__(self, desc, reasoner, learner, update=None, pool=None, history=None, concept=None, chunk=None, step=None, log=None):
        self.desc, self._r, self.learner, self._update = desc, reasoner, learner, update
        self.pool, self.history, self.concept, self.chunk, self.step = pool, history, concept, chunk, step
        self._log, self.used = log if log is not None else [], {"extra_updates": 0, "grad_calls": 0}

    def _spend(self, what):
        self.used[what] += 1
        if self.used[what] > self.desc.cost.get(what, 0):
            raise ResourceExceeded(f"{self.desc.key}: more {what} than declared ({self.desc.cost.get(what, 0)})")

    def update(self):
        """One real training update through the runner's own update code (lifetime.py), counted in compute like any other."""
        self._spend("extra_updates")
        return self._update()

    def grads(self, examples, weights=None):
        self._spend("grad_calls")
        return self._r.grads(examples, weights or [1.0] * len(examples))

    def adapter(self):
        return self._r.adapter()

    def set_adapter(self, tree, note):
        self._r.set_adapter(tree)
        self.record(note)

    def record(self, note):
        self._log.append({"op": self.desc.key, "concept": self.concept, "chunk": self.chunk, "step": self.step, **note})


def delta_digest(tree_items):
    """sha256 over (name, float32 bytes) of a weight delta, so the trace identifies the exact tensor that was applied."""
    h = hashlib.sha256()
    for k, v in sorted(tree_items, key=lambda kv: kv[0]):
        h.update(k.encode())
        h.update(np.asarray(v, dtype=np.float32).tobytes())
    return h.hexdigest()


class Components:
    """The system's components, resolved through the registry, in the order they were added."""

    def __init__(self, system, registry):
        self.items = [(*registry.runtime(c["op"]), c["args"]) for c in system.get("components", [])]
        self.log = []

    def at(self, hook):
        return [(d, impl, a) for d, impl, a in self.items if hook in d.acts_on]

    def __bool__(self):
        return bool(self.items)
