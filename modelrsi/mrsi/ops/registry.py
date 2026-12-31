"""Versioned, append-only operator registry (docs/UNIFIED_GENERATOR_DESIGN.md §9.3). Experimenter-side: the generator gets only
`view()` (descriptors of available operators) and submits proposals; it never holds a reference to this object.

`apply(system, edit)` has the interface of verify.spec.Registry, so the verifier can use it unchanged (Verifier(registry=...)).
  setting operators   delegate to the legacy spec.Registry (set_<family>@1): exactly the old checks and behaviour
  component operators add or replace one entry in system["components"] (runtime behaviour at a hook, see mrsi/ops/runtime.py)
  bundle@1            several level-1 applications at once (simultaneous, no conditions: still level 1)
  remove@1            removes one component
Level 2 (compose) and level 3 (create) are refused here, whatever the proposal says."""
import copy
import json

from ..verify.spec import Edit, EditError, Registry as LegacyRegistry, digest, validate_system
from .admission import DEVELOPMENT, AdmissionError
from .descriptor import AVAILABLE, DescriptorError

ENABLED_LEVELS = (1,)          # user decision 2026-12-30: only level 1 until levels 2 and 3 are reviewed


class RegistryError(EditError):
    pass


class OperatorRegistry:
    def __init__(self, built=None, policy=DEVELOPMENT):
        self.legacy, self.policy = LegacyRegistry(built), policy
        self.entries, self.history = {}, []        # key -> {"descriptor", "impl", "status"}; history: append-only event list

    # ---- experimenter side
    def register(self, desc, impl=None, status="built_in"):
        """Built-in operators are registered by the experimenter at start-up. Anything else enters as `proposed`."""
        desc.validate()
        if desc.key in self.entries:
            raise RegistryError(f"{desc.key} exists; register a new version instead")
        if status not in ("built_in", "proposed"):
            raise RegistryError("new operators enter as built_in (experimenter) or proposed")
        if status == "proposed" and desc.provenance.get("author") == "generator" and 3 not in ENABLED_LEVELS:
            raise RegistryError("generator-created operators (level 3) are not enabled")
        self.entries[desc.key] = {"descriptor": desc, "impl": impl, "status": status}
        self.history.append({"event": "register", "key": desc.key, "sha256": desc.digest(), "status": status})
        return desc.key

    def transition(self, key, new, evidence, approval=None):
        """Status change under the admission policy. Built-in operators never change status except retirement."""
        e = self.entries[key]
        cur = e["status"]
        if cur == "built_in" and new != "retired":
            raise AdmissionError("built-in operators are not admitted again")
        self.policy.check(cur, new, {**evidence, "operator": key}, approval)
        e["status"] = new
        self.history.append({"event": "status", "key": key, "from": cur, "to": new, "policy": self.policy.kind, "evidence": evidence,
                             "approval": approval})

    # ---- what the generator may see
    def view(self, exclude_tags=("generator",)):
        """Descriptors of available operators. Generator-targeting operators are excluded until the generator-level test exists."""
        return [e["descriptor"] for e in self.entries.values() if e["status"] in AVAILABLE and not set(e["descriptor"].tags) & set(exclude_tags)]

    def descriptor(self, key):
        return self.entries[key]["descriptor"]

    def runtime(self, key):
        e = self.entries.get(key)
        if e is None or e["status"] not in AVAILABLE:
            raise RegistryError(f"{key} is not available to run")
        return e["descriptor"], e["impl"]

    # ---- applying edits (same interface as spec.Registry)
    def apply(self, system, edit):
        if edit.parent != digest(system):
            raise RegistryError("parent is not the current system")
        new, again = (self._apply(copy.deepcopy(system), edit.op, copy.deepcopy(edit.payload)) for _ in range(2))
        validate_system(new)
        if digest(new) != digest(again):
            raise RegistryError("operator is not repeatable")
        if digest(new) == digest(system):
            raise RegistryError("no change")
        for c in new.get("components", []):           # every component must be runnable and legal
            d, _ = self.runtime(c["op"])
            d.args_ok(c["args"])
        return new

    def _apply(self, system, op, payload):
        if op == "bundle@1":
            subs = payload.get("edits")
            if not isinstance(subs, list) or not 1 <= len(subs) <= 3:
                raise RegistryError("a bundle has 1 to 3 edits")
            paths = [json.dumps(s, sort_keys=True) for s in subs]
            if len(set(paths)) != len(paths):
                raise RegistryError("a bundle repeats an edit")
            for s in subs:
                system = self._apply(system, s["op"], s.get("payload", {}))
            return system
        if op == "remove@1":
            k = payload.get("op")
            comps = system.get("components", [])
            if k not in [c["op"] for c in comps]:
                raise RegistryError(f"{k} is not a component of this system")
            system["components"] = [c for c in comps if c["op"] != k]
            if not system["components"]:
                del system["components"]
            return system
        if op not in self.entries:
            raise RegistryError(f"unknown operator {op}")
        d, impl = self.runtime(op)
        if d.level not in ENABLED_LEVELS:
            raise RegistryError(f"level {d.level} operators are not enabled")
        try:
            args = d.args_ok(payload.get("args", {}))
        except DescriptorError as x:
            raise RegistryError(str(x))
        if hasattr(impl, "validate"):
            try:
                impl.validate(args, system)
            except ValueError as x:
                raise RegistryError(f"{d.key}: {x}")
        if d.kind == "setting":
            family, name = impl["family"], impl["setting"]
            if system[family][name] == args["value"]:
                raise RegistryError(f"{d.key}: value is already {args['value']!r}")
            e = Edit(family=family, op=f"set_{family}@1", payload={name: args["value"]}, parent=digest(system))
            return self.legacy.apply(system, e)
        comps = [c for c in system.get("components", []) if c["op"] != d.key]
        system["components"] = comps + [{"op": d.key, "args": args}]       # one instance per operator: re-applying replaces its arguments
        return system


def edit_for(system, changes, goal="learning", max_cost=1.0, predicted=0.0):
    """[(op_key, args), ...] -> one spec.Edit (a bundle when there are several), parented on `system`."""
    subs = [{"op": k, "payload": {"args": a}} if k != "remove@1" else {"op": k, "payload": a} for k, a in changes]
    if len(subs) == 1:
        return Edit(family="operator", op=subs[0]["op"], payload=subs[0]["payload"], parent=digest(system), goal=goal, max_cost=max_cost, predicted=predicted)
    return Edit(family="operator", op="bundle@1", payload={"edits": subs}, parent=digest(system), goal=goal, max_cost=max_cost, predicted=predicted)

