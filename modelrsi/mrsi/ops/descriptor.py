"""Operator descriptors: what an operator is, in terms the generator can reason about and the runner can enforce
(docs/UNIFIED_GENERATOR_DESIGN.md §9.2). Descriptors are immutable and content-addressed; a change is a new version.

The five ModelRSI categories (weights, memory, execution, learning, generator) appear only as TAGS. Nothing structural depends on them."""
import hashlib
import json
from dataclasses import asdict, dataclass, field

KINDS = ("setting", "weight_edit", "bundle", "composite", "module", "rule", "transform")
# Where an operator may act. Built-in behaviour is the empty set of components at every hook.
HOOKS = ("system.setting", "adapter_init", "select", "loss_weights", "update", "lr", "memory", "chunk_end", "answer", "observe")
# What an operator may read: observable signals of the learner's own run. Never verifier data, never evaluation instances.
SIGNALS = ("setting_value", "pool_examples", "example_history", "per_example_loss", "batch_loss", "gradients", "adam_state",
           "adapter", "memory_examples", "replay_loss_rise", "prompt_text", "step_index", "stored_tensor")
# Never writable by any operator, whoever wrote it. Enforced at registration (registry.py) and by the runner.
PROTECTED = ("verifier", "acceptance_criteria", "evaluation_data", "data_roles", "budget", "ledger", "registry", "admission_policy",
             "sandbox_limits")
STATUSES = ("built_in", "proposed", "sandboxed", "practice_passed", "certified", "retired")
AVAILABLE = ("built_in", "certified")           # what the generator may use
LEVELS = {1: "apply", 2: "compose", 3: "create"}


class DescriptorError(ValueError):
    pass


@dataclass(frozen=True)
class Param:
    """One argument. type: float | int | choice | bool | tensor_ref. Ranges are inclusive."""
    type: str
    lo: float = None
    hi: float = None
    choices: tuple = ()
    log: bool = False          # a log-scale range (for rendering and sampling only)
    doc: str = ""

    def check(self, v):
        if self.type == "bool":
            return isinstance(v, bool)
        if self.type == "choice":
            return any(type(v) is type(c) and v == c for c in self.choices)
        if self.type == "int":
            return isinstance(v, int) and not isinstance(v, bool) and self.lo <= v <= self.hi
        if self.type == "float":
            return isinstance(v, (int, float)) and not isinstance(v, bool) and v == v and self.lo <= v <= self.hi
        if self.type == "tensor_ref":
            return isinstance(v, dict) and set(v) == {"path", "sha256"} and all(isinstance(x, str) for x in v.values())
        return False

    def coerce(self, v):
        """Model output -> typed value, or raise. Strings that spell a number or a choice are converted; nothing else is guessed."""
        if self.type == "bool" and isinstance(v, str) and v.strip().lower() in ("true", "false"):
            v = v.strip().lower() == "true"
        elif self.type in ("float", "int") and isinstance(v, str):
            try:
                v = float(v) if self.type == "float" else int(float(v)) if float(v).is_integer() else v
            except ValueError:
                pass
        elif self.type == "int" and isinstance(v, float) and v.is_integer():
            v = int(v)
        elif self.type == "float" and isinstance(v, int) and not isinstance(v, bool):
            v = float(v)
        elif self.type == "choice" and isinstance(v, str):
            m = [c for c in self.choices if str(c).lower() == v.strip().strip('"').lower()]
            v = m[0] if len(m) == 1 else v
        if not self.check(v):
            raise DescriptorError(f"illegal value {v!r}")
        return v

    def render(self):
        if self.type == "choice":
            return "one of " + ", ".join(json.dumps(c) for c in self.choices)
        if self.type in ("float", "int"):
            return f"{self.type} in [{self.lo:g}, {self.hi:g}]" + (" (log scale)" if self.log else "")
        return self.type


@dataclass(frozen=True)
class Descriptor:
    name: str
    version: int
    kind: str
    level: int                       # 1 apply, 2 compose, 3 create: the capability level needed to PROPOSE an instance of it
    acts_on: tuple
    reads: tuple
    writes: tuple
    params: dict = field(default_factory=dict)      # {arg: Param}
    constraints: tuple = ()
    cost: dict = field(default_factory=dict)        # declared: {"extra_updates": int, "train_factor": float, "infer_factor": float, "grad_calls": int}
    reversible: str = "inverse"      # inverse | snapshot | remove_component
    tests: tuple = ()
    provenance: dict = field(default_factory=lambda: {"author": "human"})
    tags: tuple = ()
    doc: str = ""

    @property
    def key(self):
        return f"{self.name}@{self.version}"

    def validate(self):
        bad = [x for x, ok in (("kind", self.kind in KINDS), ("level", self.level in LEVELS), ("acts_on", set(self.acts_on) <= set(HOOKS) and self.acts_on),
                               ("reads", set(self.reads) <= set(SIGNALS)), ("reversible", self.reversible in ("inverse", "snapshot", "remove_component")),
                               ("name", isinstance(self.name, str) and "@" not in self.name and self.name), ("version", isinstance(self.version, int) and self.version >= 1),
                               ("params", all(isinstance(p, Param) for p in self.params.values()))) if not ok]
        if bad:
            raise DescriptorError(f"{self.key}: malformed {bad}")
        touched = [w for w in self.writes if any(w == p or w.startswith(p + ".") for p in PROTECTED)]
        if touched:
            raise DescriptorError(f"{self.key}: may not write {touched}")
        return self

    def as_dict(self):
        d = asdict(self)
        d["params"] = {k: asdict(v) for k, v in self.params.items()}
        return d

    def digest(self):
        return hashlib.sha256(json.dumps(self.as_dict(), sort_keys=True, default=list).encode()).hexdigest()

    def render(self):
        """One compact entry for the generator's prompt: what it does, where it acts, its arguments and extra cost. (What it reads and
        writes is for the runner; it stays in the descriptor.)"""
        ps = "; ".join(f"{k}: {p.render()}" + (f" ({p.doc})" if p.doc else "") for k, p in self.params.items())
        where = "" if self.acts_on == ("system.setting",) else f" [acts at {', '.join(self.acts_on)}]"
        cost = "; extra cost " + ", ".join(f"{k} {v:g}" for k, v in self.cost.items()) if self.cost else ""
        return f"- {self.key}{where}: {self.doc} Args: {ps or 'none'}{cost}"

    def args_ok(self, args):
        if set(args) != set(self.params):
            raise DescriptorError(f"{self.key}: needs exactly {sorted(self.params)}, got {sorted(args)}")
        return {k: self.params[k].coerce(v) for k, v in args.items()}
