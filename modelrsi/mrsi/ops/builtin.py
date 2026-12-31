"""The initial operator library: every built setting, plus gradient-informed weight operators (docs/UNIFIED_GENERATOR_DESIGN.md §4.4, §9).

Settings: one descriptor per built setting (`<family>.<name>@1`), any legal value in the schema's range, applied through the legacy
set_<family> operator, so behaviour and checks are exactly as before. The family is only a tag.

Weight operators (components; they run at learner hooks):
  weights.adam_steps@1      k extra REAL training updates after each chunk, through the runner's own update code (lifetime.py).
                            Equivalent to k more Adam steps by construction, moments and bias correction included.
  weights.direction_step@1  one structured edit after each chunk along a gradient-derived direction on a chosen scope:
                              adam  Adam-preconditioned step from the learner's moments with a FRESH gradient folded in;
                                    with scope all, modules all, opt_state advance and eta = lr it IS one Learner Adam step
                                    (the same function is called); otherwise it is one step, not several
                              grad  clipped gradient
                              proj  gradient with its conflict against replayed examples removed (A-GEM rule), if memory exists
                            then a per-tensor trust region; opt_state keep | advance says what happens to the moments.
  weights.init_from@1       every stream starts from a STORED adapter (file + sha256): A from the file, B scaled by `scale`, so the
                            starting weight change is scale * (A* B*). The "learned constant edit" (7SF's C1) as a reusable operator.
                            (Adding a delta to the fresh adapter would not be constant: each stream draws its own random A.)
                            The exact tensors are stored, never recomputed; the rank limit of the system still applies."""
import functools
import hashlib
import math
import os
import random

from ..verify.spec import SETTINGS
from .descriptor import Descriptor, Param
from .registry import OperatorRegistry

TAU = 0.1                    # trust region: ||delta_tensor|| <= TAU * (||tensor|| + 1e-3 sqrt(size))
ARTIFACT_ROOTS = [os.path.abspath(os.path.join(os.path.dirname(__file__), "../../../results/modelrsi/gen_artifacts"))]   # experimenter-set
LAYER_THIRDS = {"early": range(0, 10), "middle": range(10, 19), "late": range(19, 28), "all": range(0, 1000)}
MODULES = {"attn": ("self_attn.",), "mlp": ("mlp.",), "all": ("self_attn.", "mlp.")}


def _param_from_check(check, default):
    """Recover the range of a spec.SETTINGS check (num(lo, hi, kind) or one_of(*xs)) from its closure."""
    cells = dict(zip(check.__code__.co_freevars, (c.cell_contents for c in check.__closure__ or ())))
    if "xs" in cells:
        return Param("choice", choices=tuple(cells["xs"]))
    if {"lo", "hi", "kind"} <= set(cells):
        t = "int" if cells["kind"] is int else "float"
        lo, hi = cells["lo"], cells["hi"]
        return Param(t, lo=lo, hi=hi, log=t == "float" and lo > 0 and hi / lo >= 100)
    return None


def setting_descriptors():
    from ..generator import MEANING
    from ..system import BUILT
    out = []
    for family, fields in SETTINGS.items():
        for name, (default, check) in fields.items():
            if name not in BUILT.get(family, ()):
                continue
            p = _param_from_check(check, default)
            if p is None:
                continue
            out.append((Descriptor(name=f"{family}.{name}", version=1, kind="setting", level=1, acts_on=("system.setting",), reads=("setting_value",),
                                   writes=(f"system.{family}.{name}",), params={"value": p}, reversible="inverse", tags=(family,),
                                   doc=MEANING.get(f"{family}.{name}", name) + "."), {"family": family, "setting": name}))
    return out


def _in_scope(key, scope, modules):
    parts = key.split(".")
    layer = int(parts[parts.index("layers") + 1]) if "layers" in parts else -1
    return layer in LAYER_THIRDS[scope] and any(m in key for m in MODULES[modules])


class AdamSteps:
    def chunk_end(self, ctx, a):
        for _ in range(a["k"]):
            ctx.update()


class DirectionStep:
    def validate(self, args, system):
        full = args["scope"] == "all" and args["modules"] == "all"
        if args["opt_state"] == "advance" and not (full and args["direction"] == "adam"):
            raise ValueError("opt_state advance needs direction adam on scope all, modules all")
        if args["direction"] == "adam" and system["weights"]["optimizer"] != "adam":
            raise ValueError("direction adam needs the adam optimizer")

    def chunk_end(self, ctx, a):
        import mlx.core as mx
        from mlx.utils import tree_flatten, tree_map, tree_unflatten
        from .runtime import delta_digest
        L = ctx.learner
        rng = random.Random(f"direction_step/{ctx.concept}/{ctx.chunk}")
        k = min(len(ctx.pool), L.s["learning"]["batch"])
        exs = [ctx.pool[i] for i in sorted(rng.sample(range(len(ctx.pool)), k))]
        _, g = ctx.grads(exs)
        params = ctx.adapter()
        if a["direction"] == "adam" and a["opt_state"] == "advance":      # literally one Learner Adam step at lr = eta
            from ..learner import Learner
            new, norm = Learner.update_weights(L, params, g, a["eta"])
            d = [(n, (x - y)) for (n, x), (_, y) in zip(tree_flatten(new), tree_flatten(params))]
            ctx.set_adapter(new, {"direction": "adam", "scope": "all", "grad_norm": norm, "delta_sha256": delta_digest(d),
                                  "delta_norm": float(math.sqrt(sum(float((v * v).sum()) for _, v in d)))})
            return
        G = dict(tree_flatten(g))
        if a["direction"] == "proj" and L.memory:
            rep = rng.sample(L.memory, min(len(L.memory), k))
            _, gr = ctx.grads(rep)
            R = dict(tree_flatten(gr))
            dot = sum(float((G[n] * R[n]).sum()) for n in G)
            nr = sum(float((R[n] * R[n]).sum()) for n in R)
            if dot < 0 and nr > 0:
                G = {n: G[n] - (dot / nr) * R[n] for n in G}
        u = L.spec["update"]
        norm = math.sqrt(sum(float((v.astype(mx.float32) ** 2).sum()) for v in G.values()))
        c = min(1.0, u["clip"] / (norm + 1e-6))
        P = dict(tree_flatten(params))
        if a["direction"] == "adam":                                      # one Adam-preconditioned step; moments kept as they were
            o = L.opt or {"t": 0, "m": tree_map(mx.zeros_like, params), "v": tree_map(mx.zeros_like, params)}
            M, V, t = dict(tree_flatten(o["m"])), dict(tree_flatten(o["v"])), o["t"] + 1
            step = {n: (u["b1"] * M[n] + (1 - u["b1"]) * G[n] * c) / (1 - u["b1"] ** t) /
                       (mx.sqrt((u["b2"] * V[n] + (1 - u["b2"]) * (G[n] * c) ** 2) / (1 - u["b2"] ** t)) + u["eps"]) for n in P}
        else:
            step = {n: G[n] * c for n in P}
        new, d = {}, []
        for n, p in P.items():
            if not _in_scope(n, a["scope"], a["modules"]):
                new[n] = p
                continue
            dn = -a["eta"] * step[n]
            cap = TAU * (float(mx.sqrt((p * p).sum())) + 1e-3 * math.sqrt(p.size))
            size = float(mx.sqrt((dn * dn).sum()))
            if size > cap:
                dn = dn * (cap / size)
            new[n] = p + dn
            d.append((n, dn))
        mx.eval(list(new.values()))
        ctx.set_adapter(tree_unflatten(list(new.items())), {"direction": a["direction"], "scope": a["scope"], "modules": a["modules"], "grad_norm": norm,
                                                              "delta_sha256": delta_digest(d), "delta_norm": float(math.sqrt(sum(float((v * v).sum()) for _, v in d)))})


def file_sha256(path):
    return hashlib.sha256(open(path, "rb").read()).hexdigest()


class InitFrom:
    def validate(self, args, system):
        p = os.path.abspath(args["tensor"]["path"])
        if not any(os.path.commonpath([p, r]) == r for r in ARTIFACT_ROOTS):
            raise ValueError("stored adapters must live under an experimenter-set artifact directory")
        if not os.path.exists(p) or file_sha256(p) != args["tensor"]["sha256"]:
            raise ValueError("stored adapter is missing or does not match its sha256")

    def adapter_init(self, ctx, a):
        import mlx.core as mx
        from mlx.utils import tree_flatten, tree_unflatten
        from .runtime import delta_digest
        self.validate(a, None)
        D = mx.load(a["tensor"]["path"])
        P = dict(tree_flatten(ctx.adapter()))
        if set(D) != set(P) or any(D[n].shape != P[n].shape for n in P):
            raise ValueError("stored adapter does not match the learner's adapter")
        rank = ctx.learner.s["weights"]["rank"]
        new = {}
        for n, p in P.items():
            x = D[n].astype(p.dtype)
            if n.endswith("lora_a"):
                x = x * (mx.arange(x.shape[1]) < rank)          # the system's rank limit (system.limit_rank) still applies
            else:
                x = a["scale"] * x
            new[n] = x
        mx.eval(list(new.values()))
        ctx.set_adapter(tree_unflatten(list(new.items())), {"tensor_sha256": a["tensor"]["sha256"], "scale": a["scale"],
                                                              "adapter_sha256": delta_digest(list(new.items()))})


WEIGHT_OPS = [
    (Descriptor(name="weights.adam_steps", version=1, kind="weight_edit", level=1, acts_on=("chunk_end",), reads=("pool_examples", "example_history", "gradients", "adam_state"),
                writes=("adapter", "adam_state"), params={"k": Param("int", lo=1, hi=6, doc="extra real updates after each chunk")},
                cost={"extra_updates": 6}, reversible="remove_component", tags=("weights", "learning"),
                doc="More real training updates on the current examples after each chunk (costs k updates of training compute per chunk)."), AdamSteps()),
    (Descriptor(name="weights.direction_step", version=1, kind="weight_edit", level=1, acts_on=("chunk_end",),
                reads=("pool_examples", "gradients", "adam_state", "memory_examples", "adapter"), writes=("adapter", "adam_state"),
                params={"direction": Param("choice", choices=("adam", "grad", "proj"), doc="adam: Adam-preconditioned; grad: plain gradient; proj: gradient without its conflict with replayed earlier examples"),
                        "scope": Param("choice", choices=("early", "middle", "late", "all"), doc="which layers (thirds of 28)"),
                        "modules": Param("choice", choices=("attn", "mlp", "all")),
                        "eta": Param("float", lo=1e-5, hi=1e-2, log=True, doc="step size"),
                        "opt_state": Param("choice", choices=("keep", "advance"), doc="advance only for adam on everything")},
                constraints=("per-tensor trust region 0.1", "advance needs adam, scope all, modules all", "adam needs the adam optimizer"),
                cost={"grad_calls": 2}, reversible="remove_component", tags=("weights",),
                doc="After each chunk, one extra step along a gradient-derived direction on a chosen part of the network."), DirectionStep()),
    (Descriptor(name="weights.init_from", version=1, kind="weight_edit", level=1, acts_on=("adapter_init",), reads=("stored_tensor",), writes=("adapter",),
                params={"tensor": Param("tensor_ref", doc="an adapter stored from the generator's practice runs only"), "scale": Param("float", lo=0.0, hi=2.0, doc="scale of its B part")},
                constraints=("file under an experimenter-set artifact directory", "sha256 must match", "same adapter shapes"), cost={}, reversible="remove_component", tags=("weights",),
                doc="Start every stream from a stored adapter, i.e. a learned constant starting edit, instead of from zero."), InitFrom()),
]


@functools.lru_cache(None)
def default_registry():
    """The initial library, registered as built-in by the experimenter."""
    from ..system import BUILT
    R = OperatorRegistry(BUILT)
    for d, impl in setting_descriptors() + WEIGHT_OPS:
        R.register(d, impl, "built_in")
    return R


class ResidualStep:
    """weights.residual_step@N: the learned structured correction (gen/residual.py) applied after each chunk. Head weights are a pinned
    file (path + sha256 in the descriptor's provenance), so every version of the operator is one exact trained head."""

    def __init__(self, weights_path, sha256):
        self.path, self.sha, self._head = weights_path, sha256, None

    def head(self):
        if self._head is None:
            from ..gen.residual import ResidualHead
            if file_sha256(self.path) != self.sha:
                raise ValueError("residual head weights do not match their pinned sha256")
            import mlx.core as mx
            w = mx.load(self.path)
            h = ResidualHead(n_modules=w["emb.weight"].shape[0])
            h.load_weights(list(w.items()))
            self._head = h
        return self._head

    def validate(self, args, system):
        if system["weights"]["optimizer"] != "adam":
            raise ValueError("the residual step needs the adam optimizer (its basis uses Adam moments)")

    def chunk_end(self, ctx, a):
        import mlx.core as mx
        from mlx.utils import tree_flatten, tree_unflatten
        from ..gen.residual import tokens_of
        from ..system import BASIS, conventional_basis, numeric_snapshot
        from .runtime import delta_digest
        L = ctx.learner
        params = ctx.adapter()
        basis = conventional_basis(params, L._last_grads, L.opt, L.spec["update"], ctx.concept)
        if basis is None:
            return
        snap = numeric_snapshot(params, L._last_grads, L.opt, ctx.concept, ctx.chunk, ctx.step)
        c = self.head()(tokens_of({"sketch": snap["sketch"][None], "stats": snap["stats"][None]}, 0))
        P, new, d = dict(tree_flatten(params)), {}, []
        idx = {n: i for i, n in enumerate(snap["names"])}
        for n, p in P.items():
            mod, part = n.rsplit(".", 1)
            if not _in_scope(n, a["scope"], a["modules"]) or mod not in idx:
                new[n] = p
                continue
            cj = c[idx[mod], 0 if part == "lora_a" else 1]
            dn = a["gain"] * sum(cj[j] * basis["D"][n][j] for j in range(len(BASIS)))
            cap = TAU * (float(mx.sqrt((p * p).sum())) + 1e-3 * math.sqrt(p.size))
            size = float(mx.sqrt((dn * dn).sum()))
            if size > cap:
                dn = dn * (cap / size)
            new[n] = (p + dn).astype(p.dtype)
            d.append((n, dn))
        mx.eval(list(new.values()))
        ctx.set_adapter(tree_unflatten(list(new.items())), {"edit": "residual", "gain": a["gain"], "scope": a["scope"], "modules": a["modules"],
                                                              "delta_sha256": delta_digest(d), "head_sha256": self.sha})


def register_residual_step(registry, weights_path, version, note=""):
    """Register a trained head as weights.residual_step@version (experimenter-side, built-in status: trained by us, not by the generator)."""
    sha = file_sha256(weights_path)
    d = Descriptor(name="weights.residual_step", version=version, kind="weight_edit", level=1, acts_on=("chunk_end",),
                   reads=("gradients", "adam_state", "adapter"), writes=("adapter",),
                   params={"gain": Param("float", lo=0.0, hi=2.0, doc="scale of the learned edit (1 = as trained)"),
                           "scope": Param("choice", choices=("early", "middle", "late", "all")), "modules": Param("choice", choices=("attn", "mlp", "all"))},
                   constraints=("per-tensor trust region 0.1", "needs the adam optimizer"), cost={}, reversible="remove_component", tags=("weights",),
                   provenance={"author": "experimenter-trained", "weights_sha256": sha, "note": note},
                   doc="After each chunk, a learned edit: a state-dependent mix of the Adam step, gradient, momentum and weights, trained to "
                       "anticipate where training goes next.")
    return registry.register(d, ResidualStep(weights_path, sha), "built_in")


_ACTIVE = [None]


def use_registry(registry):
    """Experimenter-side: the registry learners resolve components through in this process (e.g. one that also holds trained operators).
    None restores the built-in library."""
    _ACTIVE[0] = registry


def active_registry():
    return _ACTIVE[0] or default_registry()
