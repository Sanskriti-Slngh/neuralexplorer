"""Runs a system description (mrsi/verify/spec.py): turns its settings into a learner and an answering procedure.
BUILT lists the settings that have working code. The registry refuses edits to anything else."""
import math
import random
import re
from collections import Counter

from .checker import first_slip, generate_checked
from .learner import BASELINE, Learner

BUILT = {
    "weights": ("train", "rank", "lr", "warmup", "decay", "optimizer", "b1", "clip", "keep_optimizer"),
    "memory": ("replay", "per_concept", "replay_rule", "select", "retrieve", "retrieve_rule"),
    "execution": ("check", "max_fixes", "max_tokens", "samples", "retries"),
    "learning": ("loss", "replay_weight", "batch", "order"),
    "generator": ("diagnose", "explore", "candidates", "history", "temperature", "notes"),  # used by mrsi/generator.py
}


class SystemLearner(Learner):
    """The H1 learner with every built setting. With the default description it makes exactly the same choices."""

    def __init__(self, system, seed=0, total_updates=24):
        w, m = system["weights"], system["memory"]
        super().__init__({**BASELINE, "update": {**BASELINE["update"], "b1": w["b1"], "clip": w["clip"]}, "lr": {"base": w["lr"], "warmup": w["warmup"]},
                          "memory": {"replay": m["replay"], "per_concept": m["per_concept"]}}, seed)
        self.s, self.total, self.info, self.n_concepts = system, total_updates, {}, 0
        self.opt = None
        self.count, self._n_new = {}, 0  # replays per concept; new examples in the current batch
        self.components, self.numeric, self._last_grads = None, [], None
        self.hindsight, self._basis = [], None     # Step 5: what the next chunk of real training did, in a basis of conventional directions
        if system.get("components"):     # operator instances at runtime hooks (mrsi/ops); none: exactly the behaviour as before
            from .ops.builtin import active_registry
            from .ops.runtime import Components
            self.components = Components(system, active_registry())

    # ---- runtime hooks for components (mrsi/ops/runtime.py); called by lifetime.py
    def _run(self, hook, reasoner, **kw):
        from .ops.runtime import Ctx
        for d, impl, a in self.components.at(hook) if self.components else ():
            getattr(impl, hook)(Ctx(d, reasoner, self, log=self.components.log, **kw), a)

    def adapter_init(self, reasoner):
        self._run("adapter_init", reasoner)

    def chunk_end(self, reasoner, pool, history, concept, chunk, step, one_update):
        self._run("chunk_end", reasoner, update=one_update, pool=pool, history=history, concept=concept, chunk=chunk, step=step)
        params = reasoner.adapter()
        self.numeric.append(numeric_snapshot(params, self._last_grads, self.opt, concept, chunk, step))
        if self._basis is not None and self._basis["concept"] == concept:
            self.hindsight.append(hindsight_coefficients(self._basis, params, concept, chunk))
        self._basis = conventional_basis(params, self._last_grads, self.opt, self.spec["update"], concept)

    def begin_concept(self):
        if not self.s["weights"]["keep_optimizer"]:
            super().begin_concept()
        self.n_concepts += 1

    # ---- memory
    def _replay(self, n):
        rule = self.s["memory"]["replay_rule"]
        if rule == "uniform" or not n:
            return self.rng.sample(self.memory, n)
        last = {id(e): self.info[id(e)] for e in self.memory}
        if rule == "hardest":  # highest loss when last trained on; ties at random
            return sorted(self.memory, key=lambda e: (-last[id(e)]["loss"], self.rng.random()))[:n]
        out = []  # by_concept: always the concept replayed least so far, so old and new concepts end up level
        while len(out) < n:
            left = [e for e in self.memory if not any(e is o for o in out)]
            c = min({last[id(e)]["concept"] for e in left}, key=lambda c: (self.count.get(c, 0), c))
            out.append(self.rng.choice([e for e in left if last[id(e)]["concept"] == c]))
            self.count[c] = self.count.get(c, 0) + 1
        return out

    def select_examples(self, pool, history, k):
        m, L = self.s["memory"], self.s["learning"]
        k = min(k, L["batch"])
        if m["replay_rule"] == "uniform" and m["select"] == "random" and L["order"] == "arrival":
            idx, mem = super().select_examples(pool, history, k)
        else:
            n = min(len(self.memory), round(k * m["replay"]))
            new = [i for i in range(len(pool)) if not history[i]]
            self.rng.shuffle(new)
            if L["order"] == "short_first":
                new.sort(key=lambda i: len(pool[i].target))
            idx = new[:k - n]
            rest = [i for i in range(len(pool)) if i not in set(idx)]
            self.rng.shuffle(rest)
            if m["select"] == "hardest":
                rest.sort(key=lambda i: -history[i][-1][1] if history[i] else -math.inf)
            elif m["select"] == "least_used":
                rest.sort(key=lambda i: len(history[i]))
            idx, mem = idx + rest[:k - n - len(idx)], self._replay(n)
        self._n_new = len(idx)
        return idx, mem

    def update_memory(self, pool, history):
        before = len(self.memory)
        super().update_memory(pool, history)
        at = {id(e): i for i, e in enumerate(pool)}
        for e in self.memory[before:]:
            h = history[at[id(e)]]
            self.info[id(e)] = {"concept": self.n_concepts, "loss": h[-1][1] if h else math.inf}

    # ---- learning procedure
    def compute_loss_weights(self, examples, histories):
        w = [1.0] * len(examples)
        if self.s["learning"]["loss"] == "high_loss":  # examples that were hard last time count up to twice as much
            seen = [h[-1][1] for h in histories if h]
            top = max(seen, default=0)
            w = [1.0 + (h[-1][1] / top if h and top > 0 else 0.0) for h in histories]
        r = self.s["learning"]["replay_weight"]
        return [x * (r if i >= self._n_new else 1.0) for i, x in enumerate(w)]

    # ---- weights
    def adapt_learning_rate(self, step, losses):
        lr, w = super().adapt_learning_rate(step, losses), self.s["weights"]
        if w["decay"] == "none" or step < w["warmup"]:
            return lr
        f = (step - w["warmup"]) / max(1, self.total - w["warmup"])
        return lr * (1 - f if w["decay"] == "linear" else 0.5 * (1 + math.cos(math.pi * f)))

    def update_weights(self, params, grads, lr):
        self._last_grads = grads              # observation only (numeric state for the generator); changes nothing
        if not self.s["weights"]["train"]:
            return params, 0.0
        if self.s["weights"]["optimizer"] == "adam":
            return super().update_weights(params, grads, lr)
        import mlx.core as mx
        from mlx.utils import tree_flatten, tree_map
        norm = mx.sqrt(sum((g.astype(mx.float32) ** 2).sum() for _, g in tree_flatten(grads)))
        c = mx.minimum(1.0, self.s["weights"]["clip"] / (norm + 1e-6))
        self.opt = self.opt or {"t": 0, "m": tree_map(mx.zeros_like, params)}
        self.opt["m"] = tree_map(lambda m, g: self.s["weights"]["b1"] * m + g * c, self.opt["m"], grads)
        new = tree_map(lambda p, m: p - lr * m, params, self.opt["m"])
        mx.eval(new, self.opt["m"], norm)
        return new, norm.item()


_PROJ = {}


def _proj(n):
    """Fixed random projection R in R^{n x 8} (numpy, seeded by n): sketches never touch the model's random state."""
    if n not in _PROJ:
        import numpy as np
        _PROJ[n] = (np.random.default_rng(n).standard_normal((n, 8)) / np.sqrt(n)).astype(np.float32)
    return _PROJ[n]


def numeric_snapshot(params, grads, opt, concept, chunk, step):
    """Numeric state of the learner after a chunk, per LoRA module: 8x8 sketches of the A and B gradients (R^T G_A, G_B R; 7SF-style),
    and statistics [|G_A|, |G_B|, |A|, |B|, |m|, mean v]. -> {"concept","chunk","step","names","sketch" [n,2,64],"stats" [n,6]} (numpy)"""
    import numpy as np
    from mlx.utils import tree_flatten
    P, G = dict(tree_flatten(params)), dict(tree_flatten(grads)) if grads is not None else {}
    M = dict(tree_flatten(opt["m"])) if opt and "m" in opt else {}
    V = dict(tree_flatten(opt["v"])) if opt and "v" in opt else {}
    f = lambda x: np.asarray(x, dtype=np.float32)
    nrm = lambda x: float(np.sqrt((f(x) ** 2).sum())) if x is not None else 0.0
    names = sorted({k.rsplit(".", 1)[0] for k in P if k.endswith("lora_a")})
    sk, st = np.zeros((len(names), 2, 64), np.float32), np.zeros((len(names), 6), np.float32)
    for i, n in enumerate(names):
        a, b = n + ".lora_a", n + ".lora_b"
        if a in G:
            ga, gb = f(G[a]), f(G[b])                      # ga: (d_in, r), gb: (r, d_out)
            sk[i, 0] = (_proj(ga.shape[0]).T @ ga).reshape(-1)[:64]
            sk[i, 1] = (gb @ _proj(gb.shape[1])).reshape(-1)[:64]
        st[i] = [nrm(G.get(a)), nrm(G.get(b)), nrm(P[a]), nrm(P[b]), nrm(M.get(a)) + nrm(M.get(b)),
                 float(f(V[a]).mean() + f(V[b]).mean()) / 2 if a in V else 0.0]
    return {"concept": concept, "chunk": chunk, "step": step, "names": names, "sketch": sk, "stats": st}


BASIS = ("adam", "grad", "momentum", "param")


def conventional_basis(params, grads, opt, u, concept):
    """Per adapter tensor, the conventional update directions available at a chunk end (Step 5): Adam step direction, last gradient,
    momentum, the parameter itself. Kept in memory until the next chunk end. Observation only."""
    import mlx.core as mx
    from mlx.utils import tree_flatten
    if grads is None or not opt or "v" not in opt:
        return None
    P, G, M, V, t = dict(tree_flatten(params)), dict(tree_flatten(grads)), dict(tree_flatten(opt["m"])), dict(tree_flatten(opt["v"])), opt["t"]
    D = {n: [(M[n] / (1 - u["b1"] ** t)) / (mx.sqrt(V[n] / (1 - u["b2"] ** t)) + u["eps"]), G[n], M[n], P[n]] for n in P}
    return {"concept": concept, "start": P, "D": D}


def hindsight_coefficients(basis, params, concept, chunk):
    """Least-squares coefficients c (per tensor) with  params_now - params_then ~= sum_j c_j D_j  over the conventional basis, and the
    share of the change they explain (R^2). -> {"coef" [n_mod, 2, 4], "r2" [n_mod, 2], ...}: the imitation target for weights.residual_step."""
    import mlx.core as mx
    import numpy as np
    from mlx.utils import tree_flatten
    P = dict(tree_flatten(params))
    names = sorted({k.rsplit(".", 1)[0] for k in P if k.endswith("lora_a")})
    coef, r2 = np.zeros((len(names), 2, len(BASIS)), np.float32), np.zeros((len(names), 2), np.float32)
    gram, bvec, dsq = np.zeros((len(names), 2, len(BASIS), len(BASIS)), np.float32), np.zeros((len(names), 2, len(BASIS)), np.float32), np.zeros((len(names), 2), np.float32)
    for i, n in enumerate(names):
        for j, part in enumerate(("lora_a", "lora_b")):
            k = f"{n}.{part}"
            d = (P[k] - basis["start"][k]).astype(mx.float32).reshape(-1)
            B = mx.stack([x.astype(mx.float32).reshape(-1) for x in basis["D"][k]])
            Gm = np.array(B @ B.T, np.float64); b = np.array(B @ d, np.float64); dd = float((d * d).sum())
            gram[i, j], bvec[i, j], dsq[i, j] = Gm, b, dd      # exact delta-space loss for any coefficients c: (dd - 2 c.b + c G c) / dd
            if dd == 0:
                continue
            c = np.linalg.solve(Gm + 1e-8 * (np.trace(Gm) / len(b) + 1e-12) * np.eye(len(b)), b)
            coef[i, j], r2[i, j] = c, 1 - max(0.0, dd - 2 * c @ b + c @ Gm @ c) / dd
    return {"concept": concept, "chunk": chunk, "names": names, "coef": coef, "r2": r2, "gram": gram, "b": bvec, "dd": dsq, "basis": BASIS}


def limit_rank(reasoner, rank):
    """Use only the first `rank` LoRA directions. With A's other columns at zero, their gradients stay exactly zero."""
    import mlx.core as mx
    from mlx.utils import tree_flatten, tree_unflatten
    cut = lambda k, v: v * (mx.arange(v.shape[1]) < rank) if k.endswith("lora_a") else v
    reasoner.set_adapter(tree_unflatten([(k, cut(k, v)) for k, v in tree_flatten(reasoner.adapter())]))


class RankLimited:
    """Reasoner whose fresh adapters have the described rank."""

    def __init__(self, reasoner, rank):
        self._r, self._rank = reasoner, rank

    def __getattr__(self, name):
        return getattr(self._r, name)

    def reset(self, seed):
        self._r.reset(seed)
        if self._rank < 8:
            limit_rank(self._r, self._rank)


# ------------------------------------------------------------------ answering
WORD = re.compile(r"\w+")


def retrieve(prompt, store, k, rule, rng, gate=None):
    """k worked examples the learner has already seen. similar: rarest shared words count most; the best match comes last.
    gate (out-of-menu reference mechanism, mrsi/reference.py; None = the menu's behaviour, unchanged): (rel, max_frac). Retrieve only
    if the query shares a DISTINCTIVE word (one in at most max_frac of the stored examples) with some example, and then only examples
    scoring at least rel x the best score. Otherwise nothing is retrieved and the prompt is left as it is."""
    if rule == "random":
        return rng.sample(store, min(k, len(store)))
    bags = [set(WORD.findall(e.prompt)) for e in store]
    df = Counter(w for b in bags for w in b)
    q = set(WORD.findall(prompt))
    score = [sum(1 / df[w] for w in q & b) / math.sqrt(1 + len(b)) for b in bags]
    top = sorted(sorted(range(len(store)), key=lambda i: (-score[i], i))[:k], reverse=True, key=lambda i: (-score[i], i))
    if gate is not None:
        rel, max_frac = gate
        distinctive = {w for w in q if df[w] <= max_frac * len(store)}
        if not any(distinctive & b for b in bags):
            return []
        best = max(score)
        top = [i for i in top if score[i] >= rel * best and distinctive & bags[i]]
    return [store[i] for i in top]


def final(text):
    """What voting compares: the final answer, or the whole program."""
    return text.rsplit("Answer:", 1)[1].strip().split("\n")[0].strip() if "Answer:" in text else text.split("###")[0].strip()


def looks_broken(text):
    """Signs of failure the system can see for itself: no answer, or arithmetic that is false."""
    return ("Answer:" not in text and "return" not in text) or first_slip(text) is not None


def answer(reasoner, prompts, system, store=(), seed=0, gate=None, placebo=False):
    """Answers the way the system description says. `store`: worked examples the learner has seen and may look up.
    gate: gated retrieval (out-of-menu reference, see retrieve); None leaves the behaviour exactly as before."""
    x, m, rng = system["execution"], system["memory"], random.Random(f"answer/{seed}")
    shown = list(prompts)
    if m["retrieve"] and store:
        def shown_for(p):
            got = retrieve(p, list(store), m["retrieve"], m["retrieve_rule"], rng, gate)
            targets = [e.target for e in got]
            if placebo:   # reference placebo: the retrieved problems, each shown with the solution of a DIFFERENT stored problem
                r_, pool_ = random.Random(f"placebo/{seed}/{p}"), [s.target for s in store]
                targets = [r_.choice([t for t in pool_ if t != tt] or [tt]) for tt in targets]
            return "".join(f"{e.prompt}{t}\n\n" for e, t in zip(got, targets)) + p
        shown = [shown_for(p) for p in prompts]
    kw = {"max_tokens": x["max_tokens"], "batch": 12 if shown != list(prompts) else 48}

    def go(ps, **more):
        out = generate_checked(reasoner, ps, x["max_fixes"], **kw, **more)[0] if x["check"] == "arithmetic" else reasoner.generate(ps, **kw, **more)
        return [o.split("### Problem")[0] for o in out] if shown != list(prompts) else out
    outs = go(shown)
    for t in range(x["retries"]):
        bad = [i for i, o in enumerate(outs) if looks_broken(o)]
        if not bad:
            break
        for i, o in zip(bad, go([shown[i] for i in bad], temperature=0.7, seed=100 + t)):
            if not looks_broken(o):
                outs[i] = o
    if x["samples"] > 1:
        votes = [[o] for o in outs]
        for t in range(x["samples"] - 1):
            for v, o in zip(votes, go(shown, temperature=0.7, seed=1000 + t)):
                v.append(o)
        for i, v in enumerate(votes):  # most common answer; ties go to the earliest
            c = Counter(map(final, v))
            outs[i] = next(o for o in v if c[final(o)] == max(c.values()))
    return outs
