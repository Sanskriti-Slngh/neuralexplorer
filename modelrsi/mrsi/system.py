"""Runs a system description (mrsi/verify/spec.py): turns its settings into a learner and an answering procedure.
BUILT lists the settings that have working code. The registry refuses edits to anything else."""
import math

from .checker import generate_checked
from .learner import BASELINE, Learner

BUILT = {
    "weights": ("lr", "warmup", "decay", "optimizer", "b1", "clip", "keep_optimizer"),
    "memory": ("replay", "per_concept", "replay_rule", "select"),
    "execution": ("check", "max_fixes", "max_tokens"),
    "learning": ("loss", "replay_weight", "batch", "order"),
    "generator": (),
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


class SystemReasoner:
    """A reasoner that answers the way the system description says. Everything else is passed through."""

    def __init__(self, reasoner, system):
        self._r, self._x = reasoner, system["execution"]

    def __getattr__(self, name):
        return getattr(self._r, name)

    def accuracy(self, concept, examples, prefix="", max_tokens=None):
        n, prompts = max_tokens or self._x["max_tokens"], [prefix + e.prompt for e in examples]
        if self._x["check"] == "arithmetic":
            outs, _ = generate_checked(self._r, prompts, self._x["max_fixes"], max_tokens=n)
        else:
            outs = self._r.generate(prompts, n)
        ok = [bool(concept.verify(e, o)) for e, o in zip(examples, outs)]
        return sum(ok) / len(ok), ok, outs
