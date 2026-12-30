"""The learning mechanism: the object that later tasks modify.

Five hooks fully determine how the reasoner learns. The runner owns everything else
(data arrival, update and token budgets, evaluation), so a modified learner cannot buy
itself more compute or see evaluation instances."""
import random

import mlx.core as mx
from mlx.utils import tree_flatten, tree_map

BASELINE = {
    "select": {"rule": "random"},                              # which examples to train on
    "loss": {"rule": "uniform"},                               # per-example weights
    "update": {"b1": 0.9, "b2": 0.99, "eps": 1e-8, "clip": 1.0},  # Adam
    "lr": {"base": 1e-3, "warmup": 4},
    "memory": {"replay": 0.0, "per_concept": 0},               # carry-over between concepts
}


class Learner:
    def __init__(self, spec=BASELINE, seed=0):
        self.spec, self.rng = spec, random.Random(f"learner/{seed}")
        self.memory = []

    def begin_concept(self):
        self.opt = None

    def select_examples(self, pool, history, k):
        """Indices into `pool`. history[i] = list of (update, loss) pairs seen for example i."""
        n_mem = min(len(self.memory), round(k * self.spec["memory"]["replay"]))
        fresh = [i for i in range(len(pool)) if not history[i]]
        self.rng.shuffle(fresh)
        idx = fresh[:k - n_mem]
        rest = [i for i in range(len(pool)) if i not in set(idx)]
        idx += self.rng.sample(rest, min(len(rest), k - n_mem - len(idx)))
        return idx, self.rng.sample(self.memory, n_mem)

    def compute_loss_weights(self, examples, histories):
        return [1.0] * len(examples)

    def adapt_learning_rate(self, step, losses):
        s = self.spec["lr"]
        return s["base"] * min(1.0, (step + 1) / s["warmup"])

    def update_weights(self, params, grads, lr):
        u = self.spec["update"]
        if self.opt is None:
            zeros = tree_map(mx.zeros_like, params)
            self.opt = {"t": 0, "m": zeros, "v": zeros}
        o = self.opt
        o["t"] += 1
        norm = mx.sqrt(sum((g.astype(mx.float32) ** 2).sum() for _, g in tree_flatten(grads)))
        c = mx.minimum(1.0, u["clip"] / (norm + 1e-6))
        grads = tree_map(lambda g: g * c, grads)
        o["m"] = tree_map(lambda m, g: u["b1"] * m + (1 - u["b1"]) * g, o["m"], grads)
        o["v"] = tree_map(lambda v, g: u["b2"] * v + (1 - u["b2"]) * g * g, o["v"], grads)
        a, b = 1 - u["b1"] ** o["t"], 1 - u["b2"] ** o["t"]
        new = tree_map(lambda p, m, v: p - lr * (m / a) / (mx.sqrt(v / b) + u["eps"]), params, o["m"], o["v"])
        mx.eval(new, o["m"], o["v"], norm)
        return new, norm.item()

    def update_memory(self, pool, history):
        n = self.spec["memory"]["per_concept"]
        self.memory += self.rng.sample(pool, min(n, len(pool)))
