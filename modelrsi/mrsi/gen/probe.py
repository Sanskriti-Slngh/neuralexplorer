"""Functional diversity probe (docs/UNIFIED_GENERATOR_DESIGN.md §4.4): two candidates count as the same only if they BEHAVE the same, not
because their arguments look different. Behaviour of a candidate system on one fixed probe concept from the generator's practice pool:
  training behaviour   per-example losses on fixed probe problems after a SHORT run (one chunk) with the candidate's learning settings
  answering behaviour  its answers to a few fixed probe prompts with its own answering procedure
UnifiedGenerator merges a candidate into an earlier one only if the loss vectors correlate above merge_corr AND the answers are identical,
so a change that only affects answering is never merged with one that only affects training. Costs one short run per distinct training
description (cached) plus a few answers; configurable, and off unless passed to the generator."""
import json

import numpy as np

from ..evaluate import training_part
from ..lifetime import Budget, run_lifetime
from ..system import SystemLearner, answer
from ..verify.spec import digest


class ShortRunProbe:
    def __init__(self, reasoner, env, concept=("math", "train", 99_001, "ops"), seed=99_001, budget=Budget(chunks=1, chunk=16, updates=6, batch=8, n_iid=8, n_ood=8),
                 n_answers=4):
        self.R, self.env, self.concept, self.seed, self.budget, self.n_answers = reasoner, env, concept, seed, budget, n_answers
        f, sp, cs, k = concept
        c = env.make_concept(f, sp, cs, k, ())
        _, self.iid, _ = env.make_data(c, seed, budget.chunks * budget.chunk, budget.n_iid, budget.n_ood)
        self._train = {}

    def __call__(self, cand, base):
        key = digest(training_part(cand))
        if key not in self._train:
            L = SystemLearner(cand, self.seed)
            run_lifetime(self.R, L, [self.concept], self.seed, self.budget, retention=False, log=lambda *_: None, env=self.env, scoring=False)
            per, _ = self.R.grads(self.iid, [1.0] * len(self.iid))
            self._train[key] = (np.array(per, np.float64), self.R.adapter())
        per, adapter = self._train[key]
        self.R.set_adapter(adapter)
        outs = answer(self.R, [e.prompt for e in self.iid[:self.n_answers]], cand, (), seed=self.seed)
        return {"losses": per, "answers": json.dumps(outs)}


class CostedProbe:
    """ShortRunProbe as a scored, CHARGED measurement for improve_budget: score = mean drop in probe losses against the current system
    (higher is better); cost in the evaluator's units from the reasoner's token counters (training and answering)."""

    def __init__(self, probe):
        self.p = probe
        self._base = {}

    def __call__(self, cand, base):
        from ..evaluate import MS_GEN, MS_TRAIN
        from ..verify.spec import digest
        R = self.p.R
        before = dict(R.counters)
        k = digest(base)
        if k not in self._base:
            self._base[k] = self.p(base, base)
        b, c = self._base[k], self.p(cand, base)
        cost = (MS_TRAIN * (R.counters["train_tokens"] - before["train_tokens"]) + MS_GEN * (R.counters["gen_tokens"] - before["gen_tokens"])) / 1000
        return {"score": float(np.mean(b["losses"]) - np.mean(c["losses"])), "cost": cost, "same_answers": b["answers"] == c["answers"]}
