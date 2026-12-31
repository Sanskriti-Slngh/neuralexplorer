"""Out-of-menu reference mechanisms (H1b headroom, docs/H1B_HEADROOM_PLAN.md). Hand-designed CONDITIONAL learning and answering
procedures that the generator's current interface (mrsi/generator.py MENU, mrsi/verify/spec.py SETTINGS) cannot express. They are
NOT settings: they are passed to the evaluator as a separate `ref` argument, so no system description, hash or generator menu changes.

They use only signals the learner can see (its own losses, its stored examples, the prompt text), never a hidden rule or test.

  gate          (rel, max_frac)   retrieve worked examples only when the query shares a distinctive word with them (see system.retrieve)
  cond_replay   {low, high, delta}  replay share switches from `low` to `high` when replayed examples' loss has risen by more than delta
                                    since they were last trained on (a forgetting signal; needs the runner's observe hook)
  curriculum    {plateau}          short new examples first; once the batch loss stops falling (< plateau relative drop), hardest first
  lr_plateau    {factor, plateau}  multiply the learning rate by `factor` whenever the batch loss stops falling
"""
from __future__ import annotations

import copy
import math
import statistics as st

from .system import SystemLearner

REFERENCES = {
    "gated_retrieval": {"answer": {"gate": (0.5, 0.5)}},
    "conditional_replay": {"learner": {"cond_replay": {"low": 0.25, "high": 0.75, "delta": 0.1}}},
    "loss_curriculum": {"learner": {"curriculum": {"plateau": 0.02}}},
    "lr_on_plateau": {"learner": {"lr_plateau": {"factor": 0.5, "plateau": 0.02}}},
    "gated_retrieval+conditional_replay": {"answer": {"gate": (0.5, 0.5)}, "learner": {"cond_replay": {"low": 0.25, "high": 0.75, "delta": 0.1}}},
}


class ReferenceLearner(SystemLearner):
    def __init__(self, system, ref, seed=0, total_updates=24):
        system = copy.deepcopy(system)
        super().__init__(system, seed, total_updates)
        self.ref = (ref or {}).get("learner", ref or {}) or {}
        self.trace = []                       # what the conditions decided, for the report
        self._lr_mult, self._phase = 1.0, "short"
        cr = self.ref.get("cond_replay")
        if cr:
            self._set_replay(cr["low"])

    # ---- signals
    def observe(self, exs, per, n_new):
        cr = self.ref.get("cond_replay")
        if cr and len(per) > n_new:
            then = [self.info.get(id(e), {}).get("loss", math.inf) for e in exs[n_new:]]
            rise = [now - t for now, t in zip(per[n_new:], then) if math.isfinite(t)]
            if rise:
                forgetting = st.mean(rise) > cr["delta"]
                self._set_replay(cr["high"] if forgetting else cr["low"])
                self.trace.append({"signal": "forgetting", "rise": round(st.mean(rise), 4), "replay": self.s["memory"]["replay"]})

    def _set_replay(self, share):
        self.s["memory"]["replay"] = share; self.spec["memory"]["replay"] = share

    # ---- conditional example order (loss-gated curriculum)
    def select_examples(self, pool, history, k):
        cu = self.ref.get("curriculum")
        if not cu:
            return super().select_examples(pool, history, k)
        self.s["learning"]["order"] = "short_first" if self._phase == "short" else "arrival"
        self.s["memory"]["select"] = "random" if self._phase == "short" else "hardest"
        return super().select_examples(pool, history, k)

    def adapt_learning_rate(self, step, losses):
        cu, lp = self.ref.get("curriculum"), self.ref.get("lr_plateau")
        stalled = len(losses) >= 4 and (st.mean(losses[-4:-2]) - st.mean(losses[-2:])) / max(1e-9, st.mean(losses[-4:-2])) < (cu or lp or {}).get("plateau", 0.0)
        if cu and stalled and self._phase == "short":
            self._phase = "hard"; self.trace.append({"signal": "loss plateau", "step": step, "phase": "hard"})
        if lp and stalled:
            self._lr_mult *= lp["factor"]; self.trace.append({"signal": "loss plateau", "step": step, "lr_mult": self._lr_mult})
        return super().adapt_learning_rate(step, losses) * self._lr_mult

    def begin_concept(self):
        super().begin_concept()
        self._phase, self._lr_mult = "short", 1.0


class ShuffledTrainEnv:
    """W-placebo: the environment with solutions (target and answer) shuffled between TRAINING problems of a concept. Tests unchanged."""

    def __init__(self, env):
        self.env = env

    def __getattr__(self, n):
        return getattr(self.env, n)

    def make_data(self, c, seed, n_train, n_iid, n_ood):
        import random as _r
        tr, iid, ood = self.env.make_data(c, seed, n_train, n_iid, n_ood)
        order = list(range(len(tr)))
        _r.Random(f"placebo/{seed}/{c.fingerprint()}").shuffle(order)
        give = {order[i]: order[(i + 1) % len(order)] for i in range(len(order))}   # a derangement: no problem keeps its own solution
        return [type(e)(e.prompt, tr[give[i]].target, tr[give[i]].answer, e.structure, e.check) for i, e in enumerate(tr)], iid, ood


def training_part(ref):
    """The parts of a reference that change training (and so the cached adapter)."""
    return {k: ref[k] for k in ("learner", "updates", "train_shuffle") if ref and k in ref} or None


def learner_for(system, ref, seed):
    return ReferenceLearner(system, ref, seed) if ref and ref.get("learner") is not None else SystemLearner(system, seed)


def ref_learner_part(ref):
    return {"learner": (ref or {}).get("learner")} if ref and ref.get("learner") else None


# Controls, not mechanisms (kept apart from REFERENCES, which must lie outside the menu). The evaluator takes either as `ref`.
CONTROLS = {
    "placebo_retrieval": {"answer": {"shuffle_targets": True}},       # retrieved worked examples with solutions shuffled among them
    "placebo_weights": {"train_shuffle": True},                      # trained on solutions shuffled between problems
    "double_updates": {"updates": 12},                               # training-compute control: 12 updates per chunk (48 per concept)
}
