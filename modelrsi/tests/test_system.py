"""Every setting marked as built must do something, and the default description must be exactly the H1 learner."""
import copy
import random

import mlx.core as mx
import pytest

from mrsi import tasks as T
from mrsi.learner import BASELINE, Learner
from mrsi.measure import four
from mrsi.system import BUILT, SystemLearner, SystemReasoner
from mrsi.verify.spec import BASE, SCHEMA

POOL = T.make_data(T.make_concept("algo", "train", 0, "pipe"), 0, 64, 1, 1)[0]
OLD = [T.make_data(T.make_concept("math", "train", i, "ops"), 0, 64, 1, 1)[0] for i in range(3)]


def system(**kw):
    s = copy.deepcopy(BASE)
    for f, v in kw.items():
        s[f].update(v)
    return s


def trace(L):
    """Every choice the learner makes over three old concepts and one new one, with made-up losses and gradients."""
    out, r = [], random.Random(0)
    p = {"a": mx.ones((3,))}
    for pool in OLD + [POOL]:
        L.begin_concept()
        h = [[] for _ in pool]
        for step in range(24):
            now = pool[:16 * (step // 6 + 1)]
            idx, mem = L.select_examples(now, h, 8)
            assert len(set(idx)) == len(idx) and len(idx) + len(mem) <= 8 and len({id(e) for e in mem}) == len(mem)
            w = L.compute_loss_weights([now[i] for i in idx] + mem, [h[i] for i in idx] + [[]] * len(mem))
            p, _ = L.update_weights(p, {"a": mx.array([r.gauss(1, 2), 3.0, -0.2])}, L.adapt_learning_rate(step, []))
            for i in idx:
                h[i].append((step, r.random()))
            out.append((idx, [e.prompt for e in mem], w, p["a"].tolist()))
        L.update_memory(pool, h)
    return out


@pytest.mark.parametrize("replay", [0.0, 0.25, 0.5])
def test_default_system_is_the_h1_learner(replay):
    spec = {**BASELINE, "memory": {"replay": replay, "per_concept": 64 if replay else 0}}
    s = system(memory={"replay": replay, "per_concept": 64 if replay else 0})
    assert trace(Learner(spec, 5)) == trace(SystemLearner(s, 5))


CHANGE = {"lr": 5e-4, "warmup": 8, "decay": "cosine", "optimizer": "sgd", "b1": 0.5, "clip": 100.0, "keep_optimizer": True, "replay": 0.5, "per_concept": 8,
          "replay_rule": "by_concept", "select": "hardest", "loss": "high_loss", "replay_weight": 3.0, "batch": 4, "order": "short_first"}


@pytest.mark.parametrize("family,key", [(f, k) for f in ("weights", "memory", "learning") for k in BUILT[f]])
def test_every_built_setting_changes_the_learner(family, key):
    ref = system(memory={"replay": 0.25, "per_concept": 64})
    new = copy.deepcopy(ref)
    new[family][key] = CHANGE[key]
    assert SCHEMA[family][key](CHANGE[key])
    assert trace(SystemLearner(ref, 1)) != trace(SystemLearner(new, 1))


@pytest.mark.parametrize("key,value", [("replay_rule", "hardest"), ("select", "least_used")])
def test_other_memory_rules(key, value):
    a = system(memory={"replay": 0.25, "per_concept": 64})
    b = system(memory={"replay": 0.25, "per_concept": 64, key: value})
    assert trace(SystemLearner(a, 1)) != trace(SystemLearner(b, 1))


def test_by_concept_replay_evens_out_concept_age():
    L = SystemLearner(system(memory={"replay": 0.5, "per_concept": 64, "replay_rule": "by_concept"}), 0)
    trace(L)
    assert max(L.count.values()) - min(L.count.values()) <= 1 and set(L.count) == {1, 2, 3}


def test_execution_settings():
    class Fake:
        counters = {"x": 1}
        def generate(self, prompts, max_tokens=224, **kw):
            self.seen = max_tokens
            return [" 5\nAnswer: 5" if p.endswith("= 5") else "2 + 3 = 6\nAnswer: 6" for p in prompts]
    class C:
        verify = staticmethod(lambda e, o: o.endswith("Answer: 5"))
    f, ex = Fake(), [T.Example("p", "", 5)]
    plain = SystemReasoner(f, system(execution={"max_tokens": 99}))
    assert plain.accuracy(C, ex)[0] == 0 and f.seen == 99 and plain.counters == {"x": 1}
    assert SystemReasoner(f, system(execution={"check": "arithmetic"})).accuracy(C, ex)[0] == 1


def test_four_measurements():
    g = lambda v, s: {"valid": v, "steps": s, "answer": True}  # `answer` alone must earn nothing
    c = {"before": [g(False, 0)] * 4, "after": [g(True, 1)] * 2 + [g(False, .5)] * 2, "end": [g(True, 1), g(False, 0)] + [g(False, 0)] * 2}
    last = {"before": [g(True, 1)] * 4, "after": [g(True, 1)] * 4, "end": None}
    assert four([c, last], 2) == {"learning": 0.5, "process": 0.875, "transfer": 0.0, "retention": 0.5}
