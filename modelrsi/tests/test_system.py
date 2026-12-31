"""Every setting marked as built must do something, and the default description must be exactly the H1 learner."""
import copy
import random

import mlx.core as mx
import pytest

from mrsi import tasks as T
from mrsi.learner import BASELINE, Learner
from mrsi.measure import measure
from mrsi.system import BUILT, SystemLearner, answer, final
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


CHANGE = {"train": False, "lr": 5e-4, "warmup": 8, "decay": "cosine", "optimizer": "sgd", "b1": 0.5, "clip": 100.0, "keep_optimizer": True, "replay": 0.5, "per_concept": 8,
          "replay_rule": "by_concept", "select": "hardest", "loss": "high_loss", "replay_weight": 3.0, "batch": 4, "order": "short_first"}


@pytest.mark.parametrize("family,key", [(f, k) for f in ("weights", "memory", "learning") for k in BUILT[f] if k in CHANGE])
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


class Fake:
    """Greedy answers are wrong. Sampled answers differ by seed."""
    def __init__(self):
        self.calls = []

    def generate(self, prompts, max_tokens=224, batch=48, temperature=0.0, seed=0):
        self.calls.append((list(prompts), max_tokens, temperature))
        if temperature:
            return ["2 + 3 = 5\nAnswer: 5"] * len(prompts)
        return [" 5\nAnswer: 5" if p.endswith("= 5") else "2 + 3 = 6\nAnswer: 6" for p in prompts]


@pytest.mark.parametrize("ex,want,calls", [({}, "6", 1), ({"max_tokens": 99}, "6", 1), ({"check": "arithmetic"}, "5", 2), ({"retries": 2}, "5", 2), ({"samples": 3}, "5", 3)])
def test_execution_settings(ex, want, calls):
    f = Fake()
    assert final(answer(f, ["p"], system(execution=ex))[0]) == want and len(f.calls) == calls
    assert f.calls[0][1] == ex.get("max_tokens", 224)


def test_retrieval_shows_only_the_store_and_the_most_similar_last():
    f, store = Fake(), OLD[0][:20] + POOL[:20]
    answer(f, [POOL[30].prompt], system(memory={"retrieve": 3}), store)
    shown = f.calls[0][0][0]
    assert shown.endswith(POOL[30].prompt) and shown.count("### Problem") == 4
    assert sum(e.prompt in shown for e in POOL[:20]) == 3 and not any(e.prompt in shown for e in OLD[0])
    answer(f, ["p"], system(memory={"retrieve": 3}), [])
    assert f.calls[-1][0] == ["p"]


def test_five_measurements():
    g = lambda v, s=0: {"valid": v, "steps": s, "answer": True}  # `answer` alone must earn nothing
    N, Y = g(False), g(True, 1)
    a = {"before": [N] * 4, "after": [Y, Y, Y, N], "plain_after": [Y, N, N, N], "end": [Y, N]}
    b = {"before": [N] * 4, "after": [Y] * 4, "plain_after": [Y] * 4, "end": None}
    avg, each = measure([a, b], 2)
    assert avg == {"learning": 0.75, "performance": 1.0, "process": 0.875, "transfer": 0.75, "retention": 0.5}
    assert each[0]["change since learned"] == -0.5 and each[1]["retention"] is None


def test_getting_worse_is_never_hidden():
    """One concept gains, one loses as much: the average is zero, not +0.5, and the loss is visible."""
    N, Y = {"valid": False, "steps": 0, "answer": False}, {"valid": True, "steps": 1, "answer": True}
    up = {"before": [N] * 4, "after": [Y] * 4, "plain_after": [Y] * 4, "end": [Y, Y]}
    down = {"before": [Y] * 4, "after": [N] * 4, "plain_after": [N] * 4, "end": None}
    avg, each = measure([up, down], 2)
    assert avg["learning"] == avg["performance"] == avg["transfer"] == 0 and [c["learning"] for c in each] == [1, -1]
    assert measure([down], 2)[0]["learning"] == -1
