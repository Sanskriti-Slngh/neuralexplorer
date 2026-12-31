"""The evaluator on a tiny random model: caching, pairing, separation of learning from execution, pool separation."""
import copy
import os

import pytest
from mlx.utils import tree_flatten

from mrsi import evaluate as E
from mrsi.system import RankLimited
from mrsi.verify.spec import BASE, METRICS


def system(**kw):
    s = copy.deepcopy(BASE)
    s["execution"]["max_tokens"] = 16
    for f, v in kw.items():
        s[f].update(v)
    return s


@pytest.fixture()
def ev(tiny, tmp_path, monkeypatch):
    monkeypatch.setattr(E, "N", 2)
    monkeypatch.setattr(E, "Budget", lambda **kw: __import__("mrsi.lifetime", fromlist=["x"]).Budget(chunks=2, chunk=8, updates=2, batch=8, n_iid=2, n_ood=2))
    real = E.answer
    monkeypatch.setattr(E, "answer", lambda r, p, s, st, seed, **kw: real(r, p, {**s, "execution": {**s["execution"], "max_tokens": 16}}, st, seed, **kw))
    return E.Evaluator(tiny, str(tmp_path))


def test_results_are_cached_and_reproducible(ev, tiny):
    a = ev(system(), "diagnosis", 0)
    assert set(METRICS) <= set(a) and all(-1 <= a[k] <= 1 for k in METRICS) and len(a['by_concept']) == 3 and a["cost"] > 0
    n = tiny.counters["updates"]
    assert ev(system(), "diagnosis", 0) == a and tiny.counters["updates"] == n
    for f in os.listdir(ev.dir):
        if f.endswith(".json"):
            os.remove(f"{ev.dir}/{f}")
    assert ev(system(), "diagnosis", 0) == a and tiny.counters["updates"] == n  # rescored from saved adapters


def test_execution_changes_reuse_training_and_cannot_count_as_learning(ev, tiny):
    a = ev(system(), "diagnosis", 1)
    n = tiny.counters["updates"]
    b = ev(system(execution={"check": "arithmetic"}), "diagnosis", 1)
    c = ev(system(memory={"retrieve": 2}), "diagnosis", 1)
    assert tiny.counters["updates"] == n and b["learning"] == a["learning"] and c["behaviour"] != a["behaviour"]
    ev(system(memory={"replay": 0.5, "per_concept": 8}), "diagnosis", 1)
    assert tiny.counters["updates"] > n


def test_pools_and_units_never_share_a_concept():
    seen = [c for p in E.POOLS for u in range(300) for c in E.concepts_for(p, u)]
    assert len(seen) == len({(f, sp, s) for f, sp, s, _ in seen}) == 300 * 3 * len(E.POOLS)
    ks = [k for u in range(9) for *_, k in E.concepts_for("screen", u)]
    assert all(ks.count(k) == 3 for k in ("ops", "seq", "digits", "pipe", "graph", "dp"))
    assert not any(sp == "evaluation" for _, sp, _, _ in seen)


def test_low_rank_stays_low_through_training(tiny):
    from mrsi import tasks as T
    from mrsi.learner import Learner
    r, L = RankLimited(tiny, 2), Learner()
    r.reset(0)
    L.begin_concept()
    ex = T.make_data(T.make_concept("algo", "train", 0), 0, 4, 2, 2)[0]
    for _ in range(3):
        _, g = r.grads(ex, [1.0] * 4)
        r.set_adapter(L.update_weights(r.adapter(), g, 1e-2)[0])
    for k, v in tree_flatten(r.adapter()):
        live = v[:, :2] if k.endswith("lora_a") else v[:2]
        assert abs(v).sum().item() == pytest.approx(abs(live).sum().item()) and abs(live).sum().item() > 0
