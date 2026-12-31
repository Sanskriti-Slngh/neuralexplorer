"""Evaluator integration of the H1b additions, on the tiny random model (uses the GPU briefly: run only when no experiment is running).
  * with no reference mechanism the five measurements are unchanged and the new fields are added
  * weights-only learning ignores retrieval; retrieval and execution gains are separated
  * a reference mechanism changes the cache key and is applied; the runner's observe hook reaches the learner"""
import copy

import pytest

from mrsi import evaluate as E
from mrsi.verify.spec import BASE, METRICS


def system(**kw):
    s = copy.deepcopy(BASE); s["execution"]["max_tokens"] = 16
    for f, v in kw.items():
        s[f].update(v)
    return s


@pytest.fixture()
def ev(tiny, tmp_path, monkeypatch):
    monkeypatch.setattr(E, "N", 2)
    monkeypatch.setattr(E, "Budget", lambda **kw: __import__("mrsi.lifetime", fromlist=["x"]).Budget(chunks=2, chunk=8, updates=2, batch=8, n_iid=2, n_ood=2))
    real = E.answer
    monkeypatch.setattr(E, "answer", lambda r, p, s, st, seed, gate=None: real(r, p, {**s, "execution": {**s["execution"], "max_tokens": 16}}, st, seed, gate))
    return E.Evaluator(tiny, str(tmp_path))


def test_new_fields_and_unchanged_measurements(ev):
    a = ev(system(), "diagnosis", 0)
    assert set(METRICS) <= set(a) and {"cost_train", "cost_inference", "attribution"} <= set(a)
    assert a["cost"] == pytest.approx(a["cost_train"] + a["cost_inference"])
    assert a["attribution"]["retrieval_gain"] == 0.0 and a["attribution"]["weights_learning"] == pytest.approx(a["learning"])


def test_retrieval_is_not_counted_as_weight_learning(ev):
    b = ev(system(memory={"retrieve": 2}), "diagnosis", 1)
    assert b["attribution"]["weights_learning"] + b["attribution"]["retrieval_gain"] == pytest.approx(b["learning"])
    c = ev(system(execution={"check": "arithmetic"}), "diagnosis", 1)
    assert c["attribution"]["execution_gain"] == pytest.approx(c["performance"] - c["learning"])


def test_reference_mechanisms_are_applied_and_keyed(ev, tiny):
    base = system(memory={"replay": 0.5, "per_concept": 8})
    a = ev(base, "diagnosis", 2)
    n = tiny.counters["updates"]
    r = ev.run(base, "diagnosis", 2, {"learner": {"cond_replay": {"low": 0.25, "high": 0.75, "delta": 0.0}}})
    assert tiny.counters["updates"] > n                                         # trained separately (different cache key)
    assert any(x.get("signal") == "forgetting" for x in r["conditions"])        # observe hook reached the learner
    g = ev.run(system(memory={"retrieve": 2}), "diagnosis", 2, {"answer": {"gate": (0.5, 0.5)}})
    assert g["ref"] == {"answer": {"gate": [0.5, 0.5]}} or g["ref"] == {"answer": {"gate": (0.5, 0.5)}}
