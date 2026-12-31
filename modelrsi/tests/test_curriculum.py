"""Longer examples on request: transfer tests stay out of reach, stay the same, and ask the right question."""
import copy
import random

import pytest

from mrsi import curriculum as Q
from mrsi import evaluate as E
from mrsi import tasks2 as T
from mrsi.verify.spec import BASE

JOBS = [(f, c.kind) for f in T.FAMILIES for c in T.KINDS[f]]
data = lambda f, k, share, when="spread", s=1003: Q.Env({"harder": share, "harder_when": when}).make_data(T.make_concept(f, "train", s, k), s, 64, 16, 16)
steps = lambda k, e: len(e.answer) if k == "kit" else len(e.target.split("\n")) - 1


@pytest.mark.parametrize("f,k", JOBS)
def test_requests_change_training_only_and_never_reach_the_tests(f, k):
    plain, *tests = data(f, k, 0.0)
    assert plain == T.make_data(T.make_concept(f, "train", 1003, k), 1003, 64, 16, 16)[0]
    for share, when in ((.25, "spread"), (.5, "late")):
        tr, *t = data(f, k, share, when)
        new = [i for i, (a, b) in enumerate(zip(tr, plain)) if a.prompt != b.prompt]
        assert t == tests and len(tr) == 64 and len(new) == 64 * share
        assert (min(new) >= 64 * (1 - share)) == (when == "late")
        assert not {e.prompt for e in tr} & {e.prompt for e in t[0] + t[1]}
        far = [e for e in t[1] if e.structure == "long"]
        assert max(steps(k, e) for e in tr) < min(steps(k, e) for e in far)
    c = T.make_concept(f, "train", 1003, k)
    assert all(c.grade(e, e.target)["valid"] for e in tr + tests[0] + tests[1])


def test_the_question_states_the_length_that_is_expected():
    for s in range(1000, 1010):
        c = T.make_concept("math", "train", s, "digits")
        tr, a, b = Q.Env({"harder": .5, "harder_when": "spread"}).make_data(c, s, 64, 16, 16)
        assert all(e.prompt.count(c.names[0] + "(") == steps("digits", e) for e in tr + a + b)
        c = T.make_concept("math", "train", s, "ops")
        tr, a, b = Q.Env({"harder": .5, "harder_when": "spread"}).make_data(c, s, 64, 16, 16)
        assert all(sum(e.prompt.count(f" {w} ") for w in c.names) == steps("ops", e) for e in tr + a + b)


def test_plain_v2_refuses_longer_examples(tiny, tmp_path):
    s = copy.deepcopy(BASE)
    s["learning"]["harder"] = .5
    with pytest.raises(ValueError, match="spoil"):
        E.Evaluator(tiny, str(tmp_path)).run(s, "diagnosis", 0)


def test_pilot_evaluator_charges_longer_examples(tiny, tmp_path, monkeypatch):
    monkeypatch.setattr(E, "N", 2)
    monkeypatch.setattr(E, "Budget", lambda **kw: __import__("mrsi.lifetime", fromlist=["x"]).Budget(chunks=2, chunk=8, updates=2, batch=8, n_iid=2, n_ood=2))
    real = E.answer
    monkeypatch.setattr(E, "answer", lambda r, p, s, st, seed: real(r, p, {**s, "execution": {**s["execution"], "max_tokens": 16}}, st, seed))
    ev, s = E.Evaluator(tiny, str(tmp_path), pilot=True), copy.deepcopy(BASE)
    a = ev.run(s, "diagnosis", 0)
    s["learning"]["harder"] = .5
    b = ev.run(s, "diagnosis", 0)
    assert b["tests"] == a["tests"] and b["losses"] != a["losses"]
    tokens = lambda: [__import__("json").load(open(p))["train_tokens"] for p in sorted(tmp_path.glob("adapters/*/done.json"), key=lambda p: p.stat().st_ctime)]
    assert len(tokens()) == 2 and max(tokens()) > min(tokens())


def test_graph_tests_are_determined_by_the_examples_and_a_real_case_is_repaired():
    changed = 0
    for s in (*range(1000, 1004), *range(10_000, 10_016)):
        c = T.make_concept("algo", "train", s, "graph")
        tr, iid, ood = T.make_data(c, s, 64, 24, 24)
        rules = Q.explaining(c, tr)
        assert c.rule in rules
        plain, a, b = Q.Env({"harder": 0.0, "harder_when": "spread"}).make_data(c, s, 64, 24, 24)
        assert plain == tr and len({e.check["key"] for e in tr + a + b}) == 64 + 48
        assert all(Q.determined(c, rules, e) for e in a + b)
        changed += a != iid
    assert changed >= 1
