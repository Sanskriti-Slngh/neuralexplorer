"""Environment v2. The full contamination audit is scripts/env2_audit.py; these are quick guards."""
import random

import pytest

from mrsi import tasks2 as T

ALL = [(f, c.kind) for f in T.FAMILIES for c in T.KINDS[f]]


@pytest.mark.parametrize("family,kind", ALL)
def test_data_is_deterministic_and_graded(family, kind):
    for s in (0, 1, 2):
        c = T.make_concept(family, "train", s, kind)
        d = T.make_data(c, 0, 64, 24, 24)
        assert d == T.make_data(T.make_concept(family, "train", s, kind), 0, 64, 24, 24) and [len(x) for x in d] == [64, 24, 24]
        assert all(c.grade(e, e.target) == {"answer": True, "valid": True, "steps": 1.0} for x in d for e in x)
        assert not {e.check["key"] for e in d[0]} & {e.check["key"] for e in d[1] + d[2]}


def test_right_answer_with_wrong_working_is_not_valid():
    c = T.make_concept("math", "train", 0, "seq")
    e = c.sample(random.Random(0), "long")
    g = c.grade(e, "\n".join(e.target.split("\n")[1:]))
    assert g == {"answer": True, "valid": False, "steps": 0.0}


def test_stream_names_are_unique_and_order_of_components_is_irrelevant():
    cs = T.make_stream("train", 0, [(f, k, i) for i, (f, k) in enumerate(ALL)])
    names = [n for c in cs for n in c.names]
    assert len(names) == len(set(names))
    r = T.make_concept("math", "selection", 0, "ops").rule
    assert T.MathOps.split_rule({**r, "ops": r["ops"][::-1]}) == "selection"
