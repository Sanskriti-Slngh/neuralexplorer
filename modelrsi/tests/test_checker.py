import random
import re

import pytest

from mrsi import tasks as T
from mrsi.checker import first_slip, generate_checked

ALL = [(f, c.kind) for f in T.FAMILIES for c in T.KINDS[f]]


@pytest.mark.parametrize("f,k", ALL)
def test_correct_solutions_are_never_touched(f, k):
    for s in range(10):
        c = T.make_concept(f, "train", s, k)
        for st in ("iid", "ood"):
            for e in T.sample_unique(c, 20, random.Random(s), st):
                assert first_slip(e.target) is None, e.target


@pytest.mark.parametrize("k", ["ops", "seq", "digits"])
def test_every_wrong_result_is_found_and_corrected(k):
    c = T.make_concept("math", "train", 1, k)
    for e in T.sample_unique(c, 20, random.Random(0)):
        for m in re.finditer(r"= (\d+)", e.target):
            bad = e.target[:m.start(1)] + str(int(m[1]) + 1) + e.target[m.end(1):]
            assert first_slip(bad) == e.target[:m.end(1)]


def test_wrong_rules_are_not_detected():
    """A wrong constant with consistent arithmetic must pass: the checker cannot know the rule."""
    for t in ("term 3: 9*6 + 1*5 + 4 = 63, 63 mod 9 = 0\nAnswer: 0", "3: max(1, 99) = 99\nAnswer: 99",
              "zib: [1, 2]\nAnswer: [1, 2]", "visit 3, waiting [1, 9]\nAnswer: [3]"):
        assert first_slip(t) is None


def test_examples():
    assert first_slip("5 mod 0 = 3") is None
    assert first_slip("6: min(12, 21) = 21\n") == "6: min(12, 21) = 12"
    assert first_slip("2*7 + 1*6 + 4 = 24, 24 mod 9 = 5") == "2*7 + 1*6 + 4 = 24, 24 mod 9 = 6"
    assert first_slip("1*7 + 5*5 + 1*1 = 32, 32 mod 8 = 0") == "1*7 + 5*5 + 1*1 = 33"


def test_loop_continues_from_the_correction_and_stops():
    class Fake:
        def __init__(self): self.calls = []
        def generate(self, ps, **kw):
            self.calls.append(list(ps))
            return ["1 + 1 = 3, 3 mod 2 = 1" if p == "P" else ", 2 mod 2 = 1" if p == "P1 + 1 = 2" else "" if p.startswith("P") else "fine" for p in ps]
    f = Fake()
    assert generate_checked(f, ["P", "Q"]) == (["1 + 1 = 2, 2 mod 2 = 0", "fine"], [2, 0])
    assert [len(c) for c in f.calls] == [2, 1, 1]
