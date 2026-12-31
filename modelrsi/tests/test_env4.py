"""Environment v4 (tasks4) and strict-equivalence grading. CPU only."""
import json

from mrsi import tasks3 as T3, tasks4 as T
from mrsi.equivalence import equivalent, equivalent_line, grade_equiv


def test_v4_is_v3_without_dp_with_fresh_namespaces():
    assert [c.kind for f in T.FAMILIES for c in T.KINDS[f]] == ["ops", "seq", "digits", "pipe", "graph", "kit"] and T.SMALL == ("seq", "digits", "graph")
    assert T.SPLIT_FILE == T3.SPLIT_FILE
    for f in T.FAMILIES:
        for C in T.KINDS[f]:
            c4, c3 = T.make_concept(f, "train", 1100, C.kind), T3.make_concept(f, "train", 1100, C.kind)
            assert c4.fingerprint().startswith("v4/") and c4.split() == "train"
            same = type(c3)(c4.rule, c4.names)                      # same rule under v3: identical problems and solutions apart from namespaces
            rng, n = __import__("random").Random(0), 0
            for _ in range(200):
                x = c4.draw(rng, "iid")
                try:
                    a = c4.solve(x)
                except T.Reject:
                    continue
                assert a == same.solve(x) and c4.body(x) == same.body(x); n += 1
            assert n > 0
    a = {e.prompt for e in sum(T.make_data(T.make_concept("math", "train", 1100, "ops"), 1100, 64, 24, 24), [])}
    b = {e.prompt for e in sum(T3.make_data(T3.make_concept("math", "train", 1000, "ops"), 1000, 64, 24, 24), [])}
    assert not a & b


def test_equivalence_is_strict():
    assert equivalent_line("0 g 4: 0*2 + 4*4 + 4 = 20, 20 mod 10 = 0", "0 g 4: 2*0 + 4*4 + 4 = 20, 20 mod 10 = 0")      # commuted, same numbers
    assert not equivalent_line("x: 3*3 + 2*6 + 5 = 28, 28 mod 10 = 8", "x: 3*3 + 2*6 + 5 = 26, 26 mod 10 = 6")           # a slip
    assert not equivalent_line("x: 3*3 + 2*6 + 7 = 28", "x: 3*3 + 2*6 + 5 = 26")
    assert not equivalent_line("x: 3*3 + 3*6 + 1 = 28", "x: 3*3 + 2*6 + 7 = 28")                                          # same value, other numbers
    assert equivalent_line("5: min(13, 3) = 3", "5: min(3, 13) = 3") and not equivalent_line("7: min(9, 17) = 9", "7: min(9, 20) = 9")
    assert equivalent_line("b(70): digits 0 + 7 = 7, 70 mod 6 = 4, 4*7 + 4*4 + 10 = 54", "b(70): digits 7 + 0 = 7, 70 mod 6 = 4, 4*7 + 4*4 + 10 = 54")
    assert not equivalent_line("visit 9, waiting [7, 1]", "visit 9, waiting [1, 7]")                                       # lists: exact only
    assert not equivalent("a: 1 + 2 = 3\nAnswer: 3", "a: 1 + 2 = 3\nb: 3 + 0 = 3\nAnswer: 3")                            # a missing line


def test_grade_equiv_only_adds_strictly_equivalent_working():
    e = {"target": "q: 2*0 + 4 = 4, 4 mod 10 = 4\nAnswer: 4"}
    assert grade_equiv(e, "q: 0*2 + 4 = 4, 4 mod 10 = 4\nAnswer: 4", True)["valid"]
    assert not grade_equiv(e, "q: 0*2 + 4 = 4, 4 mod 10 = 4\nAnswer: 4", False)["valid"]                                  # wrong answer stays wrong
    assert not grade_equiv(e, "q: 1*2 + 2 = 4, 4 mod 10 = 4\nAnswer: 4", True)["valid"]                                   # lucky stays lucky
    k = {"target": "def f(xs):\n    return xs"}
    assert grade_equiv(k, "anything", True) == {"answer": True, "valid": True, "steps": 1.0}                               # code: as grade1
