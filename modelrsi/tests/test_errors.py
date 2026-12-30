import random
import re

import pytest

from mrsi import tasks as T
from mrsi.errors import CATS, classify


def con(f, k, s=0):
    c = T.make_concept(f, "train", s, k)
    return c, T.sample_unique(c, 40, random.Random(0), "ood")


def bump(line, i):
    """Add 1 to the i-th number of a line."""
    n = [0]
    def f(m):
        n[0] += 1
        return str(int(m[0]) + 1) if n[0] - 1 == i else m[0]
    return re.sub(r"\d+", f, line)


@pytest.mark.parametrize("kind,rule_pos,exec_pos,struct_pos", [
    ("ops", (2, 4, 6, 9), (3, 5, 7, 8, 10), (0, 1)), ("seq", (1, 3, 5, 8), (2, 4, 6, 7, 9), (0,))])
def test_math_positions(kind, rule_pos, exec_pos, struct_pos):
    c, exs = con("math", kind)
    for e in exs:
        a, rest = e.target.split("\n", 1)
        for pos, want in ((rule_pos, "rule"), (exec_pos, "execution"), (struct_pos, "structure")):
            for p in pos:
                assert classify(c, e, bump(a, p) + "\n" + rest) == want, (p, a)


def test_first_error_decides():
    c, exs = con("math", "seq")
    l = exs[0].target.split("\n")
    assert classify(c, exs[0], "\n".join([l[0], bump(l[1], 6), bump(l[2], 1)] + l[3:])) == "execution"


def test_planted_rule_errors_in_every_kind():
    """Solve with a changed rule under the same names. The verdict must be 'rule' (or honestly 'unclear')."""
    change = {("math", "ops"): lambda r: r["ops"].__setitem__(0, [r["ops"][0][0] + 1] + r["ops"][0][1:]),
              ("math", "seq"): lambda r: r.update(r=r["r"] + 1), ("math", "digits"): lambda r: r.update(q=r["q"] + 1),
              ("algo", "pipe"): lambda r: r["prims"].__setitem__(0, ["rev", None] if r["prims"][0][0] != "rev" else ["tail", None]),
              ("algo", "graph"): lambda r: r.update(key="desc" if r["key"] != "desc" else "asc", k=None, tie=None),
              ("algo", "dp"): lambda r: r.update(w=r["w"] + 1), ("code", "kit"): lambda r: None}
    import copy
    for (f, k), mod in change.items():
        res = []
        for s in range(6):
            c = T.make_concept(f, "train", s, k)
            d = copy.deepcopy(c)
            mod(d.rule)
            for i in range(30):
                a, b = c.sample(random.Random(i), "ood"), d.sample(random.Random(i), "ood")
                out = b.target
                if k == "kit":
                    q = list(a.answer)
                    q[0] = (q[0] + 1) % 4
                    out = c.program(q)
                assert a.prompt == b.prompt
                if out != a.target:
                    res.append(classify(c, a, out))
        ok = sum(x in ("rule", "unclear") for x in res) / len(res)
        assert res and ok == 1.0, (f, k, {x: res.count(x) for x in CATS})


def test_execution_slips_in_graph_pipe_dp():
    c, exs = con("algo", "graph")
    for e in exs:
        l = e.target.split("\n")
        i = next(i for i, x in enumerate(l) if "[]" not in x and "," in x.split("waiting")[1])
        l[i] = re.sub(r"\[\d+, ", "[", l[i])  # a waiting node is forgotten
        assert classify(c, e, "\n".join(l)) == "execution"
    c, exs = con("algo", "dp")
    for e in exs:
        l = e.target.split("\n")
        assert classify(c, e, "\n".join([bump(l[0], 3)] + l[1:])) == "execution"
    c, exs = con("algo", "pipe")
    r = [classify(c, e, re.sub(r"\[(\d+)", lambda m: f"[{int(m[1]) + 37}", e.target, count=1)) for e in exs if re.match(r"\w+: \[\d", e.target)]
    assert r.count("execution") / len(r) > 0.9


def test_nested_heading_is_a_structure_error():
    c, exs = con("math", "digits")
    n = c.names[0]
    assert classify(c, exs[0], exs[0].target.replace(f"{n}(", f"{n}({n}(", 1).replace("):", ")):", 1)) == "structure"


def test_structure_and_other():
    for f, k in (("math", "ops"), ("algo", "pipe"), ("algo", "graph"), ("algo", "dp")):
        c, exs = con(f, k)
        l = exs[0].target.split("\n")
        assert classify(c, exs[0], "\n".join(l[:-2] + l[-1:])) == "structure"
        assert classify(c, exs[0], "\n".join(l[:-1])) == "other"
        assert classify(c, exs[0], "\n".join(l[:-1]) + "\nAnswer: 999") == "other"
