"""Benchmark defect or learner weakness? CPU only; no model output is used.
A problem is a DEFECT if its right answer is not determined by what the learner was given. For each concept: list every rule of the kind that
explains all 64 worked examples, and count the test problems on which those rules disagree. Everything determined but failed is a WEAKNESS."""
import collections
import itertools
import json
import random
import re
import sys
from concurrent.futures import ProcessPoolExecutor

from mrsi import tasks2 as T
from mrsi.tasks import PRIMS, apply_prim

KINDS = [(f, c.kind) for f in T.FAMILIES for c in T.KINDS[f]]


def ex_input(kind, e):
    """The problem as `solve` takes it, read back from the prompt."""
    k = json.loads(e.check["key"]) if kind != "kit" else None
    return k


def small(c, tr, tests):
    """seq, digits, dp, graph: every rule in the whole space, compared with full worked lines, then on the tests."""
    left = c.rules()
    c_of = lambda r: type(c)(r, c.names)

    def lines(r, x):
        try:
            return c_of(r).solve(x)
        except T.Reject:
            return None
    for e in tr:
        x, want = ex_input(c.kind, e), e.target.split("\n")[:-1]
        left = [r for r in left if (lambda s: s is not None and s[0] == want)(lines(r, x))]
        if len(left) == 1:
            break
    out = []
    for e in tests:
        x = ex_input(c.kind, e)
        out.append(len({json.dumps(lines(r, x)) for r in left}) > 1)
    return len(left), out


def words(c, tr, tests):
    """ops: constants are written in every worked line. pipe: which operations explain every step shown for a word? kit: a word is known once a
    description has been shown next to a program that contains it."""
    if c.kind == "ops":
        seen = {w for e in tr for w in re.findall(r"\d+ (\w+) \d+:", e.target)}
        need = lambda e: set(re.findall(r"\d+ (\w+) \d+:", e.target))
        return len(set(c.names) - seen) + 1, [bool(need(e) - seen) for e in tests]
    if c.kind == "pipe":
        allp = [[o, k] for o, (_, ks, _) in PRIMS.items() for k in ks or (None,)]
        fit = {n: allp for n in c.names}

        def steps(e):
            xs = json.loads(re.search(r"\[.*?\]", e.prompt)[0])
            for l in e.target.split("\n")[:-1]:
                n, y = l.split(": ")
                yield n, xs, json.loads(y)
                xs = json.loads(y)
        for e in tr:
            for n, a, b in steps(e):
                fit[n] = [p for p in fit[n] if apply_prim(p, a) == b]
        return max(map(len, fit.values())), [any(len({json.dumps(apply_prim(p, a)) for p in fit[n]}) > 1 for n, a, _ in steps(e)) for e in tests]
    # kit: assignments of words to operations that explain all training programs (description order = program order)
    spec = lambda e: re.split(r", then ", re.search(r"(?:write f\(xs\) to|should): (.*?)\.(?:\n|$)", e.prompt)[1])
    known = collections.defaultdict(set)
    for e in tr:
        for d, w in zip(spec(e), re.findall(r"\.(\w+)\(xs\)", e.target)):
            known[d].add(w)
    return max(map(len, known.values())), [any(len(known[d]) != 1 for d in spec(e)) for e in tests]


def one(job):
    f, k, s = job
    c = T.make_concept(f, "train", s, k)
    tr, iid, ood = T.make_data(c, s, 64, 24, 24)
    n, und = (small if k in T.SMALL else words)(c, tr, iid + ood)
    st = [e.structure for e in iid + ood]
    return k, s, n, {x: [sum(u for u, y in zip(und, st) if y == x), st.count(x)] for x in dict.fromkeys(st)}


if __name__ == "__main__":
    jobs = [(f, k, s) for s in (*range(1000, 1004), *range(10_000, 10_016)) for f, k in KINDS]
    out = {}
    with ProcessPoolExecutor(5) as ex:
        R = list(ex.map(one, jobs))
    for _, k in KINDS:
        r = [x for x in R if x[0] == k]
        out[k] = {"concepts": len(r), "with one explanation": sum(x[2] == 1 for x in r), "most explanations": max(x[2] for x in r),
                  "undetermined tests": {s: [sum(x[3][s][i] for x in r) for i in (0, 1)] for s in r[0][3]}}
        print(k, json.dumps(out[k]))
    json.dump(out, open("../results/modelrsi/env_v2/defects/identifiability.json", "w"), indent=1)
