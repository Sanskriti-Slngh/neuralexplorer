"""Where does a wrong answer first go wrong? Compares a generated solution with the reference, line by line.

Uses the hidden rule, so it is OUR analysis tool: its output must never reach a generator in natural-failure work.

  rule         wrong hidden constant, operation, call or ordering strategy
  execution    right rule, wrong carrying out: arithmetic, copying, reading the graph, applying a list operation
  structure    wrong step: steps missing, extra, out of order, or built on the wrong operands
  other        no final answer, unparseable text, or right steps with a wrong final answer
  unclear      wrong value that fits neither a specific rule change nor a specific slip
"""
import re

from .tasks import PRIMS

CATS = ("rule", "execution", "structure", "other", "unclear")
NUM = re.compile(r"\d+")


def _ints(s):
    return [int(x) for x in NUM.findall(s)]


def _math(c, got, ref, prev):
    if c.kind == "digits":
        pat = r"\w+\((\d+)\): digits ([\d + ]+) = (\d+), (\d+) mod (\d+) = (\d+), (\d+)\*(\d+) \+ (\d+)\*(\d+) = (\d+)$"
        g, r = re.match(pat, got), re.match(pat, ref)
        if not g:  # f(f(n)) or f(anything else) as the step's own heading: the nesting was not taken apart
            head = lambda s: s.split(":")[0]
            return "structure" if got.startswith(c.names[0] + "(") and head(got) != head(ref) else "other"
        g, r = g.groups(), r.groups()
        if g[0] != r[0]:
            return "structure"
        roles = ["", "execution", "execution", "execution", "rule", "execution", "rule", "execution", "rule", "execution", "execution"]
        return next(roles[i] for i in range(1, 11) if g[i] != r[i])
    g, r = _ints(got), _ints(ref)
    if len(g) != len(r) or re.sub(r"\d+", "", got).split(":")[1:] != re.sub(r"\d+", "", ref).split(":")[1:]:
        return "other"
    if got.split(":")[0] != ref.split(":")[0]:
        return "structure"
    roles = ("s s r e r e r e e r e" if c.kind == "ops" else "s r e r e r e e r e").split()
    first = next(k for a, b, k in zip(g, r, roles) if a != b)
    return {"s": "structure", "r": "rule", "e": "execution"}[first]


def _pipe(c, got, ref, prev):
    m = re.match(r"(\w+): (\[[\d, ]*\])$", got)
    if not m:
        return "other"
    name = ref.split(":")[0]
    if m[1] != name:
        return "structure"
    out, true = _ints(m[2]), c.rule["prims"][c.names.index(name)]
    for op, (fn, ks, _) in PRIMS.items():  # exactly what some other simple operation would give
        for k in ks or (None,):
            if [op, k] != list(true) and fn(list(prev), k) == out:
                return "rule"
    return "execution"


def _graph(c, got, ref, prev):
    pat = r"visit (\d+), waiting \[([\d, ]*)\]$"
    g, r = re.match(pat, got), re.match(pat, ref)
    if not g:
        return "other"
    if g[1] != r[1]:
        return "execution"  # did not take the head of its own (so far correct) waiting list
    a, b = _ints(g[2]), _ints(r[2])
    return "rule" if sorted(a) == sorted(b) else "execution"  # same nodes in another order / nodes missed or repeated


def _dp(c, got, ref, prev):
    pat = r"(\d+): (max|min)\((\d+), (\d+)\) = (\d+)$"
    g, r = re.match(pat, got), re.match(pat, ref)
    if not g:
        return "other"
    if g[1] != r[1]:
        return "structure"
    if g[2] != r[2]:
        return "rule"
    x, best, R, i = int(r[1]), prev, c.rule, len(prev)
    if g[3] != r[3]:
        return "unclear"
    if g[4] != r[4]:
        v, w = int(g[4]), R["w"]
        other_gap = {(best[i - k] if i >= k else 0) + w * x for k in range(1, i + 2) if k != R["gap"]}
        return "rule" if v in other_gap else "unclear"
    return "execution"


def classify(c, ex, output):
    """-> category of the first error, for an output already known to be wrong."""
    if c.family == "code":
        try:
            got = c.parse(output.split("###")[0].strip())
        except (ValueError, SyntaxError, RecursionError, MemoryError):
            return "other"
        return "structure" if len(got) != len(ex.answer) else "rule"
    if "Answer:" not in output:
        return "other"
    lines = lambda s: [l.strip() for l in s.split("Answer:")[0].strip().split("\n") if l.strip()]
    got, ref = lines(output), lines(ex.target)
    fn = {"pipe": _pipe, "graph": _graph, "dp": _dp}.get(c.kind, _math)
    prev = _ints(re.search(r"\[.*?\]", ex.prompt)[0]) if c.kind == "pipe" else []
    for i, r in enumerate(ref):
        if i >= len(got):
            return "structure"
        if got[i] != r:
            return fn(c, got[i], r, prev)
        prev = _ints(r.split(":")[1]) if c.kind == "pipe" else prev + [_ints(r)[-1]] if c.kind == "dp" else prev
    return "structure" if len(got) > len(ref) else "other"
