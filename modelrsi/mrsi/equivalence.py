"""Strict equivalence of worked solutions (review finding 2; reported beside grade1's exact matching, which stays the primary grade).

A working line that differs from the reference counts as EQUIVALENT only if all of these hold:
  - the label before ':' is the same;
  - it has the same comma-separated clauses (outside parentheses), and each clause 'expr = value' has the reference clause's value;
  - the same multiset of numbers appears in each expr;
  - every expr evaluates to its stated value (+ - * min max, 'a mod b', 'digits a + b').
List and queue lines (pipelines, graph) have no algebra: for them only an exact match is equivalent, so this can miss equivalences
there but never invents them. Code is graded by running it and is not covered."""
import ast
import operator
import re

NUM = re.compile(r"-?\d+")
OPS = {ast.Add: operator.add, ast.Sub: operator.sub, ast.Mult: operator.mul, ast.Mod: operator.mod}


def _eval(expr):
    expr = expr.replace("digits", "").replace(" mod ", " % ").strip()
    def ev(n):
        if isinstance(n, ast.Expression):
            return ev(n.body)
        if isinstance(n, ast.Constant) and isinstance(n.value, int):
            return n.value
        if isinstance(n, ast.BinOp) and type(n.op) in OPS:
            return OPS[type(n.op)](ev(n.left), ev(n.right))
        if isinstance(n, ast.UnaryOp) and isinstance(n.op, ast.USub):
            return -ev(n.operand)
        if isinstance(n, ast.Call) and isinstance(n.func, ast.Name) and n.func.id in ("min", "max") and n.args:
            return (min if n.func.id == "min" else max)(ev(a) for a in n.args)
        raise ValueError
    return ev(ast.parse(expr, mode="eval"))


def _top_level(s):
    """Split at ', ' outside parentheses."""
    parts, depth, cur = [], 0, ""
    for i, ch in enumerate(s):
        depth += (ch == "(") - (ch == ")")
        if depth == 0 and s.startswith(", ", i):
            parts.append(cur); cur = ""
            continue
        if cur == "" and ch == " " and parts:
            continue
        cur += ch
    return parts + [cur]


def clauses(line):
    if ":" not in line:
        return None, None
    label, rest = line.split(":", 1)
    out = []
    for c in _top_level(rest) if "[" not in rest else [rest]:
        if "=" not in c:
            return label.strip(), None
        e, v = c.rsplit("=", 1)
        out.append((e.strip(), v.strip()))
    return label.strip(), out


def equivalent_line(got, ref):
    if got == ref:
        return True
    lg, cg = clauses(got); lr, cr = clauses(ref)
    if lg is None or lg != lr or cg is None or cr is None or len(cg) != len(cr):
        return False
    for (eg, vg), (er, vr) in zip(cg, cr):
        if vg != vr or sorted(NUM.findall(eg)) != sorted(NUM.findall(er)):
            return False
        try:
            if _eval(eg) != int(vg):
                return False
        except (ValueError, SyntaxError, ZeroDivisionError, TypeError):
            return False
    return True


def equivalent(output, target):
    lines = lambda s: [l.strip() for l in s.split("###")[0].strip().split("\n") if l.strip()]
    got, ref = lines(output), lines(target)
    return len(got) == len(ref) and all(equivalent_line(a, b) for a, b in zip(got, ref))


def grade_equiv(e, output, ok):
    """grade1.grade, with `valid` also true for strictly equivalent working."""
    from .grade1 import grade
    g = grade(e, output, ok)
    if g["answer"] and not g["valid"] and not e["target"].startswith("def f(") and equivalent(output, e["target"]):
        g = {**g, "valid": True, "steps": 1.0}
    return g
