"""Execution checking: a calculator that verifies arithmetic the model itself wrote.

It sees only the generated text. It knows no hidden rule, no reference solution and no expected answer, so it can fix
`2*6 + 1*5 + 4 = 23` but not a wrong constant, a wrong operation or a skipped step."""
import re

_T = r"\d+(?:\*\d+)?"
CLAIM = re.compile(rf"(?<![\d*+] )(?<![\d*])((max|min)\((\d+), (\d+)\)|(\d+) mod (\d+)|{_T}(?: \+ {_T})+|\d+\*\d+) = (\d+)(?!\d)")


def _value(m):
    if m[2]:
        return (max if m[2] == "max" else min)(int(m[3]), int(m[4]))
    if m[5]:
        return int(m[5]) % int(m[6]) if int(m[6]) else None
    total = 0
    for term in m[1].split(" + "):
        p = 1
        for f in term.split("*"):
            p *= int(f)
        total += p
    return total


def first_slip(text):
    """-> text up to and including the corrected value of the first false claim, or None if every claim holds."""
    for m in CLAIM.finditer(text):
        v = _value(m)
        if v is not None and v != int(m[7]):
            return text[:m.start(7)] + str(v)
    return None


def generate_checked(reasoner, prompts, max_fixes=8, **kw):
    """Generate; at the first arithmetic slip, correct that one number and let the model continue from there."""
    texts, fixes = reasoner.generate(prompts, **kw), [0] * len(prompts)
    for _ in range(max_fixes):
        todo = [(i, s) for i, t in enumerate(texts) if (s := first_slip(t)) is not None]
        if not todo:
            break
        more = reasoner.generate([prompts[i] + s for i, s in todo], **kw)
        for (i, s), t in zip(todo, more):
            texts[i] = s + t
            fixes[i] += 1
    return texts, fixes
