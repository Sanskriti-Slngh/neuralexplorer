"""Scores v1 answers by their working as well as by the final answer, from a recorded trace. Changes no v1 result."""


def grade(e, output, ok):
    """e: recorded problem; ok: v1's recorded verdict -> {"answer", "valid", "steps"}. Code: the program is the working."""
    if e["target"].startswith("def f("):
        return {"answer": bool(ok), "valid": bool(ok), "steps": float(ok)}
    lines = lambda s: [l.strip() for l in s.split("###")[0].strip().split("\n") if l.strip()]
    got, ref = lines(output), lines(e["target"])
    n = next((i for i, (a, b) in enumerate(zip(got, ref[:-1])) if a != b), min(len(got), len(ref) - 1))
    return {"answer": bool(ok), "valid": bool(ok) and got == ref, "steps": n / (len(ref) - 1)}


