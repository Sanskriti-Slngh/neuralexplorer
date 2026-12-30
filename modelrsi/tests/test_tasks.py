import random

import pytest

from mrsi import tasks as T

ALL = [(f, c.kind) for f in T.FAMILIES for c in T.KINDS[f]]


@pytest.mark.parametrize("family,kind", ALL)
def test_targets_verify_and_are_deterministic(family, kind):
    for s in range(20):
        c = T.make_concept(family, "train", s, kind)
        a = T.make_data(c, 0, 96, 24, 24)
        assert a == T.make_data(T.make_concept(family, "train", s, kind), 0, 96, 24, 24)
        assert all(c.verify(e, e.target) for part in a for e in part)
        assert not any(c.verify(e, "") for part in a for e in part)
        tr = {e.prompt for e in a[0]}
        assert not tr & {e.prompt for e in a[1] + a[2]}


@pytest.mark.parametrize("family,kind", ALL)
def test_splits_share_no_rule(family, kind):
    fps = {s: {T.make_concept(family, s, i, kind).fingerprint() for i in range(60)} for s in T.SPLITS}
    assert not fps["train"] & fps["selection"]
    assert not fps["train"] & fps["evaluation"]
    assert not fps["selection"] & fps["evaluation"]


@pytest.mark.parametrize("family,kind", ALL)
def test_wrong_answers_rejected(family, kind):
    """Another example's solution should essentially never verify."""
    c = T.make_concept(family, "train", 3, kind)
    ex = T.sample_unique(c, 60, random.Random(0), "ood")
    pairs = [(a, b) for a, b in zip(ex, ex[1:]) if str(a.answer) != str(b.answer)]
    if family == "code":  # different programs can be truly equivalent; judge on 400 extra inputs
        probe = [T.rand_list(random.Random(i), 0, 9) for i in range(400)]
        pairs = [(a, b) for a, b in pairs
                 if any(c.run_seq(a.answer, t) != c.run_seq(b.answer, t) for t in probe)]
    wrong = [c.verify(a, b.target) for a, b in pairs]
    assert len(wrong) > 10 and sum(wrong) / len(wrong) < 0.05


def test_held_pairs_only_in_ood():
    for fam, kind in (("algo", "pipe"), ("code", "kit")):
        c = T.make_concept(fam, "train", 1, kind)
        rng = random.Random(0)
        held = c.rule["held_pairs"]
        for st in ("iid", "ood"):
            for _ in range(200):
                q = c.pick(rng, st)
                assert any([a, b] in held for a, b in zip(q, q[1:])) == (st == "ood")


def test_code_verifier_rejects_everything_but_library_calls():
    c = T.make_concept("code", "train", 0)
    lib, fn = c.names[-1], c.names[0]
    ok = f"def f(xs):\n    return {lib}.{fn}({lib}.{fn}(xs))"
    assert c.parse(ok) == [0, 0]
    for bad in ("import os", "def f(xs):\n    return sorted(xs)", f"def f(xs):\n    while True: pass",
                f"def f(xs):\n    return {lib}.__class__(xs)", f"def f(xs):\n    return [x for x in xs]",
                f"def f(xs):\n    return {lib}.{fn}(xs, 1)", "def f(xs):\n    return __import__('os')"):
        with pytest.raises((ValueError, SyntaxError)):
            c.parse(bad)


def test_rule_not_stated_in_prompts():
    """Hidden parameters appear in worked solutions only, never as a stated rule."""
    c = T.make_concept("algo", "train", 2, "pipe")
    ex = T.sample_unique(c, 30, random.Random(0))
    for e in ex:
        assert not any(T.describe(p) in e.prompt for p in c.rule["prims"])
