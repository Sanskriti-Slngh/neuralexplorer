"""Training-example complexity as something the generator controls.

A concept arrives as 64 worked examples of familiar length. `learning.harder` lets the learner ask its teacher for some of them to be LONGER, at the
same number of examples. That is new information, so three rules keep it honest:
  1. It is available to every arm, and longer examples cost more tokens, which are charged.
  2. Lengths that may be asked for are never used to judge transfer. Transfer is judged on FAR problems, longer than anything that can be asked
     for, and on held-out pairs, which are never given.
  3. No requested example repeats a test, a familiar test's reserved step, or a tested program."""
import copy
import itertools
import json
import random
import types

from . import tasks2 as T

#        what may be asked for, what judges transfer (steps, terms, applications, list length, nodes or operations)
SIZES = {"ops": ((3,), 4), "seq": ((5, 6, 7), 8), "digits": ((2,), 3), "dp": ((7, 8, 9), 10), "graph": ((7, 8), 9), "pipe": ((4,), 5), "kit": ((4,), 5)}


def _draw(kind, size):
    def draw(self, rng, structure):
        if kind == "ops":
            m = self.rule["m"]
            return [rng.randrange(m), [[rng.randrange(2), rng.randrange(m), rng.randrange(2)] for _ in range(size)]]
        if kind == "seq":
            return [rng.randint(0, 19), rng.randint(0, 19), size]
        if kind == "digits":
            return [rng.randint(11, 499), size]
        if kind == "dp":
            return [rng.randint(0, 9) for _ in range(size)]
        nodes, edges = rng.sample(range(1, T.NODES + 1), size), set()
        for i in range(1, size):
            edges.add(tuple(sorted((nodes[i], nodes[rng.randrange(i)]))))
        for _ in range(size // 3):
            edges.add(tuple(sorted(rng.sample(nodes, 2))))
        edges = sorted(edges)
        rng.shuffle(edges)
        return [[list(e) for e in edges], rng.choice(nodes)]
    return draw


def programs(c, size, rng, n=40):
    """Programs of this length without a held-out pair, without a removable step, and not equal to any shorter program."""
    W, short = range(c.n_words), {c.sig(s) for L in range(1, size) for s in itertools.product(range(c.n_words), repeat=L)}
    out, allp = [], list(itertools.product(W, repeat=size))
    rng.shuffle(allp)
    for s in allp:
        g = c.sig(s)
        if not c.held(s) and g not in short and sum(map(bool, g)) > 30:
            out.append(s)
            if len(out) == n:
                break
    return out


def of_size(c, size, rng):
    """The same concept, able to produce only problems of this size (as structure `long`)."""
    d = copy.copy(c)
    if c.kind in ("pipe", "kit"):
        d.__dict__["pools"] = {**c.pools, "long": programs(c, size, rng)}
    else:
        d.draw = types.MethodType(_draw(c.kind, size), d)
    if c.kind == "digits":  # v2's own template can only write one or two applications
        n = c.names[0]
        d.body = lambda x: f"Compute {f'{n}(' * x[1]}{x[0]}{')' * x[1]}."
    return d


def problems(c, sizes, n, rng, keys, ban=(), ban_sigs=()):
    """n distinct problems, sizes in turn. keys: problems already used (updated)."""
    made, out = [of_size(c, s, rng) for s in sizes], []
    for t in range(400 * n):
        if len(out) == n:
            return out
        e = made[len(out) % len(made)].sample(rng, "long")
        if e.check["key"] in keys or any(l in ban for l in e.target.split("\n")) or (ban_sigs and c.sig(e.answer) in ban_sigs):
            continue
        keys.add(e.check["key"])
        out.append(e)
    raise RuntimeError(f"too few problems: {c.fingerprint()} {sizes}")


def with_harder(c, train, tests, share, rng, when="spread"):
    """`share` of the examples replaced by longer ones, spread evenly over the stream or all at its end. Same number of examples."""
    n = round(share * len(train))
    if not n:
        return train
    ban = {e.check["last"] for e in tests if e.structure == "iid"} if c.kind == "ops" else ()
    sigs = {c.sig(e.answer) for e in tests} if c.kind == "kit" else ()
    new = problems(c, SIZES[c.kind][0], n, rng, {e.check["key"] for e in train + tests}, ban, sigs)
    out, step = list(train), len(train) / n
    for i, e in enumerate(new):
        out[int(i * step) if when == "spread" else len(train) - n + i] = e
    return out


def far(c, used, n, rng):
    """Transfer tests: longer than anything the learner may ask for."""
    return problems(c, (SIZES[c.kind][1],), n, rng, {e.check["key"] for e in used})


def explaining(c, train):
    """graph: every rule that explains all worked examples. The other kinds always have exactly one (scripts/env2_defects.py)."""
    left = c.rules()
    for e in train:
        x, want = json.loads(e.check["key"]), e.target.split("\n")[:-1]
        left = [r for r in left if c.walk(x, r)[0] == want]
        if len(left) == 1:
            break
    return left


def determined(c, rules, e):
    x = json.loads(e.check["key"])
    return len({json.dumps(c.walk(x, r)) for r in rules}) == 1


def redraw(c, rules, tests, draw):
    """Replace every test whose answer the examples leave open. draw(used, n) -> new tests."""
    if c.kind != "graph" or len(rules) == 1:
        return tests
    out, used = list(tests), list(tests)
    for i, e in enumerate(out):
        while not determined(c, rules, e):
            e = draw(used, 1)[0]
            used.append(e)
        out[i] = e
    return out


class Env:
    """Environment v2 with FAR transfer tests in place of its `long` ones, graph tests that the examples leave open redrawn, and training examples as the
    learner asked for. Tests, and the examples not replaced, are the same whatever is asked for. v2 itself is not changed."""

    def __init__(self, learning):
        self.share, self.when = learning["harder"], learning["harder_when"]

    make_concept = staticmethod(T.make_concept)

    def make_data(self, c, seed, n_train, n_iid, n_ood):
        train, iid, ood = T.make_data(c, seed, n_train, n_iid, n_ood)
        rng = lambda s: random.Random(f"pilot/{s}/{seed}/{c.fingerprint()}/{'/'.join(c.names)}")
        pair = [e for e in ood if e.structure == "pair"]
        rules, r1, r2 = explaining(c, train) if c.kind == "graph" else [c.rule], rng("open/iid"), rng("open/far")
        iid = redraw(c, rules, iid, lambda used, n: T._unique(c, n, r1, "iid", {e.check["key"] for e in used + train}))
        long = redraw(c, rules, far(c, iid + pair, n_ood - len(pair), rng("far")), lambda used, n: far(c, used, n, r2))
        tests = iid + pair + long
        return with_harder(c, train, tests, self.share, rng("harder"), self.when), iid, tests[len(iid):]
