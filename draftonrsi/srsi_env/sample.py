"""Rule-independent input sampling and episode / group construction (Levels 1 and 2).

Input sampler (identical for every rule): H ~ U{2..8}; W = H with probability 0.5, else
W ~ U{2..8} \\ {H}; 1-3 colours from 1..9; with probability 0.85 the content occupies a random
sub-rectangle (leaving empty margins), else the whole grid; cell density ~ U(0.3, 0.8); at least 2
non-zero cells. Universal filter, applied to every sampled grid regardless of rule: reject grids
fixed by any non-identity D4 element (so orbits under D4 have the full size).

Episode kinds:
  single       one operation from {R, H, V, S, C, RECOL(a->b)}; 3-4 demos, 1 query
  contrastive  2-3 episodes with IDENTICAL demo inputs and query, different programs, pairwise
               different answers (geometric sets, recolour sets, or mixed)
  pairing      2 episodes, programs pA != pB in {R, H, V} with g = pA^-1 pB an involution; demo
               inputs are D4 orbits {x, g x} of two sampled grids, so both episodes have identical
               demo inputs AND identical unordered demo outputs; only the pairing differs.
"""
from __future__ import annotations

import numpy as np

from srsi_env import identify
from srsi_env.ops import D4_DEPTH, apply_program, apply_word, d4_inverse_word, d4_key

OPTYPES = ["R", "H", "V", "S", "C", "RECOL"]
GEOM = ["R", "H", "V", "S", "C"]
PAIRING_PAIRS = [("R", "H"), ("R", "V"), ("H", "V")]
ALL_PAIRS = [(a, b) for a in range(1, 10) for b in range(1, 10) if a != b]


def _d4_nonidentity_words():
    words, seen = [], {d4_key(())}
    from itertools import product
    for L in range(1, 4):
        for w in product("RHV", repeat=L):
            k = d4_key(w)
            if k not in seen:
                seen.add(k); words.append(w)
    return words


D4_NONID = _d4_nonidentity_words()
assert len(D4_NONID) == 7 and len(D4_DEPTH) == 8


def sample_grid(rng, max_side=8):
    while True:
        H = int(rng.integers(2, max_side + 1))
        W = H if rng.random() < 0.5 else int(rng.choice([w for w in range(2, max_side + 1) if w != H]))
        pal = rng.choice(np.arange(1, 10), int(rng.integers(1, 4)), replace=False)
        g = np.zeros((H, W), np.int8)
        if rng.random() < 0.85 and (H > 2 or W > 2):
            r0 = int(rng.integers(0, H)); r1 = int(rng.integers(r0, H))
            c0 = int(rng.integers(0, W)); c1 = int(rng.integers(c0, W))
        else:
            r0, r1, c0, c1 = 0, H - 1, 0, W - 1
        dens = rng.uniform(0.3, 0.8)
        sub = (rng.random((r1 - r0 + 1, c1 - c0 + 1)) < dens) * rng.choice(pal, (r1 - r0 + 1, c1 - c0 + 1))
        g[r0:r1 + 1, c0:c1 + 1] = sub
        if (g != 0).sum() < 2:
            continue
        if any(apply_word(w, g).shape == g.shape and np.array_equal(apply_word(w, g), g) for w in D4_NONID):
            continue
        return g


def degenerate(demos, query, answer):
    outs = [y for _, y in demos]
    if all(x.shape == y.shape and np.array_equal(x, y) for x, y in demos):
        return "all_demo_outputs_equal_inputs"
    if len(outs) > 1 and all(o.shape == outs[0].shape and np.array_equal(o, outs[0]) for o in outs):
        return "all_demo_outputs_identical"
    if any(answer.shape == o.shape and np.array_equal(answer, o) for o in outs):
        return "query_answer_equals_a_demo_output"
    if any(query.shape == x.shape and np.array_equal(query, x) for x, _ in demos):
        return "query_input_equals_a_demo_input"
    if query.shape == answer.shape and np.array_equal(query, answer):
        return "query_answer_equals_query_input"
    return None


def accept_member(prog, xs, q):
    """Build one episode for program prog on shared inputs; returns (episode dict, reason)."""
    outs = [apply_program(prog, x) for x in xs]
    ans = apply_program(prog, q)
    if ans is None or any(o is None for o in outs):
        return None, "program_undefined"
    demos = list(zip(xs, outs))
    deg = degenerate(demos, q, ans)
    if deg:
        return None, "degenerate:" + deg
    res = identify.check(demos, q)
    v = identify.verdict(res, ans, gen_depth=len(prog))
    if v != "accept":
        return None, v
    return {"program": prog, "demos": demos, "query": q, "answer": ans, "n_consistent": res["n_consistent"],
            "min_depth": res["min_depth"]}, "accept"


def recol_choice(rng, present, pool):
    cands = [(a, b) for (a, b) in pool if a in present]
    if not cands:
        return None
    return cands[int(rng.integers(len(cands)))]


def make_single(rng, pool):
    op = OPTYPES[int(rng.integers(len(OPTYPES)))]
    xs = [sample_grid(rng) for _ in range(int(rng.integers(3, 5)))]
    q = sample_grid(rng)
    if op == "RECOL":
        ab = recol_choice(rng, set(np.unique(q).tolist()) - {0}, pool)
        if ab is None:
            return None, "recol:no_param_in_pool"
        prog = (("RECOL",) + ab,)
    else:
        prog = (op,)
    ep, why = accept_member(prog, xs, q)
    return ([ep] if ep else None), why


def make_contrastive(rng, pool):
    xs = [sample_grid(rng) for _ in range(int(rng.integers(3, 5)))]
    q = sample_grid(rng)
    kind = ["geom", "recol", "mixed"][int(rng.integers(3))]
    return _contrastive_members(rng, pool, xs, q, kind)


def make_contrastive_kind(rng, pool, kind):
    """As make_contrastive but with the group kind fixed (training stream balancing)."""
    xs = [sample_grid(rng) for _ in range(int(rng.integers(3, 5)))]
    q = sample_grid(rng)
    return _contrastive_members(rng, pool, xs, q, kind)


def _contrastive_members(rng, pool, xs, q, kind):
    qc = sorted(set(np.unique(q).tolist()) - {0})
    if kind == "geom":
        ops = list(rng.choice(GEOM, int(rng.integers(2, 4)), replace=False))
        progs = [(o,) for o in ops]
    elif kind == "recol":
        if not qc:
            return None, "contrastive:no_colour"
        a = int(rng.choice(qc))
        bs = [b for (aa, b) in pool if aa == a]
        if len(bs) < 2:
            return None, "contrastive:pool"
        bsel = rng.choice(bs, min(len(bs), int(rng.integers(2, 4))), replace=False)
        progs = [(("RECOL", a, int(b)),) for b in bsel]
    else:
        ab = recol_choice(rng, set(qc), pool)
        if ab is None:
            return None, "contrastive:pool"
        progs = [(("RECOL",) + ab,), (str(rng.choice(GEOM)),)]
    members = []
    for p in progs:
        ep, why = accept_member(p, xs, q)
        if ep is None:
            return None, "contrastive:" + why
        members.append(ep)
    keys = {(m["answer"].shape, m["answer"].tobytes()) for m in members}
    if len(keys) != len(members):
        return None, "contrastive:answers_not_distinct"
    return members, "accept:" + kind


def make_pairing(rng, pair=None):
    pa, pb = PAIRING_PAIRS[int(rng.integers(len(PAIRING_PAIRS)))] if pair is None else pair
    if rng.random() < 0.5:
        pa, pb = pb, pa
    g = (pb,) + d4_inverse_word((pa,))          # apply pB, then pA^-1  ->  g = pA^-1 o pB
    gg = apply_word(g + g, np.arange(6, dtype=np.int16).reshape(2, 3))
    assert np.array_equal(gg, np.arange(6).reshape(2, 3)), "g must be an involution"
    x1, x2 = sample_grid(rng), sample_grid(rng)
    xs = [x1, apply_word(g, x1), x2, apply_word(g, x2)]
    order = rng.permutation(4)
    xs = [xs[i] for i in order]
    q = sample_grid(rng)
    members = []
    for p in ((pa,), (pb,)):
        ep, why = accept_member(p, xs, q)
        if ep is None:
            return None, "pairing:" + why
        members.append(ep)
    A, B = members
    ka = sorted((y.shape, y.tobytes()) for _, y in A["demos"]); kb = sorted((y.shape, y.tobytes()) for _, y in B["demos"])
    if ka != kb:
        return None, "pairing:unordered_outputs_differ"
    if np.array_equal(A["answer"], B["answer"]) and A["answer"].shape == B["answer"].shape:
        return None, "pairing:answers_equal"
    uo = identify.unordered_check(xs, [y for _, y in A["demos"]], q)
    akeys = {(m["answer"].shape, m["answer"].tobytes()) for m in members}
    if not akeys <= set(uo["answers"]):
        return None, "pairing:unordered_missing_member_answer"
    for m in members:
        m["unordered_answers"] = len(uo["answers"])
    return members, "accept"
