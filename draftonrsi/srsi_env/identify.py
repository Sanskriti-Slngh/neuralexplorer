"""Bounded, exhaustive identifiability checker (experimenter-side; never model-visible).

Bound: the program space P2 = { phi o s : |s| + d(phi) <= 2 }, where s ranges over all words of
length 0-2 over {R, H, V, S, C} (31 words, including the identity) and phi over every colour map
reachable with d(phi) RECOL applications (identity, 72 single RECOLs and every distinct
composition of two). By the commutation lemma in ops.py this is exactly the set of functions
computed by programs of at most 2 operations over the pilot vocabulary {ROT90, FLIPH, FLIPV,
SHIFT(right), CROP, RECOL(a->b)} plus identity. Exact D4 equivalences (e.g. RR = HV) are covered
because every word is evaluated on the actual grids.

The check is exact: every candidate is evaluated on the actual demonstration inputs and query
(no behavioural hashing). A program undefined on any demonstration is inconsistent; a consistent
program undefined on the query makes the episode ambiguous.
"""
from __future__ import annotations

import itertools

import numpy as np

from srsi_env.ops import CDEPTH, CMAPS, SPATIAL_WORDS, apply_word

UNDEF = ("undefined",)


def _key(g):
    return (g.shape, g.tobytes())


def _required_map(pairs):
    """pairs: [(s_i, y_i)] same shapes -> {u: v} or None if not a function / moves 0."""
    req = {}
    for s, y in pairs:
        if s.shape != y.shape:
            return None
        uv = np.unique(np.stack([s.ravel(), y.ravel()], 1), axis=0)
        for u, v in uv:
            if req.setdefault(int(u), int(v)) != int(v):
                return None
    if req.get(0, 0) != 0:
        return None
    return req


def _answers_for(word, req, budget, query, answers):
    sel = CDEPTH <= budget
    for u, v in req.items():
        sel &= CMAPS[:, u] == v
    n = int(sel.sum())
    if n == 0:
        return 0
    sq = apply_word(word, query)
    if sq is None:
        answers.setdefault(UNDEF, (None, len(word)))
        return n
    cols = np.unique(sq)
    sub = CMAPS[sel][:, cols]
    dep = CDEPTH[sel]
    rows, inv = np.unique(sub, axis=0, return_inverse=True)
    for r in range(len(rows)):
        lut = np.arange(10, dtype=np.int8); lut[cols] = rows[r]
        out = lut[sq].astype(np.int8)
        d = len(word) + int(dep[inv.ravel() == r].min())
        k = _key(out)
        if k not in answers or answers[k][1] > d:
            answers[k] = (out, d)
    return n


def check(demos, query, max_depth=2):
    """Exhaustive check over P_{max_depth}. Returns {'answers': {key: (grid, min depth)},
    'n_consistent': number of (word, colour map) programs consistent with the demos,
    'min_depth': minimal depth of a consistent program}."""
    assert max_depth <= 2, "the colour-map table covers at most 2 RECOLs"
    answers, n = {}, 0
    for w in SPATIAL_WORDS:
        budget = max_depth - len(w)
        if budget < 0:
            continue
        sx = [apply_word(w, x) for x, _ in demos]
        if any(s is None for s in sx):
            continue
        req = _required_map([(s, y) for s, (_, y) in zip(sx, demos)])
        if req is None:
            continue
        n += _answers_for(w, req, budget, query, answers)
    md = min((d for _, d in answers.values()), default=None)
    return {"answers": answers, "n_consistent": n, "min_depth": md}


def unordered_check(demo_inputs, demo_outputs, query, max_depth=2):
    """Programs consistent with the UNORDERED demonstrations: p maps the multiset of inputs onto the
    multiset of outputs (some bijection). Exhaustive over P_{max_depth} and all bijections."""
    answers, n = {}, 0
    m = len(demo_inputs)
    for w in SPATIAL_WORDS:
        budget = max_depth - len(w)
        if budget < 0:
            continue
        sx = [apply_word(w, x) for x in demo_inputs]
        if any(s is None for s in sx):
            continue
        if sorted(s.shape for s in sx) != sorted(y.shape for y in demo_outputs):
            continue
        seen_req = set()
        for perm in itertools.permutations(range(m)):
            req = _required_map([(sx[i], demo_outputs[perm[i]]) for i in range(m)])
            if req is None:
                continue
            key = tuple(sorted(req.items()))
            if key in seen_req:
                continue
            seen_req.add(key)
            n += _answers_for(w, req, budget, query, answers)
    return {"answers": answers, "n_consistent": n}


def verdict(res, expected, gen_depth):
    """Accept iff the unique answer equals the generator's output and no shorter program is consistent."""
    ans = res["answers"]
    if UNDEF in ans:
        return "reject:consistent_program_undefined_on_query"
    if len(ans) == 0:
        return "reject:no_consistent_program"
    if len(ans) > 1:
        return "reject:ambiguous"
    if _key(expected) not in ans:
        return "reject:unique_answer_differs_from_generator"
    if res["min_depth"] < gen_depth:
        return "reject:shorter_program_consistent"
    return "accept"
