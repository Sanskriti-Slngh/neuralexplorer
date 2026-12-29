"""Pilot operation vocabulary (Task 5A, environment srsi-env-p0-v1). Exact semantics.

Grids are int8 arrays G with H rows and W columns, colours 0-9, 0 = background, G[r, c]
indexed r down, c right. Spatial operations (tokens):
  R  ROT90         O[r, c] = G[H-1-c, r]                      (clockwise; output W x H)
  H  FLIPH         O[r, c] = G[r, W-1-c]                      (left-right mirror)
  V  FLIPV         O[r, c] = G[H-1-r, c]                      (up-down mirror)
  S  SHIFT(right)  O[r, 0] = 0, O[r, c] = G[r, c-1] (c >= 1)  (rightmost column discarded)
  C  CROP          rows/columns of the bounding box of non-zero cells; UNDEFINED if none
Colour operation:
  RECOL(a->b)      a, b in 1..9, a != b: every cell of colour a becomes b. As a colour map
                   phi on {0..9}: phi(a) = b, phi(x) = x otherwise (phi(0) = 0).
Identity is a program of depth 0 (used by the checker, never as a task).

Commutation (exact, used by the checker): every colour map phi with phi(0) = 0 and
phi({1..9}) within {1..9} commutes with R, H, V (they permute cells), with S (it moves cells and
introduces 0, which phi fixes) and with C (phi preserves the zero/non-zero pattern, hence the
bounding box). Therefore any composition of these operations equals phi o s, with s the
composition of its spatial tokens (in order) and phi the composition of its colour maps.
"""
from __future__ import annotations

import itertools

import numpy as np

SPATIAL = ("R", "H", "V", "S", "C")


def rot90(g):
    return np.ascontiguousarray(np.rot90(g, -1))


def fliph(g):
    return np.ascontiguousarray(g[:, ::-1])


def flipv(g):
    return np.ascontiguousarray(g[::-1, :])


def shift_right(g):
    o = np.zeros_like(g)
    o[:, 1:] = g[:, :-1]
    return o


def crop(g):
    nz = np.argwhere(g != 0)
    if len(nz) == 0:
        return None
    (r0, c0), (r1, c1) = nz.min(0), nz.max(0)
    return np.ascontiguousarray(g[r0:r1 + 1, c0:c1 + 1])


SP_FN = {"R": rot90, "H": fliph, "V": flipv, "S": shift_right, "C": crop}


def apply_word(word, g):
    """Apply spatial tokens in order (word[0] first). Returns None if undefined."""
    for t in word:
        g = SP_FN[t](g)
        if g is None:
            return None
    return g


def recol_map(a, b):
    m = np.arange(10, dtype=np.int8)
    m[a] = b
    return m


def apply_map(m, g):
    return m[g].astype(np.int8)


def apply_program(prog, g):
    """prog: tuple of tokens in application order; a token is 'R','H','V','S','C' or ('RECOL', a, b)."""
    for t in prog:
        if isinstance(t, tuple):
            g = apply_map(recol_map(t[1], t[2]), g)
        else:
            g = SP_FN[t](g)
            if g is None:
                return None
    return g


def program_str(prog):
    return "id" if not prog else " ; ".join(t if isinstance(t, str) else f"RECOL({t[1]}->{t[2]})" for t in prog)


# ---------------------------------------------------------------- exact D4 algebra
_PROBE = np.arange(6, dtype=np.int16).reshape(2, 3)  # distinct entries, non-square: the D4 action is faithful


def d4_key(word):
    """Exact identity of the D4 element of a word over {R, H, V}: its action on a faithful probe."""
    g = apply_word(word, _PROBE)
    return (g.shape, g.tobytes())


def d4_table():
    """{element key: minimal word length over {R, H, V}} (breadth-first, exact)."""
    depth = {d4_key(()): 0}
    frontier = [()]
    for L in range(1, 5):
        nxt = []
        for w in frontier:
            for t in "RHV":
                k = d4_key(w + (t,))
                if k not in depth:
                    depth[k] = L
                    nxt.append(w + (t,))
        frontier = nxt
    return depth


D4_DEPTH = d4_table()


def d4_inverse_word(word):
    """A word for the inverse element (R^-1 = RRR, H and V are involutions)."""
    inv = []
    for t in reversed(word):
        inv += ["R", "R", "R"] if t == "R" else [t]
    return tuple(inv)


# ---------------------------------------------------------------- colour maps reachable with <= 2 RECOLs
def colour_maps(max_ops=2):
    """Exact set of colour maps reachable with at most max_ops RECOL applications.
    Returns (maps [N, 10] int8, depth [N] int) with the minimal number of RECOLs per map."""
    ident = np.arange(10, dtype=np.int8)
    seen = {ident.tobytes(): 0}
    maps = [ident]
    level = [ident]
    singles = [recol_map(a, b) for a in range(1, 10) for b in range(1, 10) if a != b]
    for d in range(1, max_ops + 1):
        nxt = []
        for m in level:
            for s in singles:
                c = s[m]  # apply m first, then s
                k = c.tobytes()
                if k not in seen:
                    seen[k] = d
                    maps.append(c); nxt.append(c)
        level = nxt
    return np.stack(maps), np.array([seen[m.tobytes()] for m in maps])


CMAPS, CDEPTH = colour_maps(2)
SPATIAL_WORDS = [w for L in range(0, 3) for w in itertools.product(SPATIAL, repeat=L)]
