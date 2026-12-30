"""Input-grid samplers (numpy; deterministic given the rng). Background is 0."""
from __future__ import annotations

import numpy as np

COLS = list(range(1, 10))


def colours(rng, k, exclude=()):
    pool = [c for c in COLS if c not in exclude]
    return [int(c) for c in rng.choice(pool, size=k, replace=False)]


def sparse(rng, h, w, density, cols):
    g = np.zeros((h, w), np.int8)
    m = rng.random((h, w)) < density
    g[m] = rng.choice(cols, size=int(m.sum()))
    return g


def blob(rng, max_h, max_w, n_min=2, n_max=None):
    """Random 4-connected shape (bool mask cropped to its bbox)."""
    n_max = n_max or max_h * max_w
    n = int(rng.integers(n_min, max(n_min, min(n_max, max_h * max_w)) + 1))
    m = np.zeros((max_h, max_w), bool)
    r, c = int(rng.integers(max_h)), int(rng.integers(max_w))
    m[r, c] = True
    cells = [(r, c)]
    tries = 0
    while len(cells) < n and tries < 200:
        tries += 1
        r, c = cells[int(rng.integers(len(cells)))]
        dr, dc = [(0, 1), (1, 0), (0, -1), (-1, 0)][int(rng.integers(4))]
        rr, cc = r + dr, c + dc
        if 0 <= rr < max_h and 0 <= cc < max_w and not m[rr, cc]:
            m[rr, cc] = True
            cells.append((rr, cc))
    rows, cols_ = np.where(m)
    return m[rows.min():rows.max() + 1, cols_.min():cols_.max() + 1]


def rect(h, w):
    return np.ones((h, w), bool)


def place(rng, H, W, masks, cols, gap=1, margin=0, tries=60, base=None):
    """Place masks with the given colours, no two objects 8-adjacent (gap >= 1).
    Returns (grid, [(r, c, mask, colour)]) or None."""
    g = np.zeros((H, W), np.int8) if base is None else base.copy()
    occ = g != 0
    placed = []
    for m, col in zip(masks, cols):
        h, w = m.shape
        if h + 2 * margin > H or w + 2 * margin > W:
            return None
        ok = False
        for _ in range(tries):
            r = int(rng.integers(margin, H - h - margin + 1))
            c = int(rng.integers(margin, W - w - margin + 1))
            r0, r1, c0, c1 = max(0, r - gap), min(H, r + h + gap), max(0, c - gap), min(W, c + w + gap)
            if occ[r0:r1, c0:c1].any():
                continue
            g[r:r + h, c:c + w][m] = col
            occ[r:r + h, c:c + w] |= True
            placed.append((r, c, m, col))
            ok = True
            break
        if not ok:
            return None
    return g, placed


def components(g, diag=False):
    """Connected components of same-colour non-zero cells: list of (cells array [n, 2], colour)."""
    H, W = g.shape
    seen = np.zeros((H, W), bool)
    out = []
    nb = [(0, 1), (1, 0), (0, -1), (-1, 0)] + ([(1, 1), (1, -1), (-1, 1), (-1, -1)] if diag else [])
    for r in range(H):
        for c in range(W):
            if g[r, c] == 0 or seen[r, c]:
                continue
            col = g[r, c]
            stack = [(r, c)]
            seen[r, c] = True
            cells = []
            while stack:
                a, b = stack.pop()
                cells.append((a, b))
                for da, db in nb:
                    x, y = a + da, b + db
                    if 0 <= x < H and 0 <= y < W and not seen[x, y] and g[x, y] == col:
                        seen[x, y] = True
                        stack.append((x, y))
            out.append((np.array(cells), int(col)))
    return out
