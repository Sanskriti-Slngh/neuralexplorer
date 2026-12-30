"""Task 7B: structural flood-fill families and episodes (TASK7A_DESIGN.md section 4; TASK7B_PREREG.md section 2).

Every episode uses the SAME function as Task 5D-R: fill (colour 2) every empty (colour 0) cell 4-connected to the
single seed (colour 2), walls are colour 5. Episodes differ only in the DISTRIBUTION of instances: a structural
family f and episode-level parameters theta. Support and query instances are i.i.d. from P(x | f, theta).

Model-visible data are the grids (and, for support instances, their targets). Family names, theta, BFS distances
and every other field of Episode.meta are research-only: no function in srsi_meta/flood_adapt.py accepts them.

flood(), has_unreachable() and ghash() are bit-identical to scripts/task5dr.py (tested), so 5D-R grids can be
excluded by hash. base_instance() reproduces the 5D-R training distribution (sides 3-6, wall density U(0.15, 0.5),
stratified over the 5D-R difficulty bins) for retention data.
"""
from __future__ import annotations

import hashlib
from dataclasses import dataclass, field

import numpy as np

WALL, SEED, FILL = 5, 2, 2
BINS = [(1, 2), (3, 4), (5, 6), (7, 8), (9, 99)]
TRAIN_FAMILIES = ("R", "SH", "RM", "DN")
VAL_OUT_FAMILIES = ("DG",)
TEST_OUT_FAMILIES = ("SV", "SP")
ALL_FAMILIES = TRAIN_FAMILIES + VAL_OUT_FAMILIES + TEST_OUT_FAMILIES
HARD_D = {"SH": 14}                     # hard split: horizontal serpentines with BFS distance >= 14
MAX_TRIES = 20_000


class SamplingError(RuntimeError):
    pass


class _Either:
    """Membership in either of two hash collections (avoids copying a large exclusion set per episode)."""

    def __init__(self, a, b):
        self.a, self.b = a, b

    def __contains__(self, h):
        return h in self.a or h in self.b


def rng(*key):
    return np.random.default_rng(int.from_bytes(hashlib.sha256("|".join(map(str, ("t7",) + key)).encode()).digest()[:8], "little"))


def ghash(g):
    """Identical to scripts/task5dr._ghash (shape + int8 bytes)."""
    return hashlib.sha1(np.array(g.shape, np.int16).tobytes() + g.astype(np.int8).tobytes()).hexdigest()


def flood(g):
    """(target, BFS distance d): identical to scripts/task5dr.flood."""
    H, W = g.shape
    (r, c), = np.argwhere(g == SEED)
    dist = -np.ones((H, W), int); dist[r, c] = 0; q = [(r, c)]
    for a, b in q:
        for da, db in ((1, 0), (-1, 0), (0, 1), (0, -1)):
            x, y = a + da, b + db
            if 0 <= x < H and 0 <= y < W and g[x, y] == 0 and dist[x, y] < 0:
                dist[x, y] = dist[a, b] + 1; q.append((x, y))
    out = g.copy(); out[(dist > 0)] = FILL
    return out, int(dist.max())


def has_unreachable(g):
    y, _ = flood(g)
    return bool(((g == 0) & (y == 0)).any())


# ---------------------------------------------------------------- families: theta and wall layouts (no seed yet)
def _sides(r, lo, hi):
    return int(r.integers(lo, hi + 1)), int(r.integers(lo, hi + 1))


def _serpentine(r, th, H, W):
    g = np.zeros((H, W), np.int8)
    for j, row in enumerate(range(1, H, 2)):
        g[row, :] = WALL
        if r.random() < th["p_closed"]:
            continue                                                     # closed corridor: an unreachable region
        if th["gaps"] == "alternating":
            gap = (W - 1 - int(r.integers(0, 2))) if j % 2 == 0 else int(r.integers(0, 2))
        else:
            gap = int(r.integers(0, W))
        g[row, gap] = 0
    if th["p_block"] > 0:
        g[(g == 0) & (r.random((H, W)) < th["p_block"])] = WALL
    return g


def _rooms(r, th, H, W):
    g = np.where(r.random((H, W)) < th["clutter"], WALL, 0).astype(np.int8)
    c = int(r.integers(2, W - 2)); g[:, c] = WALL
    if r.random() < th["p_door"]:
        g[int(r.integers(0, H)), c] = 0
    if th["partition"] == "vh":
        rr = int(r.integers(2, H - 2)); g[rr, :] = WALL
        for side in (np.arange(0, c), np.arange(c + 1, W)):
            if len(side) and r.random() < th["p_door"]:
                g[rr, int(r.choice(side))] = 0
    return g


def _diagonal(r, th, H, W):
    rr, cc = np.mgrid[:H, :W]
    g = np.where(((rr - cc + th["offset"]) % th["period"] == 0) & (r.random((H, W)) > th["gap_rate"]), WALL, 0).astype(np.int8)
    return g[:, ::-1].copy() if th["orient"] == "anti" else g


def _spiral(r, th, H, W):
    """A rectangular wall ring at offset 1 with at most one door, a solid core when the interior allows it, and
    (spiral variant) a radial wall across the outer corridor, which turns it into a long C-shaped path."""
    g = np.zeros((H, W), np.int8)
    g[1, 1:W - 1] = WALL; g[H - 2, 1:W - 1] = WALL; g[1:H - 1, 1] = WALL; g[1:H - 1, W - 2] = WALL
    ring = [(1, c) for c in range(2, W - 2)] + [(H - 2, c) for c in range(2, W - 2)] + [(rw, 1) for rw in range(2, H - 2)] + [(rw, W - 2) for rw in range(2, H - 2)]
    if ring and r.random() < th["p_door"]:
        a, b = ring[int(r.integers(len(ring)))]; g[a, b] = 0
    if th["core"] and H >= 6 and W >= 6:
        g[3:H - 3, 3:W - 3] = WALL
    if th["spiral"]:
        side = int(r.integers(4))
        if side == 0:
            g[0, int(r.integers(1, W - 1))] = WALL
        elif side == 1:
            g[H - 1, int(r.integers(1, W - 1))] = WALL
        elif side == 2:
            g[int(r.integers(1, H - 1)), 0] = WALL
        else:
            g[int(r.integers(1, H - 1)), W - 1] = WALL
    return g


def _random(r, th, H, W):
    return np.where(r.random((H, W)) < th["rho"], WALL, 0).astype(np.int8)


def sample_theta(fam, r):
    if fam == "R":
        return {"rho": float(r.uniform(0.15, 0.45)), "size": str(r.choice(["small", "large"]))}
    if fam == "DN":
        return {"rho": float(r.uniform(0.45, 0.6))}
    if fam in ("SH", "SV"):
        return {"gaps": str(r.choice(["alternating", "random"])), "p_closed": float(r.choice([0.1, 0.3])), "p_block": float(r.choice([0.0, 0.1]))}
    if fam == "RM":
        return {"partition": str(r.choice(["v", "vh"])), "p_door": float(r.choice([0.5, 0.8])), "clutter": float(r.choice([0.05, 0.12]))}
    if fam == "DG":
        p = int(r.choice([3, 4]))
        return {"period": p, "offset": int(r.integers(0, p)), "orient": str(r.choice(["main", "anti"])), "gap_rate": float(r.choice([0.15, 0.3]))}
    if fam == "SP":
        return {"p_door": float(r.choice([0.6, 0.9])), "core": bool(r.random() < 0.5), "spiral": bool(r.random() < 0.5)}
    raise KeyError(fam)


def walls(fam, th, r):
    if fam == "R":
        H, W = _sides(r, 4, 5) if th["size"] == "small" else _sides(r, 5, 6)
        return _random(r, th, H, W)
    if fam == "DN":
        return _random(r, th, *_sides(r, 4, 6))
    if fam == "SH":
        return _serpentine(r, th, *_sides(r, 5, 6))
    if fam == "SV":
        H, W = _sides(r, 5, 6)
        return _serpentine(r, th, W, H).T.copy()                         # SH transposed: vertical corridors
    if fam == "RM":
        return _rooms(r, th, *_sides(r, 5, 6))
    if fam == "DG":
        return _diagonal(r, th, *_sides(r, 4, 6))
    if fam == "SP":
        return _spiral(r, th, *_sides(r, 5, 6))
    raise KeyError(fam)


def sample_instance(fam, th, r, need_unreachable, exclude=frozenset(), d_min=2, tries=MAX_TRIES):
    """(grid, target, d, unreachable, rejected-by-exclusion count). Constraints: d >= d_min; if need_unreachable,
    some empty cell is not connected to the seed; the grid hash is not in `exclude`."""
    rej = 0
    for _ in range(tries):
        g = walls(fam, th, r)
        free = np.argwhere(g == 0)
        if len(free) < 2:
            continue
        a, b = free[r.integers(len(free))]; g[a, b] = SEED
        y, d = flood(g)
        if d < d_min:
            continue
        unr = bool(((g == 0) & (y == 0)).any())
        if need_unreachable and not unr:
            continue
        if ghash(g) in exclude:
            rej += 1; continue
        return g, y.astype(np.int8), d, unr, rej
    raise SamplingError(f"{fam} {th}: no instance after {tries} tries")


def base_instance(r, b, exclude=frozenset()):
    """The 5D-R training distribution (scripts/task5dr.sample_flood) in difficulty bin b; for retention data."""
    lo, hi = BINS[b]; rej = 0
    while True:
        H, W = int(r.integers(3, 7)), int(r.integers(3, 7))
        g = np.where(r.random((H, W)) < r.uniform(0.15, 0.5), WALL, 0).astype(np.int8)
        free = np.argwhere(g == 0)
        if len(free) < 2:
            continue
        a, c = free[r.integers(len(free))]; g[a, c] = SEED
        y, d = flood(g)
        if lo <= d <= hi:
            if ghash(g) in exclude:
                rej += 1; continue
            return g, y.astype(np.int8), d, rej


# ---------------------------------------------------------------- episodes
@dataclass
class Episode:
    support: list                       # [(grid, target)], model-visible (support targets are given to the learner)
    query: list                         # [(grid, target)], held: never passed to adaptation
    meta: dict = field(default_factory=dict)   # RESEARCH-ONLY: family, theta, distances, unreachable flags


def make_episode(key, fam, n_S, n_Q, exclude=frozenset(), hard=False, max_theta=20):
    """Episode `key` of family `fam`. Even-indexed support and query instances must contain unreachable empty cells
    (>= 50% per set, so fill-everything cannot solve the episode). hard=True: d >= HARD_D[fam] for every instance.
    Instances are distinct within the episode. If theta is infeasible, a new theta is drawn (recorded)."""
    r = rng("episode", *key, fam, "hard" if hard else "std")
    d_min = HARD_D[fam] if hard else 2
    for attempt in range(max_theta):
        th = sample_theta(fam, r)
        try:
            seen, sets, info, rej = set(), [], [], 0
            for n in (n_S, n_Q):
                out = []
                for i in range(n):
                    g, y, d, unr, k = sample_instance(fam, th, r, need_unreachable=(i % 2 == 0), exclude=_Either(exclude, seen), d_min=d_min,
                                                      tries=MAX_TRIES if not hard else 4 * MAX_TRIES)
                    seen.add(ghash(g)); out.append((g, y)); info.append((d, unr)); rej += k
                sets.append(out)
            meta = {"family": fam, "theta": th, "key": list(map(str, key)), "hard": hard, "theta_attempts": attempt + 1,
                    "d_support": [x[0] for x in info[:n_S]], "d_query": [x[0] for x in info[n_S:]],
                    "unreachable_support": [x[1] for x in info[:n_S]], "unreachable_query": [x[1] for x in info[n_S:]],
                    "rejected_by_exclusion_or_duplicate": rej}
            return Episode(sets[0], sets[1], meta)
        except SamplingError:
            continue
    raise SamplingError(f"episode {key} {fam}: no feasible theta")


def train_episode(fam, idx, n_S, n_Q, exclude):
    """Meta-training / external-training stream: episode idx of family fam (infinite, deterministic)."""
    return make_episode(("train", fam, idx), fam, n_S, n_Q, exclude)


def episode_hashes(ep):
    return [ghash(g) for g, _ in ep.support + ep.query]


def base_episode(key, n_S, n_Q, exclude=frozenset()):
    """Family B (Task 7-PoC): an episode from the 5D-R base distribution (sides 3-6, wall density U(0.15, 0.5),
    stratified over the 5D-R difficulty bins), so three-sided grids are covered in meta-training. No unreachable
    constraint (the base distribution is used as it is). Distinct instances within the episode; exclusion by hash."""
    r = rng("base_episode", *key)
    seen, sets, info, rej = set(), [], [], 0
    for n in (n_S, n_Q):
        out = []
        for i in range(n):
            g, y, d, k = base_instance(r, i % 5, exclude=_Either(exclude, seen))
            seen.add(ghash(g)); out.append((g, y)); info.append((d, min(g.shape) == 3)); rej += k
        sets.append(out)
    meta = {"family": "B", "theta": {}, "key": list(map(str, key)), "hard": False,
            "d_support": [x[0] for x in info[:n_S]], "d_query": [x[0] for x in info[n_S:]],
            "three_sided_support": [x[1] for x in info[:n_S]], "three_sided_query": [x[1] for x in info[n_S:]],
            "rejected_by_exclusion_or_duplicate": rej}
    return Episode(sets[0], sets[1], meta)
