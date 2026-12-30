"""ARC-Mini v3 task families (TASK9B_DESIGN.md revision 2, section 3). Hidden programs over generic arc-dsl primitives (D) and
numpy; nothing here is ever model-visible except the grids an episode produces.

A Family defines, for a structural regime `struct`:
    sample_slots(rng, struct)          the hidden rule parameters (the "program" instance)
    sample_input(rng, slots, struct)   an input grid (numpy int8) or None
    apply(slots, g)                    the output grid or None (invalid)
    hypotheses(slots, struct, demos)   the family's rule hypotheses used by the identifiability check
    program(slots)                     a hidden program description (privileged; never model input)
    meta(slots, g)                     research-only metadata (e.g. naive / shortcut depth)
Grids are <= 10 x 10 (v2 ARC-Mini policy); outputs larger than 10 x 10 are invalid.
"""
from __future__ import annotations

import itertools

import numpy as np

from srsi_arcmini.dsl import D, N, T
from srsi_arcmini.sampling import blob, colours, components, place, rect, sparse

MAXS = 10
GEOM = ["rot90", "rot180", "rot270", "hmirror", "vmirror", "dmirror", "cmirror"]
DIR4 = {"down": (1, 0), "up": (-1, 0), "right": (0, 1), "left": (0, -1)}
DIR8 = {**DIR4, "dr": (1, 1), "dl": (1, -1), "ur": (-1, 1), "ul": (-1, -1)}


def geom(e, g):
    return N(getattr(D, e)(T(g)))


def valid(o):
    return o is not None and 1 <= o.shape[0] <= MAXS and 1 <= o.shape[1] <= MAXS


class Family:
    name = ""; level = 0; tags = (); prereq = ()
    structs = {"base": {}}

    def hypotheses(self, slots, struct, demos):
        return []

    def meta(self, slots, g):
        return {"naive_depth": 1, "shortcut_depth": 1}

    def program(self, slots):
        return (self.name, tuple(sorted((k, str(v)) for k, v in slots.items())))


# ================================================================ L1 fundamental operations
class Geom(Family):
    name, level, tags = "geom", 1, ("geom",)
    EXCLUDE = set()                                    # filled by the leak audit (D2), e.g. a family-alone equivalence

    def sample_slots(self, rng, st):
        return {"e": str(rng.choice([e for e in GEOM if e not in self.EXCLUDE]))}

    def sample_input(self, rng, sl, st):
        h, w = int(rng.integers(3, 9)), int(rng.integers(3, 9))
        if sl["e"] in ("dmirror", "cmirror", "rot90", "rot270") and rng.random() < 0.5:
            w = h
        return sparse(rng, h, w, rng.uniform(0.3, 0.6), colours(rng, int(rng.integers(2, 5))))

    def apply(self, sl, g):
        return geom(sl["e"], g)

    def hypotheses(self, sl, st, demos):
        return [{"e": e} for e in GEOM if e not in self.EXCLUDE]


class ColMap(Family):
    name, level, tags = "colmap", 1, ("recolour_map",)

    def sample_slots(self, rng, st):
        src = colours(rng, int(rng.integers(2, 4))); dst = colours(rng, len(src))
        return {"map": {int(a): int(b) for a, b in zip(src, dst) if a != b} or {int(src[0]): int((src[0] % 9) + 1)}}

    def sample_input(self, rng, sl, st):
        cols = list(sl["map"]) + colours(rng, 1, exclude=list(sl["map"]))
        return sparse(rng, int(rng.integers(3, 9)), int(rng.integers(3, 9)), rng.uniform(0.3, 0.6), cols)

    def apply(self, sl, g):
        o = g.copy()
        for a, b in sl["map"].items():
            o[g == a] = b
        return o

    def identifiable(self, sl, demos, query):
        seen = set(np.unique(np.concatenate([a.reshape(-1) for a, _ in demos])))
        return set(np.unique(query)) <= seen

    def query_determined_by_family(self, sl, demos, query):
        return False                                   # the map itself is the rule: never determined without demos


class Translate(Family):
    name, level, tags = "translate", 1, ("move",)

    def sample_slots(self, rng, st):
        while True:
            dy, dx = int(rng.integers(-2, 3)), int(rng.integers(-2, 3))
            if (dy, dx) != (0, 0):
                return {"d": (dy, dx)}

    def sample_input(self, rng, sl, st):
        H, W = int(rng.integers(5, 11)), int(rng.integers(5, 11))
        r = place(rng, H, W, [blob(rng, 3, 3) for _ in range(int(rng.integers(1, 4)))], colours(rng, 3), margin=2)
        return None if r is None else r[0]

    def apply(self, sl, g):
        dy, dx = sl["d"]; H, W = g.shape; o = np.zeros_like(g)
        rr, cc = np.nonzero(g)
        if ((rr + dy < 0) | (rr + dy >= H) | (cc + dx < 0) | (cc + dx >= W)).any():
            return None
        o[rr + dy, cc + dx] = g[rr, cc]
        return o

    def hypotheses(self, sl, st, demos):
        return [{"d": (a, b)} for a in range(-2, 3) for b in range(-2, 3) if (a, b) != (0, 0)]


class SelectCrop(Family):
    name, level, tags = "select_crop", 1, ("crop",)
    CRIT = ["largest", "smallest", "topmost", "leftmost"]

    def sample_slots(self, rng, st):
        return {"crit": str(rng.choice(self.CRIT))}

    def sample_input(self, rng, sl, st):
        H, W = int(rng.integers(6, 11)), int(rng.integers(6, 11))
        r = place(rng, H, W, [blob(rng, int(rng.integers(1, 4)), int(rng.integers(1, 4)), n_min=1) for _ in range(int(rng.integers(2, 5)))], colours(rng, 4))
        return None if r is None else r[0]

    def apply(self, sl, g):
        objs = components(g, diag=True)
        if len(objs) < 2:
            return None
        key = {"largest": lambda o: -len(o[0]), "smallest": lambda o: len(o[0]), "topmost": lambda o: o[0][:, 0].min(), "leftmost": lambda o: o[0][:, 1].min()}[sl["crit"]]
        ks = sorted(key(o) for o in objs)
        if ks[0] == ks[1]:
            return None                                # ambiguous selection
        cells, _ = min(objs, key=key); r0, c0 = cells.min(0); r1, c1 = cells.max(0)
        return g[r0:r1 + 1, c0:c1 + 1].copy()

    def hypotheses(self, sl, st, demos):
        return [{"crit": c} for c in self.CRIT]


class CountBar(Family):
    name, level, tags = "count_bar", 1, ("count",)
    WHAT = ["objects", "colours", "cells_of_most_common"]

    def sample_slots(self, rng, st):
        return {"what": str(rng.choice(self.WHAT)), "oc": int(rng.integers(1, 10))}

    def sample_input(self, rng, sl, st):
        H, W = int(rng.integers(5, 10)), int(rng.integers(5, 10))
        r = place(rng, H, W, [blob(rng, 2, 2, n_min=1) for _ in range(int(rng.integers(1, 6)))], [int(c) for c in rng.choice(range(1, 10), 5)])
        return None if r is None else r[0]

    def apply(self, sl, g):
        if sl["what"] == "objects":
            n = len(components(g, diag=True))
        elif sl["what"] == "colours":
            n = len(set(np.unique(g)) - {0})
        else:
            v, c = np.unique(g[g != 0], return_counts=True); n = int(c.max()) if len(c) else 0
        return np.full((1, n), sl["oc"], np.int8) if 1 <= n <= MAXS else None

    def hypotheses(self, sl, st, demos):
        return [{"what": w, "oc": c} for w in self.WHAT for c in range(1, 10)]


class Scale(Family):
    name, level, tags = "scale", 1, ("scale",)
    OPS = [("up", 2), ("up", 3), ("hup", 2), ("vup", 2)]

    def sample_slots(self, rng, st):
        return {"op": self.OPS[int(rng.integers(len(self.OPS)))]}

    def sample_input(self, rng, sl, st):
        k = sl["op"][1]; m = MAXS // k
        return sparse(rng, int(rng.integers(2, m + 1)), int(rng.integers(2, m + 1)), rng.uniform(0.3, 0.7), colours(rng, 3))

    def apply(self, sl, g):
        kind, k = sl["op"]
        return N({"up": D.upscale, "hup": D.hupscale, "vup": D.vupscale}[kind](T(g), k))

    def hypotheses(self, sl, st, demos):
        return [{"op": o} for o in self.OPS]


def ray_paint(g, seeds, dirs, stop_at_obstacle):
    o = g.copy(); H, W = g.shape; length = 0
    for (r, c, col) in seeds:
        for dy, dx in dirs:
            y, x, n = r + dy, c + dx, 0
            while 0 <= y < H and 0 <= x < W and (not stop_at_obstacle or g[y, x] == 0):
                if o[y, x] == 0:
                    o[y, x] = col
                y += dy; x += dx; n += 1
            length = max(length, n)
    return o, length


class RayBorder(Family):
    name, level, tags = "ray_border", 1, ("ray", "diag")
    SETS = {**{k: [v] for k, v in DIR8.items()}, "orth": list(DIR4.values()), "diag": [DIR8[k] for k in ("dr", "dl", "ur", "ul")]}

    def sample_slots(self, rng, st):
        return {"dirs": str(rng.choice(list(self.SETS)))}

    def sample_input(self, rng, sl, st):
        H, W = int(rng.integers(5, 11)), int(rng.integers(5, 11)); g = np.zeros((H, W), np.int8)
        for col in colours(rng, int(rng.integers(1, 3))):
            g[int(rng.integers(H)), int(rng.integers(W))] = col
        return g

    def apply(self, sl, g):
        seeds = [(int(r), int(c), int(g[r, c])) for r, c in zip(*np.nonzero(g))]
        return ray_paint(g, seeds, self.SETS[sl["dirs"]], False)[0]

    def hypotheses(self, sl, st, demos):
        return [{"dirs": d} for d in self.SETS]


class FillEnclosed(Family):
    name, level, tags = "fill_enclosed", 1, ("fill_region", "frame")

    def sample_slots(self, rng, st):
        return {"c": int(rng.integers(1, 10))}

    def sample_input(self, rng, sl, st):
        H, W = int(rng.integers(6, 11)), int(rng.integers(6, 11)); masks = []
        for _ in range(int(rng.integers(1, 3))):
            h, w = int(rng.integers(3, 6)), int(rng.integers(3, 6)); m = np.ones((h, w), bool); m[1:-1, 1:-1] = False; masks.append(m)
        r = place(rng, H, W, masks, colours(rng, 2, exclude=[sl["c"]]))
        return None if r is None else r[0]

    def apply(self, sl, g):
        o = g.copy()
        for cells, col in components(g):
            r0, c0 = cells.min(0); r1, c1 = cells.max(0)
            if r1 - r0 >= 2 and c1 - c0 >= 2:
                sub = o[r0 + 1:r1, c0 + 1:c1]; sub[sub == 0] = sl["c"]
        return o

    def hypotheses(self, sl, st, demos):
        return [{"c": c} for c in range(1, 10)]


class Boolean(Family):
    name, level, tags = "boolean", 1, ("boolean", "crop")
    OPS = ["and", "or", "xor", "andnot"]
    EXCLUDE = set()

    def sample_slots(self, rng, st):
        ops = [(o, c) for o in self.OPS for c in range(1, 10) if (o, c) not in self.EXCLUDE]
        o, c = ops[int(rng.integers(len(ops)))]
        return {"op": o, "oc": int(c), "axis": str(rng.choice(["h", "v"]))}

    def sample_input(self, rng, sl, st):
        h, w = int(rng.integers(3, 5)), int(rng.integers(3, 5)); a, b, sep = colours(rng, 3, exclude=[sl["oc"]])
        A = (rng.random((h, w)) < 0.5).astype(np.int8) * a; B = (rng.random((h, w)) < 0.5).astype(np.int8) * b
        s = np.full((h, 1), sep, np.int8) if sl["axis"] == "h" else np.full((1, w), sep, np.int8)
        return np.concatenate([A, s, B], 1 if sl["axis"] == "h" else 0)

    def apply(self, sl, g):
        if sl["axis"] == "h":
            w = (g.shape[1] - 1) // 2
            if g.shape[1] != 2 * w + 1:
                return None
            A, B = g[:, :w] != 0, g[:, w + 1:] != 0
        else:
            h = (g.shape[0] - 1) // 2
            if g.shape[0] != 2 * h + 1:
                return None
            A, B = g[:h] != 0, g[h + 1:] != 0
        m = {"and": A & B, "or": A | B, "xor": A ^ B, "andnot": A & ~B}[sl["op"]]
        return (m.astype(np.int8) * sl["oc"])

    def hypotheses(self, sl, st, demos):
        return [{"op": o, "oc": c, "axis": sl["axis"]} for o in self.OPS for c in range(1, 10)]


class Outline(Family):
    name, level, tags = "outline", 1, ("frame",)

    def sample_slots(self, rng, st):
        return {"mode": "hollow"} if rng.random() < 0.3 else {"mode": "border", "c": int(rng.integers(1, 10))}

    def sample_input(self, rng, sl, st):
        H, W = int(rng.integers(6, 11)), int(rng.integers(6, 11))
        r = place(rng, H, W, [rect(int(rng.integers(3, 5)), int(rng.integers(3, 5))) for _ in range(int(rng.integers(1, 3)))], colours(rng, 2, exclude=[sl.get("c", 0)]))
        return None if r is None else r[0]

    def apply(self, sl, g):
        o = g.copy()
        for cells, col in components(g):
            r0, c0 = cells.min(0); r1, c1 = cells.max(0)
            if sl["mode"] == "hollow":
                o[r0 + 1:r1, c0 + 1:c1] = 0
            else:
                o[r0, c0:c1 + 1] = o[r1, c0:c1 + 1] = sl["c"]; o[r0:r1 + 1, c0] = o[r0:r1 + 1, c1] = sl["c"]
        return o

    def hypotheses(self, sl, st, demos):
        return [{"mode": "hollow"}] + [{"mode": "border", "c": c} for c in range(1, 10)]


# ================================================================ L2 compositions
def op_apply(kind, p, g):
    if kind == "G":
        return geom(p, g)
    if kind == "C":
        a, b = p; o = g.copy(); o[g == a] = b; o[g == b] = a; return o
    if kind == "U":
        return N(D.upscale(T(g), 2)) if p == "up2" else N(D.hupscale(T(g), 2))
    if kind == "S":
        dy, dx = p; H, W = g.shape; o = np.zeros_like(g); rr, cc = np.nonzero(g)
        if ((rr + dy < 0) | (rr + dy >= H) | (cc + dx < 0) | (cc + dx >= W)).any():
            return None
        o[rr + dy, cc + dx] = g[rr, cc]; return o


def op_params(kind, g=None):
    if kind == "G":
        return list(GEOM)
    if kind == "C":
        cs = sorted(set(np.unique(g)) - {0}) if g is not None else list(range(1, 10))
        return [(int(a), int(b)) for a, b in itertools.combinations(cs, 2)]
    if kind == "U":
        return ["up2", "hup2"]
    if kind == "S":
        return list(DIR4.values())


class Seq2(Family):
    name, level, tags, prereq = "seq2", 2, ("compose",), ("geom", "colmap", "scale", "translate")
    structs = {"base": {"pairs": [("G", "C"), ("C", "U"), ("G", "U"), ("S", "C")]}, "heldout": {"pairs": [("G", "S"), ("U", "S")]}}

    def sample_slots(self, rng, st):
        t1, t2 = self.structs[st]["pairs"][int(rng.integers(len(self.structs[st]["pairs"])))]
        return {"t": (t1, t2), "p1": None, "p2": None, "_rng": int(rng.integers(1 << 30))}

    def sample_input(self, rng, sl, st):
        small = "U" in sl["t"]; h, w = (int(rng.integers(3, 6)), int(rng.integers(3, 6))) if small else (int(rng.integers(5, 10)), int(rng.integers(5, 10)))
        cols = colours(rng, 3)
        if "S" in sl["t"]:
            r = place(rng, h, w, [blob(rng, 2, 2) for _ in range(2)], cols[:2], margin=1); g = None if r is None else r[0]
        else:
            g = sparse(rng, h, w, rng.uniform(0.3, 0.6), cols)
        if g is not None and sl["p1"] is None:                        # parameters drawn once per episode, valid for its inputs
            prng = np.random.default_rng(sl["_rng"])
            for key, kind in (("p1", sl["t"][0]), ("p2", sl["t"][1])):
                ps = op_params(kind, g); sl[key] = ps[int(prng.integers(len(ps)))] if ps else None
        return g

    def apply(self, sl, g):
        if sl["p1"] is None or sl["p2"] is None:
            return None
        o = op_apply(sl["t"][0], sl["p1"], g)
        return None if o is None else op_apply(sl["t"][1], sl["p2"], o)

    def hypotheses(self, sl, st, demos):
        g = demos[0][0]
        return [{"t": (t1, t2), "p1": a, "p2": b, "_rng": 0} for t1, t2 in self.structs[st]["pairs"] for a in op_params(t1, g) for b in op_params(t2, g)]

    def program(self, sl):
        return ("seq2", sl["t"], str(sl["p1"]), str(sl["p2"]))


OBJ_OPS = ["hmirror", "vmirror", "rot180", "recolor"]


def objwise_apply(g, ops):
    o = np.zeros_like(g)
    for cells, col in components(g, diag=True):
        r0, c0 = cells.min(0); r1, c1 = cells.max(0); sub = g[r0:r1 + 1, c0:c1 + 1].copy()
        for op, c in ops:
            if op == "recolor":
                sub[sub != 0] = c
            elif op == "hollow":
                if sub.shape[0] > 2 and sub.shape[1] > 2:
                    sub[1:-1, 1:-1] = 0
            else:
                sub = geom(op, sub)
        if sub.shape != (r1 - r0 + 1, c1 - c0 + 1):
            return None
        region = o[r0:r1 + 1, c0:c1 + 1]; region[sub != 0] = sub[sub != 0]
    return o


class ObjWise(Family):
    name, level, tags, prereq = "objwise", 2, ("geom", "copy_object"), ("geom", "select_crop")
    EXCLUDE = set()                                    # (op, c) pairs removed by the leak audit

    def sample_slots(self, rng, st):
        op = str(rng.choice(OBJ_OPS))
        if op != "recolor":
            return {"op": op, "c": 0}
        cs = [c for c in range(1, 10) if ("recolor", c) not in self.EXCLUDE]; return {"op": op, "c": int(cs[int(rng.integers(len(cs)))])}

    def sample_input(self, rng, sl, st):
        H, W = int(rng.integers(6, 11)), int(rng.integers(6, 11))
        r = place(rng, H, W, [blob(rng, 3, 3, n_min=3) for _ in range(int(rng.integers(1, 4)))], colours(rng, 3, exclude=[sl["c"]]))
        return None if r is None else r[0]

    def apply(self, sl, g):
        return objwise_apply(g, [(sl["op"], sl["c"])])

    def hypotheses(self, sl, st, demos):
        return [{"op": o, "c": 0} for o in OBJ_OPS[:3]] + [{"op": "recolor", "c": c} for c in range(1, 10)]


class PanelMirror(Family):
    name, level, tags, prereq = "panel_mirror", 2, ("symmetry", "compose"), ("geom",)

    def sample_slots(self, rng, st):
        return {"op": str(rng.choice(["hmirror", "vmirror", "rot180", "identity"])), "axis": str(rng.choice(["h", "v"]))}

    def sample_input(self, rng, sl, st):
        return sparse(rng, int(rng.integers(2, 6)), int(rng.integers(2, 6)), rng.uniform(0.3, 0.7), colours(rng, 3))

    def apply(self, sl, g):
        o = g.copy() if sl["op"] == "identity" else geom(sl["op"], g)
        return np.concatenate([g, o], 1 if sl["axis"] == "h" else 0)

    def hypotheses(self, sl, st, demos):
        return [{"op": o, "axis": a} for o in ("hmirror", "vmirror", "rot180", "identity") for a in ("h", "v")]


def notched(rng):
    """4x4 square with one corner removed: hollowing leaves an asymmetric ring, so hmirror / vmirror / rot180 stay visible
    (a hollowed 3x3 square is invariant under all three, which made the geometric part of a hollow pair unobservable)."""
    m = rect(4, 4); r, c = [(0, 0), (0, 3), (3, 0), (3, 3)][int(rng.integers(4))]; m[r, c] = False; return m


class ObjWise2(Family):
    name, level, tags, prereq = "objwise2", 2, ("compose", "copy_object"), ("objwise", "outline")
    structs = {"base": {"pairs": [("hmirror", "recolor"), ("rot180", "hollow")]}, "heldout": {"pairs": [("vmirror", "hollow"), ("rot180", "recolor")]}}

    def sample_slots(self, rng, st):
        a, b = self.structs[st]["pairs"][int(rng.integers(2))]; return {"ops": (a, b), "c": int(rng.integers(1, 10)) if "recolor" in (a, b) else 0}

    def sample_input(self, rng, sl, st):
        H, W = int(rng.integers(6, 11)), int(rng.integers(6, 11))
        shapes = [notched(rng) if "hollow" in sl["ops"] else blob(rng, 3, 3, n_min=3) for _ in range(int(rng.integers(1, 3)))]
        r = place(rng, H, W, shapes, colours(rng, 2, exclude=[sl["c"]]))
        return None if r is None else r[0]

    def apply(self, sl, g):
        return objwise_apply(g, [(op, sl["c"]) for op in sl["ops"]])

    def hypotheses(self, sl, st, demos):
        return [{"ops": (a, b), "c": c} for a, b in self.structs[st]["pairs"] for c in (range(1, 10) if "recolor" in (a, b) else [0])]


# ================================================================ L3 computational shortcuts
def k_panel(k, W, sep=5, col=8):
    top = np.zeros((1, W), np.int8); top[0, :k] = col
    return np.concatenate([top, np.full((1, W), sep, np.int8)], 0)


def roll(g, k, axis):
    return np.roll(g, k, axis=axis)


class RepeatK(Family):
    name, level, tags, prereq = "repeat_k", 3, ("geom", "count"), ("geom", "count_bar")
    structs = {"base": {"k": (1, 3)}, "heldout": {"k": (4, 9)}}
    OPS = ["rot90", "roll_right", "roll_down"]

    def sample_slots(self, rng, st):
        return {"op": str(rng.choice(self.OPS))}

    def sample_input(self, rng, sl, st):
        lo, hi = self.structs[st]["k"]; k = int(rng.integers(lo, hi + 1)); s = int(rng.integers(3, 7)); W = max(s, k)
        main = np.zeros((s, W), np.int8); main[:, :s] = sparse(rng, s, s, 0.5, colours(rng, 3, exclude=[5, 8]))
        return np.concatenate([k_panel(k, W), main], 0)

    def apply(self, sl, g):
        k = int((g[0] == 8).sum()); s = g.shape[0] - 2; m = g[2:, :s]
        if m.shape != (s, s) or k < 1:
            return None
        if sl["op"] == "rot90":
            return np.rot90(m, -(k % 4)).copy()
        return roll(m, k, 1 if sl["op"] == "roll_right" else 0)

    def hypotheses(self, sl, st, demos):
        return [{"op": o} for o in self.OPS]

    def meta(self, sl, g):
        k = int((g[0] == 8).sum()); order = 4 if sl["op"] == "rot90" else g.shape[0] - 2
        return {"k": k, "naive_depth": k, "shortcut_depth": 1, "k_mod_order": k % order}


class Gravity(Family):
    name, level, tags, prereq = "gravity", 3, ("move", "ray"), ("translate", "propagate_short")
    structs = {"base": {"H": (4, 6), "min_fall": 1, "max_fall": 4}, "heldout": {"H": (8, 10), "min_fall": 5, "max_fall": 99}}

    def sample_slots(self, rng, st):
        return {"dir": str(rng.choice(list(DIR4)))}

    def sample_input(self, rng, sl, st):
        lo, hi = self.structs[st]["H"]; H = W = int(rng.integers(lo, hi + 1))
        r = place(rng, H, W, [rect(1, 1) for _ in range(int(rng.integers(2, 5)))], colours(rng, 3, exclude=[5]))
        if r is None:
            return None
        g = r[0]; obs = (rng.random((H, W)) < 0.08) & (g == 0); g[obs] = 5
        return g

    def apply(self, sl, g):
        dy, dx = DIR4[sl["dir"]]; o = g.copy(); H, W = g.shape; mov = [(r, c) for r, c in zip(*np.nonzero((g != 0) & (g != 5)))]
        mov.sort(key=lambda rc: -(rc[0] * dy + rc[1] * dx)); fall = 0
        for r, c in mov:
            col = o[r, c]; o[r, c] = 0; y, x, n = r, c, 0
            while 0 <= y + dy < H and 0 <= x + dx < W and o[y + dy, x + dx] == 0:
                y += dy; x += dx; n += 1
            o[y, x] = col; fall = max(fall, n)
        self._last_fall = fall
        return o

    def hypotheses(self, sl, st, demos):
        return [{"dir": d} for d in DIR4]

    def meta(self, sl, g):
        self.apply(sl, g); return {"max_fall": self._last_fall, "naive_depth": self._last_fall, "shortcut_depth": 1}

    def accept_instance(self, sl, st, g, o):
        f = getattr(self, "_last_fall", 0); return self.structs[st]["min_fall"] <= f <= self.structs[st]["max_fall"]


class Propagate(Family):
    name, level, tags, prereq = "propagate", 3, ("ray",), ("ray_border",)
    structs = {"base": {"H": (4, 6), "min_len": 1, "max_len": 4}, "heldout": {"H": (8, 10), "min_len": 5, "max_len": 99}}

    def sample_slots(self, rng, st):
        return {"dir": str(rng.choice(list(DIR8)))}

    def sample_input(self, rng, sl, st):
        lo, hi = self.structs[st]["H"]; H = W = int(rng.integers(lo, hi + 1)); g = np.zeros((H, W), np.int8)
        g[(rng.random((H, W)) < 0.08)] = 5
        for col in colours(rng, 2, exclude=[5]):
            g[int(rng.integers(H)), int(rng.integers(W))] = col
        return g

    def apply(self, sl, g):
        seeds = [(int(r), int(c), int(g[r, c])) for r, c in zip(*np.nonzero((g != 0) & (g != 5)))]
        o, n = ray_paint(g, seeds, [DIR8[sl["dir"]]], True); self._last_len = n
        return o

    def hypotheses(self, sl, st, demos):
        return [{"dir": d} for d in DIR8]

    def meta(self, sl, g):
        self.apply(sl, g); return {"ray_len": self._last_len, "naive_depth": self._last_len, "shortcut_depth": 1}

    def accept_instance(self, sl, st, g, o):
        n = getattr(self, "_last_len", 0); return self.structs[st]["min_len"] <= n <= self.structs[st]["max_len"]


class Periodic(Family):
    name, level, tags, prereq = "periodic", 3, ("periodic", "tile"), ("scale",)
    structs = {"base": {"p": (2, 3)}, "heldout": {"p": (4, 4)}}        # p = 5 needs width >= 11 > 10

    def sample_slots(self, rng, st):
        return {"axis": str(rng.choice(["rows", "cols"]))}

    def sample_input(self, rng, sl, st):
        lo, hi = self.structs[st]["p"]; p = int(rng.integers(lo, hi + 1)); L = int(rng.integers(2 * p + 1, MAXS + 1)); n = int(rng.integers(2, 6))
        full = np.stack([np.tile(rng.integers(1, 10, p), L // p + 1)[:L] for _ in range(n)]).astype(np.int8)
        g = full.copy(); g[:, int(rng.integers(2 * p, L)):] = 0
        return g if sl["axis"] == "rows" else g.T.copy()

    def apply(self, sl, g):
        x = g if sl["axis"] == "rows" else g.T; o = x.copy()
        for i, row in enumerate(x):
            nz = int((row != 0).sum())
            if nz == 0 or (row[nz:] != 0).any():
                return None
            for p in range(1, nz // 2 + 1):
                if all(row[j] == row[j % p] for j in range(nz)):
                    break
            else:
                return None
            o[i] = [row[j % p] for j in range(len(row))]
        return o if sl["axis"] == "rows" else o.T.copy()

    def hypotheses(self, sl, st, demos):
        return [{"axis": a} for a in ("rows", "cols")]

    def _periods(self, sl, g):
        x = g if sl["axis"] == "rows" else g.T; ps = []
        for row in x:
            nz = int((row != 0).sum()); ps.append(next(p for p in range(1, nz + 1) if all(row[j] == row[j % p] for j in range(nz))))
        return ps

    def meta(self, sl, g):
        ps = self._periods(sl, g); return {"period_max": max(ps), "period_min": min(ps), "naive_depth": 1, "shortcut_depth": 1}

    def accept_instance(self, sl, st, g, o):
        lo, hi = self.structs[st]["p"]; return all(lo <= p <= hi for p in self._periods(sl, g))     # true minimal period in range


class DilateK(Family):
    name, level, tags, prereq = "dilate_k", 3, ("count", "fill_region"), ("count_bar",)
    structs = {"base": {"k": (1, 3)}}

    def sample_slots(self, rng, st):
        return {"metric": str(rng.choice(["cheb", "manh"]))}

    def sample_input(self, rng, sl, st):
        lo, hi = self.structs[st]["k"]; k = int(rng.integers(lo, hi + 1)); H = W = int(rng.integers(7, 11)); m = np.zeros((H - 2, W), np.int8)
        for col in colours(rng, 2, exclude=[5, 8]):
            m[int(rng.integers(H - 2)), int(rng.integers(W))] = col
        return np.concatenate([k_panel(k, W), m], 0)

    def apply(self, sl, g):
        k = int((g[0] == 8).sum()); m = g[2:]; o = m.copy(); H, W = m.shape
        for r, c in zip(*np.nonzero(m)):
            for y in range(max(0, r - k), min(H, r + k + 1)):
                for x in range(max(0, c - k), min(W, c + k + 1)):
                    if (sl["metric"] == "cheb" or abs(y - r) + abs(x - c) <= k) and o[y, x] == 0:
                        o[y, x] = m[r, c]
        return o

    def hypotheses(self, sl, st, demos):
        return [{"metric": m} for m in ("cheb", "manh")]

    def meta(self, sl, g):
        k = int((g[0] == 8).sum()); return {"k": k, "naive_depth": k, "shortcut_depth": 1}


class SymComplete(Family):
    name, level, tags, prereq = "sym_complete", 3, ("symmetry",), ("geom",)
    structs = {"base": {"syms": ["hmirror", "vmirror"]}, "heldout": {"syms": ["rot180"]}}

    def sample_slots(self, rng, st):
        return {"sym": str(rng.choice(self.structs[st]["syms"]))}

    def sample_input(self, rng, sl, st):
        H, W = int(rng.integers(4, 9)), int(rng.integers(4, 9)); base = rng.integers(1, 10, (H, W)).astype(np.int8)
        I = np.arange(H * W).reshape(H, W); SI = {"hmirror": np.flipud, "vmirror": np.fliplr, "rot180": lambda a: np.rot90(a, 2)}[sl["sym"]](I)
        full = base.reshape(-1)[np.minimum(I, SI).reshape(-1)].reshape(H, W)           # full[x] = base[min(x, S(x))]: exactly S-symmetric
        if not np.array_equal(geom(sl["sym"], full), full):
            return None
        for e in ("hmirror", "vmirror", "rot180"):
            if e != sl["sym"] and np.array_equal(geom(e, full), full):
                return None                                           # symmetric under a second operation: ambiguous
        g = full.copy(); h, w = int(rng.integers(1, max(2, H // 2))), int(rng.integers(1, max(2, W // 2)))
        r, c = int(rng.integers(0, H - h + 1)), int(rng.integers(0, W - w + 1)); g[r:r + h, c:c + w] = 0
        mirror = geom(sl["sym"], (g != 0).astype(np.int8))
        if (mirror[r:r + h, c:c + w] == 0).any():
            return None                                               # every hole cell must be recoverable from its mirror image
        return g

    def apply(self, sl, g):
        m = geom(sl["sym"], g); o = g.copy(); o[o == 0] = m[o == 0]
        return o if not (o == 0).any() else None

    def hypotheses(self, sl, st, demos):
        return [{"sym": s} for s in ("hmirror", "vmirror", "rot180")]


# ================================================================ L4 conditional reasoning
def pred(name, cells, g):
    r0, c0 = cells.min(0); r1, c1 = cells.max(0); H, W = g.shape
    if name == "size_ge3":
        return len(cells) >= 3
    if name == "touches_border":
        return r0 == 0 or c0 == 0 or r1 == H - 1 or c1 == W - 1
    if name == "is_rect":
        return len(cells) == (r1 - r0 + 1) * (c1 - c0 + 1) and len(cells) > 1
    raise ValueError(name)


class CondRecolor(Family):
    name, level, tags, prereq = "cond_recolor", 4, ("recolour_prop",), ("select_crop", "count_bar")
    structs = {"base": {"preds": ["size_ge3", "touches_border"]}, "heldout": {"preds": ["is_rect"]}}

    def sample_slots(self, rng, st):
        a, b = colours(rng, 2, exclude=[1]); return {"p": str(rng.choice(self.structs[st]["preds"])), "a": a, "b": b}

    def sample_input(self, rng, sl, st):
        H, W = int(rng.integers(6, 11)), int(rng.integers(6, 11))
        shapes = [rect(int(rng.integers(1, 3)), int(rng.integers(1, 3))) if rng.random() < 0.5 else blob(rng, 3, 3, n_min=1) for _ in range(int(rng.integers(3, 6)))]
        r = place(rng, H, W, shapes, [1] * len(shapes))
        return None if r is None else r[0]

    def apply(self, sl, g):
        o = g.copy(); objs = components(g, diag=True); vals = [pred(sl["p"], c, g) for c, _ in objs]
        if all(vals) or not any(vals):
            return None
        for (cells, _), v in zip(objs, vals):
            o[cells[:, 0], cells[:, 1]] = sl["a"] if v else sl["b"]
        return o

    def hypotheses(self, sl, st, demos):
        cs = sorted(set(np.unique(np.concatenate([b.reshape(-1) for _, b in demos]))) - {0})
        return [{"p": p, "a": a, "b": b} for p in ("size_ge3", "touches_border", "is_rect") for a in cs for b in cs if a != b]


class CondGlobal(Family):
    name, level, tags, prereq = "cond_global", 4, ("count", "geom"), ("count_bar", "geom")

    def sample_slots(self, rng, st):
        e1, e2 = rng.choice(["hmirror", "vmirror", "rot180"], 2, replace=False); return {"even": str(e1), "odd": str(e2)}

    def sample_input(self, rng, sl, st):
        H, W = int(rng.integers(5, 10)), int(rng.integers(5, 10))
        r = place(rng, H, W, [blob(rng, 2, 2, n_min=1) for _ in range(int(rng.integers(1, 6)))], colours(rng, 3))
        return None if r is None else r[0]

    def apply(self, sl, g):
        return geom(sl["even"] if len(components(g, diag=True)) % 2 == 0 else sl["odd"], g)

    def hypotheses(self, sl, st, demos):
        return [{"even": a, "odd": b} for a in ("hmirror", "vmirror", "rot180") for b in ("hmirror", "vmirror", "rot180") if a != b]


class SelectPred(Family):
    name, level, tags, prereq = "select_pred", 4, ("crop",), ("select_crop",)
    structs = {"base": {"preds": ["size_ge3", "touches_border"]}, "heldout": {"preds": ["is_rect"]}}

    def sample_slots(self, rng, st):
        return {"p": str(rng.choice(self.structs[st]["preds"]))}

    def sample_input(self, rng, sl, st):
        H, W = int(rng.integers(6, 11)), int(rng.integers(6, 11))
        shapes = [rect(int(rng.integers(1, 3)), int(rng.integers(1, 3))) if rng.random() < 0.5 else blob(rng, 3, 3, n_min=1) for _ in range(int(rng.integers(3, 6)))]
        r = place(rng, H, W, shapes, colours(rng, len(shapes)) if len(shapes) <= 9 else [1] * len(shapes))
        return None if r is None else r[0]

    def apply(self, sl, g):
        o = np.zeros_like(g); objs = components(g, diag=True); vals = [pred(sl["p"], c, g) for c, _ in objs]
        if all(vals) or not any(vals):
            return None
        for (cells, col), v in zip(objs, vals):
            if v:
                o[cells[:, 0], cells[:, 1]] = col
        return o

    def hypotheses(self, sl, st, demos):
        return [{"p": p} for p in ("size_ge3", "touches_border", "is_rect")]


class OddOneOut(Family):
    name, level, tags, prereq = "odd_one_out", 4, ("crop",), ("select_crop",)

    def sample_slots(self, rng, st):
        return {"attr": str(rng.choice(["colour", "shape"]))}

    def sample_input(self, rng, sl, st):
        H, W = int(rng.integers(6, 11)), int(rng.integers(6, 11)); n = int(rng.integers(3, 5)); shape = blob(rng, 2, 3, n_min=3)
        c1, c2 = colours(rng, 2); shapes, cols = [shape] * n, [c1] * n
        if sl["attr"] == "colour":
            cols[-1] = c2
        else:
            other = blob(rng, 2, 3, n_min=3)
            if other.shape == shape.shape and np.array_equal(other, shape):
                return None
            shapes[-1] = other
        r = place(rng, H, W, shapes, cols)
        return None if r is None else r[0]

    def apply(self, sl, g):
        objs = components(g, diag=True)
        if len(objs) < 3:
            return None
        def sig(o):
            cells, col = o; r0, c0 = cells.min(0)
            return col if sl["attr"] == "colour" else tuple(sorted(map(tuple, cells - [r0, c0])))
        sigs = [sig(o) for o in objs]; odd = [i for i, s in enumerate(sigs) if sigs.count(s) == 1]
        if len(odd) != 1:
            return None
        cells, _ = objs[odd[0]]; r0, c0 = cells.min(0); r1, c1 = cells.max(0)
        return g[r0:r1 + 1, c0:c1 + 1].copy()

    def hypotheses(self, sl, st, demos):
        return [{"attr": a} for a in ("colour", "shape")]


# ================================================================ L5 higher-order abstractions (rule specified inside the input)
class Legend(Family):
    name, level, tags, prereq = "legend", 5, ("recolour_map",), ("colmap", "boolean")

    def sample_slots(self, rng, st):
        return {"dir": str(rng.choice(["a2b", "b2a"]))}

    def sample_input(self, rng, sl, st):
        n = int(rng.integers(1, 4)); cs = colours(rng, 2 * n, exclude=[5]); W = max(2 * n, int(rng.integers(4, 9)))
        key = np.zeros((1, W), np.int8)
        for i in range(n):
            key[0, 2 * i], key[0, 2 * i + 1] = cs[2 * i], cs[2 * i + 1]
        src = cs[0::2] if sl["dir"] == "a2b" else cs[1::2]
        main = sparse(rng, int(rng.integers(3, 8)), W, 0.5, src)
        return np.concatenate([key, np.full((1, W), 5, np.int8), main], 0)

    def apply(self, sl, g):
        key, main = g[0], g[2:]; o = main.copy()
        for i in range(0, len(key) - 1, 2):
            a, b = int(key[i]), int(key[i + 1])
            if a == 0 or b == 0:
                continue
            s, t = (a, b) if sl["dir"] == "a2b" else (b, a); o[main == s] = t
        return o

    def hypotheses(self, sl, st, demos):
        return [{"dir": d} for d in ("a2b", "b2a")]


EX_T = {"hmirror": lambda s: geom("hmirror", s), "vmirror": lambda s: geom("vmirror", s), "rot180": lambda s: geom("rot180", s)}


class Exemplar(Family):
    name, level, tags, prereq = "exemplar", 5, ("compose", "copy_object"), ("objwise",)
    structs = {"base": {"ts": ["hmirror", "vmirror", "recolor"]}, "heldout": {"ts": ["rot180"]}}

    def sample_slots(self, rng, st):
        return {"t": str(rng.choice(self.structs[st]["ts"])), "side": str(rng.choice(["l2r", "r2l"])), "fmt": str(rng.choice(["crop", "inplace"]))}

    def _t(self, t, s, c):
        if t == "recolor":
            o = s.copy(); o[o != 0] = c; return o
        return EX_T[t](s)

    def sample_input(self, rng, sl, st):
        ex = blob(rng, 3, 3, n_min=3).astype(np.int8); tgt = blob(rng, 3, 3, n_min=3).astype(np.int8)
        c1, c2, c3 = colours(rng, 3, exclude=[5]); exg = ex * c1; tg = tgt * c2
        ex2 = self._t(sl["t"], exg, c3)
        if np.array_equal(ex2, exg) or np.array_equal(self._t(sl["t"], tg, c3), tg):
            return None
        left, right = (exg, ex2) if sl["side"] == "l2r" else (ex2, exg)
        W = 7; top = np.zeros((3, W), np.int8); top[:left.shape[0], :left.shape[1]] = left; top[:, 3] = 5; top[:right.shape[0], 4:4 + right.shape[1]] = right
        bottom = np.zeros((3, W), np.int8); bottom[:tg.shape[0], :tg.shape[1]] = tg
        g = np.concatenate([top, np.full((1, W), 5, np.int8), bottom], 0)
        outs = set()
        for cand in ("hmirror", "vmirror", "rot180"):
            if exg.shape == EX_T[cand](exg).shape and np.array_equal(EX_T[cand](exg), ex2):
                outs.add(EX_T[cand](tg).tobytes() + bytes(EX_T[cand](tg).shape))
        if sl["t"] == "recolor":
            outs.add(b"recolor")
        if len(outs) != 1:
            return None                                               # ambiguous exemplar
        return g

    def apply(self, sl, g):
        top, bottom = g[:3], g[4:]; L, R = top[:, :3], top[:, 4:7]
        before, after = (L, R) if sl["side"] == "l2r" else (R, L)
        def crop(x):
            rr, cc = np.nonzero(x)
            return None if len(rr) == 0 else x[rr.min():rr.max() + 1, cc.min():cc.max() + 1]
        b, a, t = crop(before), crop(after), crop(bottom)
        if b is None or a is None or t is None:
            return None
        res = None
        for cand in ("hmirror", "vmirror", "rot180"):
            if res is None and b.shape == EX_T[cand](b).shape and np.array_equal(EX_T[cand](b), a):
                res = EX_T[cand](t)
        cs = set(np.unique(a)) - {0}
        if res is None and b.shape == a.shape and np.array_equal(b != 0, a != 0) and len(cs) == 1:
            res = t.copy(); res[res != 0] = cs.pop()
        if res is None or sl.get("fmt", "crop") == "crop":
            return res
        if res.shape != t.shape:
            return None
        o = g.copy(); rr, cc = np.nonzero(bottom); r0, c0 = rr.min(), cc.min(); sub = o[4 + r0:4 + r0 + t.shape[0], c0:c0 + t.shape[1]]
        sub[t != 0] = 0; sub[res != 0] = res[res != 0]; return o

    def hypotheses(self, sl, st, demos):
        return [{"t": sl["t"], "side": s, "fmt": f} for s in ("l2r", "r2l") for f in ("crop", "inplace")]


class ParamPanel(Family):
    name, level, tags, prereq = "param_panel", 5, ("scale", "count"), ("repeat_k", "scale")

    def sample_slots(self, rng, st):
        return {"op": str(rng.choice(["upscale", "roll_right"]))}

    def sample_input(self, rng, sl, st):
        k = int(rng.integers(1, 4)); s = int(rng.integers(2, MAXS // k + 1)) if sl["op"] == "upscale" else int(rng.integers(3, 7)); W = max(s, k)
        main = np.zeros((s, W), np.int8); main[:, :s] = sparse(rng, s, s, 0.5, colours(rng, 3, exclude=[5, 8]))
        return np.concatenate([k_panel(k, W), main], 0)

    def apply(self, sl, g):
        k = int((g[0] == 8).sum()); s = g.shape[0] - 2; m = g[2:, :s]
        if sl["op"] == "upscale":
            return N(D.upscale(T(m), k)) if s * k <= MAXS else None
        return roll(m, k, 1)

    def hypotheses(self, sl, st, demos):
        return [{"op": o} for o in ("upscale", "roll_right")]


class MarkerOrder(Family):
    name, level, tags, prereq = "marker_order", 5, ("compose",), ("seq2",)

    def sample_slots(self, rng, st):
        return {"G": str(rng.choice(["rot90", "rot180", "hmirror", "vmirror"])), "S": tuple(int(x) for x in list(DIR4.values())[int(rng.integers(4))]),
                "first_if_1": str(rng.choice(["G", "S"]))}

    def sample_input(self, rng, sl, st):
        H = W = int(rng.integers(5, 9)); r = place(rng, H, W, [blob(rng, 2, 2) for _ in range(2)], colours(rng, 2, exclude=[1, 2]), margin=1)
        if r is None:
            return None
        g = r[0]; g[0, 0] = int(rng.choice([1, 2]))
        return g

    def apply(self, sl, g):
        m = int(g[0, 0]); x = g.copy(); x[0, 0] = 0
        order = [sl["first_if_1"], "S" if sl["first_if_1"] == "G" else "G"] if m == 1 else ["S" if sl["first_if_1"] == "G" else "G", sl["first_if_1"]]
        for o in order:
            x = op_apply("G", sl["G"], x) if o == "G" else op_apply("S", sl["S"], x)
            if x is None:
                return None
        return x

    def hypotheses(self, sl, st, demos):
        return [{"G": a, "S": tuple(b), "first_if_1": f} for a in ("rot90", "rot180", "hmirror", "vmirror") for b in DIR4.values() for f in ("G", "S")]


class RuleOfRules(Family):
    name, level, tags, prereq = "rule_of_rules", 5, ("compose", "count"), ("exemplar", "repeat_k")

    def sample_slots(self, rng, st):
        return {"side": str(rng.choice(["l2r", "r2l"])), "fmt": str(rng.choice(["crop", "inplace"]))}

    def sample_input(self, rng, sl, st):
        k = int(rng.integers(1, 4)); ex = blob(rng, 3, 3, n_min=3).astype(np.int8); tg = blob(rng, 3, 3, n_min=3).astype(np.int8)
        c1, c2 = colours(rng, 2, exclude=[5, 8]); exg = ex * c1; ex2 = np.rot90(exg, -1).copy()
        if exg.shape != (3, 3) or np.array_equal(ex2, exg):
            return None
        if len({(q * k) % 4 for q in (1, 2, 3) if np.array_equal(np.rot90(exg, -q), ex2)}) != 1:
            return None                                               # ambiguous rotation exemplar
        left, right = (exg, ex2) if sl["side"] == "l2r" else (ex2, exg)
        W = 7; top = np.zeros((3, W), np.int8); top[:, :3] = left; top[:, 3] = 5; top[:, 4:7] = right
        bottom = np.zeros((3, W), np.int8); bottom[:tg.shape[0], :tg.shape[1]] = tg * c2
        return np.concatenate([k_panel(k, W), top, np.full((1, W), 5, np.int8), bottom], 0)

    def apply(self, sl, g):
        k = int((g[0] == 8).sum()); top, bottom = g[2:5], g[6:]; L, R = top[:, :3], top[:, 4:7]
        before, after = (L, R) if sl["side"] == "l2r" else (R, L)
        rr, cc = np.nonzero(bottom)
        if len(rr) == 0:
            return None
        t = bottom[rr.min():rr.max() + 1, cc.min():cc.max() + 1]
        for q in (1, 2, 3):
            if np.array_equal(np.rot90(before, -q), after):
                res = np.rot90(t, -(q * k) % 4).copy()
                if sl.get("fmt", "crop") == "crop":
                    return res
                if res.shape != t.shape:
                    return None
                o = g.copy(); r0, c0 = rr.min(), cc.min(); sub = o[6 + r0:6 + r0 + t.shape[0], c0:c0 + t.shape[1]]
                sub[t != 0] = 0; sub[res != 0] = res[res != 0]; return o
        return None

    def hypotheses(self, sl, st, demos):
        return [{"side": s, "fmt": f} for s in ("l2r", "r2l") for f in ("crop", "inplace")]


class PropagateShort(Propagate):
    """Short-distance propagation in base (prerequisite of gravity's shortcut; base-only family)."""
    name = "propagate_short"
    structs = {"base": {"H": (4, 6), "min_len": 1, "max_len": 4}}


FAMILIES = {f.name: f for f in [Geom(), ColMap(), Translate(), SelectCrop(), CountBar(), Scale(), RayBorder(), FillEnclosed(), Boolean(), Outline(),
                                Seq2(), ObjWise(), PanelMirror(), ObjWise2(), RepeatK(), Gravity(), Propagate(), PropagateShort(), Periodic(), DilateK(),
                                SymComplete(), CondRecolor(), CondGlobal(), SelectPred(), OddOneOut(), Legend(), Exemplar(), ParamPanel(), MarkerOrder(),
                                RuleOfRules()]}

# Partition table (TASK9B_DESIGN.md section 7): (family, struct) -> partition. Held-out structures only where every prerequisite
# is trained in base and used by another base family. 'test' is sealed.
PARTITION = {
    **{(n, "base"): "base" for n in ("geom", "colmap", "translate", "select_crop", "count_bar", "scale", "ray_border", "fill_enclosed",
                                      "boolean", "outline", "seq2", "objwise", "panel_mirror", "objwise2", "repeat_k", "gravity", "propagate_short",
                                      "periodic", "sym_complete", "cond_recolor", "select_pred", "legend", "exemplar")},
    ("dilate_k", "base"): "metatrain", ("cond_global", "base"): "metatrain", ("odd_one_out", "base"): "metatrain",
    ("marker_order", "base"): "devval",
    ("seq2", "heldout"): "lifetime", ("objwise2", "heldout"): "lifetime", ("repeat_k", "heldout"): "lifetime", ("gravity", "heldout"): "lifetime",
    ("propagate", "heldout"): "lifetime", ("periodic", "heldout"): "lifetime", ("sym_complete", "heldout"): "lifetime",
    ("cond_recolor", "heldout"): "lifetime", ("select_pred", "heldout"): "lifetime", ("exemplar", "heldout"): "lifetime", ("param_panel", "base"): "lifetime",
    ("rule_of_rules", "base"): "test_only",
}
