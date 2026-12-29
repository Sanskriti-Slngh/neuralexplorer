"""Procedural rule-learning environment with semantic (function-level) splits (Task 6B; TASK6A_DESIGN.md section 4).

Grids: sides 2-6, colours 0-9 (0 = background), canvas 6. A *program* is a tuple of primitive names applied
left to right. A *function class* groups programs that compute the same function.

Equivalence (TASK6B correction 6):
  * EXACT where the algebra allows it. Programs made only of D4 elements and colour maps (with phi(0) = 0
    and phi({1..9}) within {1..9}) have the normal form (D4 element, colour LUT), because such colour maps
    commute with D4 elements. The D4 element is identified EXACTLY by its action on one grid with a trivial
    D4 stabiliser (the action is faithful); the LUT is exact.
  * Everywhere else, by two INDEPENDENT probe banks: bank A (dedup) and bank B (verification). Agreement on
    finite probes is evidence, NOT proof, of functional equivalence; split_report() records the residual
    uncertainty (pairs separated by B but merged by A, and cross-split pairs checked only by probes).
Splits are by function class: no class of one split is equivalent (exactly, or on both banks) to a class of another.
"""
from __future__ import annotations

import hashlib
import itertools
from dataclasses import dataclass, field

import numpy as np

# ---------------------------------------------------------------- primitives
D4_NAMES = ["COPY", "FLIPH", "FLIPV", "ROT90", "ROT180", "ROT270", "TRANSPOSE", "ANTITRANSPOSE"]
_D4 = {
    "COPY": lambda g: g.copy(), "FLIPH": lambda g: g[:, ::-1], "FLIPV": lambda g: g[::-1, :],
    "ROT90": lambda g: np.rot90(g, -1), "ROT180": lambda g: g[::-1, ::-1], "ROT270": lambda g: np.rot90(g, 1),
    "TRANSPOSE": lambda g: g.T, "ANTITRANSPOSE": lambda g: g[::-1, ::-1].T}


def _c(g):
    return np.ascontiguousarray(g, dtype=np.int8)


def shift(g, d, k):
    o = np.zeros_like(g); H, W = g.shape
    if d == "R" and k < W:
        o[:, k:] = g[:, :W - k]
    elif d == "L" and k < W:
        o[:, :W - k] = g[:, k:]
    elif d == "D" and k < H:
        o[k:, :] = g[:H - k, :]
    elif d == "U" and k < H:
        o[:H - k, :] = g[k:, :]
    return o


def crop(g):
    nz = np.argwhere(g != 0)
    if len(nz) == 0:
        return None
    (r0, c0), (r1, c1) = nz.min(0), nz.max(0)
    return g[r0:r1 + 1, c0:c1 + 1].copy()


def gravity(g, d):
    """Foreground cells fall towards side d, keeping their order along each column (U/D) or row (L/R)."""
    o = np.zeros_like(g)
    if d in ("D", "U"):
        for c in range(g.shape[1]):
            col = g[:, c][g[:, c] != 0]
            if len(col):
                if d == "D":
                    o[g.shape[0] - len(col):, c] = col
                else:
                    o[:len(col), c] = col
    else:
        for r in range(g.shape[0]):
            row = g[r, :][g[r, :] != 0]
            if len(row):
                if d == "R":
                    o[r, g.shape[1] - len(row):] = row
                else:
                    o[r, :len(row)] = row
    return o


def outline(g):
    """Keep foreground cells with at least one 4-neighbour that is background (outside the grid counts as background)."""
    p = np.pad(g != 0, 1, constant_values=False)
    interior = p[:-2, 1:-1] & p[2:, 1:-1] & p[1:-1, :-2] & p[1:-1, 2:]
    return np.where((g != 0) & ~interior, g, 0).astype(np.int8)


def symmetrise(g, axis):
    m = g[:, ::-1] if axis == "H" else g[::-1, :]
    return np.where(g != 0, g, m).astype(np.int8)


WALL, SEED = 5, 2


def flood(g):
    """Every background cell 4-connected to a colour-2 seed cell becomes colour 2."""
    H, W = g.shape
    seen = np.zeros((H, W), bool); q = [tuple(x) for x in np.argwhere(g == SEED)]
    for x in q:
        seen[x] = True
    o = g.copy()
    while q:
        a, b = q.pop()
        for da, db in ((1, 0), (-1, 0), (0, 1), (0, -1)):
            x, y = a + da, b + db
            if 0 <= x < H and 0 <= y < W and not seen[x, y] and g[x, y] == 0:
                seen[x, y] = True; o[x, y] = SEED; q.append((x, y))
    return o


def lut_recol(a, b):
    t = np.arange(10, dtype=np.int8); t[a] = b; return t


def lut_swap(a, b):
    t = np.arange(10, dtype=np.int8); t[a], t[b] = b, a; return t


def lut_cycle(c):
    t = np.arange(10, dtype=np.int8); t[1:] = (np.arange(9) + c) % 9 + 1; return t


@dataclass(frozen=True)
class Prim:
    name: str
    kind: str                 # "d4" | "colour" | "spatial"
    fn: object = field(compare=False, hash=False)
    lut: tuple | None = None  # for colour maps
    needs: tuple = ()         # colours that must be present for the rule to act
    sampler: str = "generic"  # input-grid sampler


def _prims():
    P = {}
    for n in D4_NAMES:
        P[n] = Prim(n, "d4", _D4[n])
    for d in "RLUD":
        for k in (1, 2):
            P[f"SHIFT_{d}{k}"] = Prim(f"SHIFT_{d}{k}", "spatial", (lambda g, d=d, k=k: shift(g, d, k)))
    for d in "RLUD":
        P[f"GRAVITY_{d}"] = Prim(f"GRAVITY_{d}", "spatial", (lambda g, d=d: gravity(g, d)))
    P["CROP"] = Prim("CROP", "spatial", crop)
    P["OUTLINE"] = Prim("OUTLINE", "spatial", outline)
    P["SYM_H"] = Prim("SYM_H", "spatial", lambda g: symmetrise(g, "H"))
    P["SYM_V"] = Prim("SYM_V", "spatial", lambda g: symmetrise(g, "V"))
    P["FLOOD"] = Prim("FLOOD", "spatial", flood, needs=(SEED,), sampler="flood")
    for a in range(1, 10):
        for b in range(1, 10):
            if a != b:
                t = lut_recol(a, b); P[f"RECOL_{a}{b}"] = Prim(f"RECOL_{a}{b}", "colour", (lambda g, t=t: t[g]), tuple(t), (a,))
    for a in range(1, 10):
        for b in range(a + 1, 10):
            t = lut_swap(a, b); P[f"SWAP_{a}{b}"] = Prim(f"SWAP_{a}{b}", "colour", (lambda g, t=t: t[g]), tuple(t), (a, b))
    for c in range(1, 9):
        t = lut_cycle(c); P[f"CYCLE_{c}"] = Prim(f"CYCLE_{c}", "colour", (lambda g, t=t: t[g]), tuple(t), ())
    return P


PRIMS = _prims()


def run_program(prog, g):
    for n in prog:
        g = PRIMS[n].fn(g)
        if g is None or g.size == 0:
            return None
        g = _c(g)
    return g


# ---------------------------------------------------------------- grids
def _rng(*key):
    return np.random.default_rng(int.from_bytes(hashlib.sha256("|".join(map(str, ("srsi-meta",) + key)).encode()).digest()[:8], "little"))


def ghash(g):
    return hashlib.sha1(np.array(g.shape, np.int16).tobytes() + np.asarray(g, np.int8).tobytes()).hexdigest()


def generic_grid(rng, needs=(), exclude=frozenset()):
    while True:
        H, W = int(rng.integers(2, 7)), int(rng.integers(2, 7))
        k = max(int(rng.integers(1, 4)), len(needs))
        pal = list(needs) + [c for c in rng.permutation(np.arange(1, 10)).tolist() if c not in needs]
        cols = np.array(pal[:k])
        g = np.where(rng.random((H, W)) < rng.uniform(0.3, 0.8), rng.choice(cols, size=(H, W)), 0).astype(np.int8)
        if g.any() and all((g == c).any() for c in needs) and ghash(g) not in exclude:
            return g


def flood_grid(rng, exclude=frozenset()):
    while True:
        H, W = int(rng.integers(3, 7)), int(rng.integers(3, 7))
        g = np.where(rng.random((H, W)) < rng.uniform(0.15, 0.5), WALL, 0).astype(np.int8)
        free = np.argwhere(g == 0)
        if len(free) < 2:
            continue
        r, c = free[rng.integers(len(free))]; g[r, c] = SEED
        if ghash(g) not in exclude:
            return g


def sample_input(rng, cls, exclude=frozenset()):
    return flood_grid(rng, exclude) if cls.sampler == "flood" else generic_grid(rng, cls.needs, exclude)


GENERIC_PROBE = np.array([[1, 2, 0], [3, 0, 4], [0, 5, 6], [7, 0, 8]], np.int8)   # 4 x 3, trivial D4 stabiliser


# ---------------------------------------------------------------- function classes
@dataclass
class FClass:
    name: str
    progs: list                # equivalent programs (the first is the representative)
    split: str
    family: str
    exact_key: tuple | None    # exact normal form when available
    probe_a: str               # signature on bank A
    probe_b: str               # signature on bank B
    needs: tuple = ()
    sampler: str = "generic"

    def __call__(self, g):
        return run_program(self.progs[0], g)


def _exact_key(prog):
    if not all(PRIMS[n].kind in ("d4", "colour") for n in prog):
        return None
    t = np.arange(10, dtype=np.int8); g = GENERIC_PROBE.copy()
    for n in prog:
        p = PRIMS[n]
        if p.kind == "d4":
            g = _c(p.fn(g))
        else:
            t = np.array(p.lut, np.int8)[t]
    d4 = next(i for i, n in enumerate(D4_NAMES) if np.array_equal(_c(_D4[n](GENERIC_PROBE)), g))
    return ("d4col", d4, tuple(t.tolist()))


def _bank(name, n=128):
    rng = _rng("probe-bank", name); out = []
    for i in range(n):
        out.append(flood_grid(rng) if i % 8 == 0 else generic_grid(rng))
    # make sure every colour can be exercised
    for c in range(1, 10):
        g = np.zeros((3, 4), np.int8); g[0, :] = c; g[1, 1] = (c % 9) + 1; g[2, 3] = SEED; out.append(g)
    return out


BANK_A, BANK_B = _bank("A"), _bank("B")


def _sig(prog, bank):
    h = hashlib.sha1()
    for g in bank:
        o = run_program(prog, g)
        h.update(b"N" if o is None else (np.array(o.shape, np.int16).tobytes() + o.tobytes()))
    return h.hexdigest()


# ---------------------------------------------------------------- split specification (TASK6A_DESIGN.md 4.3)
def _colour_split():
    rec = [f"RECOL_{a}{b}" for a in range(1, 10) for b in range(1, 10) if a != b]
    swp = [f"SWAP_{a}{b}" for a in range(1, 10) for b in range(a + 1, 10)]
    r = _rng("colour-split"); rec = [rec[i] for i in r.permutation(len(rec))]; swp = [swp[i] for i in r.permutation(len(swp))]
    return ({"train": rec[:36], "val": rec[36:54], "test": rec[54:]}, {"train": swp[:18], "val": swp[18:27], "test": swp[27:]})


RECOL_SPLIT, SWAP_SPLIT = _colour_split()
D4_FAM = ["COPY", "FLIPH", "FLIPV", "ROT90"]
D4_NOVEL = ["ROT180", "ROT270", "TRANSPOSE", "ANTITRANSPOSE"]
SHIFT_TR = ["SHIFT_R1", "SHIFT_R2", "SHIFT_D1", "SHIFT_D2"]
GRAV_TR = ["GRAVITY_D", "GRAVITY_R"]


def split_spec():
    """{split: [(family, program)]}. Templates are explicit; D4 o D4 never appears in meta-train."""
    rtr, str_ = RECOL_SPLIT["train"], SWAP_SPLIT["train"]
    col_tr = rtr + str_
    S = {"train": [], "val": [], "test_T1": [], "test_T2": [], "test_T3": [], "test_T4": []}
    S["train"] += [("D4_familiar", (n,)) for n in D4_FAM]
    S["train"] += [("SHIFT", (n,)) for n in SHIFT_TR] + [("RECOL", (n,)) for n in rtr] + [("SWAP", (n,)) for n in str_]
    S["train"] += [("GRAVITY", (n,)) for n in GRAV_TR] + [("OUTLINE", ("OUTLINE",)), ("CROP", ("CROP",))]
    S["train"] += [("D4xCOLOUR", (d, c)) for d in D4_FAM[1:] for c in col_tr]
    S["train"] += [("SHIFTxCOLOUR", (s, c)) for s in SHIFT_TR for c in col_tr]
    S["train"] += [("CROPxRECOL", ("CROP", c)) for c in rtr] + [("OUTLINExRECOL", ("OUTLINE", c)) for c in rtr]
    S["train"] += [("GRAVITYxSWAP", (g, c)) for g in GRAV_TR for c in str_]
    S["train"] += [("SHIFTxGRAVITY", (s, g)) for s in SHIFT_TR for g in GRAV_TR]
    S["val"] += [("SHIFT", (f"SHIFT_L{k}",)) for k in (1, 2)] + [("RECOL", (n,)) for n in RECOL_SPLIT["val"]]
    S["val"] += [("SWAP", (n,)) for n in SWAP_SPLIT["val"]] + [("SYM_H", ("SYM_H",))]
    S["val"] += [("SHIFTxRECOL", (f"SHIFT_L{k}", c)) for k in (1, 2) for c in RECOL_SPLIT["val"]]
    S["test_T1"] += [("SHIFT", (f"SHIFT_U{k}",)) for k in (1, 2)] + [("GRAVITY", (n,)) for n in ("GRAVITY_U", "GRAVITY_L")]
    S["test_T1"] += [("RECOL", (n,)) for n in RECOL_SPLIT["test"]] + [("SWAP", (n,)) for n in SWAP_SPLIT["test"]]
    S["test_T2"] += [("GRAVITYxRECOL", (g, c)) for g in GRAV_TR for c in rtr]
    S["test_T2"] += [("CROPxSHIFT", (s, "CROP")) for s in SHIFT_TR] + [("OUTLINExSWAP", ("OUTLINE", c)) for c in str_]
    S["test_T3"] += [("D4_novel", (n,)) for n in D4_NOVEL]
    S["test_T4"] += [("CYCLE", (f"CYCLE_{c}",)) for c in range(1, 9)] + [("SYM_V", ("SYM_V",)), ("FLOOD", ("FLOOD",))]
    return S


def build_classes():
    """Function classes per split, deduplicated within a split, with leak checks across splits."""
    spec = split_spec(); classes = {}; report = {"within_split_merges": [], "bank_disagreements": [], "cross_split_collisions": []}
    for split, items in spec.items():
        by_key = {}
        for fam, prog in items:
            ek = _exact_key(prog); pa, pb = _sig(prog, BANK_A), _sig(prog, BANK_B)
            key = ek if ek is not None else ("probe", pa)
            if key in by_key:
                c = by_key[key]; c.progs.append(prog)
                report["within_split_merges"].append({"split": split, "kept": c.name, "merged": "+".join(prog), "basis": "exact" if ek else "probe A"})
                if ek is None and c.probe_b != pb:
                    report["bank_disagreements"].append({"a": c.name, "b": "+".join(prog)})
                continue
            needs = tuple(sorted({x for n in prog for x in PRIMS[n].needs}))
            sampler = "flood" if any(PRIMS[n].sampler == "flood" for n in prog) else "generic"
            by_key[key] = FClass("+".join(prog), [prog], split, fam, ek, pa, pb, needs, sampler)
        classes[split] = list(by_key.values())
    names = list(classes)
    for i, s1 in enumerate(names):
        for s2 in names[i + 1:]:
            for a in classes[s1]:
                for b in classes[s2]:
                    if a.exact_key is not None and a.exact_key == b.exact_key:
                        report["cross_split_collisions"].append((a.name, b.name, "exact"))
                    elif a.probe_a == b.probe_a or a.probe_b == b.probe_b:
                        report["cross_split_collisions"].append((a.name, b.name, "probe"))
    return classes, report


# ---------------------------------------------------------------- uniqueness and episodes
class Library:
    """Hypothesis spaces for semantic uniqueness: eval episodes are checked against ALL classes of every split;
    training episodes against all meta-train classes plus every depth-1 class of every split."""

    def __init__(self):
        self.classes, self.report = build_classes()
        self.all = [c for v in self.classes.values() for c in v]
        depth1 = [c for c in self.all if len(c.progs[0]) == 1]
        self.train_space = list({id(c): c for c in self.classes["train"] + depth1}.values())

    def space(self, split):
        return self.train_space if split == "train" else self.all

    def consistent(self, demos, space):
        out = []
        for c in space:
            ok = True
            for x, y in demos:
                o = c(x)
                if o is None or o.shape != y.shape or not np.array_equal(o, y):
                    ok = False; break
            if ok:
                out.append(c)
        return out


def episode(lib, cls, rng, n_demos, exclude=frozenset(), max_tries=200, xs=None, q=None):
    """One WELL-POSED episode of class cls: every class of the split's hypothesis space that is consistent with
    the demonstrations gives the SAME answer on the query (answer-determinacy). Class-level uniqueness is
    recorded separately ("class_unique"): e.g. FLIPH and FLIPH o RECOL_ab are both consistent when colour a
    is absent, and they agree on the query exactly when a is absent there too."""
    space = lib.space(cls.split)
    for _ in range(max_tries):
        X = xs if xs is not None else [sample_input(rng, cls, exclude) for _ in range(n_demos)]
        Y = [cls(x) for x in X]
        trivial = cls.progs[0] != ("COPY",) and all(x.shape == y.shape and np.array_equal(x, y) for x, y in zip(X, Y) if y is not None)
        if any(y is None or y.shape[0] > 6 or y.shape[1] > 6 for y in Y) or trivial:   # non-identity rules must act on some demo
            if xs is not None:
                return None
            continue
        cons = lib.consistent(list(zip(X, Y)), space)
        if not any(c is cls for c in cons):
            if xs is not None:
                return None
            continue
        Q = q if q is not None else sample_input(rng, cls, exclude)
        t = cls(Q)
        if t is None or t.shape[0] > 6 or t.shape[1] > 6:
            if q is not None:
                return None
            continue
        answers = {ghash(o) if o is not None else "None" for o in (c(Q) for c in cons)}
        if len(answers) != 1:                                        # ambiguous: consistent rules disagree on the query
            if xs is not None or q is not None:
                return None
            continue
        return {"cls": cls.name, "split": cls.split, "family": cls.family, "demos": tuple(zip(X, Y)), "query": Q, "target": t,
                "xs": X, "n_consistent": len(cons), "class_unique": len(cons) == 1}
    return None


def make_task(lib, cls, rng, n_S, n_Q, exclude=frozenset()):
    """Support and evaluation episodes of ONE class, on disjoint grids."""
    S, Q, used = [], [], set(exclude)
    for lst, n in ((S, n_S), (Q, n_Q)):
        while len(lst) < n:
            e = episode(lib, cls, rng, int(rng.integers(3, 5)), frozenset(used))
            if e is None:
                raise RuntimeError(f"could not sample an identifying episode for {cls.name}")
            lst.append(e); used |= {ghash(x) for x in e["xs"]} | {ghash(e["query"])}
    return {"cls": cls.name, "split": cls.split, "family": cls.family, "support": S, "eval": Q}


def counterfactual_group(lib, classes, rng, n_demos=3, exclude=frozenset(), max_tries=200):
    """Same demonstration inputs and query for several classes; each member identifies its class and the
    query answers are pairwise different."""
    needs = tuple(sorted({x for c in classes for x in c.needs}))
    probe = FClass("probe", [("COPY",)], "x", "x", None, "", "", needs, classes[0].sampler)
    for _ in range(max_tries):
        X = [sample_input(rng, probe, exclude) for _ in range(n_demos)]; q = sample_input(rng, probe, exclude)
        eps = [episode(lib, c, rng, n_demos, exclude, xs=X, q=q) for c in classes]
        if all(e is not None for e in eps) and len({ghash(e["target"]) for e in eps}) == len(eps):
            return eps
    return None


def pairing_dependent(lib, a_name, b_name, rng, exclude=frozenset(), max_tries=500):
    """Demonstration inputs form orbits of h = a^-1 o b (D4 classes), so unordered demonstrations fit a and b;
    the ordered demonstrations identify the true class uniquely in the split's hypothesis space."""
    inv = {"COPY": "COPY", "FLIPH": "FLIPH", "FLIPV": "FLIPV", "ROT90": "ROT270", "ROT180": "ROT180", "ROT270": "ROT90",
           "TRANSPOSE": "TRANSPOSE", "ANTITRANSPOSE": "ANTITRANSPOSE"}
    cl = {c.name: c for c in lib.all}
    h = lambda x: run_program((b_name, inv[a_name]), x)
    for _ in range(max_tries):
        base = generic_grid(rng, (), exclude)
        if np.array_equal(h(h(base)), base):
            x2 = generic_grid(rng, (), exclude); X = [base, h(base), x2, h(x2)]
        elif base.shape[0] == base.shape[1]:
            X = [base, h(base), h(h(base)), h(h(h(base)))]
        else:
            continue
        if len({ghash(x) for x in X}) != 4:
            continue
        true = cl[a_name] if rng.random() < 0.5 else cl[b_name]
        X = [X[i] for i in rng.permutation(4)]
        e = episode(lib, true, rng, 4, exclude, xs=X, q=generic_grid(rng, (), exclude))
        if e is None:
            continue
        ys = [d[1] for d in e["demos"]]
        unordered = sorted(ghash(y) for y in ys)
        alt = cl[b_name] if true is cl[a_name] else cl[a_name]
        if sorted(ghash(alt(x)) for x in X) == unordered:
            e["pairing"] = (a_name, b_name); e["kind"] = "pairing"
            return e
    return None
