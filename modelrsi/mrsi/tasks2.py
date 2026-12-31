"""Task environment v2. Same 7 kinds as v1 (tasks.py, frozen), repaired after the implementation audit: every problem needs
its hidden rule, the working is scored as well as the answer, and splits follow behaviour. See results/modelrsi/env_v2/PREREG.md.

Structures: iid (familiar), pair (familiar length, held-out pair of operations; pipe and kit only), long (longer)."""
import functools
import hashlib
import itertools
import json
import os
import random

from .tasks import SPLITS, CodeKit, Example, apply_prim, describe, fmt_prompt, make_names, rand_list, sample_prims

SPLIT_FILE = os.path.join(os.path.dirname(__file__), "splits_v2.json")
MODES = ("bfs", "dfs", "best", "zig")  # best: always the top-ranked waiting node; zig: front and back of the queue in turn
NODES = 12


class Reject(Exception):
    """This problem would not test the rule; draw another."""


def _h(x):
    return hashlib.sha256(json.dumps(x, sort_keys=True).encode()).hexdigest()


def _split_of(key):
    u = int(_h(key), 16) % 10
    return "train" if u < 4 else "selection" if u < 8 else "evaluation"


@functools.lru_cache(None)
def split_table():
    return json.load(open(SPLIT_FILE))


class Concept:
    n_names, structures = 1, ("iid", "long")

    def __init__(self, rule, names):
        self.rule, self.names = rule, names

    def fingerprint(self):
        return f"v2/{self.family}/{self.kind}/{json.dumps(self.rule, sort_keys=True)}"

    # small kinds: every rule is enumerated and its split is looked up. Large kinds: hash of the sorted components.
    @classmethod
    def split_rule(cls, rule):
        return split_table()["small"][cls.kind].get(json.dumps(rule, sort_keys=True))

    def split(self):
        return self.split_rule(self.rule)

    @classmethod
    def usable(cls, rule):
        """Can this rule supply varied problems of every structure?"""
        c, rng = cls(rule, ["aa"] * cls.n_names), random.Random(0)
        try:
            for s in cls.structures:
                a = [str(c.sample(rng, s).answer) for _ in range(80)]
                if max(map(a.count, a)) > 20:  # R2
                    return False
        except RuntimeError:
            return False
        return True

    def sample(self, rng, structure="iid"):
        for _ in range(400):
            x = self.draw(rng, structure)
            try:
                lines, ans = self.solve(x)
                self.screen(x, lines, ans)
            except Reject:
                continue
            return Example(fmt_prompt(self.body(x)), "\n".join(lines) + f"\nAnswer: {ans}", ans, structure, {"key": self.key(x), "last": lines[-1]})
        raise RuntimeError(f"no usable problem: {self.fingerprint()}")

    def key(self, x):
        return json.dumps(x)

    def grade(self, ex, output):
        """-> final answer right, working valid too, share of needed lines right before the first error."""
        got = [l.strip() for l in output.strip().split("\n") if l.strip()]
        ref = ex.target.split("\n")
        n = next((i for i, (a, b) in enumerate(zip(got, ref[:-1])) if a != b), min(len(got), len(ref) - 1))
        ans = "Answer:" in output and output.rsplit("Answer:", 1)[1].strip().split("\n")[0].strip() == str(ex.answer)
        return {"answer": ans, "valid": ans and got == ref, "steps": n / (len(ref) - 1)}

    def verify(self, ex, output):
        return self.grade(ex, output)["answer"]


class MathOps(Concept):
    family, kind, n_names = "math", "ops", 2

    @staticmethod
    def sample_rule(rng):
        return {"m": rng.choice((9, 10, 11, 12, 13)), "ops": [[rng.randint(1, 5), rng.randint(1, 5), rng.randint(0, 6)] for _ in range(2)]}

    @classmethod
    def components(cls, r):
        m = r["m"]
        return [json.dumps([m, p % m, q % m, c % m]) for p, q, c in r["ops"]]

    @classmethod
    def split_rule(cls, r):
        return forced(cls.kind, cls.components(r)) or _split_of([cls.kind, sorted(cls.components(r))])

    def draw(self, rng, structure):
        m = self.rule["m"]
        return [rng.randrange(m), [[rng.randrange(2), rng.randrange(m), rng.randrange(2)] for _ in range(3 if structure == "long" else rng.choice((1, 2)))]]

    def solve(self, x):
        cur, m, lines = x[0], self.rule["m"], []
        for o, b, left in x[1]:
            p, q, r = self.rule["ops"][o]
            u, v = (cur, b) if left else (b, cur)
            t = p * u + q * v + r
            cur = t % m
            lines.append(f"{u} {self.names[o]} {v}: {p}*{u} + {q}*{v} + {r} = {t}, {t} mod {m} = {cur}")
        return lines, cur

    def body(self, x):
        e = str(x[0])
        for i, (o, b, left) in enumerate(x[1]):
            inner = f"({e})" if i else e
            e = f"{inner} {self.names[o]} {b}" if left else f"{b} {self.names[o]} {inner}"
        return f"Compute {e}."

    def screen(self, x, lines, ans):
        if ans in [int(l.rsplit(" ", 1)[1]) for l in lines[:-1]]:
            raise Reject


class MathSeq(Concept):
    family, kind = "math", "seq"

    @staticmethod
    def rules():
        return [{"m": m, "p": p, "q": q, "r": r} for m in range(7, 18) for p in range(1, 6) for q in range(1, 6) for r in range(10) if r < m]

    def draw(self, rng, structure):
        return [rng.randint(0, 19), rng.randint(0, 19), rng.choice((6, 7) if structure == "long" else (3, 4))]

    def solve(self, x):
        (a, b, n), R, lines = x, self.rule, []
        for i in range(3, n + 1):
            t = R["p"] * b + R["q"] * a + R["r"]
            a, b, old = b, t % R["m"], (a, b)
            lines.append(f"term {i}: {R['p']}*{old[1]} + {R['q']}*{old[0]} + {R['r']} = {t}, {t} mod {R['m']} = {b}")
        return lines, b

    def body(self, x):
        return f"A {self.names[0]} sequence starts {x[0]}, {x[1]}. Find term {x[2]}."

    def screen(self, x, lines, ans):
        if ans in x[:2] + [int(l.rsplit(" ", 1)[1]) for l in lines[:-1]]:
            raise Reject


class MathDigits(Concept):
    family, kind = "math", "digits"

    @staticmethod
    def rules():
        return [{"p": p, "k": k, "q": q, "r": r} for p in range(2, 7) for k in range(3, 13) for q in range(1, 6) for r in range(12)]

    def draw(self, rng, structure):
        return [rng.randint(11, 499), 2 if structure == "long" else 1]

    def solve(self, x):
        (v, times), R, lines = x, self.rule, []
        for _ in range(times):
            s, t = sum(map(int, str(v))), v % R["k"]
            new = R["p"] * s + R["q"] * t + R["r"]
            lines.append(f"{self.names[0]}({v}): digits {' + '.join(str(v))} = {s}, {v} mod {R['k']} = {t}, {R['p']}*{s} + {R['q']}*{t} + {R['r']} = {new}")
            v = new
        return lines, v

    def body(self, x):
        n = self.names[0]
        return f"Compute {n}({n}({x[0]}))." if x[1] == 2 else f"Compute {n}({x[0]})."

    def screen(self, x, lines, ans):
        if ans in [x[0]] + [int(l.rsplit(" ", 1)[1]) for l in lines[:-1]]:
            raise Reject


class AlgoDP(Concept):
    family, kind = "algo", "dp"

    @staticmethod
    def rules():
        return [{"gap": g, "w": w, "c": c, "d": d, "agg": a} for g in (2, 3, 4) for w in range(1, 7) for c in range(1, 13) for d in range(8) for a in ("max", "min")]

    def draw(self, rng, structure):
        return rand_list(rng, *((8, 9) if structure == "long" else (5, 6)))

    def table(self, xs, gap):
        R, f, best, lines = self.rule, max if self.rule["agg"] == "max" else min, [], []
        for i, x in enumerate(xs):
            a, b = (best[-1] if i else 0) + R["c"], (best[i - gap] if i >= gap else 0) + R["w"] * x + R["d"]
            best.append(f(a, b))
            lines.append(f"{x}: {R['agg']}({a}, {b}) = {best[-1]}")
        return lines, best

    def solve(self, x):
        lines, best = self.table(x, self.rule["gap"])
        if best[-1] in best[:-1]:
            raise Reject
        return lines, best[-1]

    def body(self, x):
        return f"Find the {self.names[0]} score of {x}."

    def screen(self, x, lines, ans):
        if self.table(x, 99)[1][-1] == ans:  # look-back ignored
            raise Reject


class AlgoGraph(Concept):
    family, kind = "algo", "graph"

    @staticmethod
    def rules():
        """Neighbours are ranked by group first (v - rot mod k, up or down), then within the group: ascending, descending, or nearest to d."""
        sec = [["asc", 0], ["desc", 0]] + [["dist", d] for d in range(2, NODES)]
        return [{"mode": m, "k": k, "rot": r, "dir": z, "then": s} for m in MODES for k in range(1, 12) for r in range(k) for z in ((1, -1) if k > 2 else (1,)) for s in sec]

    def rank(self, v, rule=None):
        R = rule or self.rule
        t, d = R["then"]
        return R["dir"] * ((v - R["rot"]) % R["k"]), v if t == "asc" else -v if t == "desc" else abs(v - d), v

    def draw(self, rng, structure):
        n = 8 if structure == "long" else rng.choice((5, 6))
        nodes, edges = rng.sample(range(1, NODES + 1), n), set()
        for i in range(1, n):
            edges.add(tuple(sorted((nodes[i], nodes[rng.randrange(i)]))))
        for _ in range(n // 3):
            edges.add(tuple(sorted(rng.sample(nodes, 2))))
        edges = sorted(edges)
        rng.shuffle(edges)
        return [[list(e) for e in edges], rng.choice(nodes)]

    @staticmethod
    def adjacency(edges):
        adj = {}
        for a, b in edges:
            adj.setdefault(a, set()).add(b)
            adj.setdefault(b, set()).add(a)
        return adj

    def walk(self, x, rule, adj=None, rk=None):
        start, adj = x[1], adj or self.adjacency(x[0])
        rk = rk or {v: self.rank(v, rule) for v in adj}.__getitem__
        order, wait, lines = [], [start], []
        while wait:
            v = wait.pop(-1 if rule["mode"] == "zig" and len(order) % 2 == 0 and order else 0)
            order.append(v)
            new = sorted((u for u in adj[v] if u not in order), key=rk)
            if rule["mode"] == "dfs":
                wait = new + [u for u in wait if u not in new]
            else:
                wait = wait + [u for u in new if u not in wait]
                if rule["mode"] == "best":
                    wait.sort(key=rk)
            lines.append(f"visit {v}, waiting {wait}")
        return lines, order

    def solve(self, x):
        return self.walk(x, self.rule)

    def body(self, x):
        return f"Graph edges: {', '.join(f'{a}-{b}' for a, b in x[0])}. Give the {self.names[0]} order from {x[1]}."

    def key(self, x):  # the same graph with its edges listed in another order is the same problem
        return json.dumps([sorted(x[0]), x[1]])

    def screen(self, x, lines, ans):
        R = self.rule
        plain = {"mode": R["mode"], "k": 1, "rot": 0, "dir": 1, "then": ["desc" if R["k"] == 1 and R["then"][0] == "asc" else "asc", 0]}
        if any(self.walk(x, r)[1] == ans for r in [plain] + [{**R, "mode": m} for m in MODES if m != R["mode"]]):
            raise Reject


@functools.lru_cache(4096)
def _probe_sig(prims, seq):
    out = []
    for i in range(40):
        x = rand_list(random.Random(f"sig{i}"), 4, 7)
        for j in seq:
            x = apply_prim(prims[j], x)
        out.append(tuple(x))
    return tuple(out)


class AlgoPipe(Concept):
    family, kind, n_names, structures, n_words, need = "algo", "pipe", 3, ("iid", "pair", "long"), 3, (9, 2, 6)

    @classmethod
    def sample_rule(cls, rng):
        pairs = [[i, j] for i in range(cls.n_words) for j in range(cls.n_words) if i != j]
        return {"prims": sample_prims(rng, cls.n_words), "held_pairs": sorted(rng.sample(pairs, 2))}

    @classmethod
    def components(cls, r):
        return [json.dumps(p) for p in r["prims"]]

    @classmethod
    def split_rule(cls, r):
        return forced(cls.kind, cls.components(r)) or _split_of([cls.kind, sorted(cls.components(r))])

    def sig(self, seq):
        return _probe_sig(tuple(map(tuple, self.rule["prims"])), tuple(seq))

    def held(self, seq):
        return any([a, b] in self.rule["held_pairs"] for a, b in zip(seq, seq[1:]))

    @functools.cached_property
    def pools(self):
        """Programs per structure. A program with a removable step, or behaving like one from an easier pool, is left out."""
        W, out = range(self.n_words), {"iid": [], "pair": [], "long": []}
        ok = lambda s: all(self.sig(s) != self.sig(s[:i] + s[i + 1:]) for i in range(len(s))) and sum(map(bool, self.sig(s))) > 30
        P = [s for L in (1, 2, 3, 4) for s in itertools.product(W, repeat=L) if ok(s)]
        out["iid"] = [s for s in P if len(s) < 4 and not self.held(s)]
        easy = {self.sig(s) for s in out["iid"]}
        out["pair"] = [s for s in P if len(s) < 4 and self.held(s) and self.sig(s) not in easy]
        out["long"] = [s for s in P if len(s) == 4 and not self.held(s) and self.sig(s) not in easy]
        return out

    @classmethod
    def usable(cls, rule):
        c = cls(rule, [f"w{i}" for i in range(cls.n_names)])
        return all(len(c.pools[s]) >= n for s, n in zip(("iid", "pair", "long"), cls.need)) and super().usable(rule)

    def draw(self, rng, structure):
        return [list(rng.choice(self.pools[structure])), rand_list(rng)]

    def solve(self, x):
        seq, xs = x
        seen, lines = [xs], []
        for i in seq:
            xs = apply_prim(self.rule["prims"][i], xs)
            if not xs or xs == seen[-1]:
                raise Reject
            seen.append(xs)
            lines.append(f"{self.names[i]}: {xs}")
        if xs in seen[:-1]:
            raise Reject
        return lines, xs

    def screen(self, x, lines, ans):
        pass

    def body(self, x):
        return f"Apply {' then '.join(self.names[i] for i in x[0])} to {x[1]}."


class Kit(AlgoPipe):
    family, kind, n_names, n_words, need = "code", "kit", 5, 4, (24, 6, 10)
    program, run_seq, parse = CodeKit.program, CodeKit.run_seq, CodeKit.parse

    @classmethod
    def usable(cls, rule):
        c = cls(rule, [f"w{i}" for i in range(cls.n_names)])
        return all(len(c.pools[s]) >= n for s, n in zip(("iid", "pair", "long"), cls.need)) and len(c.reserved) == 8

    @functools.cached_property
    def reserved(self):
        """Behaviours of 8 familiar-length programs that are used in tests only."""
        s = sorted({self.sig(p) for p in self.pools["iid"] if len(p) > 1})
        return set(random.Random(_h(self.rule)).sample(s, min(8, len(s))))

    def sample(self, rng, structure="iid"):
        """structure `train`: familiar programs, never a reserved one, neither as solution nor as the buggy version."""
        pool = self.pools["iid" if structure == "train" else structure]
        if structure in ("train", "iid"):
            pool = [p for p in pool if (self.sig(p) in self.reserved) == (structure == "iid")]
        seq, lib = list(rng.choice(pool)), self.names[-1]
        spec = ", then ".join(describe(self.rule["prims"][i]) for i in seq)
        tests = [rand_list(rng, 3, 8) for _ in range(60)]
        body = f"Using only the {lib} library, write f(xs) to: {spec}."
        if rng.random() < 0.5:
            for _ in range(100):
                bad = list(seq)
                bad[rng.randrange(len(bad))] = rng.randrange(self.n_words)
                fail = [t for t in tests if self.run_seq(bad, t) != self.run_seq(seq, t)]
                if fail and not self.held(bad) and self.sig(bad) not in self.reserved:
                    t = fail[0]
                    body = (f"Using only the {lib} library, f(xs) should: {spec}.\nThis version is wrong:\n{self.program(bad)}\nf({t}) returned "
                            f"{self.run_seq(bad, t)}, expected {self.run_seq(seq, t)}. Write the corrected f.")
                    break
        return Example(fmt_prompt(body), self.program(seq), seq, structure, {"tests": tests, "key": body, "last": None})

    def grade(self, ex, output):
        try:
            seq = self.parse(output.split("###")[0].strip())
            ok = len(seq) <= 12 and all(self.run_seq(seq, t) == self.run_seq(ex.answer, t) for t in ex.check["tests"])
        except (ValueError, SyntaxError, RecursionError, MemoryError):
            ok = False
        return {"answer": ok, "valid": ok, "steps": float(ok)}


KINDS = {"math": (MathOps, MathSeq, MathDigits), "algo": (AlgoPipe, AlgoGraph, AlgoDP), "code": (Kit,)}
FAMILIES = tuple(KINDS)
BY_KIND = {c.kind: c for v in KINDS.values() for c in v}
SMALL = ("seq", "digits", "graph", "dp")


def forced(kind, comps):
    """v1 rules that H1 used always belong to train."""
    return "train" if sorted(comps) in split_table()["v1_used"].get(kind, []) else None


@functools.lru_cache(None)
def _small_rules(kind, split):
    return [json.loads(r) for r, s in sorted(split_table()["small"][kind].items()) if s == split]


def make_concept(family, split, seed, kind, taken=()):
    """Deterministic concept. `taken`: invented names already used in the same stream."""
    assert split in SPLITS, split
    cls, rng = BY_KIND[kind], random.Random(f"v2/{family}/{split}/{seed}/{kind}")
    assert cls.family == family
    while True:
        rule = rng.choice(_small_rules(kind, split)) if kind in SMALL else cls.sample_rule(rng)
        if kind in SMALL or (cls.split_rule(rule) == split and cls.usable(rule)):
            break
    names = make_names(rng, cls.n_names)
    while set(names) & set(taken):
        names = make_names(rng, cls.n_names)
    return cls(json.loads(json.dumps(rule)), names)


def make_stream(split, seed, specs):
    """specs: [(family, kind, concept_seed)]. Invented names are unique within the stream."""
    out, taken = [], set()
    for f, k, s in specs:
        c = make_concept(f, split, s, k, tuple(sorted(taken)))
        taken |= set(c.names)
        out.append(c)
    return out


def _unique(c, n, rng, structure, keys, ban=()):
    out = []
    for _ in range(300 * n):
        if len(out) == n:
            break
        e = c.sample(rng, structure)
        if e.check["key"] in keys or any(l in ban for l in e.target.split("\n")):
            continue
        keys.add(e.check["key"])
        out.append(e)
    if len(out) < n:
        raise RuntimeError(f"too few distinct problems: {c.fingerprint()} {structure}")
    return out


def make_data(c, seed, n_train, n_iid, n_ood):
    """-> train, familiar tests, unseen tests. Unseen tests are half `pair`, half `long` where both exist."""
    fp, keys = c.fingerprint() + "/".join(c.names), set()
    rng = lambda s: random.Random(f"v2/{s}/{seed}/{fp}")
    iid = _unique(c, n_iid, rng("iid"), "iid", keys)
    kinds = c.structures[1:]
    ood = [e for i, s in enumerate(kinds) for e in _unique(c, n_ood // len(kinds) + (i < n_ood % len(kinds)), rng(s), s, keys)]
    ban = {e.check["last"] for e in iid} if c.kind == "ops" else ()  # R9
    return _unique(c, n_train, rng("train"), "train" if c.kind == "kit" else "iid", keys, ban), iid, ood
