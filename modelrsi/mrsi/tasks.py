"""Procedural task environment (Task H1).

A *concept* is one learnable unit: a hidden rule plus invented names. The learner only
ever sees problems and worked solutions, never the rule itself. Each concept yields:
  iid  fresh instances with the training structure
  ood  held-out structure (deeper compositions, longer inputs, unseen pairs)

Splits are decided by a hash of the hidden rule *without* its invented names, so no rule
occurs in two splits, whatever it is called.
"""
import ast
import hashlib
import json
import random
from dataclasses import dataclass, field

FAMILIES = ("math", "algo", "code")
SPLITS = ("train", "selection", "evaluation")


@dataclass(frozen=True)
class Example:
    prompt: str
    target: str
    answer: object = field(compare=False)
    structure: str = "iid"
    check: dict = field(default=None, compare=False)


def fmt_prompt(body):
    return f"### Problem\n{body}\n### Solution\n"


_ON = "b br d dr f fl g gl k kr m n p pl r s sk t tr v z".split()
_VO = "a e i o u".split()
_CO = "b d g k l m n p rk rn sk t x z".split()


def make_names(rng, n):
    out = []
    while len(out) < n:
        w = rng.choice(_ON) + rng.choice(_VO) + rng.choice(_CO)
        if rng.random() < 0.5:
            w += rng.choice(_VO) + rng.choice(_CO)
        if w not in out and w not in ("not", "set", "sum", "max", "min", "pop", "zip", "map", "len"):
            out.append(w)
    return out


# ------------------------------------------------------------------ list primitives
def _dedupe(x):
    return list(dict.fromkeys(x))


def _cumsum(x):
    out, s = [], 0
    for v in x:
        s += v
        out.append(s)
    return out


PRIMS = {
    "rev": (lambda x, k: x[::-1], None, "reverse the list"),
    "sorta": (lambda x, k: sorted(x), None, "sort in ascending order"),
    "sortd": (lambda x, k: sorted(x, reverse=True), None, "sort in descending order"),
    "add": (lambda x, k: [v + k for v in x], (1, 2, 3, 4, 5), "add {k} to every element"),
    "mul": (lambda x, k: [v * k for v in x], (2, 3), "multiply every element by {k}"),
    "even": (lambda x, k: [v for v in x if v % 2 == 0], None, "keep only the even elements"),
    "odd": (lambda x, k: [v for v in x if v % 2], None, "keep only the odd elements"),
    "gt": (lambda x, k: [v for v in x if v > k], (3, 4, 5, 6), "keep only elements greater than {k}"),
    "tail": (lambda x, k: x[1:], None, "remove the first element"),
    "init": (lambda x, k: x[:-1], None, "remove the last element"),
    "rotl": (lambda x, k: x[k % len(x):] + x[:k % len(x)] if x else [], (1, 2), "rotate left by {k}"),
    "uniq": (lambda x, k: _dedupe(x), None, "remove repeated elements, keeping the first of each"),
    "cums": (lambda x, k: _cumsum(x), None, "replace the list by its running sums"),
    "swap": (lambda x, k: [x[-1]] + x[1:-1] + [x[0]] if len(x) > 1 else list(x), None,
             "swap the first and last elements"),
    "dbl": (lambda x, k: x + x[:1], None, "append a copy of the first element"),
    "mod": (lambda x, k: [v % k for v in x], (3, 4, 5, 7), "replace every element by its remainder modulo {k}"),
}


def apply_prim(p, xs):
    return PRIMS[p[0]][0](list(xs), p[1])


def describe(p):
    return PRIMS[p[0]][2].format(k=p[1])


def sample_prims(rng, n):
    ks = rng.sample(sorted(PRIMS), n)
    return [[k, rng.choice(PRIMS[k][1]) if PRIMS[k][1] else None] for k in ks]


def rand_list(rng, lo=4, hi=6):
    return [rng.randint(0, 9) for _ in range(rng.randint(lo, hi))]


# ------------------------------------------------------------------ concepts
class Concept:
    family = kind = None

    def __init__(self, rng):
        self.rule = self.sample_rule(rng)
        self.names = self.sample_names(rng)

    def fingerprint(self):
        return f"{self.family}/{self.kind}/{json.dumps(self.rule, sort_keys=True)}"

    def split(self):
        h = int(hashlib.sha256(self.fingerprint().encode()).hexdigest(), 16) % 10
        return "train" if h < 6 else "selection" if h < 8 else "evaluation"

    def verify(self, ex, output):
        """Exact check of the final answer. Only the text after the last 'Answer:' counts."""
        if "Answer:" not in output:
            return False
        got = output.rsplit("Answer:", 1)[1].strip().split("\n")[0].strip()
        return got == str(ex.answer)


class MathOps(Concept):
    """Two hidden binary operations over Z_m; expressions compose them."""
    family, kind = "math", "ops"

    def sample_rule(self, rng):
        m = rng.choice((7, 8, 9, 10, 11))
        return {"m": m, "ops": [[rng.randint(1, 5), rng.randint(1, 5), rng.randint(0, 6)] for _ in range(2)]}

    def sample_names(self, rng):
        return make_names(rng, 2)

    def sample(self, rng, structure="iid"):
        depth = 3 if structure == "ood" else rng.choice((1, 2))
        m, lines = self.rule["m"], []
        cur = rng.randrange(m)
        expr = str(cur)
        for d in range(depth):
            o, b = rng.randrange(2), rng.randrange(m)
            p, q, r = self.rule["ops"][o]
            left = rng.random() < 0.5
            x, y = (cur, b) if left else (b, cur)
            inner = expr if d == 0 else f"({expr})"
            expr = f"{inner} {self.names[o]} {b}" if left else f"{b} {self.names[o]} {inner}"
            t = p * x + q * y + r
            lines.append(f"{x} {self.names[o]} {y}: {p}*{x} + {q}*{y} + {r} = {t}, {t} mod {m} = {t % m}")
            cur = t % m
        return Example(fmt_prompt(f"Compute {expr}."), "\n".join(lines) + f"\nAnswer: {cur}", cur, structure)


class MathSeq(Concept):
    """Hidden second-order linear recurrence modulo m."""
    family, kind = "math", "seq"

    def sample_rule(self, rng):
        return {"m": rng.choice((7, 8, 9, 10, 11, 13)), "p": rng.randint(1, 4), "q": rng.randint(1, 4),
                "r": rng.randint(0, 5)}

    def sample_names(self, rng):
        return make_names(rng, 1)

    def sample(self, rng, structure="iid"):
        R = self.rule
        n = rng.choice((6, 7)) if structure == "ood" else rng.choice((3, 4))
        a, b = rng.randint(0, 19), rng.randint(0, 19)
        body = f"A {self.names[0]} sequence starts {a}, {b}. Find term {n}."
        lines = []
        for i in range(3, n + 1):
            t = R["p"] * b + R["q"] * a + R["r"]
            lines.append(f"term {i}: {R['p']}*{b} + {R['q']}*{a} + {R['r']} = {t}, {t} mod {R['m']} = {t % R['m']}")
            a, b = b, t % R["m"]
        return Example(fmt_prompt(body), "\n".join(lines) + f"\nAnswer: {b}", b, structure)


class MathDigits(Concept):
    """Hidden number-theoretic function of an integer."""
    family, kind = "math", "digits"

    def sample_rule(self, rng):
        return {"p": rng.randint(2, 6), "k": rng.randint(3, 9), "q": rng.randint(1, 5)}

    def sample_names(self, rng):
        return make_names(rng, 1)

    def _f(self, n):
        R = self.rule
        s = sum(map(int, str(n)))
        v = R["p"] * s + R["q"] * (n % R["k"])
        dig = " + ".join(str(n))
        return v, (f"digits {dig} = {s}, {n} mod {R['k']} = {n % R['k']}, "
                   f"{R['p']}*{s} + {R['q']}*{n % R['k']} = {v}")

    def sample(self, rng, structure="iid"):
        n, nm = rng.randint(11, 499), self.names[0]
        times = 2 if structure == "ood" else 1
        expr, lines, v = str(n), [], n
        for _ in range(times):
            expr = f"{nm}({expr})"
            new, line = self._f(v)
            lines.append(f"{nm}({v}): {line}")
            v = new
        return Example(fmt_prompt(f"Compute {expr}."), "\n".join(lines) + f"\nAnswer: {v}", v, structure)


class AlgoPipe(Concept):
    """Invented words name hidden list operations; problems are pipelines of words."""
    family, kind = "algo", "pipe"
    n_words = 3

    def sample_rule(self, rng):
        prims = sample_prims(rng, self.n_words)
        pairs = [[i, j] for i in range(self.n_words) for j in range(self.n_words) if i != j]
        return {"prims": prims, "held_pairs": sorted(rng.sample(pairs, 2))}

    def sample_names(self, rng):
        return make_names(rng, self.n_words)

    def pick(self, rng, structure):
        n, held = self.n_words, self.rule["held_pairs"]
        while True:
            L = 3 if structure == "ood" else rng.choice((1, 2))
            seq = [rng.randrange(n) for _ in range(L)]
            has = any([a, b] in held for a, b in zip(seq, seq[1:]))
            if has == (structure == "ood"):
                return seq

    def sample(self, rng, structure="iid"):
        seq, xs = self.pick(rng, structure), rand_list(rng)
        body = f"Apply {' then '.join(self.names[i] for i in seq)} to {xs}."
        lines = []
        for i in seq:
            xs = apply_prim(self.rule["prims"][i], xs)
            lines.append(f"{self.names[i]}: {xs}")
        return Example(fmt_prompt(body), "\n".join(lines) + f"\nAnswer: {xs}", xs, structure)


class AlgoGraph(Concept):
    """Graph traversal with a hidden strategy and hidden neighbour priority."""
    family, kind = "algo", "graph"

    def sample_rule(self, rng):
        key = rng.choice(("asc", "desc", "mod", "dist"))
        k = {"asc": None, "desc": None, "mod": rng.randint(2, 6), "dist": rng.randint(1, 9)}[key]
        tie = rng.choice((1, -1)) if k else None
        return {"mode": rng.choice(("bfs", "dfs")), "key": key, "k": k, "tie": tie}

    def sample_names(self, rng):
        return make_names(rng, 1)

    def _key(self, v):
        t, k, tie = self.rule["key"], self.rule["k"], self.rule["tie"]
        if t in ("asc", "desc"):
            return v if t == "asc" else -v
        return (v % k if t == "mod" else abs(v - k), tie * v)

    def sample(self, rng, structure="iid"):
        n = rng.choice((7, 8)) if structure == "ood" else rng.choice((4, 5))
        nodes = rng.sample(range(1, 10), n)
        adj = {v: set() for v in nodes}
        for i in range(1, n):
            j = rng.randrange(i)
            adj[nodes[i]].add(nodes[j]); adj[nodes[j]].add(nodes[i])
        for _ in range(n // 3):
            a, b = rng.sample(nodes, 2)
            adj[a].add(b); adj[b].add(a)
        edges = sorted({(min(a, b), max(a, b)) for a in adj for b in adj[a]})
        rng.shuffle(edges)
        start = rng.choice(nodes)
        order, lines = [], []
        if self.rule["mode"] == "bfs":
            queue = [start]
            while queue:
                v = queue.pop(0)
                order.append(v)
                queue += [u for u in sorted(adj[v], key=self._key) if u not in order and u not in queue]
                lines.append(f"visit {v}, waiting {queue}")
        else:
            stack = [start]
            while stack:
                v = stack.pop(0)
                order.append(v)
                new = [u for u in sorted(adj[v], key=self._key) if u not in order]
                stack = new + [u for u in stack if u not in new]
                lines.append(f"visit {v}, waiting {stack}")
        body = (f"Graph edges: {', '.join(f'{a}-{b}' for a, b in edges)}. "
                f"Give the {self.names[0]} order from {start}.")
        return Example(fmt_prompt(body), "\n".join(lines) + f"\nAnswer: {order}", order, structure)


class AlgoDP(Concept):
    """Hidden dynamic-programming recurrence over a list."""
    family, kind = "algo", "dp"

    def sample_rule(self, rng):
        return {"gap": rng.choice((2, 3, 4)), "w": rng.randint(1, 4), "c": rng.randint(1, 6),
                "agg": rng.choice(("max", "min"))}

    def sample_names(self, rng):
        return make_names(rng, 1)

    def sample(self, rng, structure="iid"):
        R = self.rule
        xs = rand_list(rng, 7, 8) if structure == "ood" else rand_list(rng, 3, 5)
        f, best, lines = max if R["agg"] == "max" else min, [], []
        for i, x in enumerate(xs):
            a = (best[i - 1] if i else 0) + R["c"]
            b = (best[i - R["gap"]] if i >= R["gap"] else 0) + R["w"] * x
            best.append(f(a, b))
            lines.append(f"{x}: {R['agg']}({a}, {b}) = {best[-1]}")
        return Example(fmt_prompt(f"Find the {self.names[0]} score of {xs}."),
                       "\n".join(lines) + f"\nAnswer: {best[-1]}", best[-1], structure)


class CodeKit(Concept):
    """An invented library whose function meanings are hidden. Problems ask for a function
    built from library calls (write) or for a repair of a wrong one (fix). Solutions are
    executed on hidden inputs, so any equivalent program is accepted."""
    family, kind = "code", "kit"
    n_words = 4

    sample_rule = AlgoPipe.sample_rule
    pick = AlgoPipe.pick

    def sample_names(self, rng):
        return make_names(rng, self.n_words + 1)

    def program(self, seq):
        lib = self.names[-1]
        return "def f(xs):\n" + "".join(f"    xs = {lib}.{self.names[i]}(xs)\n" for i in seq) + "    return xs"

    def run_seq(self, seq, xs):
        for i in seq:
            xs = apply_prim(self.rule["prims"][i], xs)
        return xs

    def sample(self, rng, structure="iid"):
        seq, lib = self.pick(rng, structure), self.names[-1]
        spec = ", then ".join(describe(self.rule["prims"][i]) for i in seq)
        tests = [rand_list(rng, 3, 7) for _ in range(12)]
        if rng.random() < 0.5:
            body = f"Using only the {lib} library, write f(xs) to: {spec}."
        else:
            for _ in range(50):
                bad = list(seq)
                bad[rng.randrange(len(bad))] = rng.randrange(self.n_words)
                fail = [t for t in tests if self.run_seq(bad, t) != self.run_seq(seq, t)]
                if fail:
                    break
            else:
                return self.sample(rng, structure)
            t = fail[0]
            body = (f"Using only the {lib} library, f(xs) should: {spec}.\nThis version is wrong:\n"
                    f"{self.program(bad)}\nf({t}) returned {self.run_seq(bad, t)}, "
                    f"expected {self.run_seq(seq, t)}. Write the corrected f.")
        return Example(fmt_prompt(body), self.program(seq), seq, structure, {"tests": tests})

    def parse(self, src):
        """Strict whitelist: f(xs) made only of nested/sequential single-argument library
        calls. No loops, imports, attributes or builtins exist, so nothing is exec'd."""
        lib, idx = self.names[-1], {n: i for i, n in enumerate(self.names[:-1])}
        tree = ast.parse(src)
        if len(tree.body) != 1 or not isinstance(tree.body[0], ast.FunctionDef):
            raise ValueError("expected one function")
        fn = tree.body[0]
        a = fn.args
        if (fn.name != "f" or len(a.args) != 1 or a.vararg or a.kwarg or a.kwonlyargs or a.posonlyargs
                or a.defaults or fn.decorator_list):
            raise ValueError("bad signature")

        def ev(node, env):
            if isinstance(node, ast.Name) and node.id in env:
                return env[node.id]
            if (isinstance(node, ast.Call) and len(node.args) == 1 and not node.keywords
                    and isinstance(node.func, ast.Attribute) and isinstance(node.func.value, ast.Name)
                    and node.func.value.id == lib and node.func.attr in idx):
                return ev(node.args[0], env) + [idx[node.func.attr]]
            raise ValueError("construct not allowed")

        env = {a.args[0].arg: []}
        for st in fn.body:
            if isinstance(st, ast.Assign) and len(st.targets) == 1 and isinstance(st.targets[0], ast.Name):
                env[st.targets[0].id] = ev(st.value, env)
            elif isinstance(st, ast.Return) and st.value is not None:
                return ev(st.value, env)
            else:
                raise ValueError("construct not allowed")
        raise ValueError("no return")

    def verify(self, ex, output):
        try:
            seq = self.parse(output.split("###")[0].strip())
        except (ValueError, SyntaxError, RecursionError, MemoryError):
            return False
        if len(seq) > 12:
            return False
        return all(self.run_seq(seq, t) == self.run_seq(ex.answer, t) for t in ex.check["tests"])


KINDS = {"math": (MathOps, MathSeq, MathDigits), "algo": (AlgoPipe, AlgoGraph, AlgoDP), "code": (CodeKit,)}


def make_concept(family, split, seed, kind=None):
    """Deterministic concept for (family, split, seed); rejection-samples until the rule's
    own hash puts it in the requested split."""
    assert split in SPLITS, split
    rng = random.Random(f"concept/{family}/{split}/{seed}/{kind}")
    classes = [c for c in KINDS[family] if kind in (None, c.kind)]
    cls = rng.choice(classes)
    while True:
        c = cls(rng)
        if c.split() == split:
            return c


def sample_unique(concept, n, rng, structure="iid", exclude=()):
    """n examples with distinct prompts, none of them in `exclude`."""
    seen, out, tries = set(exclude), [], 0
    while len(out) < n:
        ex = concept.sample(rng, structure)
        tries += 1
        if tries > 200 * n:
            raise RuntimeError(f"instance space too small: {concept.fingerprint()}")
        if ex.prompt not in seen:
            seen.add(ex.prompt)
            out.append(ex)
    return out


def make_data(concept, seed, n_train, n_iid, n_ood):
    """Training stream plus evaluation instances. Evaluation is drawn first, so it does
    not depend on how much training data is requested."""
    fp = concept.fingerprint() + "/".join(concept.names)
    iid = sample_unique(concept, n_iid, random.Random(f"iid/{seed}/{fp}"))
    ood = sample_unique(concept, n_ood, random.Random(f"ood/{seed}/{fp}"), "ood")
    held = {e.prompt for e in iid + ood}
    train = sample_unique(concept, n_train, random.Random(f"train/{seed}/{fp}"), exclude=held)
    return train, iid, ood
