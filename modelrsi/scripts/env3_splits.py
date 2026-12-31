"""GENERATED from scripts/env2_splits.py by replacing tasks2 with tasks3 (no other change). Builds mrsi/splits_v3.json: enumerate the four small kinds, drop unusable rules, group rules that agree on more than 98% of
500 probe problems, and give each group one split. Rules H1 used in v1 are forced into train. CPU only."""
import json
import random
from concurrent.futures import ProcessPoolExecutor

import numpy as np

from mrsi import tasks as V1
from mrsi import tasks3 as T

K1 = [(f, c.kind) for f in V1.FAMILIES for c in V1.KINDS[f]]


def to_v2(c):
    """A v1 rule written as a v2 rule."""
    r = json.loads(json.dumps(c.rule))
    if c.kind == "digits":
        r["r"] = 0
    if c.kind == "dp":
        r["d"] = 0
    if c.kind == "graph":
        k = r["key"]
        r = {"mode": r["mode"], "k": r["k"] if k == "mod" else 1, "rot": 0, "dir": 1,
             "then": ["dist", r["k"]] if k == "dist" else ["asc" if k == "asc" or r["tie"] == 1 else "desc", 0]}
    return r


def v1_used():
    S = [(f, k, s) for f, k in K1 for s in (100, 200)]
    for s in (0, 1, 3):
        ks = K1[:]
        random.Random(f"order/{s}").shuffle(ks)
        S += [(f, k, 300 + 10 * s + i) for i, (f, k) in enumerate(ks)]
    return [V1.make_concept(f, "train", s, k) for f, k, s in S]


def answers(args):
    kind, rules, tag, n = args
    cls, out = T.BY_KIND[kind], []
    rng = random.Random(f"probe/{tag}")
    d = cls(rules[0], ["aa"])
    xs = [d.draw(rng, "long" if i % 2 else "iid") for i in range(n)]
    memo, adj = {}, [cls.adjacency(x[0]) for x in xs] if kind == "graph" else None
    for r in rules:
        c, row = cls(r, ["aa"]), []
        if kind == "graph":
            rk = {v: c.rank(v) for v in range(1, T.NODES + 1)}.__getitem__
            same = (r["mode"], *sorted(range(1, T.NODES + 1), key=rk))  # rules that rank every node alike are one rule
            if same in memo:
                out.append(memo[same])
                continue
            out.append([hash(tuple(c.walk(x, r, a, rk)[1])) & 0x7FFFFFFF for x, a in zip(xs, adj)])
            memo[same] = out[-1]
            continue
        for x in xs:
            a = c.table(x, r["gap"])[1][-1] if kind == "dp" else c.solve(x)[1]
            row.append(hash(tuple(a)) & 0x7FFFFFFF if isinstance(a, list) else a)
        out.append(row)
    return np.array(out, dtype=np.int64)


def usable(args):
    kind, rules = args
    return [T.BY_KIND[kind].usable(r) for r in rules]


def chunks(x, n=60):
    return [x[i:i + n] for i in range(0, len(x), n)]


def matrix(ex, kind, rules, tag, n):
    return np.concatenate(list(ex.map(answers, [(kind, c, tag, n) for c in chunks(rules)])))


def agreement(M, i):
    return (M == M[i]).mean(1)


if __name__ == "__main__":
    used, out = v1_used(), {"small": {}, "v1_used": {}, "groups": {}}
    with ProcessPoolExecutor(6) as ex:
        for kind in T.SMALL:
            rules = T.BY_KIND[kind].rules()
            forced = [to_v2(c) for c in used if c.kind == kind]
            extra = [r for r in forced if r not in rules]
            keep = [r for c, u in zip(chunks(rules), ex.map(usable, [(kind, c) for c in chunks(rules)])) for r, k in zip(c, u) if k]
            allr = keep + [r for r in forced if r not in keep]
            M, group = matrix(ex, kind, allr, "split", 500), list(range(len(allr)))

            def find(i):
                while group[i] != i:
                    i = group[i]
                return i
            for i in range(len(allr)):
                for j in np.flatnonzero(agreement(M, i) > 0.98):
                    a, b = find(i), find(int(j))
                    group[max(a, b)] = min(a, b)
            root = [find(i) for i in range(len(allr))]
            tr = {root[allr.index(r)] for r in forced}
            table = {json.dumps(r, sort_keys=True): "train" if g in tr else T._split_of([kind, json.dumps(allr[g], sort_keys=True)])
                     for r, g in zip(allr, root) if r in keep}
            out["small"][kind] = table
            groups = {s: len({g for r, g in zip(allr, root) if r in keep and table[json.dumps(r, sort_keys=True)] == s}) for s in T.SPLITS}
            out["groups"][kind] = groups
            print(kind, "rules", len(rules), "usable", len(keep), "distinct groups per split", groups, "| v1 rules outside v2's range", len(extra), flush=True)
    for kind in ("ops", "pipe", "kit"):
        out["v1_used"][kind] = sorted({json.dumps(sorted(T.BY_KIND[kind].components(to_v2(c)))) for c in used if c.kind == kind})
        out["v1_used"][kind] = [json.loads(x) for x in out["v1_used"][kind]]
    json.dump(out, open(T.SPLIT_FILE, "w"), sort_keys=True, indent=0)
