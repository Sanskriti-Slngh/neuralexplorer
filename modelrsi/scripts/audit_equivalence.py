"""Are rules that behave identically ever placed in different splits? (CPU only, environment v1)
Small kinds: enumerate every rule and compare behaviour on fixed probe inputs.
Large kinds: a concept is a set of components, so reordering them gives the same concept."""
import collections, itertools, json, random, sys
from mrsi import tasks as T


def bare(cls, rule):
    c = cls.__new__(cls)
    c.rule, c.names = rule, ["aa", "bb", "cc", "dd", "ee"]
    return c


def small():
    R = range
    yield T.MathSeq, [{"m": m, "p": p, "q": q, "r": r} for m in (7, 8, 9, 10, 11, 13) for p in R(1, 5) for q in R(1, 5) for r in R(6)]
    yield T.MathDigits, [{"p": p, "k": k, "q": q} for p in R(2, 7) for k in R(3, 10) for q in R(1, 6)]
    yield T.AlgoGraph, ([{"mode": m, "key": k, "k": None, "tie": None} for m in ("bfs", "dfs") for k in ("asc", "desc")]
        + [{"mode": m, "key": k, "k": v, "tie": t} for m in ("bfs", "dfs") for k, r in (("mod", R(2, 7)), ("dist", R(1, 10))) for v in r for t in (1, -1)])
    yield T.AlgoDP, [{"gap": a, "w": w, "c": c, "agg": x} for a in (2, 3, 4) for w in R(1, 5) for c in R(1, 7) for x in ("max", "min")]


out = {}
for cls, rules in small():
    groups = collections.defaultdict(set)
    for rule in rules:
        c, rng, sig = bare(cls, rule), random.Random(0), []
        for i in range(150):
            e = c.sample(rng, "ood" if i % 2 else "iid")
            sig.append((e.prompt, str(e.answer)))
        groups[hash(tuple(sig))].add((c.fingerprint(), c.split()))
    cross = [g for g in groups.values() if len({s for _, s in g}) > 1]
    n = lambda s: sum(any(x == s for _, x in g) for g in groups.values())
    clean = lambda s: sum({x for _, x in g} == {s} for g in groups.values())
    out[f"{cls.family}/{cls.kind}"] = {"rules": len(rules), "distinct_behaviours": len(groups), "behaviours_in_several_splits": len(cross),
        **{f"{s}_total/clean": [n(s), clean(s)] for s in T.SPLITS}, "example": sorted(x for x, _ in cross[0])[:3] if cross else None}

for cls, field, k in ((T.MathOps, "ops", 2), (T.AlgoPipe, "prims", 3), (T.CodeKit, "prims", 4)):
    rng, moved, N = random.Random(0), 0, 2000
    for _ in range(N):
        c = bare(cls, cls.sample_rule(bare(cls, None), rng))
        s = {c.split()}
        for perm in itertools.permutations(range(k)):
            r = dict(c.rule); r[field] = [c.rule[field][i] for i in perm]
            if "held_pairs" in r:
                inv = {o: j for j, o in enumerate(perm)}
                r["held_pairs"] = sorted([inv[a], inv[b]] for a, b in c.rule["held_pairs"])
            s.add(bare(cls, r).split())
        moved += len(s) > 1
    out[f"{cls.family}/{cls.kind}"] = {"reordering_can_change_split": round(moved / N, 3)}
for k, v in out.items():
    print(k, json.dumps(v))
if len(sys.argv) > 1:
    json.dump(out, open(sys.argv[1], "w"), indent=1)
