"""GENERATED from scripts/env3_audit.py for environment v4 (results/modelrsi/env_v4/PREREG.md): tasks3 -> tasks4, output -> env_v4/audit.json.
v4 is v3 without DP and reuses splits_v3.json, so: v1 DP rules are not checked (K3), the behaviour target covers v4's kinds only,
and K15 checks that v3 (code, split table, preregistration, verdict) is unchanged. The cross-split probes (env3_splits.answers) run on
tasks3's classes, whose rules and problem generators v4 uses unchanged; only fingerprints differ. Every other check is v3's."""
import collections
import hashlib
import json
import random
import re
import statistics as st
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

sys.path.insert(0, "scripts")
from env3_splits import agreement, chunks, answers, to_v2, v1_used
from mrsi import tasks4 as T
from mrsi.tasks import PRIMS

ALL = [(f, c.kind) for f in T.FAMILIES for c in T.KINDS[f]]
N = 20
V1_SHA = "85d91d08f24607a1c86dbe2a6aceb7ce46919e7096fb1b75e4ac6956ab0fb15e"


# ---- separately written solvers: they read only the prompt and the rule
def nums(s):
    return [int(x) for x in re.findall(r"\d+", s)]


def s_ops(R, names, p):
    e = re.search(r"Compute (.*)\.", p)[1]
    while True:
        m = re.search(r"\(?(\d+) (\w+) (\d+)\)?", e)
        if not m:
            return int(e)
        a, b, c = R["ops"][names.index(m[2])]
        v = (a * int(m[1]) + b * int(m[3]) + c) % R["m"]
        e = e[:m.start()] + str(v) + e[m.end():]


def s_seq(R, names, p):
    a, b, n = nums(p.split("starts")[1])
    t = {1: a, 2: b}
    for i in range(3, n + 1):
        t[i] = (R["p"] * t[i - 1] + R["q"] * t[i - 2] + R["r"]) % R["m"]
    return t[n]


def s_digits(R, names, p):
    n = nums(p)[0]
    for _ in range(p.count(names[0] + "(")):
        n = R["p"] * sum(int(c) for c in str(n)) + R["q"] * (n % R["k"]) + R["r"]
    return n


def s_dp(R, names, p):
    x, f = nums(p.split("score of")[1]), max if R["agg"] == "max" else min
    B = lambda i: 0 if i < 0 else f(B(i - 1) + R["c"], B(i - R["gap"]) + R["w"] * x[i] + R["d"])
    return B(len(x) - 1)


def s_graph(R, names, p):
    E, start = [tuple(map(int, e)) for e in re.findall(r"(\d+)-(\d+)", p)], int(re.search(r"from (\d+)", p)[1])
    kind, d = R["then"]
    order = sorted(range(1, T.NODES + 1), key=lambda v: (R["dir"] * ((v - R["rot"]) % R["k"]), {"asc": v, "desc": -v, "dist": abs(v - d)}[kind], v))
    near = lambda v: [u for u in order if (u, v) in E or (v, u) in E]
    out = []
    if R["mode"] == "dfs":
        def go(v):
            out.append(v)
            for u in near(v):
                if u not in out:
                    go(u)
        go(start)
    elif R["mode"] == "bfs":
        out, i = [start], 0
        while i < len(out):
            out += [u for u in near(out[i]) if u not in out]
            i += 1
    elif R["mode"] == "zig":
        import collections as C
        q, seen, turn = C.deque([start]), {start}, 0
        while q:
            v = q.pop() if turn % 2 == 0 and turn else q.popleft()
            turn += 1
            out.append(v)
            for u in near(v):
                if u not in seen:
                    seen.add(u)
                    q.append(u)
    else:
        out = [start]
        while True:
            c = [u for u in order if u not in out and any(v in out for v in near(u))]
            if not c:
                break
            out.append(c[0])
    return out


def s_list(R, seq, x):
    for i in seq:
        o, k = R["prims"][i]
        x = {"rev": lambda: list(reversed(x)), "sorta": lambda: sorted(x), "sortd": lambda: sorted(x)[::-1], "add": lambda: [v + k for v in x],
             "mul": lambda: [v * k for v in x], "even": lambda: [v for v in x if not v & 1], "odd": lambda: [v for v in x if v & 1],
             "gt": lambda: [v for v in x if v >= k + 1], "tail": lambda: x[1:], "init": lambda: x[:len(x) - 1], "rotl": lambda: [x[(j + k) % len(x)] for j in range(len(x))],
             "uniq": lambda: [v for j, v in enumerate(x) if v not in x[:j]], "cums": lambda: [sum(x[:j + 1]) for j in range(len(x))],
             "swap": lambda: x if len(x) < 2 else [x[-1], *x[1:-1], x[0]], "dbl": lambda: x + x[:1], "mod": lambda: [v - k * (v // k) for v in x]}[o]()
    return x


def s_pipe(R, names, p):
    m = re.search(r"Apply (.*) to (\[.*\])\.", p)
    return s_list(R, [names.index(w) for w in m[1].split(" then ")], nums(m[2]))


SOLVE = {"ops": s_ops, "seq": s_seq, "digits": s_digits, "dp": s_dp, "graph": s_graph, "pipe": s_pipe}


def kind_check(job):
    from huggingface_hub import snapshot_download
    from mlx_lm.utils import load_tokenizer
    from mrsi.model import BASE, BASE_REV
    tok = load_tokenizer(Path(snapshot_download(BASE, revision=BASE_REV, allow_patterns=["*.json", "*.txt"], local_files_only=True)))
    f, k, split = job
    bad, mode, shuf, tokens, n, comps, false_ok, pairs = collections.Counter(), collections.defaultdict(list), collections.defaultdict(list), 0, 0, {}, 0, 0
    for _ in (0,):
        for s in range(N):
            c = T.make_concept(f, split, s, k)
            tr, iid, ood = T.make_data(c, 0, 128, 24, 24)
            assert c.split() == split
            K = {e.check["key"] for e in tr}
            bad["K6 test problem in training"] += sum(e.check["key"] in K or e.prompt in {x.prompt for x in tr} for e in iid + ood)
            groups = {"iid": iid, **{s2: [e for e in ood if e.structure == s2] for s2 in c.structures[1:]}}
            for name, es in groups.items():
                a = [str(e.answer) for e in es]
                mode[name].append(max(map(a.count, a)) / len(a))
                shuf[name].append(st.mean(a[i] == a[j] for i in range(len(a)) for j in range(len(a)) if i != j))
            for e in tr + iid + ood:
                n += 1
                tokens = max(tokens, len(tok.encode(e.target, add_special_tokens=False)) + 1)
                g = c.grade(e, e.target)
                bad["K8 reference refused"] += not (g["answer"] and g["valid"] and g["steps"] == 1)
                bad["K10 empty output accepted"] += c.grade(e, "")["answer"]
                if k == "kit":
                    for m in re.finditer(r"f\((\[.*?\])\) returned (\[.*?\]), expected (\[.*?\])\.", e.prompt):
                        shown = [c.names.index(w) for w in re.findall(r"\.(\w+)\(xs\)", e.prompt)]
                        bad["K11 wrong target"] += s_list(c.rule, e.answer, nums(m[1])) != nums(m[3]) or s_list(c.rule, shown, nums(m[1])) != nums(m[2]) or m[2] == m[3]
                    continue
                bad["K11 wrong target"] += SOLVE[k](c.rule, c.names, e.prompt) != e.answer
                vals = [l.split("= ")[-1] if k != "pipe" else l.split(": ")[1] for l in e.target.split("\n")[:-1]]
                if k != "graph":
                    bad["K10 R1 answer appears earlier"] += str(e.answer) in vals[:-1]
                if k == "dp":
                    bad["K10 R3 look-back not needed"] += s_dp({**c.rule, "gap": 99}, c.names, e.prompt) == e.answer
                if k == "graph":
                    plain = {"mode": c.rule["mode"], "k": 1, "rot": 0, "dir": 1, "then": ["asc", 0]}
                    own = c.rule["k"] == 1 and c.rule["then"][0] == "asc"
                    bad["K10 R4 plain order or other mode"] += (not own and s_graph(plain, c.names, e.prompt) == e.answer) or any(
                        s_graph({**c.rule, "mode": m}, c.names, e.prompt) == e.answer for m in T.MODES if m != c.rule["mode"])
                if k == "pipe":
                    bad["K10 R5 idle step or empty list"] += "[]" in vals or any(a == b for a, b in zip([str(nums(e.prompt.split(" to ")[1]))] + vals, vals))
            if k == "ops":
                L = {l for e in tr for l in e.target.split("\n")}
                bad["K10 R9 last step was trained"] += sum(e.check["last"] in L for e in iid)
            if k in ("pipe", "kit"):
                held = lambda q: any([a, b] in c.rule["held_pairs"] for a, b in zip(q, q[1:]))
                words = lambda e: ([c.names.index(w) for w in re.findall(r"\.(\w+)\(xs\)", e.prompt)] if k == "kit" else
                                   [c.names.index(w) for w in re.search(r"Apply (.*) to \[", e.prompt)[1].split(" then ")])
                bad["K10 R7 held-out pair in training"] += sum(held(words(e)) or (k == "kit" and held(e.answer)) for e in tr)
                Q = (lambda e: e.answer) if k == "kit" else words
                longest = max(len(Q(e)) for e in tr)
                bad["K10 R8 structures mixed"] += sum(len(Q(e)) <= longest or held(Q(e)) for e in groups["long"]) + sum(len(Q(e)) > longest or not held(Q(e)) for e in groups["pair"])
            if k == "kit":
                rng = random.Random(1)
                probes = [[rng.randint(0, 9) for _ in range(rng.randint(3, 8))] for _ in range(60)]
                beh = lambda q: str([s_list(c.rule, q, x) if x else x for x in probes]) if True else None
                try:
                    trained = {beh(e.answer) for e in tr}
                    bad["K10 R6 test program was trained"] += sum(beh(e.answer) in trained for e in iid + ood)
                except ZeroDivisionError:
                    pass
            for a, b in zip(iid + ood, (iid + ood)[1:]):  # another problem's solution must not pass
                if str(a.answer) != str(b.answer) and (k != "kit" or beh(a.answer) != beh(b.answer)):
                    pairs += 1
                    false_ok += c.grade(a, b.target)["answer"]
    return k, n, bad, tokens, false_ok, pairs, mode, shuf


def merge(parts):
    """Join the per-split results of each kind."""
    out = {}
    for _, k in ALL:
        P = [p for p in parts if p[0] == k]
        join = lambda i: {s: [x for p in P for x in p[i][s]] for s in P[0][i]}
        out[k] = {"examples": sum(p[1] for p in P), "violations": dict(sum((p[2] for p in P), collections.Counter()) | collections.Counter()), "longest_solution_tokens": max(p[3] for p in P),
                  "false_accepts": [sum(p[4] for p in P), sum(p[5] for p in P)],
                  "most_common_answer_share": {s: [round(st.mean(v), 3), round(max(v), 3)] for s, v in join(6).items()},
                  "shuffled_answers_right": {s: round(st.mean(v), 3) for s, v in join(7).items()}}
    return out


def cross_split(kind, ex):
    """Small kinds: agreement on 2,000 new probes between rules in different splits."""
    tab = T.split_table()["small"][kind]
    rules, splits = [json.loads(r) for r in tab], np.array(list(tab.values()))
    if kind == "graph":  # equal rankings side by side, so each worker solves them once
        o = sorted(range(len(rules)), key=lambda i: (rules[i]["mode"], sorted(range(1, T.NODES + 1), key=lambda v: T.AlgoGraph(rules[i], ["a"]).rank(v))))
        rules, splits = [rules[i] for i in o], splits[o]
    M = np.concatenate(list(ex.map(answers, [(kind, c, "fresh", 2000) for c in chunks(rules)]))).astype(np.int32)
    U, first, inv, size = np.unique(M, axis=0, return_index=True, return_inverse=True, return_counts=True)
    inv, inside = inv.ravel(), [set() for _ in U]
    for i, u in enumerate(inv):
        inside[u].add(splits[i])
    same, us = sum(len(x) > 1 for x in inside), splits[first]
    U = np.stack([np.unique(c, return_inverse=True)[1].ravel().astype(np.int16) for c in U.T], 1)  # small codes: faster to compare
    from concurrent.futures import ThreadPoolExecutor
    with ThreadPoolExecutor(5) as th:
        A = list(th.map(lambda i: (lambda a: (float(a.max()), int(a.argmax())))(np.where(us == us[i], 0, agreement(U, i))), range(len(U))))
    near = int(sum(size[i] for i, x in enumerate(A) if x[0] > .9))
    i = max(range(len(A)), key=lambda i: A[i][0])
    top, pair = A[i][0], [rules[first[i]], rules[first[A[i][1]]]]
    return kind, {"identical_across_splits": same, "rules_with_a_90%_twin_in_another_split": near, "rules": len(rules), "highest_agreement": round(top, 4), "example": pair}


def stream_names(_):
    clash = 0
    for s in range(150):
        cs = T.make_stream("train", s, [(f, k, 7 * s + i) for i, (f, k) in enumerate(ALL)])
        w = [x for c in cs for x in c.names]
        clash += len(w) != len(set(w))
    return clash


def big_rules(job):
    """Large kinds, 25 concepts: components, and how many change split when their components are reordered."""
    k, split, start = job
    cls, comp, moved = T.BY_KIND[k], set(), 0
    f = "ops" if k == "ops" else "prims"
    for s in range(start, start + 25):
        r = T.make_concept(cls.family, split, s, k).rule
        comp |= set(cls.components(r))
        moved += cls.split_rule({**r, f: r[f][::-1]}) != split
    return k, split, comp, moved


if __name__ == "__main__":
    out = {"checks": {}}
    with ProcessPoolExecutor(6) as ex:
        a, c = ex.map(kind_check, [(f, k, sp) for f, k in sorted(ALL, key=lambda x: x[1] != "graph") for sp in ("train", "selection")]), ex.submit(stream_names, 0)
        b = [cross_split(k, ex) for k in T.SMALL]
        big = list(ex.map(big_rules, [(k, sp, i) for k in ("kit", "pipe", "ops") for sp in ("train", "selection") for i in range(0, 150, 25)]))
        out["kinds"], out["cross_split"], clash = merge(list(a)), dict(b), c.result()
    K, X, C = out["kinds"], out["cross_split"], out["checks"]
    moved = sum(x[3] for x in big)
    tab = T.split_table()
    lost = sum((tab["small"][c.kind].get(json.dumps(to_v2(c), sort_keys=True), "train") if c.kind in T.SMALL else T.BY_KIND[c.kind].split_rule(to_v2(c))) != "train" for c in v1_used() if c.kind in T.BY_KIND)
    vio = lambda p: sum(n for v in K.values() for x, n in v["violations"].items() if x.startswith(p))
    C["K1 same behaviour in two splits"] = [moved, moved == 0]
    C["K2 same, 2,000 new probes"] = [sum(v["identical_across_splits"] for v in X.values()), all(v["identical_across_splits"] == 0 for v in X.values())]
    C["K3 v1 rules outside train"] = [lost, lost == 0]
    C["K4 highest agreement across splits"] = [max(v["highest_agreement"] for v in X.values()), all(v["highest_agreement"] <= .98 for v in X.values())]
    comp = {}
    for k in ("ops", "pipe", "kit"):
        S = [set().union(*(x[2] for x in big if x[:2] == (k, sp))) for sp in ("train", "selection")]
        comp[k] = f"{len(S[1] & S[0])} of {len(S[1])} selection components also in train (150 concepts each)"
    C["K5 components shared (reported)"] = [comp, True]
    C["K6 test problems in training"] = [vio("K6"), vio("K6") == 0]
    m = {k: max(x[0] for x in v["most_common_answer_share"].values()) for k, v in K.items()}
    C["K7 always giving the commonest answer"] = [m, max(m.values()) <= .35]
    C["K8 reference refused / false accepts"] = [[vio("K8"), sum(v["false_accepts"][0] for v in K.values()), sum(v["false_accepts"][1] for v in K.values())],
                                                 vio("K8") == 0 and all(v["false_accepts"][0] == 0 for v in K.values()) and K["kit"]["false_accepts"][1] >= 1000]
    C["K9 v1 unchanged"] = [None, hashlib.sha256(open("mrsi/tasks.py", "rb").read()).hexdigest() == V1_SHA]
    C["K10 repairs violated"] = [{x: n for v in K.values() for x, n in v["violations"].items() if x.startswith("K10")} | {"R10 repeated words": clash}, vio("K10") + clash == 0]
    C["K11 wrong targets"] = [vio("K11"), vio("K11") == 0]
    q = {k: max(v["shuffled_answers_right"].values()) for k, v in K.items()}
    C["K12 shuffled answers right"] = [q, max(q.values()) <= .15]
    C["K13 longest solution, tokens"] = [{k: v["longest_solution_tokens"] for k, v in K.items()}, all(v["longest_solution_tokens"] <= 200 for v in K.values())]
    g = tab["groups"]
    g = {k: v for k, v in g.items() if k in T.BY_KIND}    # v4: DP removed
    C["Target: behaviours in selection and evaluation (400)"] = [g, all(v[s] >= 400 for k, v in g.items() for s in ("selection", "evaluation"))]
    V2_SHA = {"mrsi/tasks2.py": "599159069f49b97f75ebf04c0161e5d9a1d40c3c25925a6cface158af8cd32f7", "mrsi/splits_v2.json": "f64e87ba6f3b845ed328023952ba0aa0fd83e534d2234dc4ab0d9f64febd29ba"}
    C["K14 v2 unchanged"] = [None, all(hashlib.sha256(open(p, "rb").read()).hexdigest() == h for p, h in V2_SHA.items())]
    V3_SHA = {"mrsi/tasks3.py": "9a653fff4122a08ff6c91a6a7f4a17fb2b1942901b0a4ac704bade7e30d284eb", "mrsi/splits_v3.json": "b2e2d9d00a9d86aa5c5e272e1e8f6c55725afdb417f810cdbd433177322b89a1",
              "../results/modelrsi/env_v3/difficulty/verdict.json": "6843cd561c57b4508dc8eebcb1f9f812b78c517385700fad796c51829c61d66a",
              "../results/modelrsi/env_v3/difficulty/PREREG.md": "f28b949f5494d15638e7a140cb3c3fb773824c8fa90b4f204189c44adee74bfe"}
    C["K15 v3 unchanged (code, splits, preregistration, failed verdict)"] = [None, all(hashlib.sha256(open(p, "rb").read()).hexdigest() == h for p, h in V3_SHA.items())]
    out["module_sha256"] = {p: hashlib.sha256(open(p, "rb").read()).hexdigest() for p in ("mrsi/tasks4.py", "mrsi/splits_v3.json")}
    out["all_passed"] = all(v[1] for v in C.values())
    json.dump(out, open("../results/modelrsi/env_v4/audit.json", "w"), indent=1)
    for k, v in C.items():
        print("PASS" if v[1] else "FAIL", k, json.dumps(v[0]))
    print(json.dumps({k: [v["examples"], v["false_accepts"], v["shuffled_answers_right"]] for k, v in K.items()}))
    print(json.dumps(X))
