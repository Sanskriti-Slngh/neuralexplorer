"""Execution checking and replay, scored by valid working as well as final answers. CPU only; descriptive additions to the
preregistered analysis in baselines_report.py. Writes valid_report.json next to each baseline's report."""
import collections
import json
import os
import random
import statistics as st

from mrsi.grade1 import grade
from mrsi.record import read

D, rnd = "../results/modelrsi", random.Random(0)
rows = lambda p: [json.loads(l) for l in open(p)] if os.path.exists(p) else []
M = ("answer", "valid", "steps")


def ci(xs, n=4000):
    b = sorted(st.mean(rnd.choices(xs, k=len(xs))) for _ in range(n))
    return [round(st.mean(xs), 3), round(b[int(.025 * n)], 3), round(b[int(.975 * n)], 3)]


def graded(path):
    """-> {concept: (kind, {when: [grade of each of 48 answers]})}, {concept: rows of updates}"""
    out, ups = {}, collections.defaultdict(list)
    for x in read(path):
        if x["type"] == "concept":
            out[x["c"]] = (x["rule"].split("/")[1], {}, x)
        elif x["type"] == "eval":
            out[x["c"]][1][x["when"]] = [grade(e, o, k) for e, o, k in zip(out[x["c"]][2]["eval"], x["outputs"], x["ok"])]
        else:
            ups[x["c"]].append(x)
    return out, ups


def m(g, metric, part):
    return st.mean(float(x[metric]) for x in (g[:24] if part == "familiar" else g[24:]))


H = {s: graded(f"{D}/h1/traces/stream_s{s}_lr0.001.jsonl.gz") for s in (0, 1, 3)}


def execution():
    R, o, flips, before = rows(f"{D}/exec_check/runs.jsonl"), {}, collections.Counter(), collections.Counter()
    d = collections.defaultdict(list)
    for r in R:
        kind, ev, con = H[r["seed"]][0][r["c"]]
        a, b = ev[24], [grade(e, x, k) for e, x, k in zip(con["eval"], r["outputs"], r["ok"])]
        for p in ("familiar", "unseen"):
            for q in M:
                d[f"{p} {q}"].append((m(a, q, p), m(b, q, p)))
        for x, y in zip(a, b):
            before["right answers"] += x["answer"]
            before["valid answers"] += x["valid"]
            before["lucky answers"] += x["answer"] and not x["valid"]
            flips["right -> wrong"] += x["answer"] and not y["answer"]
            flips["valid -> not valid"] += x["valid"] and not y["valid"]
            flips["lucky -> wrong"] += x["answer"] and not x["valid"] and not y["answer"]
            flips["lucky -> valid"] += x["answer"] and not x["valid"] and y["valid"]
            flips["wrong -> valid"] += not x["answer"] and y["valid"]
            flips["wrong -> lucky"] += not x["answer"] and y["answer"] and not y["valid"]
    o = {k: {"plain": round(st.mean(x for x, _ in v), 3), "checked": round(st.mean(y for _, y in v), 3), "change": ci([y - x for x, y in v])} for k, v in d.items()}
    n = before["valid answers"]
    o.update(before=dict(before), changes=dict(flips), harm_to_valid_answers=[flips["valid -> not valid"], n, f"95% upper bound {1 - .05 ** (1 / n):.2%}" if not flips["valid -> not valid"] else ""])
    json.dump(o, open(f"{D}/exec_check/valid_report.json", "w"), indent=1)
    print("EXECUTION CHECKING, by working")
    for k, v in o.items():
        print("  ", k, json.dumps(v))


def replay():
    conf = rows(f"{D}/replay/confirm.jsonl")
    if len(conf) < 3:
        return print("replay confirm: finished", len(conf), "of 3")
    P = {r["seed"]: graded(f"{D}/replay/traces/confirm_{r['key']}.jsonl.gz") for r in conf}
    o, share = {"share": conf[0]["share"]}, conf[0]["share"]
    # pairing: same problems; before the first replay the two runs must be the same run
    o["pairing"] = {"same_training_and_tests": all(P[s][0][c][2] == H[s][0][c][2] for s in P for c in P[s][0]),
                    "first_concept_losses_identical": all([u["losses"] for u in P[s][1][0]] == [u["losses"] for u in H[s][1][0]] for s in P),
                    "first_concept_scores_identical": all(P[s][0][0][1][24] == H[s][0][0][1][24] for s in P)}
    src, bad, cover = collections.defaultdict(list), 0, []
    for s in P:
        own = {e["prompt"]: c for c, x in P[s][0].items() for e in x[2]["train"]}
        tests = {e["prompt"] for x in P[s][0].values() for e in x[2]["eval"]}
        n = collections.Counter()
        for c, us in P[s][1].items():
            cover.append(len({i for u in us for i in u["idx"]}))
            assert len(us) == 24 and all(len(u["idx"]) + len(u["memory"]) == 8 for u in us)
            for u in us:
                for p in u["memory"]:
                    bad += p in tests or own[p] >= c
                    n[own[p]] += 1
        for c in range(6):
            src[c].append(n[c])
    o["replayed_from_tests_or_current_concept"], o["new_examples_used_min_of_64"] = bad, min(cover)
    keys = [(s, c) for s in P for c in range(6)]
    for q in M:
        for p in ("familiar", "unseen"):
            g = lambda R, when: [m(R[s][0][c][1][when], q, p) for s, c in keys]
            A, B, X, Y = g(H, 24), g(H, "end"), g(P, 24), g(P, "end")
            o[f"{p} {q}"] = {"H1 learned/end": [round(st.mean(A), 3), round(st.mean(B), 3)], "replay learned/end": [round(st.mean(X), 3), round(st.mean(Y), 3)],
                             "end gain over H1": ci([y - b for y, b in zip(Y, B)]), "learning change": ci([x - a for x, a in zip(X, A)]),
                             "end gain by stream": [round(st.mean(y - b for (s, _), y, b in zip(keys, Y, B) if s == t), 3) for t in P]}
    age = {}
    for c in range(6):
        g = lambda R, w, q: st.mean(m(R[s][0][c][1][w], q, "familiar") for s in P)
        age[f"{6 - c} later concepts"] = {"replays per run": round(st.mean(src[c])), "answer learned/end": [round(g(P, 24, "answer"), 2), round(g(P, "end", "answer"), 2)],
                                          "valid learned/end": [round(g(P, 24, "valid"), 2), round(g(P, "end", "valid"), 2)], "H1 answer end": round(g(H, "end", "answer"), 2)}
    o["by_age"] = age
    h = {r["seed"]: r for r in rows(f"{D}/h1/stream.jsonl")}
    o["compute replay/H1"] = {k: round(sum(r["compute"][k] for r in conf) / sum(h[r["seed"]]["compute"][k] for r in conf), 3) for k in ("updates", "train_tokens", "train_s", "gen_tokens")}
    o["new_example_slots_per_later_concept"] = {"H1": 192, "replay": round(192 * (1 - share))}
    json.dump(o, open(f"{D}/replay/valid_report.json", "w"), indent=1)
    print("REPLAY, by working, age and compute")
    for k, v in o.items():
        print("  ", k, json.dumps(v))


execution()
replay()
