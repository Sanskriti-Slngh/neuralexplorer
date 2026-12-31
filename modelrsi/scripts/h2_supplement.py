"""Supplementary: does Qwen use the REPORT, or do the displayed settings give the fault away? (PREREG, Supplement.) Cannot change the verdict.
Learner settings are held fixed while the report is absent or comes from another faulty learner. Inference only.
  ask     GPU: whole blocks in a fixed order, as far as the cap allows
  report  CPU"""
import collections
import itertools
import json
import os
import random
import statistics as st
import sys

from h2_diagnosis import CAT, DETAIL, FAULTS, LEARNERS, OUT, UNITS
from h2_explore import texts

from mrsi.generator import MENU, parse, prompt

X, NAMES, NONE = f"{OUT}/supplement", list(FAULTS), "(no report available)"
BLOCKS = {"no report": (0, 1), "swapped, reply 0": (0,), "swapped, reply 1": (1,)}


def build(R):
    """-> {block: [(meta, prompt)]}. Same menu orders as the preregistered prompts, so a swapped prompt differs from its original in the report only."""
    T = {n: dict(texts(R, n, DETAIL[2])) for n in NAMES}
    p = lambda n, text, u, i: prompt(LEARNERS[n], text, [], None, MENU, random.Random(f"{u}/{i}"))
    out = {}
    for b, reps in BLOCKS.items():
        cells = [(n, None) for n in NAMES] if b == "no report" else [(n, m) for n in NAMES for m in NAMES if m != n]
        out[b] = [({"settings": n, "report": m, "left_out": u, "i": i}, p(n, T[m][u] if m else NONE, u, i)) for n, m in cells for u in UNITS for i in reps]
    return out


def ask():
    from mrsi.gate import open_experiment
    from mrsi.ledger import Ledger, OverBudget
    from mrsi.llm import LocalLLM
    open_experiment("h2/diagnosis")
    assert os.path.exists(f"{OUT}/verdict.json"), "the preregistered verdict comes first"
    os.makedirs(X, exist_ok=True)
    main, led = [json.loads(l)["s"] for l in open(f"{OUT}/replies_raw.jsonl")], Ledger(f"{OUT}/gpu_ledger.jsonl", 8500)
    for k, (b, items) in enumerate(build(json.load(open(f"{OUT}/runs.json"))).items()):
        f = f"{X}/{b.replace(', ', '_').replace(' ', '_')}"
        if os.path.exists(f"{f}.jsonl"):
            continue
        jobs = [{"prompts": [q for _, q in items[a:a + 48]], "temperature": 0.7, "seed": 9000 + 1000 * k + a} for a in range(0, len(items), 48)]
        try:
            led.check(1.1 * sorted(main)[-2] * len(items) / 48 + 10)  # a block starts only if all of it should fit
            got = LocalLLM().saved_batches(jobs, f"{f}_raw.jsonl", led, f"supplement: {b}")
        except OverBudget as e:
            print("not run or not finished:", b, "|", e)
            return
        with open(f"{f}.jsonl", "w") as h:
            for (m, _), t in zip(items, got):
                x = parse(t, LEARNERS[m["settings"]], MENU)
                h.write(json.dumps({**m, "path": x and x[0], "value": x and x[1], "weakness": x and x[2], "reply": t}) + "\n")
        print(b, len(got), "replies")


def row_test(M):
    """M[i][j] = share of right answers for fault i, learner i's settings, report j. Own report minus the mean of the others, averaged over faults.
    p: any of the reports could have been called 'own' (exact, separately per row, one-sided)."""
    d = [[v - (sum(r) - v) / (len(r) - 1) for v in r] for r in M]
    base = st.mean(d[i][i] for i in range(len(M)))
    dist = {0.0: 1}
    for r in d:
        new = collections.Counter()
        for s, c in dist.items():
            for v in r:
                new[round(s + v, 9)] += c
        dist = new
    return base, sum(c for s, c in dist.items() if s / len(M) >= base - 1e-9) / len(M[0]) ** len(M)


def analyse():
    load = lambda f: [json.loads(l) for l in open(f)] if os.path.exists(f) else []
    main = [{**q, "settings": q["fault"], "report": q["fault"]} for q in load(f"{OUT}/replies.jsonl") if q["detail"] == DETAIL[2] and q["fault"] in FAULTS]
    none = load(f"{X}/no_report.jsonl")
    reps = [i for i in (0, 1) if os.path.exists(f"{X}/swapped_reply_{i}.jsonl")]
    swap = [q for i in reps for q in load(f"{X}/swapped_reply_{i}.jsonl")]
    cat = lambda q: q["path"] and q["path"].split(".")[0]
    LEVEL = {"category": (cat, CAT), "setting": (lambda q: q["path"], {n: FAULTS[n][0] for n in NAMES})}
    o = {"replies": {"own report": len(main), "no report": len(none), "swapped": len(swap)}}
    for name, (get_, right) in LEVEL.items():
        hit = lambda Q, n: st.mean(get_(q) == right[n] for q in Q if q["settings"] == n)
        r = o[name] = {"own report": round(st.mean(hit(main, n) for n in NAMES), 3)}
        if none:
            r["no report"] = round(st.mean(hit(none, n) for n in NAMES), 3)
            r["no report, by fault"] = {n: round(hit(none, n), 2) for n in NAMES}
        if swap:
            Q = swap + [q for q in main if q["i"] in reps]
            cell = lambda i, j, want: st.mean(get_(q) == right[want] for q in Q if q["settings"] == i and q["report"] == j)
            M = [[cell(i, j, i) for j in NAMES] for i in NAMES]
            r["same settings, another learner's report"] = round(st.mean(M[a][b] for a, b in itertools.permutations(range(8), 2)), 3)
            r["effect of the report, settings fixed"], r["p report"] = (round(x, 4) for x in row_test(M))
            S = [[cell(j, i, i) for j in NAMES] for i in NAMES]
            r["effect of the settings, report fixed"], r["p settings"] = (round(x, 4) for x in row_test(S))
            clash = [q for q in swap if right[q["settings"]] != right[q["report"]]]
            r["when settings and report disagree"] = {"follows settings": round(st.mean(get_(q) == right[q["settings"]] for q in clash), 3), "follows report": round(st.mean(get_(q) == right[q["report"]] for q in clash), 3)}
    json.dump(o, open(f"{X}/report.json", "w"), indent=1)
    print(json.dumps(o, indent=1))


if __name__ == "__main__":
    {"ask": ask, "report": analyse}[sys.argv[1]]()
