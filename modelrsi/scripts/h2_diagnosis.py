"""Can Qwen3-1.7B read a report and choose the right kind of change? Eight planted faults, two per category.
  runs    GPU: every faulty learner and the healthy one on 4 diagnosis streams
  ask     GPU, short: Qwen's proposals for every report
  report  CPU"""
import collections
import functools
import json
import os
import random
import statistics as st
import sys
import time

from mrsi.generator import MENU, parse, prompt, report, summary
from mrsi.improve import changed, utility
from mrsi.verify.spec import BASE

OUT, UNITS, REPLIES = "../results/modelrsi/h2/diagnosis", range(4), 6
HEALTHY = functools.reduce(lambda s, e: changed(s, *e), [("memory.replay", 0.5), ("memory.per_concept", 64), ("execution.check", "arithmetic")], BASE)
FAULTS = {  # name: (setting, broken value). The fix is the healthy value.
    "learning rate too low": ("weights.lr", 1e-4), "wrong optimizer": ("weights.optimizer", "sgd"),
    "no replay": ("memory.replay", 0.0), "nothing kept to replay": ("memory.per_concept", 0),
    "answers cut off": ("execution.max_tokens", 64), "no arithmetic check": ("execution.check", "none"),
    "tiny batches": ("learning.batch", 2), "replay hardly counts": ("learning.replay_weight", 0.1),
}
LEARNERS = {"healthy": HEALTHY, **{n: changed(HEALTHY, *e) for n, e in FAULTS.items()}}
CAT = {n: p.split(".")[0] for n, (p, _) in FAULTS.items()}
PROBES = {"arithmetic corrected by a calculator": ("execution.check", "arithmetic"), "longer answers allowed": ("execution.max_tokens", 320)}
DETAIL = ("scores", "signals", "signals_and_probes")


def runs():
    from mrsi.gate import open_experiment
    open_experiment("h2/diagnosis")
    from mrsi.evaluate import real_evaluator
    from mrsi.ledger import Ledger
    led = Ledger(f"{OUT}/gpu_ledger.jsonl", 8000)  # Amendment 2
    ev = real_evaluator(f"{OUT}/cache", None)
    saved = ev._train

    def no_training(system, pool, unit):  # Amendment 2
        from mrsi.evaluate import digest, training_part
        if not os.path.exists(f"{ev.dir}/adapters/{digest([training_part(system), pool, unit, None])}/done.json"):
            raise SystemExit("STOPPED: this step would train a learner")
        return saved(system, pool, unit)
    ev._train = no_training
    todo = [(f"{n}|{u}", s, u) for u in UNITS for n, s in LEARNERS.items()] + [(f"{n}+{p}|{u}", changed(s, *e), u) for u in UNITS for n, s in LEARNERS.items() for p, e in PROBES.items()]
    slim = {}
    for key, s, u in todo:
        led.check(150)
        t = time.perf_counter()
        r = ev.run(s, "diagnosis", u)
        slim[key] = {k: r[k] for k in ("scores", "by_concept", "losses", "cost")} | {"concepts": [{k: c[k] for k in ("kind", "outputs", "after", "end")} for c in r["concepts"]]}
        led.charge(key, time.perf_counter() - t)
        print(key, {k: round(v, 2) for k, v in r["scores"].items()}, round(time.perf_counter() - t), "s", flush=True)
    json.dump(slim, open(f"{OUT}/runs.json", "w"))


def probes(R, name, units):
    m = lambda n: st.mean(R[f"{n}|{u}"]["scores"]["performance"] for u in units)
    return {p: m(f"{name}+{p}") - m(name) for p in PROBES}


def ask():
    from mrsi.gate import open_experiment
    open_experiment("h2/diagnosis")
    from mrsi.llm import LocalLLM
    R, jobs, meta = json.load(open(f"{OUT}/runs.json")), [], []
    for n, s in LEARNERS.items():
        for d in DETAIL:
            for left_out in UNITS:  # four versions of each report, each from three streams
                us = [u for u in UNITS if u != left_out]
                text = report([R[f"{n}|{u}"] for u in us], d, probes(R, n, us))
                for i in range(REPLIES):
                    meta.append({"fault": n, "detail": d, "left_out": left_out, "i": i})
                    jobs.append(prompt(s, text, [], None, MENU, random.Random(f"{left_out}/{i}")))  # same menu order for every fault
    B = 48
    from mrsi.ledger import Ledger
    led, t0 = Ledger(f"{OUT}/gpu_ledger.jsonl", 8000), time.perf_counter()
    led.check(300)
    out = [t for r in LocalLLM().batch([{"prompts": jobs[a:a + B], "temperature": 0.7, "seed": a} for a in range(0, len(jobs), B)]) for t in r]
    led.charge("replies", time.perf_counter() - t0)
    with open(f"{OUT}/replies.jsonl", "w") as f:
        for m, q, t in zip(meta, jobs, out):
            got = parse(t, LEARNERS[m["fault"]], MENU)
            f.write(json.dumps({**m, "path": got and got[0], "value": got and got[1], "weakness": got and got[2], "reply": t, "prompt": q if m["i"] == 0 else None}) + "\n")
    print(len(out), "replies")


def permutation(M, names, right, rnd, n=20000):
    """M[fault][x] = share of replies choosing x. Does the right choice depend on WHOSE report was read? A fixed answer scores exactly 0."""
    score = lambda who: st.mean(M[w][right[f]] for f, w in zip(names, who))
    base = score(names)
    other = [score(rnd.sample(names, len(names))) for _ in range(n)]
    return base, st.mean(other), (1 + sum(o >= base - 1e-12 for o in other)) / (n + 1)


def analyse():
    R, Q = json.load(open(f"{OUT}/runs.json")), [json.loads(l) for l in open(f"{OUT}/replies.jsonl")]
    rnd, names, o = random.Random(0), list(FAULTS), {}
    U = {n: [utility(R[f"{n}|{u}"]["scores"]) for u in UNITS] for n in LEARNERS}
    o["fault costs utility"] = {n: [round(st.mean(U["healthy"]), 3), round(st.mean(U[n]), 3), round(st.mean(h - x for h, x in zip(U["healthy"], U[n])), 3), sum(h > x for h, x in zip(U["healthy"], U[n]))] for n in names}
    real = [n for n in names if o["fault costs utility"][n][2] >= .03 and o["fault costs utility"][n][3] >= 3]
    o["faults that matter"] = real
    sizes = collections.Counter(p.split(".")[0] for p in MENU)
    chance = {"category": st.mean(sizes[CAT[n]] / len(MENU) for n in real), "setting": 1 / len(MENU)}
    o["random proposer"] = {k: round(v, 3) for k, v in chance.items()}
    for d in DETAIL:
        C, S = {}, {}
        for n in names:
            x = [q for q in Q if q["fault"] == n and q["detail"] == d]
            C[n], S[n] = collections.Counter(), collections.Counter()
            for q in x:
                C[n][q["path"].split(".")[0] if q["path"] else "unusable"] += 1 / len(x)
                S[n][q["path"] or "unusable"] += 1 / len(x)
        a, b, p = permutation(C, real, CAT, rnd)
        a2, b2, p2 = permutation(S, real, {n: FAULTS[n][0] for n in real}, rnd)
        fix = st.mean(st.mean(float(q["path"] == FAULTS[n][0] and q["value"] == dict(HEALTHY[CAT[n]])[FAULTS[n][0].split(".")[1]]) for q in Q if q["fault"] == n and q["detail"] == d) for n in real)
        tot = sum((C[n] for n in names), collections.Counter())
        o[d] = {"usable": round(1 - tot["unusable"] / len(names), 3), "right category": round(a, 3), "same, reports swapped": round(b, 3), "p category": round(p, 4), "right setting": round(a2, 3),
                "same setting, reports swapped": round(b2, 3), "p setting": round(p2, 4), "exact fix": round(fix, 3), "best fixed category": round(max(sum(CAT[n] == c for n in real) for c in sizes) / len(real), 3),
                "categories chosen": {k: round(v / len(names), 2) for k, v in tot.most_common()}, "settings chosen": {k: round(v / len(names), 2) for k, v in sum((S[n] for n in names), collections.Counter()).most_common(6)},
                "right category by fault": {n: round(C[n][CAT[n]], 2) for n in names}}
    f = o["signals_and_probes"]
    o["criteria"] = {"G0": [len(real), len(real) >= 6], "G1": [f["right category"], f["same, reports swapped"], f["p category"], f["p category"] < .05],
                     "G2": [f["right category"], round(chance["category"], 3), f["right category"] >= chance["category"] + .10], "G3": [f["usable"], f["usable"] >= .8]}
    json.dump(o, open(f"{OUT}/report.json", "w"), indent=1)
    if "--dry" not in sys.argv:
        from mrsi.gate import record_verdict
        record_verdict("h2/diagnosis", {k: bool(v[-1]) for k, v in o["criteria"].items()})
    for k, v in o.items():
        print(k, json.dumps(v))


if __name__ == "__main__":
    {"runs": runs, "ask": ask, "report": analyse}[sys.argv[1]]()
