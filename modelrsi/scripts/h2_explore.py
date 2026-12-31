"""Exploratory questions about Qwen's diagnoses (PREREG, Amendment 2). Runs only after the preregistered verdict exists. No training.
  ask     GPU, inference only: three extra question sets
  report  CPU"""
import collections
import json
import os
import random
import re
import statistics as st
import sys

from h2_diagnosis import CAT, DETAIL, FAULTS, HEALTHY, LEARNERS, OUT, REPLIES, UNITS, probes

from mrsi.generator import MENU, options, parse, prompt, report

X = f"{OUT}/exploratory"
TOLD = {
    "learning rate too low": "The learning rate is far too low, so training barely changes the model.", "wrong optimizer": "The optimizer is plain gradient descent, which makes almost no progress here.",
    "no replay": "Training never uses examples of earlier concepts, so earlier concepts are forgotten.", "nothing kept to replay": "No examples of finished concepts are kept, so nothing can be replayed and earlier concepts are forgotten.",
    "answers cut off": "Answers are cut off because the longest allowed answer is too short.", "no arithmetic check": "False arithmetic in the answers is never corrected.",
    "tiny batches": "Each update uses too few examples.", "replay hardly counts": "Replayed examples have almost no weight in the loss, so earlier concepts are forgotten.",
}
CAUSE = {
    "learning rate too low": r"learning rate|\blr\b|step size", "wrong optimizer": r"optimi[sz]er|\bsgd\b|gradient descent", "no replay": r"replay|rehears|revisit|(never|not|no|without)\b.{0,30}examples (of|from) earlier",
    "nothing kept to replay": r"(kept|keep|stor|sav|retain)\w* .{0,30}example|example\w* .{0,30}(kept|stored|saved|retained)|memory (size|capacity)|replay", "answers cut off": r"cut.?off|truncat|too short|token limit|length limit|max_tokens",
    "no arithmetic check": r"arithmetic|calculat", "tiny batches": r"batch|examples per update|few examples", "replay hardly counts": r"replay.{0,40}weight|weight.{0,40}replay",
}
SYMPTOM = r"forg[eo]t|retention|retain|earlier concept|loss|transfer|longer|unfamiliar|generali[sz]|new problems|not improve|did not|got worse|performance|low|poor|incorrect|wrong|error|solved|correct|arithmetic|cut.?off|steps"
STATED = ("answers cut off", "no arithmetic check")  # the report names these causes itself
R_ = [("memory.retrieve", v) for v in (2, 4, 8)]
SLOW = [("weights.lr", 3e-4)]
GOOD = {  # fault: (A repairs, B plausible)
    "learning rate too low": ([("weights.lr", v) for v in (3e-4, 1e-3, 2e-3)], [("weights.lr", 5e-3), ("weights.warmup", 1)] + R_),
    "wrong optimizer": ([("weights.optimizer", "adam")], [("weights.lr", 2e-3), ("weights.lr", 5e-3), ("weights.warmup", 1), ("weights.clip", 100.0)] + R_),
    "no replay": ([("memory.replay", v) for v in (.25, .5, .75)], R_ + SLOW),
    "nothing kept to replay": ([("memory.per_concept", v) for v in (16, 64)], SLOW),
    "answers cut off": ([("execution.max_tokens", v) for v in (128, 224, 320)], []),
    "no arithmetic check": ([("execution.check", "arithmetic")], [("execution.retries", 1), ("execution.retries", 3), ("execution.samples", 3), ("execution.samples", 5)]),
    "tiny batches": ([("learning.batch", v) for v in (4, 8)], SLOW),
    "replay hardly counts": ([("learning.replay_weight", v) for v in (.5, 1.0, 2.0)], [("memory.replay", .75)] + SLOW),
}
BAD = [("weights.optimizer", "sgd"), ("weights.lr", 1e-4), ("learning.batch", 2), ("weights.rank", 2), ("execution.max_tokens", 64), ("execution.check", "none"), ("memory.replay", 0.0), ("memory.per_concept", 0), ("learning.replay_weight", .5)]


def grade(fault, path, value):
    if path is None:
        return "unusable"
    a, b = GOOD[fault]
    return "A" if (path, value) in a else "B" if (path, value) in b else "D" if (path, value) in BAD else "C"


def coded(fault, text):
    t = (text or "").lower()
    return "cause" if re.search(CAUSE[fault], t) else "symptom only" if re.search(SYMPTOM, t) else "neither"


def copied(text, source, n=4):
    w = lambda s: re.findall(r"[a-z]+", s.lower())
    a, b = w(text or ""), w(source)
    runs = {tuple(b[i:i + n]) for i in range(len(b) - n + 1)}
    return any(tuple(a[i:i + n]) in runs for i in range(len(a) - n + 1))


def texts(R, n, d):
    for out in UNITS:
        us = [u for u in UNITS if u != out]
        yield out, report([R[f"{n}|{u}"] for u in us], d, probes(R, n, us))


def ask():
    from mrsi.gate import open_experiment
    from mrsi.ledger import Ledger
    from mrsi.llm import LocalLLM
    open_experiment("h2/diagnosis")
    assert os.path.exists(f"{OUT}/verdict.json"), "the preregistered verdict comes first"
    os.makedirs(X, exist_ok=True)
    R, meta, jobs = json.load(open(f"{OUT}/runs.json")), [], []
    D = "signals_and_probes"
    healthy = dict(texts(R, "healthy", D))
    for n in FAULTS:
        for out, text in texts(R, n, D):
            for kind, sys_, t in (("report only", HEALTHY, text), ("settings only", LEARNERS[n], healthy[out]), ("told the cause", LEARNERS[n], TOLD[n])):
                for i in range(REPLIES):
                    meta.append({"fault": n, "set": kind, "left_out": out, "i": i})
                    jobs.append(prompt(sys_, t, [], None, MENU, random.Random(f"{out}/{i}")))
    led, B = Ledger(f"{OUT}/gpu_ledger.jsonl", 8500), 48
    got = LocalLLM().saved_batches([{"prompts": jobs[a:a + B], "temperature": 0.7, "seed": 5000 + a} for a in range(0, len(jobs), B)], f"{X}/replies_raw.jsonl", led, "exploratory replies")
    with open(f"{X}/replies.jsonl", "w") as f:
        for m, q, t in zip(meta, jobs, got):
            p = parse(t, HEALTHY if m["set"] == "report only" else LEARNERS[m["fault"]], MENU)
            f.write(json.dumps({**m, "path": p and p[0], "value": p and p[1], "weakness": p and p[2], "reply": t, "prompt": q if m["i"] == 0 else None}) + "\n")
    print(len(got), "replies")


def analyse():
    R = json.load(open(f"{OUT}/runs.json"))
    Q = [json.loads(l) for l in open(f"{OUT}/replies.jsonl")]
    E = [json.loads(l) for l in open(f"{X}/replies.jsonl")] if os.path.exists(f"{X}/replies.jsonl") else []  # not run: the cap was reached
    os.makedirs(X, exist_ok=True)
    src = {(n, d, out): t for n in LEARNERS for d in DETAIL for out, t in texts(R, n, d)}
    share = lambda v: {k: round(c / len(v), 2) for k, c in collections.Counter(v).most_common()}
    hit = lambda q: q["path"] == FAULTS[q["fault"]][0]
    o = {"by report": {}, "by fault, full report": {}, "extra sets": {}, "random proposer": {}}
    row = lambda q: {"right category": round(st.mean(bool(x["path"]) and x["path"].split(".")[0] == CAT[x["fault"]] for x in q), 3), "right setting": round(st.mean(map(hit, q)), 3), "grades": share([grade(x["fault"], x["path"], x["value"]) for x in q])}
    for d in DETAIL:
        q = [x for x in Q if x["detail"] == d and x["fault"] in FAULTS]
        o["by report"][d] = {**row(q), "weakness, cause not stated in report": share([coded(x["fault"], x["weakness"]) for x in q if x["path"] and x["fault"] not in STATED]),
                             "weakness, cause stated in report": share([coded(x["fault"], x["weakness"]) for x in q if x["path"] and x["fault"] in STATED]),
                             "copies the report": round(st.mean(copied(x["weakness"], src[x["fault"], d, x["left_out"]]) for x in q if x["path"]), 3)}
    for n in FAULTS:
        q = [x for x in Q if x["detail"] == DETAIL[2] and x["fault"] == n]
        o["by fault, full report"][n] = {**row(q), "weakness": share([coded(n, x["weakness"]) for x in q if x["path"]]), "settings": share([f"{x['path']}={x['value']}" for x in q])}
        op = options(LEARNERS[n])
        per = collections.Counter(p for p, _ in op)
        g = collections.Counter()
        for p, v in op:
            g[grade(n, p, v)] += 1 / len(per) / per[p]
        o["random proposer"][n] = {k: round(v, 3) for k, v in sorted(g.items())}
    o["random proposer"]["mean"] = {k: round(st.mean(o["random proposer"][n].get(k, 0) for n in FAULTS), 3) for k in "ABCD"}
    for s in ("report only", "settings only", "told the cause"):
        q = [x for x in E if x["set"] == s]
        if not q:
            o["extra sets"][s] = "not run"
            continue
        o["extra sets"][s] = {**row(q), "right setting by fault": {n: round(st.mean(hit(x) for x in q if x["fault"] == n), 2) for n in FAULTS}}
    o["healthy learner, settings chosen"] = share([x["path"] for x in Q if x["fault"] == "healthy" and x["detail"] == DETAIL[2]])
    pos = []
    for x in Q:
        if x["path"]:
            order = list(MENU)
            random.Random(f"{x['left_out']}/{x['i']}").shuffle(order)
            pos.append(order.index(x["path"]))
    o["menu position of the choice, share per quarter"] = [round(st.mean(a <= p / len(MENU) < a + .25 for p in pos), 2) for a in (0, .25, .5, .75)]
    ex = {}
    for n in FAULTS:
        q = [x for x in Q if x["fault"] == n and x["detail"] == DETAIL[2]]
        for name, keep in (("successful", lambda x: grade(n, x["path"], x["value"]) == "A"), ("unsuccessful", lambda x: grade(n, x["path"], x["value"]) != "A")):
            k = [x for x in q if keep(x)]
            if k:
                top = collections.Counter((x["path"], str(x["value"])) for x in k).most_common(1)[0]
                ex.setdefault(n, {})[name] = {"times": top[1], "of": len(q), "reply": next(x["reply"] for x in k if (x["path"], str(x["value"])) == top[0])}
    o["examples"] = ex
    json.dump(o, open(f"{X}/report.json", "w"), indent=1)
    print(json.dumps(o, indent=1))


if __name__ == "__main__":
    {"ask": ask, "report": analyse}[sys.argv[1]]()
