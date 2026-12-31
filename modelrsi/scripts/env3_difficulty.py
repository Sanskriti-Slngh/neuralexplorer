"""GENERATED from scripts/env2_difficulty.py for environment v3 (results/modelrsi/env_v3/PREREG.md): tasks2 -> tasks3, output env_v3/difficulty,
cap 2,300 GPU-s; the report also compares with v2, splits unseen failures into execution (arithmetic slips) and the rest, and records the verdict.
Criteria D0-D4 are unchanged. `run` needs the GPU; `report` is CPU only."""
import collections
import json
import os
import random
import statistics as st
import sys
import time

from mrsi import tasks3 as T
from mrsi.grade1 import grade
from mrsi.record import read

OUT = "../results/modelrsi/env_v3/difficulty"
KINDS = [(f, c.kind) for f in T.FAMILIES for c in T.KINDS[f]]
JOBS = [(f, k, s) for s in range(1000, 1004) for f, k in KINDS]


def run():
    from mrsi.gate import open_experiment
    open_experiment("env_v3/difficulty")
    from mrsi.checker import generate_checked
    from mrsi.learner import Learner
    from mrsi.ledger import Ledger, append, rows
    from mrsi.lifetime import run_lifetime
    from mrsi.model import Reasoner
    from mrsi.record import Recorder
    led = Ledger(f"{OUT}/gpu_ledger.jsonl", 2400)  # amended 2026-12-30 (approved): 2,300 -> 2,400 to run kit_1003 only; see RUN_NOTES.md
    led.check()
    R, done = Reasoner(), {r["key"] for r in rows(f"{OUT}/runs.jsonl")}
    for f, k, s in JOBS:
        key = f"{k}_{s}"
        if key in done:
            continue
        led.check(130)
        t = time.perf_counter()
        try:
            r = run_lifetime(R, Learner(seed=s), [(f, "train", s, k)], s, recorder=Recorder(f"{OUT}/traces/{key}.jsonl.gz", f"{OUT}/adapters/{key}"), env=T)
            c = T.make_concept(f, "train", s, k)
            _, iid, ood = T.make_data(c, s, 64, 24, 24)
            outs, fixes = generate_checked(R, [e.prompt for e in iid + ood])
            append(f"{OUT}/runs.jsonl", {"key": key, "kind": k, "checked": outs, "checked_ok": [int(c.verify(e, o)) for e, o in zip(iid + ood, outs)], "fixes": fixes, **r})
        finally:
            led.charge(key, time.perf_counter() - t)
    print("spent", round(led.spent()))


def ci(xs, rnd=random.Random(0), n=4000):
    b = sorted(st.mean(rnd.choices(xs, k=len(xs))) for _ in range(n))
    return [round(st.mean(xs), 3), round(b[int(.025 * n)], 3), round(b[int(.975 * n)], 3)]


def report():
    from mrsi import tasks as V1
    R = [json.loads(l) for l in open(f"{OUT}/runs.jsonl")]
    v, right, lucky = collections.defaultdict(lambda: collections.defaultdict(list)), 0, 0
    for r in R:
        t = read(f"{OUT}/traces/{r['key']}.jsonl.gz")
        ev, E = t[0]["eval"], {x["when"]: x for x in t if x["type"] == "eval"}
        G = {w: [grade(e, o, k) for e, o, k in zip(ev, x["outputs"], x["ok"])] for w, x in E.items()}
        G["checked"] = [grade(e, o, k) for e, o, k in zip(ev, r["checked"], r["checked_ok"])]
        right += sum(g["answer"] for g in G[24])
        lucky += sum(g["answer"] and not g["valid"] for g in G[24])
        for w, g in G.items():
            for m in ("answer", "valid", "steps"):
                for p in ("iid", "pair", "long", "unseen"):
                    x = [float(a[m]) for a, e in zip(g, ev) if e["structure"] == p or (p == "unseen" and e["structure"] != "iid")]
                    if x:
                        v[(w, m, p)][r["kind"]].append(st.mean(x))
    mk = lambda *k: {a: round(st.mean(b), 3) for a, b in v[k].items()}
    al = lambda *k: [x for b in v[k].values() for x in b]
    o = {"concepts": len(R), "familiar_valid_curve": {w: ci(al(w, "valid", "iid")) for w in (0, 6, 12, 18, 24)}, "unseen_valid_curve": {w: ci(al(w, "valid", "unseen")) for w in (0, 6, 12, 18, 24)}}
    for n, k in {"familiar valid": (24, "valid", "iid"), "familiar answer": (24, "answer", "iid"), "familiar valid, checked": ("checked", "valid", "iid"), "unseen valid": (24, "valid", "unseen"),
                 "unseen answer": (24, "answer", "unseen"), "unseen valid, checked": ("checked", "valid", "unseen"), "pair valid": (24, "valid", "pair"), "long valid": (24, "valid", "long"), "unseen steps": (24, "steps", "unseen")}.items():
        o[n] = {"mean": ci(al(*k)), **mk(*k)}
    old = collections.defaultdict(list)
    for s in (0, 1, 3):
        t = read(f"../results/modelrsi/h1/traces/stream_s{s}_lr0.001.jsonl.gz")
        C = {x["c"]: x for x in t if x["type"] == "concept"}
        for x in t:
            if x["type"] == "eval" and x["when"] == 24:
                g = [grade(e, a, k)["valid"] for e, a, k in zip(C[x["c"]]["eval"], x["outputs"], x["ok"])]
                old[C[x["c"]]["rule"].split("/")[1]].append((sum(g[:24]) / 24, sum(g[24:]) / 24))
    o["v1 valid [familiar, unseen]"] = {k: [round(st.mean(x[i] for x in b), 2) for i in (0, 1)] for k, b in old.items()}
    fam, uns, zero = mk(24, "valid", "iid"), mk(24, "valid", "unseen"), st.mean(al(0, "valid", "iid") + al(0, "valid", "unseen"))
    F, U = st.mean(fam.values()), st.mean(uns.values())
    o["criteria"] = {"D0": [round(zero, 3), zero <= .05], "D1": [[k for k in fam if fam[k] < .2], sum(x >= .2 for x in fam.values()) >= 6], "D2": [round(F, 3), round(U, 3), F <= .85 and U <= .85],
                     "D3": [[k for k in uns if uns[k] < .05], sum(x >= .05 for x in uns.values()) >= 4], "D4": [round(lucky / right, 3), lucky <= .15 * right]}
    o["seconds_per_concept"] = round(st.mean(r["wall_s"] for r in R), 1)
    v2 = json.load(open("../results/modelrsi/env_v2/difficulty/report.json"))
    o["v2 [familiar valid, unseen valid]"] = {k: [v2["familiar valid"].get(k), v2["unseen valid"].get(k)] for k in fam}
    o["differences from v2 above .15"] = [k for k in fam if abs(fam[k] - v2["familiar valid"].get(k, fam[k])) > .15 or abs(uns[k] - v2["unseen valid"].get(k, uns[k])) > .15]
    from mrsi.checker import first_slip
    slips, wrong = collections.Counter(), collections.Counter()
    for r in R:
        t = read(f"{OUT}/traces/{r['key']}.jsonl.gz"); ev = t[0]["eval"]; last = [x for x in t if x["type"] == "eval" and x["when"] == 24][0]
        for e, out, k in zip(ev, last["outputs"], last["ok"]):
            if e["structure"] != "iid" and not grade(e, out, k)["valid"]:
                wrong[r["kind"]] += 1; slips[r["kind"]] += first_slip(out) is not None
    o["unseen failures that are arithmetic slips"] = {k: [slips[k], wrong[k]] for k in wrong}
    from mrsi.gate import record_verdict
    o["verdict_passed"] = record_verdict("env_v3/difficulty", {d: bool(x[-1]) for d, x in o["criteria"].items()})
    json.dump(o, open(f"{OUT}/report.json", "w"), indent=1)
    for k, x in o.items():
        print(k, json.dumps(x))


{"run": run, "report": report}[sys.argv[1]]()
