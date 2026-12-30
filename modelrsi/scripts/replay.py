"""Replay-enabled baseline. tune: two replay shares on one stream of new concepts. confirm: the winner on H1's three
streams, paired with H1's recorded no-replay runs. Batch size and number of updates are unchanged, so replay displaces
new examples instead of adding compute."""
import argparse
import copy
import json
import os
import random
import time

from mrsi import tasks as T
from mrsi.behaviour import h1_behaviours, pick_new
from mrsi.learner import BASELINE, Learner
from mrsi.ledger import Ledger, append, rows
from mrsi.lifetime import run_lifetime
from mrsi.model import Reasoner
from mrsi.record import Recorder

OUT = os.path.join(os.path.dirname(__file__), "../../results/modelrsi/replay")
KINDS = [(f, c.kind) for f in T.FAMILIES for c in T.KINDS[f]]


def spec(share):
    s = copy.deepcopy(BASELINE)
    s["memory"] = {"replay": share, "per_concept": 64}
    return s


def tuning_stream():
    used = h1_behaviours(T.make_concept, KINDS)
    for f, k in KINDS:
        pick_new(f, k, 400, used, T.make_concept)  # the diagnostic's concepts
    ks = KINDS[:]
    random.Random("replay/order").shuffle(ks)
    return [(f, "train", pick_new(f, k, 500, used, T.make_concept), k) for f, k in ks]


def h1_stream(s):
    ks = KINDS[:]
    random.Random(f"order/{s}").shuffle(ks)
    return [(f, "train", 300 + 10 * s + i, k) for i, (f, k) in enumerate(ks)]


def end_accuracy(r):
    """Mean accuracy over all 7 concepts at the end of the stream: rewards learning and keeping."""
    c = r["concepts"]
    return (sum(x["acc_at_end"] for x in c[:-1]) + (c[-1]["curve"][-1][1] + c[-1]["curve"][-1][2]) / 2) / len(c)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("stage", choices=["tune", "confirm"])
    a = ap.parse_args()
    led = Ledger(f"{OUT}/gpu_ledger.jsonl", 2700)
    led.check()
    R, path = Reasoner(), f"{OUT}/{a.stage}.jsonl"
    done = {r["key"] for r in rows(path)}
    if a.stage == "tune":
        jobs = [(f"share{x}", x, tuning_stream(), 10) for x in (0.25, 0.5)]
    else:
        t = {r["share"]: end_accuracy(r) for r in rows(f"{OUT}/tune.jsonl")}
        assert len(t) == 2
        x = max(t, key=t.get)
        print("chosen share", x, t)
        jobs = [(f"share{x}_s{s}", x, h1_stream(s), s) for s in (0, 1, 3)]
    for key, share, concepts, seed in jobs:
        if key in done:
            continue
        led.check(420)
        t0 = time.perf_counter()
        try:
            r = run_lifetime(R, Learner(spec(share), seed), concepts, seed,
                             recorder=Recorder(f"{OUT}/traces/{a.stage}_{key}.jsonl.gz", f"{OUT}/adapters/{a.stage}_{key}"))
            append(path, {"key": key, "share": share, **r})
            print(key, "end accuracy", round(end_accuracy(r), 3), [(c["kind"], round(c.get("acc_when_learned", -1), 2), round(c.get("acc_at_end", -1), 2)) for c in r["concepts"]], flush=True)
        finally:
            led.charge(key, time.perf_counter() - t0)
    print("spent", round(led.spent()))
