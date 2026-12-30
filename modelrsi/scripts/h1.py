"""Task H1 stages. Every row is saved as soon as it exists; reruns skip finished rows.
  profile            one small lifetime per family, timing and peak memory
  lr  --lrs a b c    single-concept learning curves for every kind at each learning rate
  icl                no-training reference: k worked examples in the prompt
  stream --seeds ..  sequential lifetimes (curves plus retention) with the baseline learner
Only the `train` split is used here. `selection` and `evaluation` stay untouched for H2-H5."""
import argparse
import copy
import json
import os
import random
import time

import mlx.core as mx

from mrsi import tasks as T
from mrsi.learner import BASELINE, Learner
from mrsi.ledger import Ledger, append, rows
from mrsi.lifetime import Budget, run_lifetime
from mrsi.model import Reasoner
from mrsi.record import Recorder

OUT = os.path.join(os.path.dirname(__file__), "../../results/modelrsi/h1")
KINDS = [(f, c.kind) for f in T.FAMILIES for c in T.KINDS[f]]

ap = argparse.ArgumentParser()
ap.add_argument("stage", choices=["profile", "lr", "icl", "stream"])
ap.add_argument("--lrs", type=float, nargs="+", default=[3e-4, 1e-3, 3e-3])
ap.add_argument("--lr", type=float, default=BASELINE["lr"]["base"])
ap.add_argument("--seeds", type=int, nargs="+", default=[0])
ap.add_argument("--shots", type=int, default=8)
ap.add_argument("--cap", type=float, default=5400, help="total H1 GPU-seconds")
a = ap.parse_args()

led = Ledger(f"{OUT}/gpu_ledger.jsonl", a.cap)
led.check()
path = f"{OUT}/{a.stage}.jsonl"
seen = {r["key"] for r in rows(path)}
R = Reasoner()


def spec(lr):
    s = copy.deepcopy(BASELINE)
    s["lr"]["base"] = lr
    return s


def rec(key):
    """Full traces (committed) and end-of-concept adapters (local only) for one row."""
    name = f"{a.stage}_{key.replace('/', '_')}"
    return Recorder(f"{OUT}/traces/{name}.jsonl.gz", f"{OUT}/adapters/{name}")


def go(key, fn):
    if key in seen:
        return
    led.check()
    t = time.perf_counter()
    try:
        row = fn()
        append(path, {"key": key, **row})
    finally:
        led.charge(f"{a.stage}:{key}", time.perf_counter() - t)


if a.stage == "profile":
    b = Budget(chunks=1, chunk=16, updates=6)
    for f, k in (("math", "ops"), ("algo", "graph"), ("code", "kit")):
        mx.reset_peak_memory()
        go(f"{f}/{k}", lambda: {**run_lifetime(R, Learner(BASELINE, 0), [(f, "train", 100, k)], 0, b,
                                               recorder=rec(f"{f}/{k}")),
                                "peak_gb": mx.get_peak_memory() / 1e9})
        r = [x for x in rows(path) if x["key"] == f"{f}/{k}"][-1]
        print(json.dumps({k: r[k] for k in ("compute", "wall_s", "peak_gb")}))
elif a.stage == "lr":
    for s in a.seeds:
        for f, k in KINDS:
            for lr in a.lrs:
                print("lr", lr, end=" ")
                go(f"{f}/{k}/s{s}/lr{lr:g}", lambda: {"lr": lr, **run_lifetime(
                    R, Learner(spec(lr), s), [(f, "train", 200 + s, k)], s,
                    recorder=rec(f"{f}/{k}/s{s}/lr{lr:g}"))})
elif a.stage == "icl":
    for s in a.seeds:
        for f, k in KINDS:
            def one():
                c = T.make_concept(f, "train", 200 + s, k)
                tr, iid, ood = T.make_data(c, s, 64, 24, 24)
                R.reset(s)
                pre = "\n\n".join(e.prompt + e.target for e in tr[:a.shots]) + "\n\n"
                _, ok, outs = R.accuracy(c, iid + ood, prefix=pre)
                rc = rec(f"{f}/{k}/s{s}/k{a.shots}")
                rc.concept(0, c, tr[:a.shots], iid, ood)
                rc.evaluation(0, "icl", ok, outs)
                r = {"kind": f"{f}/{k}", "seed": s, "shots": a.shots, "iid": sum(ok[:24]) / 24, "ood": sum(ok[24:]) / 24,
                     "sample": outs[0][:200]}
                print(r)
                return r
            go(f"{f}/{k}/s{s}/k{a.shots}", one)
else:
    for s in a.seeds:
        ks = KINDS[:]
        random.Random(f"order/{s}").shuffle(ks)
        go(f"s{s}/lr{a.lr:g}", lambda: run_lifetime(
            R, Learner(spec(a.lr), s), [(f, "train", 300 + 10 * s + i, k) for i, (f, k) in enumerate(ks)], s,
            recorder=rec(f"s{s}/lr{a.lr:g}")))
print(f"H1 GPU spent {led.spent():.0f}/{a.cap:.0f}s")
