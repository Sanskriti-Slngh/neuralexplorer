"""Phase 4 training: the Phase 2 loop (p2_train.train) unchanged, with Phase 4 streams and models swapped in.

Usage: RSI_OUT=<p4 dir> .venv/bin/python p4_train.py ARCH SEED STEPS LR OUT_DIR
  ARCH: tf (Phase 2 Transformer)  |  p3-full-S (Phase 3 architecture, Phase 4 backbone of seed S)  |  p4-MODE-S (p4_model.Multi)
  LR "auto": the rate tuning chose for that model family (lowest final validation loss in tune_<family>_<rate>).
Each step's batch depends only on (SEED, step); validation streams are fixed and never used for training.
"""
import json
import sys

import torch

import p2_train as P
import p4_tasks as T
from p3_model import Split
from p4_model import P4, Multi

RATES = ("0.0003", "0.001", "0.003")


def build(arch):
    p = arch.split("-")
    if p[0] == "p3":
        return Split("hand") if p[1] == "hand" else Split(p[1], int(p[2]))
    if p[0] == "p4":
        return Multi(p[1], int(p[2]))
    return P.Learner(arch, P.D_IN, dim=P.DIM[arch], layers=4)


def family(arch):
    return "tf" if arch == "tf" else arch.rsplit("-", 1)[0]


P.build = build
P.batch = lambda cond, B, short, g: T.batch(B, g)

if __name__ == "__main__":
    torch.set_num_threads(1)
    a = sys.argv
    arch, seed, steps, lr, out = a[1], int(a[2]), int(a[3]), a[4], a[5]
    if lr.startswith("auto"):  # "auto": this model's own tuning; "auto:FAMILY": another family's (ablations share the bank's rate)
        fam = lr.split(":", 1)[1] if ":" in lr else family(arch)
        val = {r: json.load(open(f"{P4}/tune_{fam}_{r}/done.json"))["val"][-1][1] for r in RATES}
        lr = min(val, key=val.get)
        print("tuning", val, "->", lr, flush=True)
    P.train(arch, "switch", seed, steps, float(lr), T.SHORT, out)
