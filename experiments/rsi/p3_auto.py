"""Train a Phase 3 model with the learning rate that tuning chose for the full model (lowest final validation loss).

Usage: .venv/bin/python p3_auto.py ARCH COND SEED STEPS SHORT OUT_DIR   (B2 shares the full model's rate, as planned)
"""
import json
import sys

import torch

from p2_train import train
from p3_model import P3

RATES = ("0.0003", "0.001", "0.003")

if __name__ == "__main__":
    torch.set_num_threads(1)
    a = sys.argv
    val = {r: json.load(open(f"{P3}/tune_full_{r}/done.json"))["val"][-1][1] for r in RATES}
    lr = min(val, key=val.get)
    print("tuning", val, "->", lr, flush=True)
    train(a[1], a[2], int(a[3]), int(a[4]), float(lr), int(a[5]), a[6])
