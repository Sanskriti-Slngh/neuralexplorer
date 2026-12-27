"""Phase 2 training. Resumes from its last save, and keeps the weights every 2,500 steps.

Usage: .venv/bin/python p2_train.py ARCH COND SEED STEPS LR SHORT OUT_DIR
  ARCH srwm|delta|tf (4 layers)   COND stay|switch   SHORT examples in a short task
Each step's batch depends only on (COND, SEED, step), so all networks see the same data and a resumed run
is the same as an uninterrupted one.
"""
import json
import math
import os
import sys
import time

import torch

from fwp import Learner
from p2_tasks import D, D_IN, ERR_NORM, LONG, batch

B, SAVE, LOG = 96, 2500, 100
DIM = {"srwm": 76, "delta": 64, "tf": 64, "gdelta": 64}  # about 135,000 to 139,000 weights each


def build(arch):
    if arch.startswith(("sp-", "lora-")):  # Phase 3 models, see p3_model.py
        from p3_model import build as build3
        return build3(arch)
    return Learner(arch, D_IN, dim=DIM[arch], layers=4)


def loss_of(model, data):
    demos, q, target, weight = data
    return ((model(demos, q)[0] - target).square() * weight).sum() / weight.sum() / ERR_NORM


@torch.no_grad()
def validate(model, cond, short):
    """Loss on fixed streams of training kinds, never used for training."""
    g = torch.Generator().manual_seed(77_000_001)
    return sum(loss_of(model, batch(cond, 200, short, g)).item() for _ in range(5)) / 5


def train(arch, cond, seed, steps, lr, short, out):
    os.makedirs(out, exist_ok=True)
    torch.manual_seed(seed)
    model = build(arch)
    opt = torch.optim.Adam(model.parameters(), lr)
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: min(1, (s + 1) / 200) * 0.5 * (1 + math.cos(math.pi * s / steps)))
    log = {"arch": arch, "cond": cond, "seed": seed, "steps": steps, "lr": lr, "short": short, "cpu_seconds": 0.0,
           "params": sum(p.numel() for p in model.parameters()), "loss": [], "val": []}
    first, last = 0, out + "/last.pt"
    if os.path.exists(last):
        s = torch.load(last, weights_only=False)
        model.load_state_dict(s["model"]), opt.load_state_dict(s["opt"]), sched.load_state_dict(s["sched"])
        first, log = s["step"], s["log"]
        print("resumed at", first, flush=True)
    g, t, cpu0 = torch.Generator(), time.process_time(), log["cpu_seconds"]
    acc = []
    for step in range(first, steps):
        g.manual_seed((seed + 1) * 1_000_003 + step * 7919 + (cond == "switch") * 500_000_000)
        loss = loss_of(model, batch(cond, B, short, g))
        opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        sched.step()
        acc.append(loss.item())
        if not math.isfinite(acc[-1]):
            raise SystemExit(f"loss is not finite at step {step}")
        done = step + 1
        if done % LOG == 0:
            log["loss"].append([done, round(sum(acc) / len(acc), 4)])
            acc = []
        if done % SAVE == 0 or done == steps:
            log["cpu_seconds"] = cpu0 + time.process_time() - t
            log["val"].append([done, round(validate(model, cond, short), 4)])
            torch.save(model.state_dict(), f"{out}/step_{done:06d}.pt")
            torch.save({"model": model.state_dict(), "opt": opt.state_dict(), "sched": sched.state_dict(), "step": done,
                        "log": log}, last + ".tmp")
            os.replace(last + ".tmp", last)
            print(arch, cond, seed, done, log["loss"][-1][1], "val", log["val"][-1][1], round(log["cpu_seconds"]), "cpu s", flush=True)
    with open(out + "/done.json", "w") as f:
        json.dump(log, f)


if __name__ == "__main__":
    torch.set_num_threads(1)
    a = sys.argv
    if a[1] == "time":  # p2_train.py time ARCH SHORT
        m = build(a[2])
        opt, g = torch.optim.Adam(m.parameters(), 1e-3), torch.Generator().manual_seed(0)
        t = time.time()
        for _ in range(30):
            l = loss_of(m, batch("switch", B, int(a[3]), g))
            opt.zero_grad(), l.backward(), opt.step()
        print(a[2], "weights", sum(p.numel() for p in m.parameters()), "seconds per 1000 steps", round((time.time() - t) / 0.03))
    else:
        train(a[1], a[2], int(a[3]), int(a[4]), float(a[5]), int(a[6]), a[7])
