"""Phase 7 pilot training (research/rsi_phase7_plan.md): the Phase 2-6 loop (p2_train.train, unchanged) with p7_model and
p7_tasks.batch_world7 (Phase 6 world streams plus a new-family final segment, weighted x 2).

Usage: RSI_OUT=<p4 dir> .venv/bin/python p7_train.py ARCH SEED STEPS LR N_EX OUT_DIR    (ARCH p7-Q7-0 | p7-Q7r-0 | p7-N7-0)
Matched to Phase 6: N_EX = 480, 12 streams per step, 5000 steps. Validation: Phase 7 streams of 480 examples, 24 streams, fixed seed.
"""
import json
import resource
import sys

import torch

import p2_train as P
import p7_model
import p7_tasks as W7

if __name__ == "__main__":
    torch.set_num_threads(1)
    a = sys.argv
    arch, seed, steps, lr, n_ex, out = a[1], int(a[2]), int(a[3]), float(a[4]), int(a[5]), a[6]
    Bs = P.B * 60 // n_ex
    assert Bs * n_ex == P.B * 60, (Bs, n_ex)
    P.build = p7_model.build
    P.batch = lambda cond, B, short, g: W7.batch_world7(Bs, g, n_ex)
    P.validate = torch.no_grad()(lambda model, cond, short: sum(
        P.loss_of(model, W7.batch_world7(12, g, n_ex)).item()
        for g in [torch.Generator().manual_seed(77_000_001)] for _ in range(2)) / 2)
    P.train(arch, "switch", seed, steps, lr, None, out)
    log = json.load(open(out + "/done.json"))
    log.update(objective="full, final new-family segment x 2", n_ex=n_ex, streams_per_step=Bs, examples_per_step=Bs * n_ex,
               examples_seen=Bs * n_ex * steps, max_rss_mb=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 2 ** 20,
               streams="world + new-family tail (p7_tasks.batch_world7)")
    json.dump(log, open(out + "/done.json", "w"))
