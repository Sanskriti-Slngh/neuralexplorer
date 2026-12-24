"""Phase 6 pilot training on world streams: the Phase 4/5 training loop (p2_train.train, unchanged) with p6_tasks.batch_world.

Usage: RSI_OUT=<p4 dir> .venv/bin/python p6_train.py ARCH SEED STEPS LR N_EX OUT_DIR
Matched to the Phase 5 L arms: N_EX = 480 examples per stream, 96 * 60 / N_EX = 12 streams per step (5,760 examples per step),
full-stream gradient, the Phase 5 learning rates. Validation: world streams of 60 examples (fixed seed), so the validation loss
tracks the training distribution. done.json adds examples seen, streams per step and peak memory.
"""
import json
import resource
import sys

import torch

import p2_train as P
import p4_train  # noqa: F401  (sets P.build: Phase 4 models)
import p6_tasks as W

if __name__ == "__main__":
    torch.set_num_threads(1)
    a = sys.argv
    arch, seed, steps, lr, n_ex, out = a[1], int(a[2]), int(a[3]), float(a[4]), int(a[5]), a[6]
    Bs = P.B * 60 // n_ex
    assert Bs * n_ex == P.B * 60, (Bs, n_ex)
    P.batch = lambda cond, B, short, g: W.batch_world(Bs if B == P.B else B, g, n_ex if B == P.B else 60)
    P.validate = torch.no_grad()(lambda model, cond, short: sum(
        P.loss_of(model, W.batch_world(200, g, 60)).item()
        for g in [torch.Generator().manual_seed(66_000_001)] for _ in range(5)) / 5)
    P.train(arch, "switch", seed, steps, lr, None, out)
    log = json.load(open(out + "/done.json"))
    log.update(objective="full", n_ex=n_ex, streams_per_step=Bs, examples_per_step=Bs * n_ex, examples_seen=Bs * n_ex * steps,
               max_rss_mb=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 2 ** 20, streams="world (p6_tasks.batch_world)")
    json.dump(log, open(out + "/done.json", "w"))
