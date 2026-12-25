"""Phase 9 training (research/rsi_phase9_plan.md): the Phase 2-7 loop (p2_train.train, unchanged) with p9_model and
p9_tasks.batch_world9 (no announcements, related consecutive families). Matched to Phase 7: N_EX = 480, 12 streams per step, 5,000
steps, lr 0.003, the new-family tail weighted x 2. Validation: batch_world9, 24 streams, fixed seed.
Usage: RSI_OUT=<p4 dir> .venv/bin/python p9_train.py ARCH SEED STEPS LR N_EX OUT_DIR    (ARCH p9-U-S | p9-LG-S | p9-CG-S)
"""
import json
import resource
import sys

import torch

import p2_train as P
import p9_model
import p9_tasks as W9

if __name__ == "__main__":
    torch.set_num_threads(1)
    a = sys.argv
    arch, seed, steps, lr, n_ex, out = a[1], int(a[2]), int(a[3]), float(a[4]), int(a[5]), a[6]
    Bs = P.B * 60 // n_ex
    assert Bs * n_ex == P.B * 60, (Bs, n_ex)
    P.build = p9_model.build
    P.batch = lambda cond, B, short, g: W9.batch_world9(Bs, g, n_ex)
    P.validate = torch.no_grad()(lambda model, cond, short: sum(
        P.loss_of(model, W9.batch_world9(12, g, n_ex)).item()
        for g in [torch.Generator().manual_seed(99_000_001)] for _ in range(2)) / 2)
    P.train(arch, "switch", seed, steps, lr, None, out)
    log = json.load(open(out + "/done.json"))
    log.update(objective="full, final new-family segment x 2 (Phase 7 objective)", n_ex=n_ex, streams_per_step=Bs,
               examples_per_step=Bs * n_ex, examples_seen=Bs * n_ex * steps,
               max_rss_mb=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 2 ** 20,
               streams="p9_tasks.batch_world9: no announcements, related consecutive families (P_REL 0.5)")
    json.dump(log, open(out + "/done.json", "w"))
