"""Phase 11 training (research/rsi_phase11_plan.md section 2): the Phase 7 recipe (p2_train.train, unchanged; 5,000 steps, lr 0.003,
12 streams x 480 examples) with p11_model variants on stationary (p7_tasks.batch_world7) or drift (p11_tasks.batch_drift) streams.
Usage: RSI_OUT=<p4 dir> .venv/bin/python p11_train.py ARCH SEED STEPS LR N_EX STREAMS OUT_DIR   (ARCH p11-<variant>-<seed>; STREAMS stat|drift)
"""
import json
import resource
import sys

import torch

import p2_train as P
import p7_tasks as W7
import p11_model
import p11_tasks as W11

if __name__ == "__main__":
    torch.set_num_threads(1)
    a = sys.argv
    arch, seed, steps, lr, n_ex, streams, out = a[1], int(a[2]), int(a[3]), float(a[4]), int(a[5]), a[6], a[7]
    Bs = P.B * 60 // n_ex
    assert Bs * n_ex == P.B * 60
    gen = W7.batch_world7 if streams == "stat" else W11.batch_drift
    vseed = 77_000_001 if streams == "stat" else 99_000_011
    P.build = p11_model.build
    P.batch = lambda cond, B, short, g: gen(Bs, g, n_ex)
    P.validate = torch.no_grad()(lambda model, cond, short: sum(
        P.loss_of(model, gen(12, g, n_ex)).item() for g in [torch.Generator().manual_seed(vseed)] for _ in range(2)) / 2)
    P.train(arch, "switch", seed, steps, lr, None, out)
    log = json.load(open(out + "/done.json"))
    log.update(objective="Phase 7 objective", streams=streams, n_ex=n_ex, streams_per_step=Bs,
               max_rss_mb=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 2 ** 20)
    json.dump(log, open(out + "/done.json", "w"))
