"""Phase 5 horizon pilot: the Phase 4 training loop (p2_train.train, unchanged) with long training streams.

Usage: RSI_OUT=<p4 dir> .venv/bin/python p5_train.py ARCH SEED STEPS LR N_EX SEGMENT OUT_DIR [OBJ]
  N_EX     examples per training stream (Phase 4: 60)
  SEGMENT  none -> "L" (same per-task family hazard); 60 -> "L-concat" (new family forced every 60 examples, so the family-run
           distribution matches 60-example streams)
  OBJ      full (default): Phase 4 loss, gradient through the whole stream
           trunc60: the same loss, but the stream is run in chunks of 60 examples with the state carried forward and its
                    gradient stopped between chunks (long lifetimes without long-horizon credit assignment)
           late:    loss weights ramp linearly over the stream's positions from 0 to 2 (mean 1), favouring later tasks
Observation budget matched to Phase 4: batch = 96 * 60 / N_EX streams, so every step sees 5,760 training examples.
Validation stays on Phase 4's 60-example streams (p2_train.validate with p4_tasks.batch), so validation losses are comparable.
Logged in done.json besides p2_train's log: examples seen, streams per step, peak memory (max RSS), run-length statistics.
"""
import json
import resource
import sys

import torch

import p2_train as P
import p4_tasks as T
import p4_train  # sets P.build and P.batch (Phase 4 models and streams)
import p5_tasks as Q
from p2_tasks import D

def detach(st):
    if isinstance(st, dict):
        return {k: detach(v) for k, v in st.items()}
    if isinstance(st, (list, tuple)):
        return type(st)(detach(v) for v in st)
    return st.detach() if torch.is_tensor(st) else st


def chunked(model, demos, q, chunk, stop_grad=True):
    """Predictions for every query position, running the stream in chunks of `chunk` demos with the state carried forward."""
    N, st, out = demos.shape[1], None, []
    for c in range(0, N, chunk):
        e = min(N, c + chunk)
        p, st = model(demos[:, c:e], q[:, c:e + 1], st)
        out.append(p if e == N else p[:, :-1])
        if stop_grad:
            st = detach(st)
    return torch.cat(out, 1)


def loss_trunc(model, data, chunk=60):
    demos, q, target, weight = data
    return ((chunked(model, demos, q, chunk) - target).square() * weight).sum() / weight.sum() / D


def loss_late(model, data):
    demos, q, target, weight = data
    n = weight.shape[1]
    w = weight * (2.0 * torch.arange(n) / (n - 1))[None, :, None]
    return ((model(demos, q)[0] - target).square() * w).sum() / w.sum() / D


if __name__ == "__main__":
    torch.set_num_threads(1)
    a = sys.argv
    arch, seed, steps, lr, n_ex, seg, out = a[1], int(a[2]), int(a[3]), float(a[4]), int(a[5]), a[6], a[7]
    seg = None if seg == "none" else int(seg)
    obj = a[8] if len(a) > 8 else "full"
    train_loss = {"full": P.loss_of, "trunc60": loss_trunc, "late": loss_late}[obj]
    val_loss = P.loss_of
    Bs = P.B * 60 // n_ex
    assert Bs * n_ex == P.B * 60, (Bs, n_ex)
    short_batch = lambda cond, B, short, g: T.batch(B, g)
    P.batch = lambda cond, B, short, g: Q.batch_long(Bs, g, n_ex, seg) if B == P.B else short_batch(cond, B, short, g)
    P.validate = torch.no_grad()(lambda model, cond, short: sum(
        val_loss(model, short_batch(cond, 200, short, g)).item()
        for g in [torch.Generator().manual_seed(77_000_001)] for _ in range(5)) / 5)
    P.loss_of = train_loss  # p2_train.train calls loss_of for the training batches; validation keeps the Phase 4 loss
    P.train(arch, "switch", seed, steps, lr, T.SHORT, out)
    log = json.load(open(out + "/done.json"))
    L, Fm, NT = Q.run_stats(400, torch.Generator().manual_seed(5), n_ex, seg)
    log.update(objective=obj, n_ex=n_ex, segment=seg, streams_per_step=Bs, examples_per_step=Bs * n_ex, examples_seen=Bs * n_ex * steps,
               max_rss_mb=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 2 ** 20,
               run_len_mean=L.mean().item(), run_len_p90=L.quantile(0.9).item(), run_len_max=L.max().item(),
               families_per_stream=Fm.mean().item(), tasks_per_stream=NT.mean().item())
    json.dump(log, open(out + "/done.json", "w"))
