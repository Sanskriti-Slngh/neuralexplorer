"""Pretrain a Phase 4 frozen backbone on single tasks of the training kinds, each with a fresh structure (never a family).

Usage: RSI_OUT=<p4 dir> .venv/bin/python p4_pretrain.py SEED [STEPS]  -> backbone_SEED.pt
Same recipe as Phase 3 (p3_pretrain.py): feature layer, base prediction, base preconditioner and noise level are trained through the
fresh recursive-least-squares learner. A task never shares its structure with another, so no family can be learned here.
"""
import json
import sys
import time

import torch

import p4_tasks as T
from p2_tasks import D, random_ids, tokens
from p3_model import P3, Split

B = 256


def batch(g):
    ys, xs, qs, ts = [], [], [], []
    per = B // len(T.TRAIN)
    for kind in T.TRAIN:
        S = T.draw_family(kind, per, g)
        a, w = T.draw_tasks(kind, S, per, 1, g)
        x, y = T.observe(kind, S, a, w, T.LONG, g)
        xq = torch.randn(per, 1, T.LONG + 1, 8, D, generator=g)
        ts.append(T.task_values(kind, S, a, w, xq.reshape(per, 1, -1, D)).reshape(per, T.LONG + 1, 8))
        xs.append(x[:, 0]), ys.append(y[:, 0]), qs.append(xq[:, 0])
    x, y, xq, tgt = torch.cat(xs), torch.cat(ys), torch.cat(qs), torch.cat(ts)
    ids = random_ids(len(x), g)[:, 0]
    return tokens(x, y, ids[:, None], 1.0, 1.0, 0.0), tokens(xq, None, ids[:, None, None], 1.0, 1.0, 0.0), tgt


def main():
    seed, steps = int(sys.argv[1]), int(sys.argv[2]) if len(sys.argv) > 2 else 4000
    torch.manual_seed(seed)
    torch.set_num_threads(1)
    m = Split("fixed")
    for p in m.parameters():
        p.requires_grad_(False)
    train = list(m.bb.parameters()) + [m.L0, m.log_lam]
    for p in train:
        p.requires_grad_(True)
    opt = torch.optim.Adam(train, 3e-3)
    g, gv = torch.Generator().manual_seed(seed), torch.Generator().manual_seed(66_000 + seed)
    t, log = time.process_time(), []
    for step in range(1, steps + 1):
        demos, q, target = batch(g)
        loss = (m(demos, q)[0] - target).square().mean() / D
        opt.zero_grad(), loss.backward(), opt.step()
        if step % 500 == 0:
            with torch.no_grad():
                demos, q, target = batch(gv)
                e = (m(demos, q)[0] - target).square().mean((0, 2)) / D
            log.append([step, loss.item(), e.tolist()])
            print(step, round(loss.item(), 4), "val error after 0..10 examples", [round(v, 3) for v in e.tolist()], flush=True)
    torch.save({"bb": m.bb.state_dict(), "L0": m.L0.detach(), "log_lam": m.log_lam.detach()}, f"{P3}/backbone_{seed}.pt")
    json.dump({"seed": seed, "steps": steps, "log": log, "cpu_seconds": time.process_time() - t}, open(f"{P3}/backbone_{seed}.json", "w"))


if __name__ == "__main__":
    main()
