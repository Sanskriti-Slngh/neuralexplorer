"""Pretrain the frozen backbone on single, unrelated tasks (`none` kind), one backbone per seed.

Usage: .venv/bin/python p3_pretrain.py SEED [STEPS]  -> results/rsi/p3/backbone_SEED.pt
Trained: the feature layer, the base prediction, the base preconditioner P0 = L0 L0^T and the noise level.
Inner loop: the fresh path of the split model (exact recursive least squares with prior P0), no editor, no family.
The backbone never sees a family, so any use of family structure later has to come from the memories and the editor.
"""
import json
import sys
import time

import torch

from p2_tasks import D, LONG, make, observe, random_ids, tokens
from p3_model import P3, Split

B = 256


def batch(g):
    c, L = make("none", torch.zeros(B, 0))
    w = c + (L[:, 0] @ torch.randn(B, D, 1, generator=g))[..., 0]
    x, y = observe(w, LONG, g)
    ids = random_ids(B, g)[:, 0]
    demos = tokens(x, y, ids[:, None], 1.0, 1.0, 0.0)
    xq = torch.randn(B, LONG + 1, 8, D, generator=g)
    q = tokens(xq, None, ids[:, None, None], 1.0, 1.0, 0.0)
    return demos, q, (xq * w[:, None, None]).sum(-1)


def main():
    seed, steps = int(sys.argv[1]), int(sys.argv[2]) if len(sys.argv) > 2 else 3000
    torch.manual_seed(seed)
    torch.set_num_threads(1)
    m = Split("fixed")
    for p in m.parameters():
        p.requires_grad_(False)
    train = list(m.bb.parameters()) + [m.L0, m.log_lam]
    for p in train:
        p.requires_grad_(True)
    opt = torch.optim.Adam(train, 3e-3)
    g, gv = torch.Generator().manual_seed(seed), torch.Generator().manual_seed(55_000 + seed)
    t, log = time.process_time(), []
    for step in range(1, steps + 1):
        demos, q, target = batch(g)
        loss = (m(demos, q)[0] - target).square().mean() / D
        opt.zero_grad(), loss.backward(), opt.step()
        if step % 250 == 0:
            with torch.no_grad():
                demos, q, target = batch(gv)
                e = (m(demos, q)[0] - target).square().mean((0, 2)) / D
            log.append([step, loss.item(), e.tolist()])
            print(step, round(loss.item(), 4), "val error after 0..6 examples", [round(v, 3) for v in e.tolist()], flush=True)
    torch.save({"bb": m.bb.state_dict(), "L0": m.L0.detach(), "log_lam": m.log_lam.detach()}, f"{P3}/backbone_{seed}.pt")
    json.dump({"seed": seed, "steps": steps, "log": log, "cpu_seconds": time.process_time() - t}, open(f"{P3}/backbone_{seed}.json", "w"))


if __name__ == "__main__":
    main()
