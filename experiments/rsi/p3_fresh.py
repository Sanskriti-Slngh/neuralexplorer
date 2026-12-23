"""Robustness on fresh task families that no model (and no ideal learner) has seen. Every family has E|w|^2 = 4.

Usage: RSI_OUT=<p3 dir> .venv/bin/python p3_fresh.py ARCH WEIGHTS OUT.pt [N]
Kinds:
  volume         a hidden 3-dimensional subspace
  offset-plane   a plane that does not pass through zero (centre and plane each carry half the size)
  three-lines    each task lies on one of three hidden lines
  axis-lines     each task lies on one coordinate axis (sparse w)
Measures, per kind: fresh settled error; within-family gain after 4 and 12 tasks (share of fresh early error removed);
harm after 8 tasks of a training kind (line, plane, mean) then a switch to the fresh kind, announced (early, % of fresh) and
unannounced (settled, absolute). No ideal learner exists for these kinds, so results are comparisons between models only.
"""
import math
import os
import sys

import torch

from p2_eval import Net, history, queries, tri
from p2_tasks import D, N_HIST, N_OLD, _pack, draw, make, orth

FRESH = ("volume", "offset-plane", "three-lines", "axis-lines")
OLD = ("line", "plane", "mean")


def make_fresh(kind, N, g):
    z = lambda *s: torch.randn(*s, generator=g)
    zero = torch.zeros(N, D)
    if kind == "volume":
        return zero, (math.sqrt(4 / 3) * orth(z(N, D, 3)))[:, None]
    if kind == "offset-plane":
        return z(N, D) * math.sqrt(0.5), orth(z(N, D, 2))[:, None]
    if kind == "three-lines":
        return zero, 2 * torch.stack([orth(z(N, D, 1)) for _ in range(3)], 1)
    if kind == "axis-lines":
        return zero, 2 * torch.eye(D)[:, :, None].expand(N, D, D, 1)
    raise ValueError(kind)


def within(kind, N):
    g = torch.Generator().manual_seed(4242 + FRESH.index(kind))
    c, L = make_fresh(kind, N, g)
    w = draw(c, L, N_HIST + 1, g)
    return _pack(w[:, :-1], w[:, -1], g)


def switch(old, new, N):
    g = torch.Generator().manual_seed(5151 + 7 * FRESH.index(new) + OLD.index(old))
    c, L = make(old, torch.randn(N, {"line": 4, "plane": 8, "mean": 4}[old], generator=g))
    w_old = draw(c, L, N_OLD, g)
    c, L = make_fresh(new, N, g)
    w = draw(c, L, 1, g)
    return _pack(w_old, w[:, 0], g)


@torch.no_grad()
def evaluate(net, N):
    res = {}
    for k in FRESH:
        t = within(k, N)
        xq, ids = queries(N, 21), t["ids"][:, N_HIST]
        st = history(net, t, [1.0] + [0.0] * N_HIST, 1.0, 0.0, 3, {0, 4, 12})
        res[f"within:{k}"] = torch.stack([tri(net.learn(st[n], t["w_new"], t["xn"], t["yn"], xq, ids, float(n == 0), 1.0, 0.0)[0])
                                          for n in (0, 4, 12)], 1)  # [N, 3 points, (start, early, settled)]
        for o in OLD:
            t = switch(o, k, N)
            xq, ids = queries(N, 22), t["ids"][:, N_OLD]
            for use in (1.0, 0.0):
                st = history(net, t, [1.0] + [0.0] * N_OLD, use, 0.0, 3, {0, N_OLD})
                res[f"switch:{o}/{k}/{'announced' if use else 'unannounced'}"] = torch.stack(
                    [tri(net.learn(st[n], t["w_new"], t["xn"], t["yn"], xq, ids, use, use, 0.0)[0]) for n in (0, N_OLD)], 1)
    return res


def main():
    torch.set_num_threads(1)
    arch, weights, path = sys.argv[1], sys.argv[2], sys.argv[3]
    N = int(sys.argv[4]) if len(sys.argv) > 4 else 2000
    res = evaluate(Net(arch, weights), N)
    torch.save(res, path + ".tmp")
    os.replace(path + ".tmp", path)
    print("done", path)


if __name__ == "__main__":
    main()
