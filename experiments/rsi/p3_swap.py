"""Exact editor swap (Waiting-for-Godel style) and the second-order test, for split-memory models.

Usage: RSI_OUT=<p3 dir> .venv/bin/python p3_swap.py ARCH WEIGHTS OUT.pt [N]

1. Component swap. After 0 (fresh) or 12 (experienced) tasks of a family, close the last task. Knowledge K = mu; strategy
   S = (Sig_f, Sig_s, n, N). Run a new task of the same family from each of the four combinations (K from a, S from b) and
   record the error after 0..6 examples. Strategy effect = error(K, S fresh) - error(K, S experienced), for K fixed: the same
   target, a different editor.
2. Second-order test. After 8 tasks, keep S's content but reset its counts n, N to 0 ("fresh writer"), or keep them
   ("experienced writer"). Both then learn 4 more tasks of the family, then the probe task. If the experienced writer ends
   better, experience improved how the strategy itself is updated.
Also on linked streams (`linked:ellipse`, `linked:mix`): experienced = after 4 families.
"""
import sys

import torch

from p2_eval import Net, history, queries
from p2_tasks import HELD_OUT, N_HIST, PER_FAM, TRAIN_KINDS, test_linked, test_within

KINDS = TRAIN_KINDS[:3] + HELD_OUT


def combo(net, K, S, linked):
    """State that starts a new task with knowledge from K and strategy from S (both closed)."""
    fk, fs = net.model.close(K, linked), net.model.close(S, linked)
    st = dict(S, on=torch.zeros_like(S["on"]), mu=fk["mu"], Sf=fs["Sf"], Ss=fs["Ss"], n=fs["n"], N=fs["N"])
    return st


def probe(net, st, t, linked, mark, xq):
    e = net.learn(st, t["w_new"], t["xn"], t["yn"], xq, t["ids"][:, N_HIST], mark, 1.0, linked)[0]
    return e  # [n, 7]


@torch.no_grad()
def run(net, t, linked, marks, n_exp, mark_probe):
    n = len(t["w_new"])
    xq = queries(n, 11)
    lk = torch.full((n,), float(linked))
    st = history(net, t, marks, 1.0, float(linked), 3, {0, n_exp, 8 if not linked else n_exp})
    out = {}
    for kn, K in (("Kfresh", st[0]), ("Kexp", st[n_exp])):
        for sn, S in (("Sfresh", st[0]), ("Sexp", st[n_exp])):
            out[f"{kn}/{sn}"] = probe(net, combo(net, K, S, lk), t, float(linked), mark_probe, xq)
    if not linked:  # second-order: 8 tasks, counts kept or reset, then 4 more tasks (8..11), then the probe
        for name, reset in (("writer_exp", False), ("writer_fresh", True)):
            s = dict(st[8])
            if reset:
                f = net.model.close(s, lk)
                s = dict(s, on=torch.zeros_like(s["on"]), mu=f["mu"], Sf=f["Sf"], Ss=f["Ss"], n=torch.zeros_like(f["n"]), N=torch.zeros_like(f["N"]))
            for i in range(8, N_HIST):
                s = net.read(s, t["x"][:, i, :3], t["y"][:, i, :3], t["ids"][:, i], marks[i], 1.0, 0.0)
            out[name] = probe(net, s, t, 0.0, mark_probe, xq)
    return out


def main():
    torch.set_num_threads(1)
    arch, weights, path = sys.argv[1], sys.argv[2], sys.argv[3]
    N = int(sys.argv[4]) if len(sys.argv) > 4 else 2000
    net = Net(arch, weights)
    res = {}
    for k in KINDS:
        res[f"within:{k}"] = run(net, test_within(k, N), False, [1.0] + [0.0] * N_HIST, N_HIST, 0.0)
    for k in ("ellipse", "mix"):
        marks = [float(j % PER_FAM == 0) for j in range(N_HIST)] + [1.0]
        res[f"linked:{k}"] = run(net, test_linked(k, N), True, marks, N_HIST, 1.0)
    torch.save(res, path + ".tmp")
    import os
    os.replace(path + ".tmp", path)
    print("done", path)


if __name__ == "__main__":
    main()
