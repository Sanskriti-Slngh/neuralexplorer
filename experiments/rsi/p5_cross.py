"""Paired cross-family lifetime evaluation (review item 4, 2026-12-23). New evaluation; earlier evaluations are unchanged.

Fresh and experienced learners meet exactly the same target family, the same target tasks and the same probe observations;
the only difference is P tasks of earlier experience on families of kinds UNRELATED to the target (the target's own base kind
is excluded from the prefix). The prefix is drawn once per stream at P = 48 and condition P uses its last P tasks, so the
experience nearest the target is shared across P.

  targets  relu, sine, relu-wide, sine-two, tree (relu-wide / sine-two: development kinds)
  prefix   runs of 4 tasks per family; kinds from the training set minus the target's base kind
  P        0 (fresh), 12, 48 prefix tasks;  n_t = 0, 4, 12 target tasks before the probe (first n_t of one draw of 12)
  marks    announced (family starts marked, incl. the target's first task) and unannounced
Output "cross:<kind>/<ann>/P<P>/n<n_t>" -> err [N, 11] (probe error after 0..10 examples, / D), same streams for every P.

Usage: RSI_OUT=<p4 dir> .venv/bin/python p5_cross.py ARCH WEIGHTS OUT.pt [N]
"""
import os
import sys

import torch

import p4_tasks as T
import p5_tasks as Q
from p4_eval import learn, read
from p4_train import build

KINDS = ("relu", "sine", "relu-wide", "sine-two", "tree")
BASE = {"relu": "relu", "relu-wide": "relu", "sine": "sine", "sine-two": "sine", "tree": "tree"}
PS, NTS, RUN, PMAX, NMAX, CH = (0, 12, 48), (0, 4, 12), 4, 48, 12, 150


def streams(kind, N):
    g = torch.Generator().manual_seed(Q.seed5("cross", kind))
    pool = [k for k in T.TRAIN if k != BASE[kind]]
    xs, ys, marks = [], [], []
    for f in range(PMAX // RUN):
        k = pool[int(torch.randint(len(pool), (1,), generator=g))]
        Sf = T.draw_family(k, N, g)
        a, w = T.draw_tasks(k, Sf, N, RUN, g)
        x, y = T.observe(k, Sf, a, w, T.SHORT, g)
        xs.append(x), ys.append(y)
        marks += [1.0] + [0.0] * (RUN - 1)
    S = T.draw_family(kind, N, g)
    a, w = T.draw_tasks(kind, S, N, NMAX, g)
    x, y = T.observe(kind, S, a, w, T.SHORT, g)
    xs.append(x), ys.append(y)
    marks += [1.0] + [0.0] * (NMAX - 1)
    out = dict(x=torch.cat(xs, 1), y=torch.cat(ys, 1), ids=Q.cyc_ids(N, g, PMAX + NMAX), marks=marks)
    out.update(Q._probe(kind, S, N, g))
    return out


@torch.no_grad()
def evaluate(m, N):
    res = {}
    for kind in KINDS:
        full = streams(kind, N)
        for use in (1.0, 0.0):
            ann = "announced" if use else "unannounced"
            acc = {(P, n): [] for P in PS for n in NTS}
            for i in range(0, N, CH):
                t = {k: (v[i:i + CH] if torch.is_tensor(v) else v) for k, v in full.items()}
                for P in PS:
                    st = None
                    lo = PMAX - P
                    for j in range(lo, PMAX + NMAX + 1):
                        n_t = j - PMAX
                        if n_t in NTS:
                            mk = use if n_t == 0 else 0.0  # probe starts a new family only when no target task came first
                            acc[(P, n_t)].append(learn(m, st, t["xn"], t["yn"], t["xq"], t["yq"], t["ids"][:, -1], mk, use))
                        if j < PMAX + NMAX:
                            mark = 1.0 if j == lo else t["marks"][j]  # the first task read is always a family start
                            st = read(m, st, t["x"][:, j], t["y"][:, j], t["ids"][:, j], mark * use, use)
            for (P, n), v in acc.items():
                res[f"cross:{kind}/{ann}/P{P}/n{n}"] = torch.cat(v)
        e = lambda k: res[k][:, 1:4].mean().item()
        print(kind, {f"P{P}n{n}": round(e(f'cross:{kind}/announced/P{P}/n{n}'), 3) for P in PS for n in NTS}, flush=True)
    return res


if __name__ == "__main__":
    torch.set_num_threads(1)
    arch, weights, out = sys.argv[1], sys.argv[2], sys.argv[3]
    N = int(sys.argv[4]) if len(sys.argv) > 4 else 300
    m = build(arch).eval()
    m.load_state_dict(torch.load(weights, weights_only=True))
    res = evaluate(m, N)
    res["meta"] = dict(arch=arch, weights=weights, N=N, PS=PS, NTS=NTS, run=RUN, kinds=KINDS)
    os.makedirs(os.path.dirname(out), exist_ok=True)
    torch.save(res, out + ".tmp")
    os.replace(out + ".tmp", out)
    print("done", arch)
