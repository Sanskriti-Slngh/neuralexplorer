"""Phase 7 diagnostic (evaluation only, exploratory, no rule): where does Q7's cost on the first examples of an unseen-family task come from?
State interventions on existing checkpoints at first contact (announced, n_t = 0), on the flushed 48-task same-world state fs:
  P0        no history (reference)                      fsame48   everything carried (reference)
  allreset  every lifetime entry reset (must equal P0: check of the intervention)
  Qonly     Q and Macc carried, the bank (A, B, mu, Sig, n, age, logpi) reset   -> what the written metric gives on its own
  noQ       the bank carried, Q = I and Macc = 0                               -> what the carried bank gives without the metric
  Qoracle   everything reset, Q = Qof(U U^T / |U U^T|)                         -> the mechanism's ceiling with a perfect write
  scale c   everything reset, Q = c I for c in 0.25, 0.5, 0.75                 -> is the fresh cost an input-scale mismatch?
Output "diag:<cls>/<cond>" -> err [N, 11] (errors after 0..10 probe examples, / D).
Usage: RSI_OUT=<p4 dir> RSI_CROSS_TAG=<tag> .venv/bin/python p7_diag_start.py ARCH WEIGHTS OUT.pt [N]
"""
import os
import sys

import torch

import p6_cross as C
import p6_tasks as W
import p7_model as Q7
from p4_eval import learn

BANK = ("A", "B", "mu", "Sig", "n", "age", "logpi")


@torch.no_grad()
def run(m, N):
    res = {}
    I = torch.eye(Q7.D)
    for cls in W.HELD:
        full = W.cross_streams(cls, N)
        out = {}
        for i in range(0, N, C.CH):
            t = {k: (v[i:i + C.CH] if torch.is_tensor(v) else v) for k, v in full.items()}
            Bt = len(t["xn"])
            probe = lambda st: learn(m, st, t["xn"], t["yn"], t["xq"], t["yq"], t["ids"][:, -1], 1.0, 1.0)
            fs = C.flush(m, C.prefix(m, t, 48, "yp_same", 1.0))
            init = m.init_state(Bt)
            reset = C.mix(fs, init, BANK + ("N", "Macc", "Q"))
            P = t["U"] @ t["U"].mT
            Mo = P / P.flatten(1).norm(dim=1)[:, None, None]
            conds = {"P0": None, "fsame48": fs, "allreset": reset, "Qonly": C.mix(fs, init, BANK), "noQ": C.mix(fs, init, ("Macc", "Q")),
                     "Qoracle": dict(reset, Macc=Mo, Q=m.Qof(Mo))}
            for c in (0.25, 0.5, 0.75):
                conds[f"scale{c}"] = dict(reset, Q=(c * I).expand(Bt, -1, -1).clone())
            for k, st in conds.items():
                out.setdefault(k, []).append(probe(st))
        for k, v in out.items():
            res[f"diag:{cls}/{k}"] = torch.cat(v)
        e = lambda k: res[f"diag:{cls}/{k}"][:, 1:4].mean().item()
        print(cls, {k: round(e(k), 3) for k in out}, flush=True)
    return res


if __name__ == "__main__":
    torch.set_num_threads(1)
    arch, weights, out = sys.argv[1], sys.argv[2], sys.argv[3]
    N = int(sys.argv[4]) if len(sys.argv) > 4 else 300
    m = Q7.build(arch).eval()
    m.load_state_dict(torch.load(weights, weights_only=True))
    res = run(m, N)
    res["meta"] = dict(arch=arch, weights=weights, N=N, tag=W.CROSS_TAG)
    os.makedirs(os.path.dirname(os.path.abspath(out)), exist_ok=True)
    torch.save(res, out + ".tmp")
    os.replace(out + ".tmp", out)
    print("done", arch)
