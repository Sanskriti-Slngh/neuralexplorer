"""Phase 9 independent experiment (research/rsi_phase9_plan.md, section X): geometry x learner, crossed. Evaluation only.

At first contact with an unseen family (n_t = 0, announced, held-out classes) after a 48-task same-world history (p6 cross streams):
  geometries M (each a PSD D x D matrix): identity I; Q7 = the Macc the trained Q7 network wrote over the history (bank active);
            AGOP = the summed per-task AGOP of the conventional learner over the same history (p6_refs.task_agop); oracle = U U^T.
  learners: Q7 = the trained network's own learner with its bank reset to initial values (Phase 8 'entry' state: N carried) and its
            input metric set to Q_eps(M); GP = the conventional GP learner of p6_refs.probe_err with metric G = Q_eps(M)^2 / lambda_max.
  One convention for both learners: inputs become Q_eps(M) x, with Q_eps(M) = (M + eps I) / (|M|_F + eps) (the network's own map from
  Macc to Q). Every geometry is scaled to the Frobenius norm of the Macc the network wrote in that stream (so the Q7 geometry at the
  learned eps is exactly the network's own Q). The GP's x -> x G^(1/2) is the same map up to scale, which its marginal-likelihood
  mixture over length-scales absorbs.
  eps is the only free scalar, tuned per (geometry, learner) on DEVELOPMENT worlds (cross-rep8, already seen) from
  EPS_GRID x learned eps; identity needs no tuning.
-> "x:<cls>/<learner>/<geometry>" [N, 11] errors after 0..10 probe examples / D.
Usage: RSI_OUT=<p4 dir> .venv/bin/python p9x_cross.py WEIGHTS ARCH OUT.pt N EPS_JSON|tune WORLD_TAG
       (tune on the development tag cross-rep8; test on cross-rep10)
"""
import json
import math
import os
import sys

import torch

import p6_cross as C
import p6_refs as RF
import p6_tasks as W
import p7_model as Q7
import p8b_eval as E
from p4_eval import learn

EPS_GRID = (0.25, 0.5, 1.0, 2.0, 4.0)        # multiples of the network's learned eps (pre-registered)
EPS_WIDE = (0.0625, 0.125) + EPS_GRID         # logged deviation (2026-12-25 02:09): sensitivity grid, decided before any test result was read
GEOS, LEARNERS = ("identity", "Q7", "AGOP", "oracle"), ("Q7", "GP")


def Qeps(M, eps):
    nrm = M.flatten(1).norm(dim=1)[:, None, None]
    return (M + eps * torch.eye(W.D)) / (nrm + eps)


@torch.no_grad()
def run(m, N, eps_of, classes=None):
    res = {}
    e0 = m.log_eps.exp().item()
    for cls in (classes or W.HELD):
        full = W.cross_streams(cls, N)
        out = {}
        for i in range(0, N, C.CH):
            t = {k: (v[i:i + C.CH] if torch.is_tensor(v) else v) for k, v in full.items()}
            Bt = len(t["xn"])
            t["marks"] = E.as_tensor_marks(t, Bt)
            z = torch.zeros(Bt, E.NPOS, dtype=torch.bool)
            fs = C.flush(m, E.history(m, t, "yp_same", 1.0, z))                     # bank active throughout the history
            ent = E.reset_mask(m, fs, torch.ones(Bt, dtype=torch.bool))              # Phase 8 'entry' state
            Mg = {"Q7": fs["Macc"], "AGOP": RF.task_agop(t["xp"], t["yp_same"]).sum(1), "oracle": t["U"] @ t["U"].mT}
            for lr in LEARNERS:
                for geo in GEOS:
                    if geo == "identity":
                        Q = torch.eye(W.D).expand(Bt, -1, -1).clone()
                        Mm = torch.zeros(Bt, W.D, W.D)
                    else:
                        # one scale for every geometry: the Frobenius norm of the Macc the network itself wrote in this stream, so at the
                        # learned eps the Q7 geometry gives exactly the network's own Q
                        Mm = Mg[geo] / Mg[geo].flatten(1).norm(dim=1).clamp(min=1e-12)[:, None, None] * fs["Macc"].flatten(1).norm(dim=1)[:, None, None]
                        Q = Qeps(Mm, e0 * eps_of[f"{lr}/{geo}"])
                    if lr == "Q7":
                        st = dict(ent, Macc=Mm, Q=Q)
                        err = learn(m, st, t["xn"], t["yn"], t["xq"], t["yq"], t["ids"][:, -1], 1.0, 1.0)
                    else:
                        G = Q @ Q
                        G = G / torch.linalg.eigvalsh(G)[:, -1].clamp(min=1e-12)[:, None, None]
                        err = RF.probe_err(t["xn"], t["yn"], t["xq"], t["yq"], G)
                    out.setdefault(f"x:{cls}/{lr}/{geo}", []).append(err)
        for k, v in out.items():
            res[k] = torch.cat(v)
    return res


def tune(m, N, grid=EPS_GRID):
    """Choose eps per (learner, geometry) minimising examples 1-10 error on development worlds (all held-out classes pooled)."""
    best, table = {}, {}
    for f in grid:
        r = run(m, N, {f"{lr}/{g}": f for lr in LEARNERS for g in GEOS})
        for lr in LEARNERS:
            for geo in GEOS[1:]:
                v = torch.stack([r[f"x:{c}/{lr}/{geo}"][:, 1:11].mean() for c in W.HELD]).mean().item()
                table[f"{lr}/{geo}/{f}"] = v
                if f"{lr}/{geo}" not in best or v < table[f"{lr}/{geo}/{best[f'{lr}/{geo}']}"]:
                    best[f"{lr}/{geo}"] = f
    best.update({f"{lr}/identity": 1.0 for lr in LEARNERS})
    return best, table


if __name__ == "__main__":
    torch.set_num_threads(1)
    weights, arch, out, N = sys.argv[1], sys.argv[2], sys.argv[3], int(sys.argv[4])
    mode = sys.argv[5] if len(sys.argv) > 5 else "tune"
    W.CROSS_TAG = sys.argv[6]                      # cross_streams reads this module global at call time
    assert mode.startswith("tune") == (W.CROSS_TAG == "cross-rep8"), "tune on development worlds (cross-rep8), test elsewhere"
    m = Q7.build(arch).eval()
    m.load_state_dict(torch.load(weights, weights_only=True))
    os.makedirs(os.path.dirname(os.path.abspath(out)), exist_ok=True)
    if mode in ("tune", "tune-wide"):
        best, table = tune(m, N, EPS_GRID if mode == "tune" else EPS_WIDE)
        json.dump(dict(best=best, table=table, tag=W.CROSS_TAG, N=N, learned_eps=m.log_eps.exp().item()), open(out, "w"), indent=1)
        print(json.dumps(best))
    else:
        eps_of = json.load(open(mode))["best"]
        res = run(m, N, eps_of)
        res["meta"] = dict(weights=weights, arch=arch, N=N, tag=W.CROSS_TAG, eps_of=eps_of, learned_eps=m.log_eps.exp().item())
        torch.save(res, out + ".tmp")
        os.replace(out + ".tmp", out)
        print("done", arch)
