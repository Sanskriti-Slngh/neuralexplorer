"""Phase 13 M0: mechanism interventions at D = 4, evaluation only (research/rsi_phase13_m0_plan.md). Frozen checkpoints; no training.

  run SPLIT SEED   b or c1 -> results/rsi/p13/m0/{split}/m0_s{seed}.pt
"""
import os
import sys
import time

import torch

import p10_geom as G
import p12_lw as L
import p12_lwx as X
import p12_lwx2 as X2
import p12_s0 as S
import p12_s0e as E
import p12_supp as P
import p13_mech as Q

ENVS, CLS, PROBES = L.ENVS, L.CLS, L.PROBES
OUTD = os.path.normpath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "../../results/rsi/p13/m0"))


def run(split, seed):
    out = f"{OUTD}/{split}/m0_s{seed}.pt"
    if os.path.exists(out):
        return
    if split == "c1":
        L.register_conf()
    torch.set_num_threads(1)
    t0 = time.process_time()
    m = X.load_net_plain(seed)
    eps = m.log_eps.exp().item()
    mf = torch.load(f"{P.SR}/{split}/mech_s{seed}.pt", weights_only=True)
    inner = P.writer_for(seed, "dir")                                                 # SHA-256 verified
    res = {"meta": dict(split=split, seed=seed, kinds=Q.KINDS, sel=X.selected(seed), exploratory=False, stage="M0")}
    chk = 0.0
    pi = torch.tensor(PROBES)
    for env in ENVS:
        for cls in CLS:
            s = S.streamsx(cls, split, env)
            tag = f"{env}/{cls}"
            if env == ENVS[0] and cls == CLS[0]:                                     # pairing with follow-up D
                Ms, _ = L.traj(L.load_lw(seed, P.writer_for(seed, "dir")), s, "w")
                chk = (X.gp_curve(s, Ms, eps) - mf[f"gp|dir/{tag}"]).abs().max().item()
            go = s["go"]
            Gt5 = G.unitF((go[:, :, :5, :, None] * go[:, :, :5, None, :]).sum(2))
            for k in Q.KINDS:
                cap = X2.Capture(Q.Intervene(inner, k, seed))
                Ms, _ = L.traj(L.load_lw(seed, cap), s, "w")
                res[f"gp|{k}/{tag}"], res[f"own|{k}/{tag}"] = X.gp_curve(s, Ms, eps), X.own_fresh(m, s, Ms)
                pg = P.probe_geom(Ms, s["Up"], s["r"])
                res[f"s2|{k}/{tag}"], res[f"cmin|{k}/{tag}"], res[f"offmax|{k}/{tag}"] = pg["s2"], pg["cmin"], pg["offmax"]
                Mc = torch.stack([x[0] for x in cap.log], 1)
                Gn = torch.stack([x[1] for x in cap.log], 1)
                Gw = torch.stack([x[2] for x in cap.log], 1)
                ws = P.write_stats(Mc, Gn, Gw, s["Ut"][:, :72], Gt5, s["r"])
                for q in ("valid", "rho1_n", "rho1_w", "share_n", "share_w", "r2"):
                    res[f"w_{q}|{k}/{tag}"] = ws[q]
            for a in ("net", "dir"):
                for lr in ("gp", "own"):
                    res[f"{lr}|{a}/{tag}"] = mf[f"{lr}|{a}/{tag}"]
                res[f"s2|{a}/{tag}"], res[f"cmin|{a}/{tag}"], res[f"offmax|{a}/{tag}"] = (mf[f"pg_s2|{a}/{tag}"], mf[f"pg_cmin|{a}/{tag}"],
                                                                                         mf[f"pg_offmax|{a}/{tag}"])
            res[f"since/{tag}"], res[f"ret/{tag}"] = s["k"][:, pi], s["seen"][:, pi]
            for kk in ("keff", "r", "sched"):
                res[f"{kk}/{tag}"] = mf[f"{kk}/{tag}"]
            print(time.strftime("%H:%M"), "m0", split, seed, tag, f"{time.process_time() - t0:.0f} cpu-s", flush=True)
    res["meta"]["pair_check"] = chk
    assert chk < 1e-5, chk
    res["meta"]["cpu_s"] = time.process_time() - t0
    os.makedirs(os.path.dirname(out), exist_ok=True)
    E.save(res, out)
    print(time.strftime("%H:%M"), "m0", split, seed, f"{res['meta']['cpu_s']:.0f} cpu-s check {chk:.1e}", flush=True)


if __name__ == "__main__":
    if sys.argv[1] == "run":
        run(sys.argv[2], int(sys.argv[3]))
    else:
        raise SystemExit(__doc__)
