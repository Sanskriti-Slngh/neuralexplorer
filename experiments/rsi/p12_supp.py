"""Phase 12 LW follow-up D: is the learned discovery bias a mechanism or simple suppression? EXPLORATORY, evaluation only
(research/rsi_phase12_supp_plan.md). No training, no architecture change; the registered verdict is unchanged.

  sel SEED          split a only: lam grid of the dominant-direction suppression writer (R*, e(1-10)) and the direction writer's
                    median per-write log-odds suppression -> supp/a/sel_s{seed}.json
  mech SPLIT SEED   b or c1: arms net, dir@sel, rw@sel, supp@tuned, supp@matched through GP R* and Q7's own learner (fresh
                    states); per-write statistics; B3 classes on full-batch trajectories; divergence flags -> supp/{split}/mech_s{seed}.pt
"""
import json
import math
import os
import sys
import time

import torch
import torch.nn as nn

import p12_lw as L
import p12_lwx as X
import p12_lwx2 as X2
import p12_s0 as S
import p12_s0e as E
import p10_geom as G

D, PROBES, ENVS, CLS, SEEDS = L.D, L.PROBES, L.ENVS, L.CLS, L.SEEDS
SR = f"{L.RL}/supp"
TAU = L.DEC_TAU
LAMS = [round(0.1 * i, 1) for i in range(11)]
CLAMP = 1e-6


class SuppWriter(nn.Module):
    """Conventional writer: suppress the dominant eigenvector u of the accumulated geometry, Gw = unitF(A Gnet A^T), A = I - lam u u^T."""
    def __init__(self, lam):
        super().__init__()
        self.lam = float(lam)

    def forward(self, xs, ys, g, Mcur, Gnet):
        if self.lam == 0.0:
            return Gnet
        lm, V = torch.linalg.eigh(E.sym(Mcur))
        u = V[..., -1]
        A = torch.eye(D) - self.lam * u[..., :, None] * u[..., None, :]
        Gs = A @ Gnet @ A.mT
        ok = (lm[..., -1] > 1e-9) & (Gs.flatten(-2).norm(dim=-1) > 1e-12)
        return torch.where(ok[:, None, None], G.unitF(Gs), Gnet)


def logit(p):
    p = p.clamp(CLAMP, 1 - CLAMP)
    return torch.log(p) - torch.log1p(-p)


def trnorm(Gm):
    return Gm / torch.diagonal(Gm, dim1=-2, dim2=-1).sum(-1).clamp(min=1e-12)[..., None, None]


def quad(Gh, u):
    return (Gh @ u[..., None])[..., 0].mul(u).sum(-1)


def writer_for(seed, arm, sel=None):
    if arm == "net":
        return X2.NetWriter()
    if arm in ("dir", "rw"):
        return L.load_writer(seed, arm, int(X.selected(seed)[arm].split("@")[1]), verify=True)
    if arm.startswith("supp"):
        return SuppWriter(sel["lam_tuned"] if arm == "supp_t" else sel["lam_matched"])
    raise ValueError(arm)


def captured(seed, s, inner):
    cap = X2.Capture(inner)
    Ms, _ = L.traj(L.load_lw(seed, cap), s, "w")
    Mc = torch.stack([x[0] for x in cap.log], 1)                                     # [N, 72, D, D] geometry before each write
    Gn = torch.stack([x[1] for x in cap.log], 1)
    Gw = torch.stack([x[2] for x in cap.log], 1)
    return Ms, Mc, Gn, Gw


def write_stats(Mc, Gn, Gw, Ut, Gt5, r):
    """Per-write statistics [N, 72] (plan sections 2-3)."""
    lam, V = torch.linalg.eigh(E.sym(Mc))
    u1 = V[..., -1]
    Gnh, Gwh = trnorm(Gn), trnorm(Gw)
    r1n, r1w = quad(Gnh, u1), quad(Gwh, u1)
    P = Ut @ Ut.mT
    m = 1 - (Ut.mT @ u1[..., None])[..., 0].square().sum(-1)
    cpl = (Ut.mT @ u1[..., None])[..., 0]
    perp = torch.stack([-cpl[..., 1], cpl[..., 0]], -1)
    perp = perp / perp.norm(dim=-1, keepdim=True).clamp(min=1e-12)
    v2 = (Ut @ perp[..., None])[..., 0]
    PN = torch.eye(D) - P
    r2n, r2w = quad(Gnh, v2), quad(Gwh, v2)
    irn, irw = (PN * Gnh).sum((-1, -2)) / 2, (PN * Gwh).sum((-1, -2)) / 2
    Pu = G.unitF(P)
    return {
        "valid": lam[..., -1] > 1e-9,
        "rho1_n": r1n, "rho1_w": r1w, "sigma": logit(r1n) - logit(r1w), "m": m,
        "e_true": 1 - quad(trnorm(Gt5), u1), "e_net": 1 - r1n,
        "rho2_n": r2n, "rho2_w": r2w, "irr_n": irn, "irr_w": irw,
        "share_n": r2n / (1 - r1n).clamp(min=1e-9), "share_w": r2w / (1 - r1w).clamp(min=1e-9),
        "dlogk": torch.log(r2w.clamp(min=1e-9) / irw.clamp(min=1e-9)) - torch.log(r2n.clamp(min=1e-9) / irn.clamp(min=1e-9)),
        "dist_n": (G.unitF(Gn) - Pu).flatten(-2).norm(dim=-1), "dist_w": (G.unitF(Gw) - Pu).flatten(-2).norm(dim=-1),
        "r2": (r == 2)[:, None].expand_as(m),
    }


def probe_geom(Ms, Up, r):
    """second_dir metrics plus selective presence (plan 3e): c_min(U^T Xhat U) > lambda_max(P_N Xhat P_N)."""
    out = X.second_dir(Ms, Up, r)
    Xh = trnorm(E.sym(Ms))
    c = torch.linalg.eigvalsh(Up.mT @ Xh @ Up)
    PN = torch.eye(D) - Up @ Up.mT
    offmax = torch.linalg.eigvalsh(E.sym(PN @ Xh @ PN))[..., -1]
    out["cmin"], out["offmax"] = c[..., 0], offmax
    out["selpres"] = (out["present2"] > 0) & (c[..., 0] > offmax)
    return out


# ------------------------------------------------------------------------------------------------ split a: lambda selection
def run_sel(seed):
    out = f"{SR}/a/sel_s{seed}.json"
    if os.path.exists(out):
        return
    torch.set_num_threads(1)
    t0 = time.process_time()
    eps = L.load_lw(seed).log_eps.exp().item()
    stored = torch.load(L.fname_eval("a", seed, "net"), weights_only=True)
    scores, chk, sig = {}, 0.0, []
    for lam in LAMS:
        per = []
        for env in ENVS:
            for cls in CLS:
                s = L.eval_streams(cls, "a", env)
                Ms, _ = L.traj(L.load_lw(seed, SuppWriter(lam)), s, "w")
                if lam == 0.0:
                    chk = max(chk, (Ms - stored[f"M/{env}/{cls}"]).abs().max().item())
                per.append(S.probe_e(s, Ms, E.readout_fn(L.RSTAR, eps))[..., 0].mean())
        scores[lam] = torch.stack(per).mean().item()
        print(time.strftime("%H:%M"), "sel", seed, lam, f"{scores[lam]:.5f}", flush=True)
    assert chk < 1e-4, chk
    for env in ENVS:                                                                  # the direction writer's typical suppression
        for cls in CLS:
            s = S.streamsx(cls, "a", env)
            _, Mc, Gn, Gw = captured(seed, s, writer_for(seed, "dir"))
            ws = write_stats(Mc, Gn, Gw, s["Ut"][:, :72], Gn, s["r"])
            sig.append(ws["sigma"][ws["valid"]])
    sig = torch.cat(sig)
    smed = sig.median().item()
    best = min(LAMS, key=lambda l: (round(scores[l], 6), l))
    res = dict(seed=seed, scores=scores, lam_tuned=best, sigma_med_dir=smed, sigma_mean_dir=sig.mean().item(),
               lam_matched=1 - math.exp(-smed / 2), net_score_stored=json.load(open(f"{L.RL}/selected.json"))[str(seed)]["net_a"],
               lam0_check=chk, cpu_s=time.process_time() - t0, exploratory=True)
    json.dump(res, open(out, "w"), indent=1)
    print(time.strftime("%H:%M"), "sel", seed, f"lam_tuned {best} lam_matched {res['lam_matched']:.3f} {res['cpu_s']:.0f} cpu-s", flush=True)


# ------------------------------------------------------------------------------------------------ b / c1: mechanism
ARMS = ("net", "dir", "rw", "supp_t", "supp_m")


def run_mech(split, seed):
    out = f"{SR}/{split}/mech_s{seed}.pt"
    if os.path.exists(out):
        return
    if split == "c1":
        L.register_conf()
    torch.set_num_threads(1)
    t0 = time.process_time()
    sel = json.load(open(f"{SR}/a/sel_s{seed}.json"))
    m = X.load_net_plain(seed)
    eps = m.log_eps.exp().item()
    stored = {a: torch.load(L.fname_eval(split, seed, X.selected(seed)[a]), weights_only=True) for a in ("net", "dir", "rw")}
    res = {"meta": dict(split=split, seed=seed, arms=ARMS, sel=X.selected(seed), lam_tuned=sel["lam_tuned"],
                        lam_matched=sel["lam_matched"], exploratory=True)}
    chk = {}
    for ie, env in enumerate(ENVS):
        for ic, cls in enumerate(CLS):
            s = S.streamsx(cls, split, env)
            N = len(s["r"])
            r2 = s["r"] == 2
            sub = {k: (v[r2] if torch.is_tensor(v) and v.dim() >= 1 and len(v) == N else v) for k, v in s.items()}
            go = s["go"]
            Gt5 = G.unitF((go[:, :, :5, :, None] * go[:, :, :5, None, :]).sum(2))
            Gt40 = G.unitF((go[:, :, :, :, None] * go[:, :, :, None, :]).sum(2))
            Ut, kk = s["Ut"][:, :72], s["k"]
            div = torch.zeros(N, dtype=torch.bool)
            tag = f"{env}/{cls}"
            for a in ARMS:
                Ms, Mc, Gn, Gw = captured(seed, s, writer_for(seed, a, sel))
                if a in stored:                                                       # (i) full batch vs the stored registered geometry
                    dev = (Ms - stored[a][f"M/{tag}"]).abs().amax((-1, -2, -3))
                    res[f"dev|{a}/{tag}"] = dev
                    div |= dev > 1e-4
                    chk[a] = max(chk.get(a, 0.0), dev.max().item())
                if a in ("net", "dir") and r2.any():                                  # (ii) the B3 rank-2-subset trajectory vs full batch
                    Msub, _ = L.traj(L.load_lw(seed, writer_for(seed, a, sel)), sub, "w")
                    dsub = (Msub - Ms[r2]).abs().amax((-1, -2, -3))
                    dd = torch.zeros(N)
                    dd[r2] = dsub
                    res[f"devsub|{a}/{tag}"] = dd
                    div |= dd > 1e-4
                res[f"gp|{a}/{tag}"] = X.gp_curve(s, Ms, eps)
                res[f"own|{a}/{tag}"] = X.own_fresh(m, s, Ms)
                for k, v in probe_geom(Ms, s["Up"], s["r"]).items():
                    res[f"pg_{k}|{a}/{tag}"] = v
                ws = write_stats(Mc, Gn, Gw, Ut, Gt5, s["r"])
                for k, v in ws.items():
                    res[f"w_{k}|{a}/{tag}"] = v
                if r2.any():                                                          # B3 classes, full batch, rank-2 streams
                    W_, R_, E5, E40, valid = [], [], [], [], []
                    for i, j in enumerate(PROBES):
                        k = kk[r2, j]
                        tidx = torch.arange(72)[None]
                        seg = ((tidx >= (j - k)[:, None]) & (tidx < j)).float()[..., None, None]
                        U = s["Up"][r2, i]
                        E5.append(X2.s2_of((Gt5[r2] * seg).sum(1), U)), E40.append(X2.s2_of((Gt40[r2] * seg).sum(1), U))
                        W_.append(X2.s2_of((Gw[r2] * seg).sum(1), U)), R_.append(X2.s2_of(Ms[r2][:, i], U)), valid.append(k >= 1)
                    for nm, v in (("E5", E5), ("E40", E40), ("W", W_), ("R", R_), ("valid", valid)):
                        full = torch.zeros(N, len(PROBES), dtype=torch.bool if nm == "valid" else torch.float32)
                        full[r2] = torch.stack(v, 1)
                        res[f"b3_{nm}|{a}/{tag}"] = full
            if seed == 0:                                                             # identity and random geometries (plan 3e)
                geoms = {"I": torch.eye(D).expand(N, len(PROBES), D, D).clone(),
                         "rand4": L.rand_psd(N, len(PROBES), 4, 7_000 + 10 * ie + ic),
                         "rand2": L.rand_psd(N, len(PROBES), 2, 8_000 + 10 * ie + ic)}
                for gname, Xg in geoms.items():
                    res[f"gp|{gname}/{tag}"] = X.gp_curve(s, Xg, eps)
                    for k, v in probe_geom(Xg, s["Up"], s["r"]).items():
                        res[f"pg_{k}|{gname}/{tag}"] = v
            res[f"div/{tag}"] = div
            res[f"kk/{tag}"] = kk[:, :72]
            res[f"keff/{tag}"], res[f"r/{tag}"], res[f"sched/{tag}"] = S.k_eff(s), s["r"], s["sched"]
            print(time.strftime("%H:%M"), "mech", split, seed, tag, f"{time.process_time() - t0:.0f} cpu-s", flush=True)
    res["meta"]["traj_check"] = chk
    assert all(v < 1e-2 for v in chk.values()), chk
    res["meta"]["cpu_s"] = time.process_time() - t0
    E.save(res, out)
    print(time.strftime("%H:%M"), "mech", split, seed, f"{res['meta']['cpu_s']:.0f} cpu-s check {chk}", flush=True)


if __name__ == "__main__":
    for d in ("a", "b", "c1"):
        os.makedirs(f"{SR}/{d}", exist_ok=True)
    cmd = sys.argv[1]
    if cmd == "sel":
        run_sel(int(sys.argv[2]))
    elif cmd == "mech":
        run_mech(sys.argv[2], int(sys.argv[3]))
    else:
        raise SystemExit(__doc__)
