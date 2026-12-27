"""Phase 12 learned writer, Stages A-B: EXPLORATORY, evaluation only (research/rsi_phase12_lwx2_plan.md). No training, no
architecture change; the registered verdict is unchanged. Frozen checkpoints (SHA-256 verified on every writer load in new worlds).

  facs SPLIT SEED      A1: direction / shape / magnitude cells and the subspace split, gp and own curves -> x2/{split}/facs_s{seed}.pt
  ind SETTING SEED     B1: independent worlds p12-lwx-ind (default or unseen setting), fresh trajectories -> x2/ind/{setting}_s{seed}.pt
  rank2 SPLIT SEED     B3: rank-2 worlds, per-task writes with privileged true-gradient writes -> x2/{split}/rank2_s{seed}.pt
"""
import os
import sys
import time

import torch
import torch.nn as nn

import p10_worlds as V10
import p12_head as H
import p12_lw as L
import p12_lwx as X
import p12_s0 as S
import p12_s0e as E
import p6_cross as C
import p10_geom as G
from p4_eval import read

D, PROBES, ENVS, CLS, SEEDS = L.D, L.PROBES, L.ENVS, L.CLS, L.SEEDS
X2 = f"{L.RL}/x2"
TAU = L.DEC_TAU
SETTINGS = {"default": {}, "noise0.03": dict(noise=0.03), "noise0.3": dict(noise=0.3), "short3": dict(short=3), "short10": dict(short=10)}
IND_TAG = "p12-lwx-ind"


def psd(M):
    lam, U = torch.linalg.eigh(E.sym(M))
    return U @ torch.diag_embed(lam.clamp(min=0)) @ U.mT


def fac_cells(Mn, Md, Up):
    ln, Un = torch.linalg.eigh(E.sym(Mn))
    ld, Ud = torch.linalg.eigh(E.sym(Md))
    ln, ld = ln.clamp(min=0), ld.clamp(min=0)
    mn, md = ln.norm(dim=-1).clamp(min=1e-12), ld.norm(dim=-1).clamp(min=1e-12)
    U_, Sh, Mg = {"n": Un, "d": Ud}, {"n": ln / mn[..., None], "d": ld / md[..., None]}, {"n": mn, "d": md}
    out = {a + b + c: U_[a] @ torch.diag_embed(Sh[b]) @ U_[a].mT * Mg[c][..., None, None] for a in "nd" for b in "nd" for c in "nd"}
    P = Up @ Up.mT
    dM = Md - Mn
    out["rel"] = psd(Mn + P @ dM @ P)
    out["irr"] = psd(Mn + dM - P @ dM @ P)
    return out


def run_facs(split, seed):
    out = f"{X2}/{split}/facs_s{seed}.pt"
    if os.path.exists(out):
        return
    if split == "c1":
        L.register_conf()
    torch.set_num_threads(1)
    t0 = time.process_time()
    sel = X.selected(seed)
    m = X.load_net_plain(seed)
    eps = m.log_eps.exp().item()
    Mn_all = torch.load(L.fname_eval(split, seed, sel["net"]), weights_only=True)
    Md_all = torch.load(L.fname_eval(split, seed, sel["dir"]), weights_only=True)
    res = {"meta": dict(split=split, seed=seed, arms=sel, exploratory=True)}
    rec = 0.0
    for env in ENVS:
        for cls in CLS:
            s = L.eval_streams(cls, split, env)
            Mn, Md = Mn_all[f"M/{env}/{cls}"], Md_all[f"M/{env}/{cls}"]
            cells = fac_cells(Mn, Md, s["Up"])
            rec = max(rec, (cells["nnn"] - Mn).abs().max().item(), (cells["ddd"] - Md).abs().max().item())
            for k, Ms in cells.items():
                res[f"gp|{k}/{env}/{cls}"] = X.gp_curve(s, Ms, eps)
                res[f"own|{k}/{env}/{cls}"] = X.own_fresh(m, s, Ms)
            for k in ("keff", "r", "sched"):
                res[f"{k}/{env}/{cls}"] = Mn_all[f"{k}/{env}/{cls}"]
    res["meta"]["recon_err"] = rec
    assert rec < 1e-4, rec
    res["meta"]["cpu_s"] = time.process_time() - t0
    E.save(res, out)
    print(time.strftime("%H:%M"), "facs", split, seed, f"{res['meta']['cpu_s']:.0f} cpu-s recon {rec:.1e}", flush=True)


# ------------------------------------------------------------------------------------------------ B1
def arm_geoms(seed, s, arms):
    out = {}
    for a in arms:
        if a == "net":
            Ms, _ = L.traj(L.load_lw(seed), s, "net")
        elif a in ("dir", "rw"):
            step = int(X.selected(seed)[a].split("@")[1])
            Ms, _ = L.traj(L.load_lw(seed, L.load_writer(seed, a, step, verify=True)), s, "w")
        else:
            Ms, _, _ = S.traj0(E.load_net(seed), s, f"wr:{a}", info=S.Poison())
        out[a] = Ms
    return out


def run_ind(setting, seed):
    out = f"{X2}/ind/{setting}_s{seed}.pt"
    if os.path.exists(out):
        return
    torch.set_num_threads(1)
    t0 = time.process_time()
    split = f"ind-{setting}"
    H.SPLITS[split] = IND_TAG
    arms = ("net", "dir", "rw", "wpow:2") + (("wqp:0.5",) if setting == "default" else ())
    m = X.load_net_plain(seed)
    eps = m.log_eps.exp().item()
    res = {"meta": dict(setting=setting, seed=seed, tag=IND_TAG, arms=arms, sel=X.selected(seed), exploratory=True)}
    with V10.setting(**SETTINGS[setting]):
        for env in ENVS:
            for cls in CLS:
                s = H.streams(cls, split, env)
                geo = arm_geoms(seed, s, arms)
                for a, Ms in geo.items():
                    res[f"gp|{a}/{env}/{cls}"] = X.gp_curve(s, Ms, eps)
                    res[f"own|{a}/{env}/{cls}"] = X.own_fresh(m, s, Ms)
                res[f"keff/{env}/{cls}"], res[f"r/{env}/{cls}"], res[f"sched/{env}/{cls}"] = S.k_eff(s), s["r"], s["sched"]
                res[f"since/{env}/{cls}"] = s["k"][:, torch.tensor(PROBES)]
                if setting == "default":
                    for nc in X.NEWC:                                   # nested setting() restores the default generators on exit
                        pr = X.new_probes(s, nc, split, env, cls)
                        for a in ("net", "dir", "rw"):
                            res[f"gp|{a}/{env}/{cls}/new:{nc}"] = X.gp_curve(pr, geo[a], eps)
                            res[f"own|{a}/{env}/{cls}/new:{nc}"] = X.own_fresh(m, pr, geo[a])
                print(time.strftime("%H:%M"), setting, seed, env, cls, f"{time.process_time() - t0:.0f} cpu-s", flush=True)
    res["meta"]["cpu_s"] = time.process_time() - t0
    E.save(res, out)
    print(time.strftime("%H:%M"), "ind", setting, seed, f"{res['meta']['cpu_s']:.0f} cpu-s", flush=True)


# ------------------------------------------------------------------------------------------------ B3
class NetWriter(nn.Module):
    """The network's own write (Gw = Gnet): reproduces the original network inside the writer harness."""
    def forward(self, xs, ys, g, Mcur, Gnet):
        return Gnet


class Capture(nn.Module):
    def __init__(self, inner):
        super().__init__()
        self.inner, self.log = inner, []

    def forward(self, xs, ys, g, Mcur, Gnet):
        Gw = self.inner(xs, ys, g, Mcur, Gnet)
        self.log.append((Mcur.detach().clone(), Gnet.detach().clone(), Gw.detach().clone()))
        return Gw


def s2_of(Gs, U):
    Gh = Gs / torch.diagonal(Gs, dim1=-2, dim2=-1).sum(-1).clamp(min=1e-12)[..., None, None]
    c = torch.linalg.eigvalsh(U.mT @ Gh @ U)
    return c[..., 0] / c[..., 1].clamp(min=1e-12)


def run_rank2(split, seed):
    out = f"{X2}/{split}/rank2_s{seed}.pt"
    if os.path.exists(out):
        return
    if split == "c1":
        L.register_conf()
    torch.set_num_threads(1)
    t0 = time.process_time()
    step = int(X.selected(seed)["dir"].split("@")[1])
    res = {"meta": dict(split=split, seed=seed, dir_step=step, exploratory=True)}
    stored = {a: torch.load(L.fname_eval(split, seed, X.selected(seed)[a]), weights_only=True) for a in ("net", "dir")}
    chk, nbad, ntot = 0.0, 0, 0
    for env in ENVS:
        for cls in CLS:
            sx = S.streamsx(cls, split, env)
            r2 = sx["r"] == 2
            N = len(sx["r"])
            s = {k: (v[r2] if torch.is_tensor(v) and v.dim() >= 1 and len(v) == N else v) for k, v in sx.items()}
            go = s["go"]                                                   # [n, 72, 40, D] true gradients at the observed inputs
            Gt5 = G.unitF((go[:, :, :5, :, None] * go[:, :, :5, None, :]).sum(2))
            Gt40 = G.unitF((go[:, :, :, :, None] * go[:, :, :, None, :]).sum(2))
            Ut = s["Ut"][:, :72]                                           # [n, 72, D, 2] true basis per task
            kk = s["k"]                                                    # [n, 73] tasks since the latest change (current segment)
            for a in ("net", "dir"):
                inner = NetWriter() if a == "net" else L.load_writer(seed, "dir", step, verify=(split == "c1"))
                cap = Capture(inner)
                m = L.load_lw(seed, cap)
                Ms, _ = L.traj(m, s, "w")
                dev = (Ms - stored[a][f"M/{env}/{cls}"][r2]).abs().amax((-1, -2))
                chk = max(chk, dev.max().item())
                nbad, ntot = nbad + int((dev > 1e-4).sum()), ntot + dev.numel()
                Mc = torch.stack([x[0] for x in cap.log], 1)               # [n, 72, D, D] geometry before each write
                Gn = torch.stack([x[1] for x in cap.log], 1)
                Gw = torch.stack([x[2] for x in cap.log], 1)
                # per probe: evidence / estimate / retained over the current segment's tasks
                E5, E40, Wa, Ra, valid = [], [], [], [], []
                for i, j in enumerate(PROBES):
                    k = kk[:, j]
                    tidx = torch.arange(72)[None]
                    seg = ((tidx >= (j - k)[:, None]) & (tidx < j)).float()[..., None, None]
                    U = s["Up"][:, i]
                    E5.append(s2_of((Gt5 * seg).sum(1), U)), E40.append(s2_of((Gt40 * seg).sum(1), U))
                    Wa.append(s2_of((Gw * seg).sum(1), U)), Ra.append(s2_of(Ms[:, i], U)), valid.append(k >= 1)
                for nm, v in (("E5", E5), ("E40", E40), ("W", Wa), ("R", Ra), ("valid", valid)):
                    res[f"{nm}|{a}/{env}/{cls}"] = torch.stack(v, 1)
                # reinforcement, per task with at least one earlier task in the segment
                lam, V = torch.linalg.eigh(E.sym(Mc))
                u1 = V[..., -1]                                            # [n, 72, D]
                cpl = (Ut.mT @ u1[..., None])[..., 0]                      # [n, 72, 2]
                perp = torch.stack([-cpl[..., 1], cpl[..., 0]], -1)
                perp = perp / perp.norm(dim=-1, keepdim=True).clamp(min=1e-12)
                v2 = (Ut @ perp[..., None])[..., 0]
                rho = lambda Gm, u: ((Gm / torch.diagonal(Gm, dim1=-2, dim2=-1).sum(-1).clamp(min=1e-12)[..., None, None]) @ u[..., None])[..., 0].mul(u).sum(-1)
                res[f"rho1_w|{a}/{env}/{cls}"], res[f"rho1_n|{a}/{env}/{cls}"] = rho(Gw, u1), rho(Gn, u1)
                res[f"rho2_w|{a}/{env}/{cls}"], res[f"rho2_n|{a}/{env}/{cls}"] = rho(Gw, v2), rho(Gn, v2)
                res[f"tvalid|{a}/{env}/{cls}"] = (kk[:, :72] >= 1) & (lam[..., -1] > 1e-9)
            res[f"sched/{env}/{cls}"], res[f"keff/{env}/{cls}"] = s["sched"], S.k_eff(s)
            print(time.strftime("%H:%M"), "rank2", split, seed, env, cls, f"{time.process_time() - t0:.0f} cpu-s", flush=True)
    # the rank-2 subset changes the batch composition; float noise can grow through the recursion in rare streams (seen once: 10 of
    # 342 probe geometries of one stratum up to 4e-3). Require >= 99% of probe geometries within 1e-4 and max < 1e-2; report both.
    res["meta"]["traj_check"], res["meta"]["traj_frac_bad"] = chk, nbad / max(ntot, 1)
    assert chk < 1e-2 and nbad / max(ntot, 1) <= 0.01, (chk, nbad, ntot)
    res["meta"]["cpu_s"] = time.process_time() - t0
    E.save(res, out)
    print(time.strftime("%H:%M"), "rank2", split, seed, f"{res['meta']['cpu_s']:.0f} cpu-s check {chk:.1e}", flush=True)


if __name__ == "__main__":
    for d in ("b", "c1", "ind"):
        os.makedirs(f"{X2}/{d}", exist_ok=True)
    cmd = sys.argv[1]
    if cmd == "facs":
        run_facs(sys.argv[2], int(sys.argv[3]))
    elif cmd == "ind":
        run_ind(sys.argv[2], int(sys.argv[3]))
    elif cmd == "rank2":
        run_rank2(sys.argv[2], int(sys.argv[3]))
    else:
        raise SystemExit(__doc__)
