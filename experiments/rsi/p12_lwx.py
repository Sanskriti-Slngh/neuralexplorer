"""Phase 12 learned writer: EXPLORATORY follow-up analyses (research/rsi_phase12_lwx_plan.md). Evaluation only: no training, no
architecture change; the registered verdict is unchanged. Reuses the stored probe geometries of the frozen arms.

  run SPLIT SEED  -> results/rsi/p12/lw/x/{split}/s{seed}.pt
     items 1, 3, 4, 5: error curves [N, 18, 11] (0..10 probe examples) for the GP R* learner ("gp") and Q7's own learner in an
     identical fresh state ("own") for geometries net / dir / rw (+ shuffled-world versions and the I / P references), on the
     held-out classes; Q7's own learner in each arm's own lifetime state ("life"); and both learners on probes of the four
     unfamiliar classes drawn in the same worlds ("new:<class>").
  dec SPLIT       -> results/rsi/p12/lw/x/{split}/dec.pt
     item 2: section-6 decomposition cells for the writer geometries and references, and the second-direction metrics.
"""
import json
import os
import sys
import time

import torch

import p10_worlds as V10
import p11_drift as DR
import p11_model as M11
import p12_lw as L
import p12_s0 as S
import p12_s0e as E
import p4_tasks as T
import p6_cross as C
import p6_refs as RF
import p6_tasks as W
from p4_eval import learn, read

D, PROBES, ENVS, CLS, SEEDS = L.D, L.PROBES, L.ENVS, L.CLS, L.SEEDS
XR = f"{L.RL}/x"
NEWC = V10.NEW                                    # prod, cubic, saw, gpsample: never used in any training, selection or tuning
TAU = L.DEC_TAU


def selected(seed):
    fz = json.load(open(f"{L.RL}/frozen.json"))["selected"][str(seed)]
    return {"net": "net", "dir": f"dir@{fz['dir']}", "rw": f"rw@{fz['rw']}"}


def load_net_plain(seed):
    m = M11.MultiQ11("full").eval()
    m.load_state_dict(torch.load(DR.ckpt("Q7-drift", seed), weights_only=True))
    return m


def shuffle_idx(r):
    """Cyclic shift by one within each rank group: every stream gets the geometry of another stream (another world) of the same rank."""
    idx = torch.arange(len(r))
    for rk in r.unique():
        g = (r == rk).nonzero()[:, 0]
        if len(g) > 1:
            idx[g] = g.roll(-1)
    return idx


def unitP(Up):
    P = Up @ Up.mT
    return P / P.flatten(-2).norm(dim=-1)[..., None, None]


@torch.no_grad()
def own_fresh(m, probes, Ms):
    """Q7's own learner, identical fresh state (bank initial, N = probe position), geometry Macc = M, Q = Qof(M). -> [N, P, 11]"""
    out = []
    for i, j in enumerate(PROBES):
        Bt = len(Ms)
        st = m.init_state(Bt)
        st["N"] = torch.full((Bt,), float(j))
        st["Macc"], st["Q"] = Ms[:, i], m.Qof(Ms[:, i])
        out.append(learn(m, st, probes["xn"][:, i], probes["yn"][:, i], probes["xq"][:, i], probes["yq"][:, i], probes["ids"][:, j], 0.0, 0.0))
    return torch.stack(out, 1)


@torch.no_grad()
def gp_curve(probes, Ms, eps):
    Gf = E.readout_fn(L.RSTAR, eps)
    return torch.stack([RF.probe_err(probes["xn"][:, i], probes["yn"][:, i], probes["xq"][:, i], probes["yq"][:, i], Gf(Ms[:, i]))
                        for i in range(len(PROBES))], 1)


@torch.no_grad()
def own_life(m, s, mode):
    """Each arm's own full lifetime state at the probes (bank differs between arms). -> curves [N, P, 11], Ms [N, P, D, D]"""
    Bt, T1 = s["xp"].shape[:2]
    m.start_life(Bt, mode, S.Poison())
    m.train_w = False
    st, Ms, out = None, [], []
    z = torch.zeros(Bt, 1)
    for j in range(T1 + 1):
        if st is not None:
            m.flushing, m.j = True, j - 1
            st = C.flush(m, st)
            m.flushing = False
            if j in PROBES:
                i = PROBES.index(j)
                Ms.append(st["Macc"])
                out.append(learn(m, st, s["xn"][:, i], s["yn"][:, i], s["xq"][:, i], s["yq"][:, i], s["ids"][:, j], 0.0, 0.0))
        if j < T1:
            st = read(m, st, s["xp"][:, j], s["yp"][:, j], s["ids"][:, j], z, 0.0)
    return torch.stack(out, 1), torch.stack(Ms, 1)


def new_probes(s, nc, split, env, cls):
    """Probes of an unfamiliar class nc in the same worlds (true subspace and rank at each probe) as stream set (split, env, cls)."""
    N = len(s["xp"])
    g = torch.Generator().manual_seed(DR.seed10(f"p12-lwx-new/{split}/{env}/{cls}", nc))
    xn, yn, xq, yq = [], [], [], []
    with V10.setting():
        for i in range(len(PROBES)):
            U = s["Up"][:, i]
            Sf = W.draw_family(nc, N, g)
            a1, w1 = W.draw_tasks(nc, Sf, N, 1, g)
            x1, y1, _ = W.observe(nc, Sf, a1, w1, T.LONG, g, U, s["r"])
            q = torch.randn(N, 1, 16, D, generator=g)
            xn.append(x1[:, 0]), yn.append(y1[:, 0]), xq.append(q[:, 0]), yq.append(W.values(nc, Sf, a1, w1, q, U, s["r"])[:, 0])
    return dict(xn=torch.stack(xn, 1), yn=torch.stack(yn, 1), xq=torch.stack(xq, 1), yq=torch.stack(yq, 1), ids=s["ids"])


def run(split, seed):
    out = f"{XR}/{split}/s{seed}.pt"
    if os.path.exists(out):
        return
    assert split in ("b", "c1")
    if split == "c1":
        L.register_conf()                                      # asserts frozen.json exists, then registers the confirmation tag
    torch.set_num_threads(1)
    t0 = time.process_time()
    sel = selected(seed)
    m = load_net_plain(seed)
    eps = m.log_eps.exp().item()
    stored = {a: torch.load(L.fname_eval(split, seed, arm), weights_only=True) for a, arm in sel.items()}
    lives = {}
    for a, arm in sel.items():
        if a == "net":
            lives[a] = (L.load_lw(seed), "net")
        else:
            kind, step = arm.split("@")
            lives[a] = (L.load_lw(seed, L.load_writer(seed, kind, int(step), verify=(split == "c1"))), "w")
    res = {"meta": dict(split=split, seed=seed, arms=sel, eps=eps, readout=L.RSTAR, exploratory=True)}
    chk = {}
    for env in ENVS:
        for cls in CLS:
            s = L.eval_streams(cls, split, env)
            N = len(s["xp"])
            sh = shuffle_idx(s["r"])
            geo = {a: stored[a][f"M/{env}/{cls}"] for a in sel}
            geo.update({f"{a}_shuf": geo[a][sh] for a in sel})
            geo["I"] = torch.zeros(N, len(PROBES), D, D)
            geo["P"] = unitP(s["Up"])
            for g_, Ms in geo.items():
                res[f"gp|{g_}/{env}/{cls}"] = gp_curve(s, Ms, eps)
                res[f"own|{g_}/{env}/{cls}"] = own_fresh(m, s, Ms)
            for a in sel:                                                    # check: recomputed GP R* equals the stored registered values
                d = (res[f"gp|{a}/{env}/{cls}"][..., 1:11].mean(-1) - stored[a][f"{L.RSTAR}/{env}/{cls}"][..., 0]).abs().max().item()
                chk[f"gp|{a}"] = max(chk.get(f"gp|{a}", 0.0), d)
                lm, mode = lives[a]
                cur, Ml = own_life(lm, s, mode)
                res[f"life|{a}/{env}/{cls}"] = cur
                chk[f"lifeM|{a}"] = max(chk.get(f"lifeM|{a}", 0.0), (Ml - geo[a]).abs().max().item())
            for nc in NEWC:
                pr = new_probes(s, nc, split, env, cls)
                for a in sel:
                    res[f"gp|{a}/{env}/{cls}/new:{nc}"] = gp_curve(pr, geo[a], eps)
                    res[f"own|{a}/{env}/{cls}/new:{nc}"] = own_fresh(m, pr, geo[a])
            for k in ("keff", "r", "sched", "since", "ret", "afterchg"):
                res[f"{k}/{env}/{cls}"] = stored["net"][f"{k}/{env}/{cls}"]
            print(time.strftime("%H:%M"), split, seed, env, cls, f"{time.process_time() - t0:.0f} cpu-s", flush=True)
    res["meta"]["checks"] = chk
    assert all(v < 1e-4 for k, v in chk.items() if k.startswith("gp|")), chk
    assert all(v < 1e-4 for k, v in chk.items() if k.startswith("lifeM|")), chk
    res["meta"]["cpu_s"] = time.process_time() - t0
    E.save(res, out)
    print(time.strftime("%H:%M"), "lwx run", split, seed, f"{res['meta']['cpu_s']:.0f} cpu-s", chk, flush=True)


def second_dir(X, Up, r):
    """Per probe: on-subspace mass, second-direction strength c2/c1, top-r subspace alignment. X [N, P, D, D], Up [N, P, D, 2]."""
    X = E.sym(X)
    Xh = X / torch.diagonal(X, dim1=-2, dim2=-1).sum(-1).clamp(min=1e-12)[..., None, None]
    on = (Up @ Up.mT * Xh).sum((-1, -2))
    c = torch.linalg.eigvalsh(Up.mT @ Xh @ Up)                   # ascending; for rank 1 the first is 0 (zero second column)
    s2 = c[..., 0] / c[..., 1].clamp(min=1e-12)
    V = torch.linalg.eigh(X)[1]
    a2 = (Up.mT @ V[..., -2:]).square().sum((-1, -2)) / 2
    a1 = (Up.mT @ V[..., -1:]).square().sum((-1, -2))
    rr = r[:, None].expand_as(on)
    align = torch.where(rr == 2, a2, a1)
    return dict(on=on, s2=s2, present2=(s2 >= TAU).float(), align=align)


def run_dec(split):
    out = f"{XR}/{split}/dec.pt"
    if os.path.exists(out):
        return
    assert split in ("b", "c1")
    if split == "c1":
        L.register_conf()
    torch.set_num_threads(1)
    t0 = time.process_time()
    stored = {(a, sd): torch.load(L.fname_eval(split, sd, arm), weights_only=True) for sd in SEEDS for a, arm in selected(sd).items()}
    res = {"meta": dict(split=split, readouts=L.DEC_RO, tau=TAU, cells=E.DEC_CELLS, exploratory=True)}
    for ie, env in enumerate(ENVS):
        for ic, cls in enumerate(CLS):
            s = L.eval_streams(cls, split, env)
            N = len(s["xp"])
            Pn = s["Up"] @ s["Up"].mT
            geoms = {f"{a}{sd}": stored[(a, sd)][f"M/{env}/{cls}"] for (a, sd) in stored}
            geoms["I"] = torch.eye(D).expand(N, len(PROBES), D, D).clone()
            geoms["rand4"] = L.rand_psd(N, len(PROBES), 4, 7_000 + 10 * ie + ic)
            geoms["rand2"] = L.rand_psd(N, len(PROBES), 2, 8_000 + 10 * ie + ic)
            for gname, X in geoms.items():
                Xn = L.G.unitF(E.sym(X))
                res[f"off|{gname}/{env}/{cls}"] = 1 - (Pn * Xn).sum((-1, -2)) / torch.diagonal(Xn, dim1=-2, dim2=-1).sum(-1).clamp(min=1e-12)
                for k, v in second_dir(X, s["Up"], s["r"]).items():
                    res[f"{k}|{gname}/{env}/{cls}"] = v
                for c in E.DEC_CELLS:
                    Xc = X if c == "" else (Pn if c == "OMW" else E.correct(X, Pn, c, TAU))
                    for ro in L.DEC_RO:
                        res[f"{gname}|{c}|{ro}/{env}/{cls}"] = S.probe_e(s, Xc, E.readout_fn(ro, None))[..., 0]
            res[f"keff/{env}/{cls}"], res[f"r/{env}/{cls}"], res[f"sched/{env}/{cls}"] = S.k_eff(s), s["r"], s["sched"]
    res["meta"]["cpu_s"] = time.process_time() - t0
    E.save(res, out)
    print(time.strftime("%H:%M"), "lwx dec", split, f"{res['meta']['cpu_s']:.0f} cpu-s", flush=True)


if __name__ == "__main__":
    os.makedirs(f"{XR}/b", exist_ok=True), os.makedirs(f"{XR}/c1", exist_ok=True)
    cmd = sys.argv[1]
    if cmd == "run":
        run(sys.argv[2], int(sys.argv[3]))
    elif cmd == "dec":
        run_dec(sys.argv[2])
    else:
        raise SystemExit(__doc__)
