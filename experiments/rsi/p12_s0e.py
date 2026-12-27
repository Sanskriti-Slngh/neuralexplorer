"""Phase 12 Stage 0-E, EVALUATION ONLY (approved 2026-12-26; pre-registration research/rsi_phase12_stage0e_plan.md).

Is there a genuine opportunity for a learned geometry writer beyond conventional mathematical corrections? The Phase 11 drift-trained
networks (Q7-drift seeds 0-2) stay frozen. Nothing is trained. Results go to results/rsi/p12/s0e/.

Splits: a = p12-dev-a (selection), b = p12-dev-b (estimation), c0 = p12-conf-s0 (diagnostic replication, as in Stage 0),
e0 = p12-wr-s0 (NEW, independent evaluation worlds for the item-6 primary). p12-conf-s1 stays reserved and is never generated.

Geometries at the probes [N, 18, D, D] are built from per-task writes W_t [N, T, D, D] through one of two lineages:
  EQ  the equal-weight mean of the writes made in the probe's true world before the probe (Stage 0's oracle_mean; registered)
  NS  the network's own learned schedule: M <- (1 - eta_t) M + eta_t W_t with the eta_t recorded on the seed's learned 5-example
      trajectory (the same schedule for every writer, so only the writes differ). NS of the network's own writes is its own M.
Writers: N5 / N10 (the network's recursive writes; EQ: Stage 0 omean:rec writes, NS: the learned trajectory's), Nn5 / Nn10 (non-
recursive, Stage 0 omean:nonrec), T5 / T10 / T40 / T64 (AGOP of true-function gradients at the first 5 / 10 / 40 observed inputs or 64
fresh ones), GP5 / GP10 / GP40 (GP posterior-mean gradient AGOP, identity map), Pt (the true per-task projector; item-5 control).

Write rules (item 6; controller 'wr:RULE'; the network's own eta and its native recursion through Q = Qof(Macc)):
  net        the network's own write (identical to 'learned'; tested)
  weq:TAU    the network's write -> projector onto its eigenvectors with eigenvalue >= TAU * max (per-task equalisation)
  wpow:B     unitF(G^B) (B < 1 flattens, B > 1 sharpens)
  wqp:K      Pi G Pi + K (G - Pi G Pi), Pi = projector onto the current geometry's eigenvectors >= 0.2 * max (recursive denoising)
  wdir       sum of unit per-example gradient outer products (each example's direction, not its energy)
  wsec       secant outer product of the 5 examples: sum over pairs ((y_i - y_j) / |x_i - x_j|)^2 d d^T, d = unit(x_i - x_j)
  wsecqp     wsec, then wqp:0
  wgp        GP posterior-mean gradient AGOP through the current geometry A = Q / lambda_max (conventional writer, network schedule)
  wmix:A     unitF(A * net + (1 - A) * wsec)
  wtrue      PRIVILEGED: AGOP of the true-function gradients at the same 5 inputs (restricted oracle)
  wtrueP     PRIVILEGED: the true per-task projector (a perfect write)
Causal rules receive a Poison object in place of the stream information; they see only the task's 5 examples, the network's own fit
and the current geometry.

Usage: .venv/bin/python p12_s0e.py JOB ARGS (main() at the bottom; job lists p12_s0e_jobs*.txt)
"""
import json
import os
import sys
import time

import torch

import p10_down as DN
import p10_geom as G
import p12_head as H
import p12_s0 as S
import p4_model as PM
import p6_tasks as W

H.SPLITS.setdefault("e0", "p12-wr-s0")
assert S.STAGE1_CONF not in H.SPLITS.values()
RE = f"{H.R12}/s0e"
D, P11, PROBES, KW = S.D, S.P11, S.PROBES, S.KW
ENVS, CHG = S.ENVS, S.CHG
CLS = W.HELD
SEEDS = (0, 1, 2)

CAUSAL_RULES = ["net", "weq:0.1", "weq:0.3", "weq:0.5", "wpow:0.5", "wpow:2", "wqp:0", "wqp:0.5", "wdir", "wsec", "wsecqp", "wgp",
                "wmix:0.5"]
PRIV_RULES = ["wtrue", "wtrueP"]
RULES = CAUSAL_RULES + PRIV_RULES

DOWN = [f"d{e:g}:{s_:g}" for e, s_ in DN.DOWN]
EPS5 = (1 / 32, 1 / 8, 1 / 2, 2.0, 8.0)
TAUS = (0.05, 0.1, 0.2, 0.3, 0.5)
SPEC_CAUSAL = [f"er|e{e:g}" for e in EPS5] + [f"th{t:g}|e{e:g}" for t in TAUS for e in EPS5] + [f"eq{t:g}|e{e:g}" for t in TAUS for e in EPS5]
SPEC_KR = [f"kr|e{e:g}" for e in EPS5]
DEC_TAUS = (0.02, 0.05, 0.1)
DEC_CELLS = ["", "O", "M", "W", "OM", "OW", "MW", "OMW"]


def wr_causal(ctl):
    return ctl.split(":")[1] not in PRIV_RULES if ctl.startswith("wr:") else S.is_causal(ctl)


# ------------------------------------------------------------------------------------------------ spectral helpers
def sym(X):
    return 0.5 * (X + X.mT)


def lmax(X):
    return torch.linalg.eigvalsh(sym(X))[..., -1]


def eig_keep(X, tau, equal):
    """Eigenvalues of X below tau * max set to 0; retained ones kept (equal=False) or set to 1 (equal=True)."""
    ev, V = torch.linalg.eigh(sym(X))
    keep = (ev >= tau * ev[..., -1:]) & (ev[..., -1:] > 0)
    val = keep.float() if equal else ev.clamp(min=0) * keep
    return V @ torch.diag_embed(val) @ V.mT


def top_r(X, r):
    """Projector onto the top-r eigenvectors; r [...] long."""
    ev, V = torch.linalg.eigh(sym(X))
    idx = torch.arange(D).expand(ev.shape)
    keep = (idx >= D - r[..., None]).float()
    return V @ torch.diag_embed(keep) @ V.mT


def est_rank(X):
    """Rank at the largest eigen-ratio lambda_i / lambda_{i+1} (descending order), i = 1..D-1."""
    ev = torch.linalg.eigvalsh(sym(X)).flip(-1).clamp(min=0)
    lo = ev[..., 1:].clamp(min=1e-6 * ev[..., :1].clamp(min=1e-12))
    ratio = ev[..., :-1].clamp(min=1e-12) / lo
    return ratio.argmax(-1) + 1


def spectral(X, name, r=None):
    """Readout-only corrections of item 4. name: er | th{tau} | eq{tau} | kr (r = true rank, privileged)."""
    if name == "er":
        return top_r(X, est_rank(X))
    if name == "kr":
        return top_r(X, r)
    if name.startswith("th"):
        return eig_keep(X, float(name[2:]), False)
    if name.startswith("eq"):
        return eig_keep(X, float(name[2:]), True)
    raise ValueError(name)


def correct(X, Pn, cells, tau):
    """Item-3 decomposition of the AGOP bias. Corrections applied in the order O, M, W to the max-normalised geometry X:
       O  outdated history removed: X <- Pn X Pn (only the current world's subspace kept)
       M  missing directions filled: the current-subspace directions with no weight in Pn X Pn (eigenvalue < tau * max) are added
          at the mean retained eigenvalue
       W  directional weighting equalised: X <- projector onto its eigenvectors >= tau * max
    All three give Pn exactly."""
    X = sym(X) / lmax(X).clamp(min=1e-12)[..., None, None]
    if "O" in cells:
        X = Pn @ X @ Pn
    if "M" in cells:
        ev, V = torch.linalg.eigh(sym(Pn @ X @ Pn))
        pres = (ev >= tau * ev[..., -1:]) & (ev > 1e-9)
        Ppres = V @ torch.diag_embed(pres.float()) @ V.mT
        mbar = (ev * pres).sum(-1) / pres.sum(-1).clamp(min=1)
        mbar = torch.where(pres.any(-1), mbar, torch.ones_like(mbar))
        X = X + mbar[..., None, None] * (Pn - Ppres)
    if "W" in cells:
        X = eig_keep(X, tau, True)
    return X


# ------------------------------------------------------------------------------------------------ controller with write rules
class EQ(S.S0Q):
    def start_life(self, Bt, ctl, info, zstats=None, gen_seed=0):
        super().start_life(Bt, ctl, info, zstats, gen_seed)
        self.etas = []
        self.rule = ctl.split(":", 1)[1] if ctl.startswith("wr:") else None

    def close(self, st):
        if self.ctl != "learned" and self.rule is None:
            return super().close(st)
        out = PM.Multi.close(self, st)
        if not self.flushing:
            out.update(Macc=st["Macc"], Q=st["Q"])
            return out
        Bt = len(st["Macc"])
        Gnet = self.task_agop(st)
        eta_net, _ = self.rate(st)
        first = st["N"] == 0
        on = st["on"] > 0
        Mcur = st["Macc"]
        Gw = Gnet if self.rule in (None, "net") else self.write(st, Gnet, Mcur, first)
        if self.rule is None:                                            # 'learned': the Stage 0 fast path, unchanged
            eta, _ = H.CtlQ.control(self, st, {}, eta_net, Mcur, self.j, None, first)
            eta = torch.where(first, eta_net, eta).clamp(0, 1)
        else:
            eta = eta_net.clamp(0, 1)
        Macc = (1 - eta)[:, None, None] * Mcur + eta[:, None, None] * Gw
        self.rec0.append(torch.stack([eta, eta_net], 1))
        self.writes.append(Gw)
        self.etas.append(torch.where(on, eta, torch.zeros_like(eta)))
        Macc = torch.where(on[:, None, None], Macc, Mcur)
        out.update(Macc=Macc, Q=torch.where(on[:, None, None], self.Qof(Macc), st["Q"]))
        return out

    def ex_grads(self, st):
        """Per-example input gradients of the network's prediction on the task's stored examples (as task_agop) -> g [Bt, SCR, D], m."""
        with torch.enable_grad():
            x = st["xs"].detach().requires_grad_(True)
            f = self.phi(x, st["Ab"].detach(), st["Bb"].detach(), st["Qt"].detach())
            p = (f * st["v"].detach()[:, :, None]).sum(-1) + self.base(f)
            w = torch.softmax(st["ell"].detach(), 1)[:, :, None]
            m = (torch.arange(x.shape[1])[None] < st["cnt"][:, None]).float()
            pred = ((w * p).sum(1) * m).sum()
            g, = torch.autograd.grad(pred, x)
        return g.detach(), m

    def write(self, st, Gnet, Mcur, first):
        r, *a = self.rule.split(":")
        n = int(st["cnt"].max())
        x, y = st["xs"][:, :n], st["ys"][:, :n]
        if r == "weq":
            return G.unitF(eig_keep(Gnet, float(a[0]), True))
        if r == "wpow":
            return G.unitF(G.matpow(Gnet, float(a[0])))
        if r == "wqp":
            return self.qp(Gnet, Mcur, first, float(a[0]))
        if r == "wdir":
            g, m = self.ex_grads(st)
            u = g / g.norm(dim=-1, keepdim=True).clamp(min=1e-9) * m[..., None]
            return G.unitF(u.mT @ u)
        if r in ("wsec", "wsecqp", "wmix"):
            Gs = secant(x, y)
            if r == "wsecqp":
                return self.qp(Gs, Mcur, first, 0.0)
            if r == "wmix":
                al = float(a[0])
                return G.unitF(al * Gnet + (1 - al) * Gs)
            return Gs
        if r == "wgp":
            Q = self.Qof(Mcur)
            A = Q / torch.linalg.eigvalsh(Q)[:, -1].clamp(min=1e-12)[:, None, None]
            g = G.gp_grad(x, y, A)
            return G.unitF(g.mT @ g)
        if r == "wtrue":
            g = self.info["go"][:, self.j, :5]
            return G.unitF(g.mT @ g)
        if r == "wtrueP":
            U = self.info["Ut"][:, self.j]
            return G.unitF(U @ U.mT)
        raise ValueError(self.rule)

    def qp(self, Gw, Mcur, first, kap):
        Pi = eig_keep(Mcur, 0.2, True)
        inside = Pi @ Gw @ Pi
        ok = ~first & (Mcur.flatten(1).norm(dim=1) > 1e-9) & (inside.flatten(1).norm(dim=1) > 1e-6)
        out = inside + kap * (Gw - inside)
        return torch.where(ok[:, None, None], G.unitF(out), Gw)


def secant(x, y):
    """Secant outer product of one task's examples x [B, n, D], y [B, n]."""
    d = x[:, :, None] - x[:, None, :]                                   # [B, n, n, D]
    nd = d.norm(dim=-1)
    iu = torch.triu_indices(x.shape[1], x.shape[1], 1)
    d, nd = d[:, iu[0], iu[1]], nd[:, iu[0], iu[1]]
    dy = y[:, iu[0]] - y[:, iu[1]]
    s2 = (dy / nd.clamp(min=1e-9)) ** 2
    u = d / nd.clamp(min=1e-9)[..., None]
    return G.unitF(((s2[..., None, None]) * (u[..., :, None] * u[..., None, :])).sum(1))


def load_net(seed):
    m = EQ("full").eval()
    m.load_state_dict(torch.load(S.DR.ckpt("Q7-drift", seed), weights_only=True))
    return m


def traj_e(m, s, ctl):
    """-> Ms [N, P, D, D], writes [N, T, D, D], etas [N, T]. Causal controllers get Poison; privileged ones the stream."""
    info = S.Poison() if wr_causal(ctl) else dict(k=s["k"], change=s["change"], seen=s["seen"], wid=s["wid"], go=s["go"], Ut=s["Ut"])
    Ms, rec, wr = S.traj0(m, s, ctl, info=info)
    return Ms, wr, torch.stack(m.etas, 1)


# ------------------------------------------------------------------------------------------------ lineages and writers
def acc_ns(Wt, etas, probes=PROBES):
    """The network's schedule applied to the writes Wt: M after task p-1 at each probe p."""
    N = len(Wt)
    M, out, ps = torch.zeros(N, D, D), [], set(probes)
    for t in range(Wt.shape[1]):
        e = etas[:, t][:, None, None]
        M = (1 - e) * M + e * Wt[:, t]
        if t + 1 in ps:
            out.append(M)
    return torch.stack(out, 1)


def writers(s):
    """Seed-independent per-task writes of one stream set (streamsx)."""
    go, gf = s["go"], s["gf"]
    agop = lambda g: G.unitF(g.mT @ g)
    out = {"T5": agop(go[:, :, :5]), "T10": agop(go[:, :, :10]), "T40": agop(go), "T64": agop(gf)}
    xm, ym = s["xm"], s["ym"]
    for n in (5, 10, 40):
        out[f"GP{n}"] = torch.stack([agop(G.gp_grad(xm[:, t, :n], ym[:, t, :n])) for t in range(xm.shape[1])], 1)
    Ut = s["Ut"][:, :P11]
    out["Pt"] = G.unitF(Ut @ Ut.mT)
    return out


def p_now(s):
    return s["Up"] @ s["Up"].mT


def p_prev(s):
    U = s["Ut"][:, [p - 1 for p in PROBES]]
    return U @ U.mT


def fname_net(split, seed, nex):
    return f"{RE}/{split}/s{seed}/net_x{nex}.pt"


def save(res, out):
    os.makedirs(os.path.dirname(out), exist_ok=True)
    torch.save(res, out + ".tmp")
    os.replace(out + ".tmp", out)


def run_net(seed, split):
    """The learned network's 5- and 10-example trajectories with their writes and schedule (NS lineage)."""
    m = load_net(seed)
    for nex in (5, 10):
        out = fname_net(split, seed, nex)
        if os.path.exists(out):
            continue
        t0 = time.process_time()
        res = {"meta": dict(seed=seed, split=split, nex=nex)}
        for env in ENVS:
            for cls in CLS:
                s = S.with_examples(S.streamsx(cls, split, env), nex)
                Ms, wr, et = traj_e(m, s, "learned")
                res[f"M/{env}/{cls}"], res[f"W/{env}/{cls}"], res[f"eta/{env}/{cls}"] = Ms, wr, et
                res[f"keff/{env}/{cls}"], res[f"r/{env}/{cls}"] = S.k_eff(s), s["r"]
        res["meta"]["cpu_s"] = time.process_time() - t0
        save(res, out)
        print(time.strftime("%H:%M"), "net", split, seed, nex, f"{res['meta']['cpu_s']:.0f} cpu-s", flush=True)


# ------------------------------------------------------------------------------------------------ readouts
def readout_fn(name, eps_net, r=None):
    """name: native | d{e}:{s} | {spec}|e{eps}  -> function M [N, D, D] -> metric G."""
    if name == "native":
        return lambda M_: S.DR.G_native_net(M_, eps_net)
    if name.startswith("d") and "|" not in name:
        e, s_ = name[1:].split(":")
        return lambda M_: DN.down_G(M_, float(e), float(s_))
    sp, e = name.split("|")
    e = float(e[1:])
    return lambda M_: DN.down_G(G.unitF(spectral(M_, sp, r)), e, 1.0)


def eval_geom(s, Ms, names, eps_net):
    """Probe errors e(1-10) [N, P] of the geometry Ms [N, P, D, D] under each readout name."""
    out = {}
    r = s["r"]
    for nm in names:
        f = readout_fn(nm, eps_net, r)
        out[nm] = S.probe_e(s, Ms, f)[..., 0]
    return out


# ------------------------------------------------------------------------------------------------ item 6: write-rule trajectories
def fname_wr(split, seed, rule):
    return f"{RE}/{split}/s{seed}/wr_{rule.replace(':', '_')}.pt"


def wr_readouts(split, seed, rule, sel):
    if split == "a":
        return ["native"] + DOWN + SPEC_CAUSAL + (SPEC_KR if rule == "net" else [])
    o = sel[str(seed)]
    names = {"native", o["wr_tuned"][rule]}
    if rule == "net":
        names |= {o["Rstar"], o["wr_tuned"]["net"], o["kr_net"], o["down_net"]}
    if rule == o["best_rule"]:
        names.add(o["best_ro"])
    if rule == o["best_native_rule"]:
        names.add("native")
    return sorted(names)


def run_wr(seed, split, rules):
    m = load_net(seed)
    eps = m.log_eps.exp().item()
    sel = None if split == "a" else json.load(open(f"{RE}/selected.json"))
    for rule in rules:
        out = fname_wr(split, seed, rule)
        if os.path.exists(out):
            continue
        t0 = time.process_time()
        names = wr_readouts(split, seed, rule, sel)
        res = {"meta": dict(seed=seed, split=split, rule=rule, causal=wr_causal(f"wr:{rule}"), readouts=names)}
        for env in ENVS:
            for cls in CLS:
                s = S.streamsx(cls, split, env)
                Ms, wr, et = traj_e(m, s, f"wr:{rule}")
                res[f"M/{env}/{cls}"] = Ms
                for nm, v in eval_geom(s, Ms, names, eps).items():
                    res[f"{nm}/{env}/{cls}"] = v
        res["meta"]["cpu_s"] = time.process_time() - t0
        save(res, out)
        print(time.strftime("%H:%M"), "wr", split, seed, rule, f"{res['meta']['cpu_s']:.0f} cpu-s", flush=True)


# ------------------------------------------------------------------------------------------------ items 1-5: diagnostic geometries
def geoms_x(s, wr0):
    """Seed-independent geometries (EQ lineage of the true / GP / projector writers, P, P_prev, decomposition and the true writers)."""
    out = {f"{w}-EQ": S.oracle_mean(s, wr0[w]) for w in ("T5", "T10", "T40", "T64", "GP5", "GP10", "GP40", "Pt")}
    out["P"], out["Pprev"] = p_now(s), p_prev(s)
    Pn = out["P"]
    for w in ("T64", "T5"):
        for tau in (DEC_TAUS if w == "T64" else (0.05,)):
            for c in DEC_CELLS[1:-1]:
                out[f"dec{tau:g}:{c}:{w}-EQ"] = correct(out[f"{w}-EQ"], Pn, c, tau)
    return out


def geoms_s(s, wr0, net5, net10, b5r, b10r, b5n, b10n, key):
    """Seed-dependent geometries: NS lineage of every writer; EQ lineage of the network's writes; decomposition cells."""
    eta = net5[f"eta/{key}"]
    W5, W10 = net5[f"W/{key}"], net10[f"W/{key}"]
    out = {f"{w}-NS": acc_ns(wr0[w], eta) for w in ("T5", "T10", "T40", "T64", "GP5", "GP10", "GP40", "Pt")}
    out["N5-NS"], out["N10-NS"] = net5[f"M/{key}"], acc_ns(W10, eta)
    out["Nn5-NS"], out["Nn10-NS"] = acc_ns(b5n[f"W/{key}"], eta), acc_ns(b10n[f"W/{key}"], eta)
    out["N5-EQ"], out["N10-EQ"] = S.oracle_mean(s, b5r[f"W/{key}"]), S.oracle_mean(s, b10r[f"W/{key}"])
    out["Nn5-EQ"], out["Nn10-EQ"] = S.oracle_mean(s, b5n[f"W/{key}"]), S.oracle_mean(s, b10n[f"W/{key}"])
    Pn = p_now(s)
    for g in ("T64-NS", "T5-NS", "N5-EQ", "N5-NS"):
        for c in DEC_CELLS[1:-1]:
            out[f"dec0.05:{c}:{g}"] = correct(out[g], Pn, c, 0.05)
    return out


SPEC_GEOMS_X = ("T64-EQ", "T5-EQ")
SPEC_GEOMS_S = ("N5-NS", "N5-EQ", "T64-NS", "T5-NS")
NATIVE_GEOMS = ("N5-NS", "N10-NS")


def diag_names(gname, split, sel, seed):
    if split == "a":
        names = list(DOWN)
        if gname in SPEC_GEOMS_X + SPEC_GEOMS_S:
            names += SPEC_CAUSAL + SPEC_KR
        if gname in NATIVE_GEOMS:
            names.append("native")
        return names
    o = sel["x" if seed == "x" else str(seed)]
    names = {o["tuned"][gname]}
    if gname in o.get("spec", {}):
        names |= set(o["spec"][gname].values())
    if gname in NATIVE_GEOMS:
        names.add("native")
    return sorted(names)


def run_diag(split, seed):
    """seed = 'x' for the seed-independent geometries, else 0 / 1 / 2."""
    out = f"{RE}/{split}/diag_{seed}.pt"
    if os.path.exists(out):
        return
    selall = None if split == "a" else json.load(open(f"{RE}/selected.json"))
    sel = None if selall is None else selall["diag"]
    t0 = time.process_time()
    res = {"meta": dict(split=split, seed=seed)}
    if seed != "x":
        eps = load_net_eps(seed)
        net5, net10 = (torch.load(fname_net(split, seed, n), weights_only=False) for n in (5, 10))
        bf = lambda c, n: torch.load(f"{S.R0}/{split}/s{seed}/B_{c}_x{n}.pt", weights_only=False)
        b5r, b10r, b5n, b10n = bf("omean_rec", 5), bf("omean_rec", 10), bf("omean_nonrec", 5), bf("omean_nonrec", 10)
    else:
        eps = None
    for env in ENVS:
        for cls in CLS:
            s = S.streamsx(cls, split, env)
            wr0 = writers(s)
            key = f"{env}/{cls}"
            gs = geoms_x(s, wr0) if seed == "x" else geoms_s(s, wr0, net5, net10, b5r, b10r, b5n, b10n, key)
            for gname, Ms in gs.items():
                names = diag_names(gname, split, sel, seed)
                if split != "a" and gname == "N5-NS":
                    names = sorted(set(names) | {selall[str(seed)]["Rstar"]})
                for nm, v in eval_geom(s, Ms, names, eps).items():
                    res[f"{gname}|{nm}/{key}"] = v
            if seed == "x":
                res[f"keff/{key}"], res[f"r/{key}"] = S.k_eff(s), s["r"]
                pn = p_now(s)
                for w in ("T64", "T5"):
                    X = S.oracle_mean(s, wr0[w])
                    Y = sym(pn @ X @ pn)
                    ev = torch.linalg.eigvalsh(Y)
                    res[f"missing:{w}/{key}"] = s["r"][:, None] - (ev >= 0.05 * ev[..., -1:]).sum(-1)       # [N, P]
                    res[f"cap:{w}/{key}"] = S.capture(X, pn)
        print(time.strftime("%H:%M"), "diag", split, seed, env, flush=True)
    res["meta"]["cpu_s"] = time.process_time() - t0
    save(res, out)


def load_net_eps(seed):
    return load_net(seed).log_eps.exp().item()


if __name__ == "__main__":
    torch.set_num_threads(1)
    a = sys.argv
    job = a[1]
    if job == "net":                         # net SEED SPLIT
        run_net(int(a[2]), a[3])
    elif job == "wr":                        # wr SEED SPLIT RULE[,RULE]
        run_wr(int(a[2]), a[3], a[4].split(","))
    elif job == "diag":                      # diag SPLIT SEED|x
        run_diag(a[2], a[3] if a[3] == "x" else int(a[3]))
    else:
        raise SystemExit(f"unknown job {job}")
    print("done", a[1:])
