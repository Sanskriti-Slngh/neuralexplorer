"""Phase 13 headroom check (research/rsi_phase13_head_plan.md; evaluation only). Run with RSI_D=16 or RSI_D unset (D = 4).

  profile           time one privileged stream set (streamsx) and one trajectory at this D
  priv SEED         split b: identity-map check against the stored network evaluation, then privileged writes t5, t40, tP
  refs              split b: identity (I) and oracle-subspace (P) geometries (D = 4; D = 16 uses the stored T16a refs)
  ce1 SEED          D = 16, split a: network alone from step_002500.pt vs step_005000.pt
  report            the decomposition at D = 4 and D = 16 -> results/rsi/p13/head/report.txt
Outputs: results/rsi/p13/head/d{D}/.
"""
import json
import os
import sys
import time

import torch
import torch.nn as nn

import p12_lw as L
import p12_lw_analyse as A
import p12_lwx_analyse as XA
import p12_s0 as S
import p12_s0e as E
import p12_supp as P

D, ENVS, CLS, SEEDS, PROBES = L.D, L.ENVS, L.CLS, L.SEEDS, L.PROBES
ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "../../results/rsi/p13/head"))
OUT = f"{ROOT}/d{D}"
MODES = ("t5", "t40", "tP")


class PrivWriter(nn.Module):
    """PRIVILEGED write for the task being flushed (index m.j): AGOP of the true gradients at its first n inputs, or its true projector."""
    def __init__(self, mode, sx):
        super().__init__()
        self.mode, self.sx, self.m = mode, sx, None

    def forward(self, xs, ys, g, Mcur, Gnet):
        j = self.m.j
        if self.mode == "tP":
            U = self.sx["Ut"][:, j]
            return L.G.unitF(U @ U.mT)
        n = 5 if self.mode == "t5" else 40
        gt = self.sx["go"][:, j, :n]
        return L.G.unitF(gt.mT @ gt)


def rstar(s, Ms):
    return S.probe_e(s, Ms, E.readout_fn(L.RSTAR, None))


def save(res, out):
    os.makedirs(os.path.dirname(out), exist_ok=True)
    torch.save(res, out + ".tmp")
    os.replace(out + ".tmp", out)


def stored(split, seed, arm):
    return torch.load(L.fname_eval(split, seed, arm), weights_only=True)


def dir_step(seed):
    if D == 4:
        return json.load(open(f"{L.RL}/selected.json"))[str(seed)]["dir"]
    return json.load(open(f"{L.RL}/../../t16a/selected.json"))["dir"][str(seed)]


def check_pairing(s, sx):
    for k in ("xp", "yp", "xq", "yq", "xn", "yn"):
        if not torch.equal(s[k], sx[k]):
            raise SystemExit(f"pairing check FAILED: {k} differs between eval_streams and streamsx")


def run_priv(seed):
    out = f"{OUT}/priv_s{seed}.pt"
    if os.path.exists(out):
        return
    torch.set_num_threads(1)
    t0 = time.process_time()
    net = stored("b", seed, "net")
    supp0 = torch.load(f"{L.RL}/../../t16a/b/supp_s{seed}.pt", weights_only=True) if D == 16 else None
    res = {"meta": dict(seed=seed, D=D, split="b")}
    worst, dsum, dn, worst_supp = 0.0, 0.0, 0, 0.0
    for ei, env in enumerate(ENVS):
        for ci, cls in enumerate(CLS):
            s = L.eval_streams(cls, "b", env)
            sx = S.streamsx(cls, "b", env)
            check_pairing(s, sx)
            m0 = L.load_lw(seed, P.SuppWriter(0.0))
            Ms0, _ = L.traj(m0, s, "w")
            e0 = rstar(s, Ms0)
            res[f"netw/{env}/{cls}"] = e0                                        # the network through the writer path (deviation)
            dd = (e0 - net[f"{L.RSTAR}/{env}/{cls}"]).abs()
            worst, dsum, dn = max(worst, dd.max().item()), dsum + dd.sum().item(), dn + dd.numel()
            if supp0 is not None:
                worst_supp = max(worst_supp, (e0 - supp0[f"e/{env}/{cls}"]).abs().max().item())
            if ei == 0 and ci == 0:
                res["align"] = align_check(seed, s, sx)
            for mode in MODES:
                w = PrivWriter(mode, sx)
                m = L.load_lw(seed, w)
                w.m = m
                Ms, _ = L.traj(m, s, "w")
                res[f"{mode}/{env}/{cls}"] = rstar(s, Ms)
            res[f"sched/{env}/{cls}"], res[f"keff/{env}/{cls}"] = s["sched"], S.k_eff(s)
        print(time.strftime("%H:%M"), "priv", D, seed, env, f"{time.process_time() - t0:.0f} cpu-s", flush=True)
    res["meta"].update(native_max_abs=worst, native_mean_abs=dsum / dn, supp0_max_abs=worst_supp)
    print(f"identity map vs stored native net: max {worst:.2e}, mean {dsum / dn:.2e}; vs T16a supp lam 0: max {worst_supp:.2e}", flush=True)
    if supp0 is not None and worst_supp > 1e-6:
        raise SystemExit(f"identity-map check FAILED: max |e - T16a supp lam 0| = {worst_supp:.2e}")
    res["meta"]["cpu_s"] = time.process_time() - t0
    save(res, out)


class Rec(nn.Module):
    """Identity map that records the network's write and the flushed task index."""
    def __init__(self):
        super().__init__()
        self.m, self.rec = None, []

    def forward(self, xs, ys, g, Mcur, Gnet):
        self.rec.append((self.m.j, Gnet.clone()))
        return Gnet


def align_check(seed, s, sx):
    """Mean cosine between the network's write for task j and the t5 write of tasks j - 1, j, j + 1 (first stratum)."""
    w = Rec()
    m = L.load_lw(seed, w)
    w.m = m
    L.traj(m, s, "w")
    T = sx["go"].shape[1]
    out = {}
    for off in (-1, 0, 1):
        cs = []
        for j, Gn in w.rec:
            jj = j + off
            if 0 <= jj < T:
                gt = sx["go"][:, jj, :5]
                Gt = L.G.unitF(gt.mT @ gt)
                cs.append(((Gn * Gt).sum((-2, -1)) / (Gn.flatten(1).norm(dim=1) * Gt.flatten(1).norm(dim=1)).clamp(min=1e-12)).mean())
        out[str(off)] = torch.stack(cs).mean().item()
    if not (out["0"] > out["-1"] and out["0"] > out["1"]):
        raise SystemExit(f"alignment check FAILED: {out}")
    print("alignment cosines (offset -1, 0, +1):", out, flush=True)
    return out


def run_refs():
    out = f"{OUT}/refs_b.pt"
    if os.path.exists(out):
        return
    torch.set_num_threads(1)
    res = {}
    for env in ENVS:
        for cls in CLS:
            s = L.eval_streams(cls, "b", env)
            N = len(s["xp"])
            res[f"I/{env}/{cls}"] = rstar(s, torch.eye(D).expand(N, len(PROBES), D, D).clone())
            res[f"P/{env}/{cls}"] = rstar(s, s["Up"] @ s["Up"].mT)
    save(res, out)


def run_ce1(seed):
    out = f"{OUT}/ce1_s{seed}.pt"
    if os.path.exists(out):
        return
    torch.set_num_threads(1)
    t0 = time.process_time()
    last = S.DR.ckpt("Q7-drift", seed)
    res = {"meta": dict(seed=seed, D=D, split="a", ckpts={"2500": last.replace("step_005000", "step_002500"), "5000": last})}
    for tag, path in res["meta"]["ckpts"].items():
        m = L.LW("full").eval()
        m.load_state_dict(torch.load(path, weights_only=True))
        for p in m.parameters():
            p.requires_grad_(False)
        m.writer, m.ns, m.train_w = P.SuppWriter(0.0), None, False
        per = []
        for env in ENVS:
            for cls in CLS:
                s = L.eval_streams(cls, "a", env)
                Ms, _ = L.traj(m, s, "w")
                e = rstar(s, Ms)
                res[f"{tag}/{env}/{cls}"] = e
                per.append(e[..., 0].mean())
        res[f"score/{tag}"] = torch.stack(per).mean().item()
        print(time.strftime("%H:%M"), "ce1", seed, tag, f"{res[f'score/{tag}']:.4f}", flush=True)
    res["meta"]["cpu_s"] = time.process_time() - t0
    save(res, out)


def profile():
    torch.set_num_threads(1)
    t0 = time.process_time()
    sx = S.streamsx("quad", "b", "stationary")
    t1 = time.process_time()
    s = L.eval_streams("quad", "b", "stationary")
    check_pairing(s, sx)
    w = PrivWriter("t5", sx)
    m = L.load_lw(0, w)
    w.m = m
    Ms, _ = L.traj(m, s, "w")
    rstar(s, Ms)
    t2 = time.process_time()
    print(f"D = {D}: streamsx {t1 - t0:.1f} cpu-s, one privileged trajectory + readout {t2 - t1:.1f} cpu-s (pairing ok)", flush=True)


# ------------------------------------------------------------------------------------------------ report
def load_D(d_):
    """Per seed: a dict with keys {arm}/{env}/{cls} -> e(1-10) per probe [N, P], plus sched."""
    base = f"{ROOT}/d{d_}"
    if d_ == 4:
        rl, refs = os.path.abspath(os.path.join(ROOT, "../../p12/lw")), torch.load(f"{base}/refs_b.pt", weights_only=True)
        sel = {sd: json.load(open(f"{rl}/selected.json"))[str(sd)]["dir"] for sd in SEEDS}
        refk = lambda k, e, c: refs[f"{k}/{e}/{c}"]
    else:
        rl = os.path.abspath(os.path.join(ROOT, f"../d{d_}/p12/lw"))
        t16 = os.path.abspath(os.path.join(ROOT, f"../d{d_}/t16a"))
        sel = {sd: json.load(open(f"{t16}/selected.json"))["dir"][str(sd)] for sd in SEEDS}
        refs = torch.load(f"{t16}/b/refs.pt", weights_only=True)
        refk = lambda k, e, c: refs[f"e/{k}/{e}/{c}"]
    out = {}
    for sd in SEEDS:
        ev = lambda arm: torch.load(f"{rl}/b/s{sd}/{arm.replace(':', '_').replace('@', '_')}.pt", weights_only=True)
        net, dr = ev("net"), ev(f"dir@{sel[sd]}")
        pv = torch.load(f"{base}/priv_s{sd}.pt", weights_only=True)
        d = {}
        for e in ENVS:
            for c in CLS:
                d[f"sched/{e}/{c}"] = net[f"sched/{e}/{c}"]
                d[f"net/{e}/{c}"] = pv[f"netw/{e}/{c}"][..., 0]                 # writer-path network (plan deviation)
                d[f"netnative/{e}/{c}"] = net[f"{L.RSTAR}/{e}/{c}"][..., 0]
                d[f"dir/{e}/{c}"] = dr[f"{L.RSTAR}/{e}/{c}"][..., 0]
                for k in ("I", "P"):
                    d[f"{k}/{e}/{c}"] = refk(k, e, c)[..., 0]
                for k in MODES:
                    d[f"{k}/{e}/{c}"] = pv[f"{k}/{e}/{c}"][..., 0]
        out[sd] = (d, pv["meta"], pv.get("align"), sel[sd])
    return out


CHAIN = ("I", "net", "dir", "t5", "t40", "tP", "P")


def report():
    lines = []
    def say(*a):
        s_ = " ".join(str(x) for x in a)
        print(s_, flush=True)
        lines.append(s_)
    say("PHASE 13 HEADROOM CHECK (split b, e(1-10), GP R* readout; same network, schedule and readout for every write)")
    for d_ in (4, 16):
        say(f"\nD = {d_}")
        for sd, (d, meta, al, st) in load_D(d_).items():
            lv = {k: XA.con(d, k + "/{env}/{cls}", raw=True)[0] for k in CHAIN}
            tot = lv["I"] - lv["P"]
            nat = XA.con(d, "net/{env}/{cls}", "netnative/{env}/{cls}", raw=True)
            say(f"  seed {sd} (dir@{st}; writer-path net vs stored native net: max |delta| {meta['native_max_abs']:.1e}, mean "
                f"{meta['native_mean_abs']:.1e}, level difference {A.f3(nat)}; vs T16a supp lam 0 max {meta['supp0_max_abs']:.1e}; alignment {al})")
            say("    levels: " + " ".join(f"{k} {lv[k]:.4f}" for k in CHAIN) + f"   I - P = {tot:.4f}")
            for a, b in zip(CHAIN[:-1], CHAIN[1:]):
                c = XA.con(d, a + "/{env}/{cls}", b + "/{env}/{cls}", raw=True)
                say(f"    {a:>4} -> {b:<4}: {A.f3(c)}   fraction of I - P {c[0] / tot:+.3f}")
            h5 = XA.con(d, "net/{env}/{cls}", "t5/{env}/{cls}", raw=True)
            dt5 = XA.con(d, "dir/{env}/{cls}", "t5/{env}/{cls}", raw=True)
            say(f"    H_priv5 = net - t5 {A.f3(h5)}; dir - t5 {A.f3(dt5)}; capture (net - dir) / H_priv5 = {(lv['net'] - lv['dir']) / h5[0]:+.3f}")
    say("\nCE1 (D = 16, split a, network alone): e(2,500) - e(5,000); undertraining plausible if >= 0.003 on any seed")
    for sd in SEEDS:
        r = torch.load(f"{ROOT}/d16/ce1_s{sd}.pt", weights_only=True)
        say(f"  seed {sd}: e(2,500) {r['score/2500']:.4f}, e(5,000) {r['score/5000']:.4f}, difference {r['score/2500'] - r['score/5000']:+.4f}")
    open(f"{ROOT}/report.txt", "w").write("\n".join(lines) + "\n")


if __name__ == "__main__":
    cmd = sys.argv[1]
    if cmd == "profile":
        profile()
    elif cmd == "priv":
        run_priv(int(sys.argv[2]))
    elif cmd == "refs":
        run_refs()
    elif cmd == "ce1":
        run_ce1(int(sys.argv[2]))
    elif cmd == "report":
        report()
    else:
        raise SystemExit(__doc__)
