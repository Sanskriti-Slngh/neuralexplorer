"""Phase 12 learned writer: EXPLORATORY follow-up report (research/rsi_phase12_lwx_plan.md). Reads results/rsi/p12/lw/x/ and writes
results/rsi/p12/lw/x/report_x.txt and summary_x.json. The registered verdict (report.txt) is unchanged and is not re-tested here."""
import json
import math
import os

import torch

import p12_lw as L
import p12_lw_analyse as A
import p12_lwx as X

ENVS, CLS, SEEDS, RSTAR = L.ENVS, L.CLS, L.SEEDS, L.RSTAR
CHG = A.CHG
XR = X.XR
OUT, SUM = [], {}
_C = {}


def say(*a):
    s = " ".join(str(x) for x in a)
    print(s, flush=True)
    OUT.append(s)


def ldx(sp, sd):
    f = f"{XR}/{sp}/s{sd}.pt" if sd is not None else f"{XR}/{sp}/dec.pt"
    if f not in _C:
        _C[f] = torch.load(f, weights_only=True)
    return _C[f]


def metric(curve, idx):
    return curve[..., 1:11].mean(-1) if idx == 0 else curve[..., 1:4].mean(-1)


def strata(d, key, envs=ENVS, classes=CLS, mask=None, idx=0, new=None, raw=False):
    """key(g) -> per-stream sums/counts over masked probes. key is a format with {env} {cls}; raw = values are per-probe metrics."""
    sums, cnts, sch = {}, {}, {}
    for e in envs:
        for c in classes:
            k = key.format(env=e, cls=c) + (f"/new:{new}" if new else "")
            v = d[k] if raw else metric(d[k], idx)
            m = torch.ones_like(v, dtype=torch.bool) if mask is None else mask(d, e, c)
            sums[(e, c)], cnts[(e, c)] = (v * m).sum(1), m.sum(1).float()
            sch[(e, c)] = d[f"sched/{e}/{c}"]
    return sums, cnts, sch


def con(d, kA, kB=None, **kw):
    sa, ca, sch = strata(d, kA, **kw)
    terms = [(1, sa, ca)]
    if kB is not None:
        sb, cb, _ = strata(d, kB, **kw)
        terms.append((-1, sb, cb))
    return A.boot_ratio(terms, sch)


def lvl(t):
    return f"{t[0]:.4f}"


def keff_mask(lo, hi):
    return lambda d, e, c: (d[f"keff/{e}/{c}"] >= lo) & (d[f"keff/{e}/{c}"] <= hi)


# ------------------------------------------------------------------------------------------------ item 1
def item1():
    say("\n######## ITEM 1 (exploratory): Q7's OWN neural predictions (frozen Q7-drift learner, not the downstream GP)")
    say("  own  = identical fresh state (bank initial, N = probe position), only Macc / Q = Qof(Macc) differ between arms")
    say("  life = each arm's own lifetime state (bank differs between arms; secondary)")
    say("  gp   = the registered GP R* learner on the same geometries (reference; recomputed, equals the stored values)")
    for sp in ("b", "c1"):
        say(f"\n  ==== split {sp}")
        for sd in SEEDS:
            d = ldx(sp, sd)
            say(f"  seed {sd}: checks {json.dumps({k: float(f'{v:.2e}') for k, v in d['meta']['checks'].items()})}")
        for lr in ("own", "life", "gp"):
            geos = ("net", "dir", "rw") + (("I", "P") if lr != "life" else ())
            for idx, nm in ((0, "e(1-10)"), (1, "e(1-3)")):
                say(f"  [{lr}, {nm}]")
                for sd in SEEDS:
                    d = ldx(sp, sd)
                    levels = " ".join(f"{g} {lvl(con(d, lr + '|' + g + '/{env}/{cls}', idx=idx))}" for g in geos)
                    say(f"    seed {sd}: {levels}")
                for A_, B_ in (("dir", "net"), ("rw", "net"), ("dir", "rw")):
                    r = [con(ldx(sp, sd), f"{lr}|{A_}" + "/{env}/{cls}", f"{lr}|{B_}" + "/{env}/{cls}", idx=idx) for sd in SEEDS]
                    say(f"    {A_} - {B_}: " + " ; ".join(A.f3(x) for x in r))
                    SUM[f"item1/{sp}/{lr}/{nm}/{A_}-{B_}"] = r
            if lr in ("own", "life"):
                say(f"  [{lr}, e(1-10)] per environment, dir - net | rw - net:")
                for e in ENVS:
                    rd = [con(ldx(sp, sd), f"{lr}|dir" + "/{env}/{cls}", f"{lr}|net" + "/{env}/{cls}", envs=(e,)) for sd in SEEDS]
                    rr = [con(ldx(sp, sd), f"{lr}|rw" + "/{env}/{cls}", f"{lr}|net" + "/{env}/{cls}", envs=(e,)) for sd in SEEDS]
                    say(f"    {e:11s} " + " ; ".join(A.f3(x) for x in rd) + "   | " + " ; ".join(A.f3(x) for x in rr))
                say(f"  [{lr}, e(1-10)] six changing environments by k_eff, dir - net:")
                for kb, (lo, hi) in A.KBINS.items():
                    rd = [con(ldx(sp, sd), f"{lr}|dir" + "/{env}/{cls}", f"{lr}|net" + "/{env}/{cls}", envs=CHG, mask=keff_mask(lo, hi)) for sd in SEEDS]
                    say(f"    {kb:6s} " + " ; ".join(A.f3(x) for x in rd))


# ------------------------------------------------------------------------------------------------ item 2
def item2():
    say("\n######## ITEM 2 (exploratory): corrected decomposition on the writer geometries; second relevant direction")
    W_ = {0: 1 / 3, 1: 1 / 6, 2: 1 / 3}
    for sp in ("b", "c1"):
        d = ldx(sp, None)
        geoms = [f"{a}{s}" for a in ("net", "dir", "rw") for s in SEEDS] + ["I", "rand4", "rand2"]
        say(f"\n  ==== split {sp} (k_eff >= 1; tau {X.TAU}; fixed readouts)")
        for ro in L.DEC_RO:
            for rk in (1, 2):
                for pool, envs in (("six changing", CHG), ("stationary", ("stationary",)), ("all seven", ENVS)):
                    say(f"  [{ro}, rank-{rk} worlds, {pool}]")
                    out = {}
                    m = lambda e, c: (d[f"keff/{e}/{c}"] >= 1) & (d[f"r/{e}/{c}"] == rk)[:, None]
                    for g in geoms:
                        v = {c: torch.cat([d[f"{g}|{c}|{ro}/{e}/{c2}"][m(e, c2)] for e in envs for c2 in CLS]).mean().item() for c in L.E.DEC_CELLS}
                        off = torch.cat([d[f"off|{g}/{e}/{c2}"][m(e, c2)] for e in envs for c2 in CLS]).mean().item()
                        tot = v[""] - v["OMW"]
                        sh = {}
                        for i in "OMW":
                            sh[i] = sum(W_[len(c)] * (v[c] - v["".join(x for x in "OMW" if x in c + i)]) for c in L.E.DEC_CELLS if i not in c)
                        share = {i: (sh[i] / tot if abs(tot) > 1e-9 else float("nan")) for i in "OMW"}
                        out[g] = dict(cells=v, share=share, off=off)
                    I_ = out["I"]["cells"]
                    for g in geoms:
                        v, share = out[g]["cells"], out[g]["share"]
                        cl = (I_[""] - v[""]) / (I_[""] - I_["OMW"])
                        say(f"    {g:6s} X {v['']:.4f} -> P {v['OMW']:.4f}; shares O {share['O']:+.0%} M {share['M']:+.0%} W {share['W']:+.0%}; "
                            f"off-subspace {out[g]['off']:.3f}; closes {cl:+.0%} of identity -> P")
                        out[g]["closes"] = cl
                    SUM[f"item2/{sp}/{ro}/r{rk}/{pool}"] = out
        say(f"  second-direction metrics (rank-2 worlds, k_eff >= 1): mean per geometry; dir - net and rw - net (95% CI)")
        for pool, envs in (("all seven", ENVS), ("six changing", CHG), ("stationary", ("stationary",))):
            say(f"  [{pool}]")
            m2 = lambda d_, e, c: (d_[f"keff/{e}/{c}"] >= 1) & (d_[f"r/{e}/{c}"] == 2)[:, None]
            for met in ("on", "s2", "present2", "align"):
                means = " ".join(f"{g} {con(d, met + '|' + g + '/{env}/{cls}', envs=envs, mask=m2, raw=True)[0]:.3f}"
                                 for g in [f"net{s}" for s in SEEDS] + [f"dir{s}" for s in SEEDS] + [f"rw{s}" for s in SEEDS] + ["I", "rand4", "rand2"])
                say(f"    {met:8s} {means}")
                for a in ("dir", "rw"):
                    r = [con(d, f"{met}|{a}{s}" + "/{env}/{cls}", f"{met}|net{s}" + "/{env}/{cls}", envs=envs, mask=m2, raw=True) for s in SEEDS]
                    say(f"      {a} - net: " + " ; ".join(A.f3(x) for x in r))
                    SUM[f"item2/{sp}/second/{pool}/{met}/{a}-net"] = r
        say(f"  rank-1 worlds (k_eff >= 1, all seven): on-subspace mass and top-1 alignment, dir - net and rw - net")
        m1 = lambda d_, e, c: (d_[f"keff/{e}/{c}"] >= 1) & (d_[f"r/{e}/{c}"] == 1)[:, None]
        for met in ("on", "align"):
            for a in ("dir", "rw"):
                r = [con(d, f"{met}|{a}{s}" + "/{env}/{cls}", f"{met}|net{s}" + "/{env}/{cls}", mask=m1, raw=True) for s in SEEDS]
                say(f"    {met:6s} {a} - net: " + " ; ".join(A.f3(x) for x in r))


# ------------------------------------------------------------------------------------------------ item 3
def item3():
    say("\n######## ITEM 3 (exploratory): per function class; unfamiliar classes (never used in any training, selection or tuning)")
    for sp in ("b", "c1"):
        say(f"\n  ==== split {sp}")
        for lr in ("gp", "own"):
            say(f"  [{lr}, e(1-10)] held-out classes (held out from gradient training; used for checkpoint selection): dir - net | rw - net")
            for c in CLS:
                rd = [con(ldx(sp, sd), f"{lr}|dir" + "/{env}/{cls}", f"{lr}|net" + "/{env}/{cls}", classes=(c,)) for sd in SEEDS]
                rr = [con(ldx(sp, sd), f"{lr}|rw" + "/{env}/{cls}", f"{lr}|net" + "/{env}/{cls}", classes=(c,)) for sd in SEEDS]
                say(f"    {c:9s} " + " ; ".join(A.f3(x) for x in rd) + "   | " + " ; ".join(A.f3(x) for x in rr))
                SUM[f"item3/{sp}/{lr}/{c}"] = dict(dir=rd, rw=rr)
            say(f"  [{lr}, e(1-10)] unfamiliar classes (probes in the same worlds): net level; dir - net | rw - net")
            for nc in X.NEWC:
                lv = [con(ldx(sp, sd), f"{lr}|net" + "/{env}/{cls}", new=nc)[0] for sd in SEEDS]
                rd = [con(ldx(sp, sd), f"{lr}|dir" + "/{env}/{cls}", f"{lr}|net" + "/{env}/{cls}", new=nc) for sd in SEEDS]
                rr = [con(ldx(sp, sd), f"{lr}|rw" + "/{env}/{cls}", f"{lr}|net" + "/{env}/{cls}", new=nc) for sd in SEEDS]
                say(f"    {nc:9s} net {'/'.join(f'{x:.3f}' for x in lv)}  " + " ; ".join(A.f3(x) for x in rd) + "   | " + " ; ".join(A.f3(x) for x in rr))
                SUM[f"item3/{sp}/{lr}/new:{nc}"] = dict(dir=rd, rw=rr, net=lv)
            say(f"  [{lr}, e(1-3)] unfamiliar classes, dir - net:")
            for nc in X.NEWC:
                rd = [con(ldx(sp, sd), f"{lr}|dir" + "/{env}/{cls}", f"{lr}|net" + "/{env}/{cls}", new=nc, idx=1) for sd in SEEDS]
                say(f"    {nc:9s} " + " ; ".join(A.f3(x) for x in rd))


# ------------------------------------------------------------------------------------------------ item 4
def curves(d, lr, g, news, B=1000, seed=0):
    """Pooled error curves e(0..10) (equal weight per stratum and per class set) and B cluster-bootstrap resamples (schedules within
    strata; the same resample for every geometry since the pick depends only on the stratum). -> point [11], boot [B, 11]."""
    gen = torch.Generator().manual_seed(seed)
    pts, bss = [], []
    for nc in news:
        for e in ENVS:
            for c in CLS:
                k = f"{lr}|{g}/{e}/{c}" + (f"/new:{nc}" if nc else "")
                v = d[k]                                                       # [N, P, 11]
                sc = d[f"sched/{e}/{c}"]
                ids = sc.unique()
                Ssum = torch.stack([v[sc == u].sum((0, 1)) for u in ids])        # [n_sched, 11]
                Cn = torch.stack([torch.tensor(float(v[sc == u].shape[0] * v.shape[1])) for u in ids])
                pts.append(Ssum.sum(0) / Cn.sum())
                pick = torch.randint(len(ids), (B, len(ids)), generator=gen)
                bss.append(Ssum[pick].sum(1) / Cn[pick].sum(1)[:, None])
    return torch.stack(pts).mean(0), torch.stack(bss).mean(0)


def n_equiv(net, target):
    """Examples the network curve needs to reach `target`, by linear interpolation from the curve's maximum onwards."""
    k0 = int(torch.argmax(net).item())
    if target >= net[k0]:
        return float(k0)
    for k in range(k0, len(net) - 1):
        if net[k] >= target >= net[k + 1]:
            return k + (net[k] - target).item() / max((net[k] - net[k + 1]).item(), 1e-12)
    return math.inf


def item4():
    say("\n######## ITEM 4 (exploratory): sample efficiency. n_net(n) = examples the NETWORK geometry needs to reach the error the writer")
    say("  geometry reaches after n examples (interpolated on the network curve from its maximum; '>10' if not reached; 95% bootstrap CI)")
    for sp in ("b", "c1"):
        say(f"\n  ==== split {sp}")
        for lr in ("gp", "own"):
            for cname, news in (("held-out classes", (None,)), ("unfamiliar classes", X.NEWC)):
                say(f"  [{lr}, {cname}]")
                for sd in SEEDS:
                    d = ldx(sp, sd)
                    cn, bn = curves(d, lr, "net", news)
                    say(f"    seed {sd} net curve e(0..10): " + " ".join(f"{x:.3f}" for x in cn))
                    for a in ("dir", "rw"):
                        ca, ba = curves(d, lr, a, news)
                        row = []
                        for n in (1, 2, 3, 5, 7, 10):
                            if n < int(torch.argmax(cn)):
                                continue
                            pt = n_equiv(cn, ca[n])
                            bs = torch.tensor([n_equiv(bn[b], ba[b, n]) for b in range(len(bn))])
                            fin = bs[torch.isfinite(bs)]
                            lo = torch.quantile(bs.clamp(max=99.0), 0.025).item()
                            hi = torch.quantile(bs.clamp(max=99.0), 0.975).item()
                            f = lambda x: ">10" if x > 10 else f"{x:.2f}"
                            row.append(f"n={n}: {f(pt)} [{f(lo)}, {f(hi)}]")
                            SUM[f"item4/{sp}/{lr}/{cname}/s{sd}/{a}/n{n}"] = dict(pt=pt, lo=lo, hi=hi, frac_reached=len(fin) / len(bs))
                        say(f"      {a}: curve " + " ".join(f"{x:.3f}" for x in ca))
                        say(f"      {a}: n_net " + " | ".join(row))


# ------------------------------------------------------------------------------------------------ item 5
def item5():
    say("\n######## ITEM 5 (exploratory): shuffled-world geometry (each stream gets the geometry of another world, same rank and lifetime position)")
    for sp in ("b", "c1"):
        say(f"\n  ==== split {sp}")
        for lr in ("gp", "own"):
            for idx, nm in ((0, "e(1-10)"), (1, "e(1-3)")):
                say(f"  [{lr}, {nm}]")
                for A_, B_, txt in (("dir_shuf", "net_shuf", "writer gain with irrelevant experience"),
                                    ("rw_shuf", "net_shuf", "reweighter gain with irrelevant experience"),
                                    ("dir", "dir_shuf", "value of relevant experience, writer"),
                                    ("net", "net_shuf", "value of relevant experience, network"),
                                    ("net_shuf", "I", "irrelevant geometry vs identity")):
                    r = [con(ldx(sp, sd), f"{lr}|{A_}" + "/{env}/{cls}", f"{lr}|{B_}" + "/{env}/{cls}", idx=idx) for sd in SEEDS]
                    say(f"    {A_} - {B_} ({txt}): " + " ; ".join(A.f3(x) for x in r))
                    SUM[f"item5/{sp}/{lr}/{nm}/{A_}-{B_}"] = r
            say(f"  [{lr}, e(1-10)] dir_shuf - net_shuf by environment:")
            for e in ENVS:
                r = [con(ldx(sp, sd), f"{lr}|dir_shuf" + "/{env}/{cls}", f"{lr}|net_shuf" + "/{env}/{cls}", envs=(e,)) for sd in SEEDS]
                say(f"    {e:11s} " + " ; ".join(A.f3(x) for x in r))


def main():
    need = [f"{XR}/{sp}/s{sd}.pt" for sp in ("b", "c1") for sd in SEEDS] + [f"{XR}/{sp}/dec.pt" for sp in ("b", "c1")]
    miss = [f for f in need if not os.path.exists(f)]
    say("PHASE 12 LW EXPLORATORY FOLLOW-UP (research/rsi_phase12_lwx_plan.md). EXPLORATORY: the registered verdict (report.txt: primary on c1")
    say("NOT MET) is unchanged and not re-tested. Evaluation only; no training or architecture change.")
    say(f"COVERAGE: {len(need) - len(miss)} of {len(need)} expected outputs present" + (f"; MISSING {miss}" if miss else ""))
    cpu = sum(torch.load(f, weights_only=True)["meta"]["cpu_s"] for f in need if os.path.exists(f))
    say(f"  recorded CPU: {cpu / 3600:.2f} h")
    if miss:
        raise SystemExit("missing outputs")
    item1(), item2(), item3(), item4(), item5()
    open(f"{XR}/report_x.txt", "w").write("\n".join(OUT) + "\n")
    json.dump(SUM, open(f"{XR}/summary_x.json", "w"), indent=1, default=lambda o: list(o) if isinstance(o, tuple) else str(o))


if __name__ == "__main__":
    main()
