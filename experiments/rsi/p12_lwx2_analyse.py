"""Phase 12 learned writer, Stages A-B report: EXPLORATORY (research/rsi_phase12_lwx2_plan.md). Reads results/rsi/p12/lw/x, x2 and
the registered eval outputs; writes results/rsi/p12/lw/x2/report_x2.txt and summary_x2.json. Registered verdict unchanged."""
import json
import os

import torch

import p12_lw as L
import p12_lw_analyse as A
import p12_lwx as X
import p12_lwx2 as X2
import p12_lwx_analyse as XA

ENVS, CLS, SEEDS, RSTAR, PROBES = L.ENVS, L.CLS, L.SEEDS, L.RSTAR, L.PROBES
CHG = A.CHG
OUT, SUM = [], {}
_C = {}
TAU = X2.TAU
W3 = {0: 1 / 3, 1: 1 / 6, 2: 1 / 3}


def say(*a):
    s = " ".join(str(x) for x in a)
    print(s, flush=True)
    OUT.append(s)


def ld(path):
    if path not in _C:
        _C[path] = torch.load(path, weights_only=True)
    return _C[path]


def terms(d, spec, envs=ENVS, classes=CLS, mask=None, idx=0, raw=False, new=None):
    """spec: [(weight, key format)] -> boot_ratio terms and schedules."""
    out, sch = [], None
    for w, k in spec:
        s_, c_, sch = XA.strata(d, k, envs=envs, classes=classes, mask=mask, idx=idx, raw=raw, new=new)
        out.append((w, s_, c_))
    return out, sch


def lin(d, spec, **kw):
    t, sch = terms(d, spec, **kw)
    return A.boot_ratio(t, sch)


def all_pos(r):
    return all(x[2] < 0 for x in r)


f3 = A.f3


# ------------------------------------------------------------------------------------------------ A1
def shapley_spec(lr, factor):
    """Three-factor Shapley contribution of factor (0 directions, 1 shape, 2 magnitude) to e(ddd) - e(nnn), as cell weights."""
    spec = {}
    others = [i for i in range(3) if i != factor]
    for mask_ in range(4):
        S_ = [others[i] for i in range(2) if mask_ >> i & 1]
        w = W3[len(S_)]
        lo = "".join("d" if (i in S_) else "n" for i in range(3))
        hi = "".join("d" if (i in S_ or i == factor) else "n" for i in range(3))
        spec[hi] = spec.get(hi, 0) + w
        spec[lo] = spec.get(lo, 0) - w
    return [(w, f"{lr}|{c}" + "/{env}/{cls}") for c, w in spec.items() if abs(w) > 1e-12]


def stageA1():
    say("\n######## A1: what changes help? directions vs eigenvalue shape vs magnitude (cells U_a diag(s_b) U_a^T m_c), norm matching")
    for sp in ("b", "c1"):
        say(f"\n  ==== split {sp}")
        for sd in SEEDS:
            say(f"  seed {sd}: reconstruction error {ld(f'{X2.X2}/{sp}/facs_s{sd}.pt')['meta']['recon_err']:.1e}")
        for lr in ("gp", "own"):
            say(f"  [{lr}, e(1-10)]")
            tot = [lin(ld(f"{X2.X2}/{sp}/facs_s{sd}.pt"), [(1, f"{lr}|ddd" + "/{env}/{cls}"), (-1, f"{lr}|nnn" + "/{env}/{cls}")]) for sd in SEEDS]
            say(f"    total dir - net                        " + " ; ".join(f3(x) for x in tot))
            for fi, nm in enumerate(("directions", "eigenvalue shape", "magnitude")):
                r = [lin(ld(f"{X2.X2}/{sp}/facs_s{sd}.pt"), shapley_spec(lr, fi)) for sd in SEEDS]
                say(f"    Shapley {nm:17s}              " + " ; ".join(f3(x) for x in r))
                SUM[f"A1/{sp}/{lr}/{nm}"] = r
            for c, txt in (("ddn", "dir at net's norm - net (norm-matched)"), ("dnn", "dir directions, net spectrum - net"),
                           ("ndn", "net directions, dir shape - net"), ("nnd", "net at dir's norm - net"),
                           ("rel", "net + writer change inside true subspace"), ("irr", "net + writer change outside/across")):
                r = [lin(ld(f"{X2.X2}/{sp}/facs_s{sd}.pt"), [(1, f"{lr}|{c}" + "/{env}/{cls}"), (-1, f"{lr}|nnn" + "/{env}/{cls}")]) for sd in SEEDS]
                say(f"    {txt:39s}" + " ; ".join(f3(x) for x in r))
                SUM[f"A1/{sp}/{lr}/{c}-nnn"] = r
            fr = [SUM[f"A1/{sp}/{lr}/rel-nnn"][i][0] / tot[i][0] if abs(tot[i][0]) > 1e-9 else float("nan") for i in range(3)]
            say(f"    rel share of the total change: " + " / ".join(f"{x:.0%}" for x in fr))
            SUM[f"A1/{sp}/{lr}/rel_share"] = fr
            SUM[f"A1/{sp}/{lr}/total"] = tot


# ------------------------------------------------------------------------------------------------ A2 / A3
def stageA2():
    say("\n######## A2: matched vs shuffled histories. interaction I = (dir - net) - (dir_shuf - net_shuf), paired 95% CI")
    for sp in ("b", "c1"):
        say(f"\n  ==== split {sp}")
        for lr in ("gp", "own"):
            for idx, nm in ((0, "e(1-10)"), (1, "e(1-3)")):
                d = [ld(f"{X.XR}/{sp}/s{sd}.pt") for sd in SEEDS]
                spec = [(1, f"{lr}|dir" + "/{env}/{cls}"), (-1, f"{lr}|net" + "/{env}/{cls}"), (-1, f"{lr}|dir_shuf" + "/{env}/{cls}"), (1, f"{lr}|net_shuf" + "/{env}/{cls}")]
                I_ = [lin(x, spec, idx=idx) for x in d]
                m_ = [lin(x, spec[:2], idx=idx) for x in d]
                s_ = [lin(x, [(1, f"{lr}|dir_shuf" + "/{env}/{cls}"), (-1, f"{lr}|net_shuf" + "/{env}/{cls}")], idx=idx) for x in d]
                say(f"  [{lr}, {nm}] matched dir-net " + " ; ".join(f3(x) for x in m_))
                say(f"  [{lr}, {nm}] shuffled dir_shuf-net_shuf " + " ; ".join(f3(x) for x in s_))
                say(f"  [{lr}, {nm}] interaction I " + " ; ".join(f3(x) for x in I_))
                SUM[f"A2/{sp}/{lr}/{nm}"] = dict(matched=m_, shuffled=s_, I=I_)


def stageA3():
    say("\n######## A3: reading (fixed in the plan): relevant-direction recovery if I < 0 consistently AND rel >= 50% of the change on every seed;")
    say("  generic regularisation if dir_shuf - net_shuf < 0 consistently and I not consistently < 0; mixed otherwise")
    for sp in ("b", "c1"):
        for lr in ("gp", "own"):
            I_ = SUM[f"A2/{sp}/{lr}/e(1-10)"]["I"]
            sh = SUM[f"A2/{sp}/{lr}/e(1-10)"]["shuffled"]
            rs = SUM[f"A1/{sp}/{lr}/rel_share"]
            Ineg, shneg, relok = all_pos(I_), all_pos(sh), all(x >= 0.5 for x in rs)
            rd = ("relevant-direction recovery" if (Ineg and relok) else "generic regularisation" if (shneg and not Ineg) else "mixed")
            say(f"  {sp} {lr}: I<0 on all seeds {Ineg}; shuffled gain <0 on all seeds {shneg}; rel >= 50% on all seeds {relok} -> {rd}")
            SUM[f"A3/{sp}/{lr}"] = rd


# ------------------------------------------------------------------------------------------------ A4
def stageA4():
    say("\n######## A4: growth with experience. stationary probes at lifetime task j; changing environments by k_eff bin. dir - net | rw - net")
    pos = {4: 0, 8: 1, 16: 3, 32: 7, 64: 15}
    bins = {"~4 (3-5)": (3, 5), "~8 (6-11)": (6, 11), "~16 (12-23)": (12, 23), "~32 (24-47)": (24, 47), "~64 (48-72)": (48, 72)}
    for sp in ("b", "c1"):
        say(f"\n  ==== split {sp}")
        for lr in ("gp", "own"):
            say(f"  [{lr}, e(1-10)] stationary")
            for j, pi in pos.items():
                mk = lambda d, e, c, pi=pi: (torch.arange(len(PROBES)) == pi).expand_as(d[f"keff/{e}/{c}"])
                rd = [lin(ld(f"{X.XR}/{sp}/s{sd}.pt"), [(1, f"{lr}|dir" + "/{env}/{cls}"), (-1, f"{lr}|net" + "/{env}/{cls}")], envs=("stationary",), mask=mk) for sd in SEEDS]
                rr = [lin(ld(f"{X.XR}/{sp}/s{sd}.pt"), [(1, f"{lr}|rw" + "/{env}/{cls}"), (-1, f"{lr}|net" + "/{env}/{cls}")], envs=("stationary",), mask=mk) for sd in SEEDS]
                say(f"    j={j:3d}  " + " ; ".join(f3(x) for x in rd) + "   | " + " ; ".join(f3(x) for x in rr))
                SUM[f"A4/{sp}/{lr}/stat/j{j}"] = dict(dir=rd, rw=rr)
            say(f"  [{lr}, e(1-10)] six changing environments by k_eff")
            for nm, (lo, hi) in bins.items():
                mk = XA.keff_mask(lo, hi)
                rd = [lin(ld(f"{X.XR}/{sp}/s{sd}.pt"), [(1, f"{lr}|dir" + "/{env}/{cls}"), (-1, f"{lr}|net" + "/{env}/{cls}")], envs=CHG, mask=mk) for sd in SEEDS]
                say(f"    k_eff {nm:12s} " + " ; ".join(f3(x) for x in rd))
                SUM[f"A4/{sp}/{lr}/chg/{nm}"] = rd


# ------------------------------------------------------------------------------------------------ branch conditions
def conditions():
    say("\n######## STAGE B CONDITIONS (fixed in the plan)")
    own_c1 = XA.SUM.get("item1/c1/own/e(1-10)/dir-net") or [XA.con(ld(f"{X.XR}/c1/s{sd}.pt"), "own|dir/{env}/{cls}", "own|net/{env}/{cls}") for sd in SEEDS]
    own_b = [XA.con(ld(f"{X.XR}/b/s{sd}.pt"), "own|dir/{env}/{cls}", "own|net/{env}/{cls}") for sd in SEEDS]
    gp_c1 = [XA.con(ld(f"{X.XR}/c1/s{sd}.pt"), "gp|dir/{env}/{cls}", "gp|net/{env}/{cls}") for sd in SEEDS]
    B1 = all_pos(own_c1) and all_pos(own_b)
    B2 = all_pos(gp_c1) and not all_pos(own_c1)
    rk = {}
    for lr in ("gp", "own"):
        rr = []
        for sd in SEEDS:
            d = ld(f"{X.XR}/c1/s{sd}.pt")
            g = {r: XA.con(d, f"{lr}|dir" + "/{env}/{cls}", f"{lr}|net" + "/{env}/{cls}", mask=A.rmask(r))[0] for r in (1, 2)}
            rr.append(g)
        rk[lr] = rr
    B3 = any(all(abs(x[2]) < 0.5 * abs(x[1]) and x[1] < 0 for x in rk[lr]) for lr in ("gp", "own"))
    say(f"  own dir-net c1 " + " ; ".join(f3(x) for x in own_c1) + " | b " + " ; ".join(f3(x) for x in own_b))
    for lr in ("gp", "own"):
        say(f"  {lr} c1 rank-1 / rank-2 dir-net: " + " ; ".join(f"{x[1]:+.4f} / {x[2]:+.4f}" for x in rk[lr]))
    say(f"  -> B1 (own improves consistently on c1 and b): {B1}; B2 (gp yes, own no): {B2}; B3 (rank 2 < half of rank 1, all seeds): {B3}")
    SUM["conditions"] = dict(B1=B1, B2=B2, B3=B3)
    return B1, B2, B3


# ------------------------------------------------------------------------------------------------ B1
def stageB1():
    say("\n######## B1: independent worlds p12-lwx-ind (never generated before), frozen checkpoints; default and unseen settings")
    for st in X2.SETTINGS:
        fs = [f"{X2.X2}/ind/{st}_s{sd}.pt" for sd in SEEDS]
        if not all(os.path.exists(f) for f in fs):
            say(f"  [{st}] MISSING: " + ", ".join(f for f in fs if not os.path.exists(f)))
            continue
        ds = [ld(f) for f in fs]
        say(f"\n  ==== setting {st} (cpu {sum(d['meta']['cpu_s'] for d in ds) / 3600:.2f} h)")
        arms = ds[0]["meta"]["arms"]
        for lr in ("gp", "own"):
            for idx, nm in ((0, "e(1-10)"), (1, "e(1-3)")):
                lv = " ".join(a + " " + "/".join(f"{XA.con(d, f'{lr}|{a}' + '/{env}/{cls}', idx=idx)[0]:.4f}" for d in ds) for a in arms)
                say(f"  [{lr}, {nm}] levels: {lv}")
                for A_, B_ in [("dir", "net"), ("rw", "net"), ("dir", "rw"), ("dir", "wpow:2"), ("net", "wpow:2")] + ([("dir", "wqp:0.5")] if "wqp:0.5" in arms else []):
                    r = [XA.con(d, f"{lr}|{A_}" + "/{env}/{cls}", f"{lr}|{B_}" + "/{env}/{cls}", idx=idx) for d in ds]
                    say(f"    {A_} - {B_}: " + " ; ".join(f3(x) for x in r))
                    SUM[f"B1/{st}/{lr}/{nm}/{A_}-{B_}"] = r
            for rkk in (1, 2):
                r = [XA.con(d, f"{lr}|dir" + "/{env}/{cls}", f"{lr}|net" + "/{env}/{cls}", mask=A.rmask(rkk)) for d in ds]
                say(f"    rank-{rkk} dir - net: " + " ; ".join(f3(x) for x in r))
                SUM[f"B1/{st}/{lr}/r{rkk}"] = r
            if st == "default":
                for nc in X.NEWC:
                    r = [XA.con(d, f"{lr}|dir" + "/{env}/{cls}", f"{lr}|net" + "/{env}/{cls}", new=nc) for d in ds]
                    say(f"    unfamiliar {nc:9s} dir - net: " + " ; ".join(f3(x) for x in r))
                    SUM[f"B1/{st}/{lr}/new:{nc}"] = r
            # equivalent examples saved at n = 5, 10
            groups = [("all", None, (None,))] + [(f"rank {r_}", r_, (None,)) for r_ in (1, 2)] + ([("unfamiliar", None, X.NEWC)] if st == "default" else [])
            for gname, rr_, news in groups:
                row = []
                for d in ds:
                    dd = d if rr_ is None else masked_rank(d, rr_)
                    cn, _ = XA.curves(dd, lr, "net", news, B=1)
                    ca, _ = XA.curves(dd, lr, "dir", news, B=1)
                    e5, e10 = XA.n_equiv(cn, ca[5]), XA.n_equiv(cn, ca[10])
                    row.append(f"net level e(1-10) {cn[1:11].mean():.3f}: n_net(5) {e5:.2f}, n_net(10) {'>10' if e10 > 10 else f'{e10:.2f}'}")
                    SUM.setdefault(f"B1/{st}/{lr}/equiv/{gname}", []).append(dict(level=cn[1:11].mean().item(), n5=e5, n10=e10))
                say(f"    equivalent examples [{gname}]: " + " | ".join(row))


def masked_rank(d, r):
    """Copy of the curve dict restricted to streams of rank r (for the curve and equivalence analysis)."""
    out = {}
    for k, v in d.items():
        if not torch.is_tensor(v) or "|" not in k:
            continue
        e, c = k.split("/")[1:3]
        m = d[f"r/{e}/{c}"] == r
        out[k] = v[m]
    for e in ENVS:
        for c in CLS:
            m = d[f"r/{e}/{c}"] == r
            out[f"sched/{e}/{c}"] = d[f"sched/{e}/{c}"][m]
    return out


# ------------------------------------------------------------------------------------------------ B3
def stageB3():
    say("\n######## B3: rank-2 worlds. evidence / estimate / retained second direction; reinforcement (classes assigned in the order:")
    say("  recovered (R >= tau) first, then insufficient evidence (E5 < tau), estimation failure (W < tau), retention failure)")
    for sp in ("c1", "b"):
        fs = [f"{X2.X2}/{sp}/rank2_s{sd}.pt" for sd in SEEDS]
        if not all(os.path.exists(f) for f in fs):
            say(f"  [{sp}] MISSING")
            continue
        ds = [ld(f) for f in fs]
        say(f"\n  ==== split {sp} (trajectory checks: max " + ", ".join(f"{d['meta']['traj_check']:.1e}" for d in ds) + "; fraction of probe geometries > 1e-4: " + ", ".join(f"{d['meta'].get('traj_frac_bad', 0):.4f}" for d in ds) + ")")
        for d in ds:                                                                  # derive class indicators
            for a in ("net", "dir"):
                for e in ENVS:
                    for c in CLS:
                        E5, W_, R_ = d[f"E5|{a}/{e}/{c}"], d[f"W|{a}/{e}/{c}"], d[f"R|{a}/{e}/{c}"]
                        rec = R_ >= TAU
                        ins = ~rec & (E5 < TAU)
                        est = ~rec & ~ins & (W_ < TAU)
                        ret = ~rec & ~ins & ~est
                        for nm, v in (("rec", rec), ("ins", ins), ("est", est), ("ret", ret), ("e40", (d[f"E40|{a}/{e}/{c}"] >= TAU) & (E5 < TAU))):
                            d[f"cls_{nm}|{a}/{e}/{c}"] = v.float()
        vmask = lambda a: (lambda d, e, c: d[f"valid|{a}/{e}/{c}"])
        for a in ("net", "dir"):
            row = []
            for nm in ("rec", "ins", "est", "ret", "e40"):
                r = [lin(d, [(1, f"cls_{nm}|{a}" + "/{env}/{cls}")], mask=vmask(a), raw=True)[0] for d in ds]
                row.append(f"{nm} {'/'.join(f'{x:.3f}' for x in r)}")
                SUM[f"B3/{sp}/{a}/{nm}"] = r
            say(f"  {a}: fractions of rank-2 probes (k_eff >= 1): " + "; ".join(row))
        for nm in ("rec", "est", "ret"):
            r = [lin(d, [(1, f"cls_{nm}|dir" + "/{env}/{cls}"), (-1, f"cls_{nm}|net" + "/{env}/{cls}")], mask=lambda d_, e, c: d_[f"valid|net/{e}/{c}"], raw=True) for d in ds]
            say(f"  dir - net fraction {nm}: " + " ; ".join(f3(x) for x in r))
            SUM[f"B3/{sp}/diff/{nm}"] = r
        for met in ("E5", "W", "R"):
            r = [lin(d, [(1, f"{met}|dir" + "/{env}/{cls}"), (-1, f"{met}|net" + "/{env}/{cls}")], mask=lambda d_, e, c: d_[f"valid|net/{e}/{c}"], raw=True) for d in ds]
            lv = [lin(d, [(1, f"{met}|net" + "/{env}/{cls}")], mask=vmask("net"), raw=True)[0] for d in ds]
            say(f"  mean s2 {met}: net {'/'.join(f'{x:.3f}' for x in lv)}; dir - net " + " ; ".join(f3(x) for x in r))
        tm = lambda d_, e, c: d_[f"tvalid|dir/{e}/{c}"]
        for k, txt in (("rho1", "weight on the already-dominant direction u1"), ("rho2", "weight on the undiscovered true direction v2")):
            for d in ds:
                for e in ENVS:
                    for c in CLS:
                        d[f"{k}_diff|dir/{e}/{c}"] = d[f"{k}_w|dir/{e}/{c}"] - d[f"{k}_n|dir/{e}/{c}"]
            r = [lin(d, [(1, f"{k}_diff|dir" + "/{env}/{cls}")], mask=tm, raw=True) for d in ds]
            lv = [lin(d, [(1, f"{k}_n|dir" + "/{env}/{cls}")], mask=tm, raw=True)[0] for d in ds]
            say(f"  {k} ({txt}): network estimate {'/'.join(f'{x:.3f}' for x in lv)}; writer - network estimate " + " ; ".join(f3(x) for x in r))
            SUM[f"B3/{sp}/{k}"] = r
        up = all_pos([(-x[0], -x[2], -x[1]) for x in SUM[f"B3/{sp}/rho1"]])
        down = all_pos(SUM[f"B3/{sp}/rho2"])
        say(f"  -> reinforces at the expense of discovery (rho1 up AND rho2 down on all seeds): {up and down} (rho1 up {up}, rho2 down {down})")


def main():
    say("PHASE 12 LW STAGES A-B (research/rsi_phase12_lwx2_plan.md). EXPLORATORY; the registered verdict is unchanged. Evaluation only.")
    need = [f"{X2.X2}/{sp}/facs_s{sd}.pt" for sp in ("b", "c1") for sd in SEEDS] + [f"{X.XR}/{sp}/s{sd}.pt" for sp in ("b", "c1") for sd in SEEDS]
    miss = [f for f in need if not os.path.exists(f)]
    say(f"COVERAGE (Stage A inputs): {len(need) - len(miss)} of {len(need)}" + (f"; MISSING {miss}" if miss else ""))
    allf = [os.path.join(dp, f) for dp, _, fs in os.walk(X2.X2) for f in fs if f.endswith(".pt")]
    say(f"  x2 outputs present: {len(allf)}; recorded CPU {sum(ld(f)['meta']['cpu_s'] for f in allf) / 3600:.2f} h")
    for fn in (stageA1, stageA2, stageA3, stageA4):
        try:
            fn()
        except Exception as ex:                                     # continue independent work if one analysis fails
            say(f"  !! {fn.__name__} failed: {ex!r}")
    B1, B2, B3 = conditions()
    if B1:
        stageB1()
    if B3:
        stageB3()
    if B2:
        say("\n  B2 triggered: see p12_lwx2_b2 (not run unless triggered)")
    open(f"{X2.X2}/report_x2.txt", "w").write("\n".join(OUT) + "\n")
    json.dump(SUM, open(f"{X2.X2}/summary_x2.json", "w"), indent=1, default=lambda o: list(o) if isinstance(o, tuple) else str(o))


if __name__ == "__main__":
    main()
