"""Phase 12 learned geometry writer: selection, job lists, freeze and report (pre-registration research/rsi_phase12_lw_plan.md).
Written and committed before any split-b or c1 writer result exists.

Usage (.venv/bin/python p12_lw_analyse.py CMD):
  plan_sel   job list for checkpoint selection on split a                    -> p12_lw_jobs2.txt
  select     choose the checkpoint per (seed, kind) on split a              -> results/rsi/p12/lw/selected.json, p12_lw_jobs3.txt (b, dec)
  freeze     record selected steps, checkpoint SHA-256 and the code commit  -> results/rsi/p12/lw/frozen.json, p12_lw_jobs4.txt (c1)
  verify     coverage of every expected output
  report     -> results/rsi/p12/lw/report.txt, decisions.json
"""
import json
import math
import os
import subprocess
import sys

import torch

import p12_lw as L
import p12_s0_report as SR

RL, ENVS, CLS, SEEDS, RSTAR = L.RL, L.ENVS, L.CLS, L.SEEDS, L.RSTAR
KINDS = ("dir", "rw")
STEPS = list(range(0, 2001, 250))
CHG = tuple(e for e in ENVS if e != "stationary")
KBINS = {"k=0": (0, 0), "k=1-2": (1, 2), "k=3-7": (3, 7), "k>=8": (8, 99)}
OUT = []


def say(*a):
    s = " ".join(str(x) for x in a)
    print(s, flush=True)
    OUT.append(s)


def job(split, seed, arm):
    return f"../p12/lw/{split}/s{seed}/{arm.replace(':', '_').replace('@', '_')}.pt | p12_lw.py eval {seed} {split} {arm}"


def plan_sel():
    lines = ["# Phase 12 LW wave 2: checkpoint selection on split a (net + every checkpoint of both writers)"]
    for sd in SEEDS:
        lines.append(job("a", sd, "net"))
        for k in KINDS:
            for st in STEPS:
                lines.append(job("a", sd, f"{k}@{st}") + f" | after=../p12/lw/train/{k}_{sd}/done.json")
    open(os.path.join(os.path.dirname(__file__), "p12_lw_jobs2.txt"), "w").write("\n".join(lines) + "\n")
    print(len(lines) - 1, "jobs -> p12_lw_jobs2.txt")


_C = {}


def ld(split, seed, arm):
    f = L.fname_eval(split, seed, arm)
    if f not in _C:
        _C[f] = torch.load(f, weights_only=True)
    return _C[f]


def score(d, ro=RSTAR, envs=ENVS):
    """Mean e(1-10) over environments and classes (stream means over all probes)."""
    return torch.stack([d[f"{ro}/{e}/{c}"][..., 0].mean() for e in envs for c in CLS]).mean().item()


def arms_for(sel, sd, split=None):
    """Arms per seed, deduplicated (review item 2: a step-0 selection must not duplicate dir@0 / rw@0). Split b also gets the
    evaluation-only directional ablation (review item 6)."""
    o = sel[str(sd)]
    arms = ["net", "dir@0", f"dir@{o['dir']}", "rw@0", f"rw@{o['rw']}", f"dir-ns@{o['dir']}", "wqp:0.5"]
    if split == "b":
        arms.append(f"dirdiag@{o['dir']}")
    return list(dict.fromkeys(arms))


def select():
    sel = {}
    say("CHECKPOINT SELECTION on split a (R*, e(1-10), seven environments, all probes)")
    for sd in SEEDS:
        net = score(ld("a", sd, "net"))
        sel[str(sd)] = {"net_a": net}
        for k in KINDS:
            sc = {st: score(ld("a", sd, f"{k}@{st}")) for st in STEPS}
            best = min(sc, key=sc.get)
            sel[str(sd)][k] = best
            sel[str(sd)][f"{k}_scores"] = sc
            say(f"  seed {sd} {k}: net {net:.4f}; " + " ".join(f"{st}:{v:.4f}" for st, v in sc.items()) + f"  -> step {best}")
    json.dump(sel, open(f"{RL}/selected.json", "w"), indent=1)
    lines = ["# Phase 12 LW wave 3: split-a extras for the analysis dry run; estimation split b (all arms); section-6 decomposition (b, c0)"]
    for sd in SEEDS:
        lines += [job("a", sd, a) for a in arms_for(sel, sd) if not os.path.exists(L.fname_eval("a", sd, a))]
    for sd in SEEDS:
        lines += [job("b", sd, a) for a in arms_for(sel, sd, "b")]
    lines += ["../p12/lw/b/dec.pt | p12_lw.py dec b", "../p12/lw/c0/dec.pt | p12_lw.py dec c0"]
    open(os.path.join(os.path.dirname(__file__), "p12_lw_jobs3.txt"), "w").write("\n".join(lines) + "\n")
    say(len(lines) - 1, "jobs -> p12_lw_jobs3.txt")


def freeze():
    sel = json.load(open(f"{RL}/selected.json"))
    fz = {"selected": {sd: {k: sel[sd][k] for k in KINDS} for sd in sel}, "sha256": {},
          "code_commit": subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip(),
          "note": "checkpoints and design frozen before the confirmation worlds p12-conf-s1 are generated"}
    for sd in SEEDS:
        for k in KINDS:
            for st in sorted({0, sel[str(sd)][k]}):
                p = f"{L.tdir(sd, k)}/step_{st:06d}.pt"
                fz["sha256"][p.split("/lw/")[1]] = L.sha(p)
    json.dump(fz, open(f"{RL}/frozen.json", "w"), indent=1)
    lines = ["# Phase 12 LW wave 4: CONFIRMATION split c1 = p12-conf-s1 (generated only now; checkpoints frozen in frozen.json)"]
    for sd in SEEDS:
        lines += [job("c1", sd, a) for a in arms_for(sel, sd)]
    open(os.path.join(os.path.dirname(__file__), "p12_lw_jobs4.txt"), "w").write("\n".join(lines) + "\n")
    print("frozen.json written;", len(lines) - 1, "jobs -> p12_lw_jobs4.txt")


def verify(splits=("a", "b", "c1")):
    sel = json.load(open(f"{RL}/selected.json")) if os.path.exists(f"{RL}/selected.json") else None
    miss, n = [], 0
    for sd in SEEDS:
        for k in KINDS:
            n += 1
            if not os.path.exists(f"{L.tdir(sd, k)}/done.json"):
                miss.append(f"train {k} {sd}")
        exp = {"a": ["net"] + [f"{k}@{st}" for k in KINDS for st in STEPS]}
        if sel:
            exp["b"], exp["c1"] = arms_for(sel, sd, "b"), arms_for(sel, sd)
            exp["a"] = sorted(set(exp["a"]) | set(arms_for(sel, sd)))
        for sp in splits:
            for a in exp.get(sp, []):
                n += 1
                if not os.path.exists(L.fname_eval(sp, sd, a)):
                    miss.append(f"{sp} s{sd} {a}")
    for sp in ("b", "c0"):
        n += 1
        if not os.path.exists(f"{RL}/{sp}/dec.pt"):
            miss.append(f"dec {sp}")
    say(f"COVERAGE: {n - len(miss)} of {n} expected outputs present" + ("" if not miss else f"; MISSING: {miss}"))
    return miss


# ------------------------------------------------------------------------------------------------ statistics
# Review item 4: with masks, streams and schedules carry different numbers of scored probes. The estimand is the probe-weighted mean
# within each (environment, class) stratum (sum of scored probe values / number of scored probes), averaged with equal weight over
# strata; every bootstrap resample (schedules resampled within strata) computes the same ratio, so the point estimate and the bootstrap
# target the same quantity. Without a mask every stream has 18 probes and every schedule 4 streams, so this equals the registered
# stream-mean / schedule-mean estimator exactly (same point, same resamples): the primary is unchanged.
def strata(d, ro, envs, mask=None, idx=0):
    """-> per-stream sums and counts of the masked probes' errors ({(env, cls): [N]}), schedules. idx 0 = e(1-10), 1 = e(1-3)."""
    sums, cnts, sch = {}, {}, {}
    for e in envs:
        for c in CLS:
            v = d[f"{ro}/{e}/{c}"][..., idx]
            m = torch.ones_like(v, dtype=torch.bool) if mask is None else mask(d, e, c)
            sums[(e, c)], cnts[(e, c)] = (v * m).sum(1), m.sum(1).float()
            sch[(e, c)] = d[f"sched/{e}/{c}"]
    return sums, cnts, sch


def boot_ratio(terms, sch, alpha=0.05, B=2000, seed=0):
    """terms: [(sign, sums, cnts)] -> (point, lo, hi) of mean over strata of sum_i sign_i * (sum_i / count_i)."""
    keys = [k for k in sch if all(t[2][k].sum() > 0 for t in terms)]
    g = torch.Generator().manual_seed(seed)
    pts, bs = [], torch.zeros(len(keys), B)
    for ki, k in enumerate(keys):
        sc = sch[k]
        ids = sc.unique()
        Ss = [torch.stack([t[1][k][sc == u].sum() for u in ids]) for t in terms]
        Cs = [torch.stack([t[2][k][sc == u].sum() for u in ids]) for t in terms]
        pts.append(sum(t[0] * (S_.sum() / C_.sum()) for t, S_, C_ in zip(terms, Ss, Cs)).item())
        pick = torch.randint(len(ids), (B, len(ids)), generator=g)
        bs[ki] = sum(t[0] * (S_[pick].sum(1) / C_[pick].sum(1)) for t, S_, C_ in zip(terms, Ss, Cs))
    bt = torch.nanmean(bs, 0)
    return (sum(pts) / len(pts), *SR.ci(bt, alpha))


def f3(t):
    return f"{t[0]:+.4f} [{t[1]:+.4f}, {t[2]:+.4f}]"


def kmask(lo, hi):
    return lambda d, e, c: (d[f"keff/{e}/{c}"] >= lo) & (d[f"keff/{e}/{c}"] <= hi)


def smask(lo, hi, returning):
    """Review item 3: probes after at least one change, in a new (returning=False) or returning world, lo <= tasks since change <= hi."""
    return lambda d, e, c: (d[f"afterchg/{e}/{c}"] & (d[f"ret/{e}/{c}"] == returning) & (d[f"since/{e}/{c}"] >= lo)
                            & (d[f"since/{e}/{c}"] <= hi))


def pmask(early):
    idx = torch.tensor(L.PROBES)
    return lambda d, e, c: ((idx <= 12) if early else (idx > 12)).expand_as(d[f"keff/{e}/{c}"])


def rmask(r):
    return lambda d, e, c: (d[f"r/{e}/{c}"] == r)[:, None].expand_as(d[f"keff/{e}/{c}"])


def contrast(sp, sd, A, B, ro=RSTAR, envs=ENVS, mask=None, alpha=0.05, idx=0):
    sa, ca, sch = strata(ld(sp, sd, A), ro, envs, mask, idx)
    sb, cb, _ = strata(ld(sp, sd, B), ro, envs, mask, idx)
    return boot_ratio([(1, sa, ca), (-1, sb, cb)], sch, alpha)


# ------------------------------------------------------------------------------------------------ report
def report_split(sp, sel, dec):
    conf = sp == "c1"
    say(f"\n######## {'CONFIRMATION (PRIMARY)' if conf else 'ESTIMATION'} split {sp}: arms with identical readouts (R* primary, native secondary)")
    rows = {}
    for sd in SEEDS:
        o = sel[str(sd)]
        arms = arms_for(sel, sd)
        rows[sd] = {a: (score(ld(sp, sd, a)), score(ld(sp, sd, a), "native")) for a in arms}
        say(f"  seed {sd} (dir step {o['dir']}, rw step {o['rw']}): " + "; ".join(f"{a} {v[0]:.4f}/{v[1]:.4f}" for a, v in rows[sd].items()))
    D = {}
    lab = lambda sd, k: f"{k}@{sel[str(sd)][k]}"
    prim = [contrast(sp, sd, lab(sd, "dir"), "net") for sd in SEEDS]
    met = all(p[0] <= -0.010 and p[2] < 0 for p in prim)
    say(f"  PRIMARY dir@sel - net (R*, 95% CI): " + " ; ".join(f3(p) for p in prim))
    say(f"    -> primary {'MET' if met else 'NOT MET'} (needs <= -0.010 with the CI below 0 on all three seeds)" + ("" if conf else "  [estimation split: not a decision]"))
    D["primary"], D["primary_met"] = prim, met
    a4 = 0.05 / 4
    secs = {"S1 dir@sel - rw@sel": lambda sd: contrast(sp, sd, lab(sd, "dir"), lab(sd, "rw"), alpha=a4),
            "S2 dir@sel - dir@0 (untrained)": lambda sd: contrast(sp, sd, lab(sd, "dir"), "dir@0", alpha=a4),
            "S3 rw@sel - net": lambda sd: contrast(sp, sd, lab(sd, "rw"), "net", alpha=a4),
            "S4 dir@sel - net (native readout)": lambda sd: contrast(sp, sd, lab(sd, "dir"), "net", ro="native", alpha=a4)}
    for nm, fn in secs.items():
        r = [fn(sd) for sd in SEEDS]
        say(f"  {nm:36s} (adjusted CI): " + " ; ".join(f3(x) for x in r))
        D[nm] = r
    for nm, (A, B) in {"untrained dir@0 - net": ("dir@0", "net"), "untrained rw@0 - net": ("rw@0", "net"),
                       "isolation dir-ns@sel - net": ("dir-ns", "net"), "wqp:0.5 - net": ("wqp:0.5", "net")}.items():
        r = [contrast(sp, sd, A if "@" in A or A == "wqp:0.5" else f"{A}@{sel[str(sd)]['dir']}", B) for sd in SEEDS]
        say(f"  {nm:36s} (95% CI): " + " ; ".join(f3(x) for x in r))
        D[nm] = r
    say("  per environment, dir@sel - net (R*):")
    for e in ENVS:
        r = [contrast(sp, sd, lab(sd, "dir"), "net", envs=(e,)) for sd in SEEDS]
        r2 = [contrast(sp, sd, lab(sd, "rw"), "net", envs=(e,)) for sd in SEEDS]
        say(f"    {e:11s} dir {' ; '.join(f3(x) for x in r)}   | rw {' ; '.join(f3(x) for x in r2)}")
        D[f"env/{e}"], D[f"env_rw/{e}"] = r, r2
    say("  early adaptation, six changing environments, dir@sel - net by k_eff (tasks already written in the current world):")
    for b, (lo, hi) in KBINS.items():
        r = [contrast(sp, sd, lab(sd, "dir"), "net", envs=CHG, mask=kmask(lo, hi)) for sd in SEEDS]
        say(f"    {b:6s} {' ; '.join(f3(x) for x in r)}")
        D[f"kbin/{b}"] = r
    for early in (True, False):
        r = [contrast(sp, sd, lab(sd, "dir"), "net", envs=("stationary",), mask=pmask(early)) for sd in SEEDS]
        say(f"  stationary, {'early probes (p <= 12)' if early else 'later probes (p > 12)'}: {' ; '.join(f3(x) for x in r)}")
        D[f"stat_early/{early}"] = r
    for rk in (1, 2):
        r = [contrast(sp, sd, lab(sd, "dir"), "net", mask=rmask(rk)) for sd in SEEDS]
        say(f"  rank-{rk} worlds, dir@sel - net: {' ; '.join(f3(x) for x in r)}")
        D[f"rank/{rk}"] = r
    # section 5: wqp:0.5 tradeoff
    say("  SECTION 5 (wqp:0.5 - net, R*):")
    h5a = [contrast(sp, sd, "wqp:0.5", "net", envs=("stationary",)) for sd in SEEDS]
    say(f"    H5a stationary: {' ; '.join(f3(x) for x in h5a)}  -> {'holds' if all(x[2] < 0 for x in h5a) else 'does not hold'}")
    low = [contrast(sp, sd, "wqp:0.5", "net", envs=CHG, mask=kmask(0, 2)) for sd in SEEDS]
    bins = {b: [contrast(sp, sd, "wqp:0.5", "net", envs=CHG, mask=kmask(lo, hi)) for sd in SEEDS] for b, (lo, hi) in KBINS.items()}
    for b, r in bins.items():
        say(f"    changing, {b:6s}: {' ; '.join(f3(x) for x in r)}")
    gap = []
    for sd in SEEDS:
        W_, N_ = ld(sp, sd, "wqp:0.5"), ld(sp, sd, "net")
        wh, ch_, sch = strata(W_, RSTAR, CHG, kmask(8, 99))
        nh, _, _ = strata(N_, RSTAR, CHG, kmask(8, 99))
        wl, cl_, _ = strata(W_, RSTAR, CHG, kmask(0, 2))
        nl, _, _ = strata(N_, RSTAR, CHG, kmask(0, 2))
        gap.append(boot_ratio([(1, wh, ch_), (-1, nh, ch_), (-1, wl, cl_), (1, nl, cl_)], sch))
    h5b = all(x[1] > 0 for x in low) and all(x[2] < 0 for x in gap)
    say(f"    H5b k<=2 (> 0 expected): {' ; '.join(f3(x) for x in low)}; (k>=8) - (k<=2) (< 0 expected): {' ; '.join(f3(x) for x in gap)}"
        f"  -> {'holds' if h5b else 'does not hold'}")
    D["H5a"], D["H5b"], D["H5_bins"], D["H5_gap"] = h5a, h5b, bins, gap
    # ---------------------------------------------------------------- review additions (not part of the registered verdict)
    say(f"  ADDITIONAL ANALYSES on {sp} (review 2026-12-26; reported separately; the registered verdict above is unchanged)")
    for sd in SEEDS:
        for k in KINDS:
            if sel[str(sd)][k] == 0:
                say(f"    note: seed {sd} selected {k} step 0 (the untrained writer); {k}@sel and {k}@0 are one evaluation")
    A = {}
    A["primary_e13"] = [contrast(sp, sd, lab(sd, "dir"), "net", idx=1) for sd in SEEDS]
    say(f"    e(1-3) dir@sel - net (R*, 95% CI): " + " ; ".join(f3(x) for x in A["primary_e13"]))
    for nm, (X, Y_) in {"S1 dir@sel - rw@sel": ("dir", "rw"), "S2 dir@sel - dir@0": ("dir", "dir@0"), "S3 rw@sel - net": ("rw", "net")}.items():
        r = [contrast(sp, sd, lab(sd, X), Y_ if "@" in Y_ or Y_ == "net" else lab(sd, Y_), alpha=a4, idx=1) for sd in SEEDS]
        say(f"    e(1-3) {nm:24s} (adjusted CI): " + " ; ".join(f3(x) for x in r))
        A[f"e13/{nm}"] = r
    say("    e(1-3) per environment, dir@sel - net:")
    for e in ENVS:
        r = [contrast(sp, sd, lab(sd, "dir"), "net", envs=(e,), idx=1) for sd in SEEDS]
        say(f"      {e:11s} {' ; '.join(f3(x) for x in r)}")
        A[f"e13/env/{e}"] = r
    REC = ("abrupt", "recurring", "svs", "svs-rec", "rec3")
    say("    recovery by tasks since the latest change (probes after a change; abrupt, recurring, svs, svs-rec, rec3), e(1-10) | e(1-3):")
    for returning in (False, True):
        for b, (lo, hi) in KBINS.items():
            m_ = smask(lo, hi, returning)
            for X in ("dir", "rw"):
                r = [contrast(sp, sd, lab(sd, X), "net", envs=REC, mask=m_) for sd in SEEDS]
                r3 = [contrast(sp, sd, lab(sd, X), "net", envs=REC, mask=m_, idx=1) for sd in SEEDS]
                say(f"      {'returning' if returning else 'new':9s} {b.replace('k', 'since'):10s} {X}@sel - net: {' ; '.join(f3(x) for x in r)} | "
                    f"{' ; '.join(f3(x) for x in r3)}")
                A[f"rec/{'ret' if returning else 'new'}/{b}/{X}"] = (r, r3)
    if sp == "b":
        say("    directional ablation (evaluation only): trained dir writer with off-diagonal components in the original write's eigenbasis removed")
        for nm, (X, Y_) in {"dirdiag - net": ("dirdiag", "net"), "dir - dirdiag (benefit of direction changes)": ("dir", "dirdiag")}.items():
            lab2 = lambda sd, k: f"{k}@{sel[str(sd)]['dir']}" if k in ("dir", "dirdiag") else k
            r = [contrast(sp, sd, lab2(sd, X), lab2(sd, Y_)) for sd in SEEDS]
            r3 = [contrast(sp, sd, lab2(sd, X), lab2(sd, Y_), idx=1) for sd in SEEDS]
            say(f"      {nm:46s} e(1-10) {' ; '.join(f3(x) for x in r)} | e(1-3) {' ; '.join(f3(x) for x in r3)}")
            A[f"ablation/{nm}"] = (r, r3)
    D["additional"] = A
    dec[f"split/{sp}"] = D
    return D


def report_dec(sp, dec):
    d = torch.load(f"{RL}/{sp}/dec.pt", weights_only=True)
    say(f"\n######## SECTION 6: CORRECTED DECOMPOSITION on {sp} (k_eff >= 1; tau {L.DEC_TAU}; fixed readouts {L.DEC_RO})")
    say("  O = P X P (injects the true subspace), M = missing current directions filled, W = retained eigenvalues equalised; OMW = P.")
    out = {}
    W_ = {0: 1 / 3, 1: 1 / 6, 2: 1 / 3}
    geoms = ["net0", "net1", "net2", "I", "rand4", "rand2"]
    for ro in L.DEC_RO:
        for rk in (1, 2):
            for pool, envs in (("six changing", CHG), ("stationary", ("stationary",)), ("all seven", ENVS)):
                say(f"  [{ro}, rank-{rk} worlds, {pool}]")
                for gname in geoms:
                    def m(e, c):
                        return (d[f"keff/{e}/{c}"] >= 1) & (d[f"r/{e}/{c}"] == rk)[:, None]
                    v = {}
                    for c in L.E.DEC_CELLS:
                        vals = [d[f"{gname}|{c}|{ro}/{e}/{c2}"][m(e, c2)] for e in envs for c2 in CLS]
                        v[c] = torch.cat(vals).mean().item()
                    off = torch.cat([d[f"off|{gname}/{e}/{c2}"][m(e, c2)] for e in envs for c2 in CLS]).mean().item()
                    tot = v[""] - v["OMW"]
                    sh = {}
                    for i in "OMW":
                        acc = 0.0
                        for c in L.E.DEC_CELLS:
                            if i in c:
                                continue
                            ci = "".join(x for x in "OMW" if x in c + i)
                            acc += W_[len(c)] * (v[c] - v[ci])
                        sh[i] = acc
                    share = {i: (sh[i] / tot if abs(tot) > 1e-9 else float("nan")) for i in "OMW"}
                    say(f"    {gname:6s} X {v['']:.4f} -> P {v['OMW']:.4f} (gap {tot:+.4f}); O alone {v['O']:.4f}; shares O {share['O']:+.0%} "
                        f"M {share['M']:+.0%} W {share['W']:+.0%}; off-subspace mass {off:.3f} (isotropic {1 - rk / 4:.3f})")
                    out[f"{ro}/r{rk}/{pool}/{gname}"] = dict(cells=v, shapley=sh, share=share, off=off)
                ni = [out[f"{ro}/r{rk}/{pool}/net{s}"] for s in SEEDS]
                I_ = out[f"{ro}/r{rk}/{pool}/I"]
                cl = [(I_["cells"][""] - n["cells"][""]) / (I_["cells"][""] - I_["cells"]["OMW"]) if abs(I_["cells"][""] - I_["cells"]["OMW"]) > 1e-9
                      else float("nan") for n in ni]
                say(f"    network closes " + " / ".join(f"{x:+.0%}" for x in cl) + " of the identity -> P gap")
                out[f"{ro}/r{rk}/{pool}/closes"] = cl
    pr_ = []
    for rk in (1, 2):
        for pool in ("six changing", "stationary"):
            s_I = out[f"{RSTAR}/r{rk}/{pool}/I"]["share"]["O"]
            s_R = out[f"{RSTAR}/r{rk}/{pool}/rand4"]["share"]["O"]
            s_N = [out[f"{RSTAR}/r{rk}/{pool}/net{s}"]["share"]["O"] for s in SEEDS]
            within = all(abs(x - s_I) <= 0.10 and abs(x - s_R) <= 0.10 for x in s_N)
            say(f"  rank-{rk} {pool}: O share network " + "/".join(f"{x:.0%}" for x in s_N) + f", identity {s_I:.0%}, random {s_R:.0%}"
                f" -> {'network not distinguished from no geometry by the O share' if within else 'O share differs from the controls by > 10 points'}")
            pr_.append(dict(rank=rk, pool=pool, within=within, I=s_I, R=s_R, N=s_N))
    out["readings"] = pr_
    dec[f"section6/{sp}"] = out


def report():
    sel = json.load(open(f"{RL}/selected.json"))
    dec = {"selected": sel}
    say("PHASE 12 LEARNED GEOMETRY WRITER REPORT (pre-registration research/rsi_phase12_lw_plan.md). Earlier results unchanged.")
    miss = verify()
    say(f"  selected checkpoints (split a): " + "; ".join(f"seed {sd}: dir {sel[str(sd)]['dir']}, rw {sel[str(sd)]['rw']}" for sd in SEEDS))
    cpu = 0.0
    for sd in SEEDS:
        for k in KINDS:
            f = f"{L.tdir(sd, k)}/done.json"
            if os.path.exists(f):
                cpu += json.load(open(f))["cpu_s"]
    for root, _, files in os.walk(RL):
        for fn in files:
            if fn.endswith(".pt") and "/train/" not in root:
                cpu += torch.load(os.path.join(root, fn), weights_only=True)["meta"].get("cpu_s", 0.0)
    say(f"  recorded CPU of present outputs: {cpu / 3600:.2f} h")
    dec["cpu_h"] = cpu / 3600
    for sp in ("b", "c1"):
        if all(os.path.exists(L.fname_eval(sp, sd, a)) for sd in SEEDS for a in arms_for(sel, sd)):
            report_split(sp, sel, dec)
        else:
            say(f"\n(split {sp}: outputs not all present; skipped)")
    for sp in ("b", "c0"):
        if os.path.exists(f"{RL}/{sp}/dec.pt"):
            report_dec(sp, dec)
    open(f"{RL}/report.txt", "w").write("\n".join(OUT) + "\n")
    json.dump(dec, open(f"{RL}/decisions.json", "w"), indent=1, default=float)


def dryrun():
    """Runs the full split report on the selection split a (no b or c1 result is read)."""
    sel = json.load(open(f"{RL}/selected.json"))
    report_split("a", sel, {})
    print("DRY RUN OK")


if __name__ == "__main__":
    {"plan_sel": plan_sel, "select": select, "freeze": freeze, "verify": verify, "report": report, "dryrun": dryrun}[sys.argv[1]]()
