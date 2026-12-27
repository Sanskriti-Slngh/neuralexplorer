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


def arms_for(sel, sd):
    o = sel[str(sd)]
    return ["net", "dir@0", f"dir@{o['dir']}", "rw@0", f"rw@{o['rw']}", f"dir-ns@{o['dir']}", "wqp:0.5"]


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
        lines += [job("b", sd, a) for a in arms_for(sel, sd)]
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
            exp["b"] = exp["c1"] = arms_for(sel, sd)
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
def strata(d, ro, envs, mask=None):
    """{(env, cls): per-stream mean e(1-10) over the masked probes (NaN where none)}, schedules."""
    out, sch = {}, {}
    for e in envs:
        for c in CLS:
            v = d[f"{ro}/{e}/{c}"][..., 0]
            m = torch.ones_like(v, dtype=torch.bool) if mask is None else mask(d, e, c)
            out[(e, c)] = torch.where(m.any(1), (v * m).sum(1) / m.sum(1).clamp(min=1), torch.full((len(v),), float("nan")))
            sch[(e, c)] = d[f"sched/{e}/{c}"]
    return out, sch


def diff(a, b):
    return {k: a[k] - b[k] for k in a}


def boot_diffs(pairs, alpha=0.05):
    """pairs: list of (dA, dB) strata dicts with a shared schedule dict -> [(point, lo, hi)]."""
    ds = [diff(a, b) for a, b, _ in pairs]
    clean = []
    for d in ds:
        clean.append({k: v for k, v in d.items() if not torch.isnan(v).all()})
    keys = set.intersection(*[set(c) for c in clean])
    ds = [{k: c[k] for k in sorted(keys)} for c in clean]
    sch = {k: pairs[0][2][k] for k in sorted(keys)}
    pts, bs = SR.boot(ds, sch)
    return [(p, *SR.ci(b, alpha)) for p, b in zip(pts, bs)]


def f3(t):
    return f"{t[0]:+.4f} [{t[1]:+.4f}, {t[2]:+.4f}]"


def kmask(lo, hi):
    return lambda d, e, c: (d[f"keff/{e}/{c}"] >= lo) & (d[f"keff/{e}/{c}"] <= hi)


def pmask(early):
    idx = torch.tensor(L.PROBES)
    return lambda d, e, c: ((idx <= 12) if early else (idx > 12)).expand_as(d[f"keff/{e}/{c}"])


def rmask(r):
    return lambda d, e, c: (d[f"r/{e}/{c}"] == r)[:, None].expand_as(d[f"keff/{e}/{c}"])


def contrast(sp, sd, A, B, ro=RSTAR, envs=ENVS, mask=None, alpha=0.05):
    a, sch = strata(ld(sp, sd, A), ro, envs, mask)
    b, _ = strata(ld(sp, sd, B), ro, envs, mask)
    return boot_diffs([(a, b, sch)], alpha)[0]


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
        w, sch = strata(ld(sp, sd, "wqp:0.5"), RSTAR, CHG, kmask(8, 99))
        n_, _ = strata(ld(sp, sd, "net"), RSTAR, CHG, kmask(8, 99))
        w2, _ = strata(ld(sp, sd, "wqp:0.5"), RSTAR, CHG, kmask(0, 2))
        n2, _ = strata(ld(sp, sd, "net"), RSTAR, CHG, kmask(0, 2))
        hi_d, lo_d = diff(w, n_), diff(w2, n2)
        keys = [k for k in hi_d if not torch.isnan(hi_d[k]).all() and not torch.isnan(lo_d[k]).all()]
        dd = {k: hi_d[k] - lo_d[k] for k in keys}
        pts, bs = SR.boot([dd], {k: sch[k] for k in keys})
        gap.append((pts[0], *SR.ci(bs[0])))
    h5b = all(x[1] > 0 for x in low) and all(x[2] < 0 for x in gap)
    say(f"    H5b k<=2 (> 0 expected): {' ; '.join(f3(x) for x in low)}; (k>=8) - (k<=2) (< 0 expected): {' ; '.join(f3(x) for x in gap)}"
        f"  -> {'holds' if h5b else 'does not hold'}")
    D["H5a"], D["H5b"], D["H5_bins"], D["H5_gap"] = h5a, h5b, bins, gap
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
