"""Phase 6 pilot report: applies the rules of research/rsi_phase6_plan.md (fixed before training) unchanged.
Usage: .venv/bin/python p6_report.py  -> results/rsi/p6/report.txt, report.json

Primary cell: announced, n_t = 0, early error (n = 1-3) / D. All differences are paired per stream; 95% intervals from 1,000 bootstrap
resamples of streams (the 4-class mean resamples the same stream indices in every class).
"""
import json
import os

import torch

import p6_tasks as W

R6 = os.path.normpath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "../../results/rsi/p6"))
ARMS = ("L6", "fixL6", "omL6", "L5")
CLS = W.HELD
NB = 1000
early = lambda e: e[:, 1:4].mean(1)
at = lambda e, n: e[:, n]
L = []


def say(*a):
    L.append(" ".join(str(x) for x in a))


def load(p):
    return torch.load(p, weights_only=False) if os.path.exists(p) else None


def boot(d, g):
    """d [C, N] per class (or [N]) -> mean, lo, hi of the class mean."""
    d = d if d.dim() == 2 else d[None]
    idx = torch.randint(d.shape[1], (NB, d.shape[1]), generator=g)
    bs = d[:, idx].mean(2).mean(0)
    return d.mean().item(), bs.quantile(0.025).item(), bs.quantile(0.975).item()


def boot_ratio(num, den, g):
    idx = torch.randint(num.shape[1], (NB, num.shape[1]), generator=g)
    bs = num[:, idx].mean(2).mean(0) / den[:, idx].mean(2).mean(0)
    return (num.mean() / den.mean()).item(), bs.quantile(0.025).item(), bs.quantile(0.975).item()


def f3(t):
    return f"{t[0]:+.3f} [{t[1]:+.3f}, {t[2]:+.3f}]"


def E(res, ann, cond, n_t, metric=early, cls=CLS):
    return torch.stack([metric(res[f"cross:{c}/{ann}/{cond}/n{n_t}"]) for c in cls])   # [C, N]


def main():
    g = torch.Generator().manual_seed(6)
    R = {a: load(f"{R6}/cross/{a}.pt") for a in ARMS}
    ref = load(f"{R6}/refs.pt")
    out = {}
    say("PHASE 6 PILOT (seed 0, single seed: exploratory). Rules: research/rsi_phase6_plan.md, fixed before training.")
    say("Primary cell: announced, n_t = 0, early error (n = 1-3) / D. Negative transfer differences = experience helps.\n")
    say("== early error by condition (primary cell), 4-class mean, and per class")
    for a, r in R.items():
        if r is None:
            say(f"   {a:6s} missing")
            continue
        row = {c: E(r, "announced", c, 0).mean().item() for c in ("P0", "same12", "same48", "diff48")}
        say(f"   {a:6s} " + " ".join(f"{k} {v:.3f}" for k, v in row.items()) + " | per class same48-P0: "
            + " ".join(f"{c} {(E(r, 'announced', 'same48', 0, cls=[c]) - E(r, 'announced', 'P0', 0, cls=[c])).mean():+.3f}" for c in CLS))
    if ref is not None:
        fr = torch.stack([early(ref[f"{c}/fresh"]) for c in CLS])
        orc = torch.stack([early(ref[f"{c}/oracle"]) for c in CLS])
        ag = torch.stack([early(ref[f"{c}/agop/same/P48/n0"]) for c in CLS])
        agd = torch.stack([early(ref[f"{c}/agop/diff/P48/n0"]) for c in CLS])
        say(f"   refs   fresh GP {fr.mean():.3f} | oracle GP {orc.mean():.3f} | AGOP same48 {ag.mean():.3f} diff48 {agd.mean():.3f} | per class "
            + " ".join(f"{c} {fr[i].mean():.3f}/{orc[i].mean():.3f}/{ag[i].mean():.3f}" for i, c in enumerate(CLS)))

    say("\n== S1 positive transfer: same48 - P0 <= -0.02 with upper < 0 on >= 3 of 4 held-out classes")
    for a, r in R.items():
        if r is None:
            continue
        rows, npass = [], 0
        for c in CLS:
            d = E(r, "announced", "same48", 0, cls=[c]) - E(r, "announced", "P0", 0, cls=[c])
            t = boot(d, g)
            ok = t[0] <= -0.02 and t[2] < 0
            npass += ok
            rows.append(f"{c} {f3(t)}{' *' if ok else ''}")
        d4 = boot(E(r, "announced", "same48", 0) - E(r, "announced", "P0", 0), g)
        s1 = npass >= 3
        out[f"{a}/S1"] = dict(pass_=s1, classes=npass, mean=d4)
        say(f"   {a:6s} {'PASS' if s1 else 'fail'} ({npass}/4) | 4-class {f3(d4)} | " + " | ".join(rows))

    say("\n== S2 world inference (only for S1 passes): diff48 - same48 >= 0.5 (P0 - same48), lower bound of diff48 - same48 > 0")
    for a, r in R.items():
        if r is None:
            continue
        dd = E(r, "announced", "diff48", 0) - E(r, "announced", "same48", 0)
        gain = E(r, "announced", "P0", 0) - E(r, "announced", "same48", 0)
        t = boot(dd, g)
        ok = t[0] >= 0.5 * gain.mean().item() and t[1] > 0
        assessed = out.get(f"{a}/S1", {}).get("pass_", False)
        out[f"{a}/S2"] = dict(pass_=ok and assessed, assessed=assessed, diff_minus_same=t, gain=gain.mean().item())
        say(f"   {a:6s} diff48 - same48 {f3(t)} vs 0.5 x gain {0.5 * gain.mean():+.3f} -> {'PASS' if ok else 'fail'}"
            + ("" if assessed else " (not assessed: S1 failed; shown for information)"))

    say("\n== S3 writable representations: delta(L6) - delta(fixL6) <= -0.02, interval excluding 0 (4-class mean)")
    if R["L6"] is not None and R["fixL6"] is not None:
        dl = E(R["L6"], "announced", "same48", 0) - E(R["L6"], "announced", "P0", 0)
        df = E(R["fixL6"], "announced", "same48", 0) - E(R["fixL6"], "announced", "P0", 0)
        t = boot(dl - df, g)
        ok = t[0] <= -0.02 and t[2] < 0
        out["S3"] = dict(pass_=ok, diff=t)
        say(f"   {f3(t)} -> {'PASS' if ok else 'fail'}")
        t2 = boot(E(R["L6"], "announced", "same48", 0) - E(R["fixL6"], "announced", "same48", 0), g)
        say(f"   (absolute, same48 L6 - fixL6: {f3(t2)})")

    if ref is not None:
        say("\n== B1 against conventional online subspace learning (AGOP): g - g_c >= 0.02, interval excluding 0; fractions of the oracle ceiling")
        fr = torch.stack([early(ref[f"{c}/fresh"]) for c in CLS])
        orc = torch.stack([early(ref[f"{c}/oracle"]) for c in CLS])
        ag = torch.stack([early(ref[f"{c}/agop/same/P48/n0"]) for c in CLS])
        gc, ceil = fr - ag, fr - orc
        say(f"   conventional g_c {f3(boot(gc, g))} | ceiling c {f3(boot(ceil, g))} | g_c / c {gc.mean() / ceil.mean():.2f} | per class g_c/c "
            + " ".join(f"{c} {gc[i].mean() / ceil[i].mean():.2f}" for i, c in enumerate(CLS)))
        for a, r in R.items():
            if r is None:
                continue
            gm = E(r, "announced", "P0", 0) - E(r, "announced", "same48", 0)
            t = boot(gm - gc, g)
            ok = t[0] >= 0.02 and t[1] > 0
            ab = boot(E(r, "announced", "same48", 0) - ag, g)
            out[f"{a}/B1"] = dict(pass_=ok, g_minus_gc=t, g_over_c=(gm.mean() / ceil.mean()).item(), abs_vs_agop=ab)
            say(f"   {a:6s} g {gm.mean():+.3f} | g / c {gm.mean() / ceil.mean():+.2f} | g - g_c {f3(t)} -> {'PASS' if ok else 'fail'} | "
                f"absolute e(same48) - e_AGOP(same48) {f3(ab)}")

    say("\n== A1 adapter subspace capture (announced): same - diff >= 0.10 and diffU2 - diff >= 0.10, intervals excluding 0; chance ~0.375")
    for a in ("L6", "omL6", "fixL6", "L5"):
        r = R[a]
        if r is None:
            continue
        cap = {n: torch.stack([r[f"cap:{c}/announced/{n}"] for c in CLS]) for n in ("same", "diff", "diffU2")}
        nrm = torch.stack([r[f"dWnorm:{c}/announced/same"] for c in CLS])
        t1, t2 = boot(cap["same"] - cap["diff"], g), boot(cap["diffU2"] - cap["diff"], g)
        ok = t1[0] >= 0.10 and t1[1] > 0 and t2[0] >= 0.10 and t2[1] > 0
        out[f"{a}/A1"] = dict(pass_=ok, same=cap["same"].nanmean().item(), diff=cap["diff"].nanmean().item(), same_minus_diff=t1, own_minus_diff=t2)
        say(f"   {a:6s} capture same {cap['same'].nanmean():.3f} diff {cap['diff'].nanmean():.3f} diffU2 {cap['diffU2'].nanmean():.3f} | "
            f"same-diff {f3(t1)} | own-diff {f3(t2)} | |dW| {nrm.mean():.3f} -> {'PASS' if ok else 'fail'}"
            + (" (adapters never written: capture undefined / not applicable)" if a == "fixL6" else ""))
    if ref is not None:
        say("   AGOP metric capture same48 " + " ".join(f"{c} {ref[f'{c}/agopcap/same/P48/n0'].nanmean():.2f}" for c in CLS)
            + " | diff48 " + " ".join(f"{c} {ref[f'{c}/agopcap/diff/P48/n0'].nanmean():.2f}" for c in CLS))

    say("\n== A2 component swaps after the flushed 48-task prefix (primary cell): share_X = (e(swapX) - e(fsame48)) / G6, G6 = e(fdiff48) - e(fsame48)")
    for a, r in R.items():
        if r is None:
            continue
        fs, fd = E(r, "announced", "fsame48", 0), E(r, "announced", "fdiff48", 0)
        G6 = boot(fd - fs, g)
        assessed = G6[1] > 0
        say(f"   {a:6s} G6 {f3(G6)}" + ("" if assessed else " -> not assessed (no world effect); shares shown for information"))
        res = {}
        for X in ("swapA", "swapMu", "swapSig", "swapN", "resetA"):
            d = E(r, "announced", X, 0) - fs
            t = boot(d, g)
            sh = boot_ratio(d, fd - fs, g) if abs(G6[0]) > 1e-6 else (float("nan"),) * 3
            carries = assessed and sh[0] >= 0.5 and (t[1] > 0 or t[2] < 0)
            res[X] = dict(diff=t, share=sh, carries=carries and X != "resetA")
            say(f"      {X:7s} e - e(fsame48) {f3(t)} | share {sh[0]:+.2f} [{sh[1]:+.2f}, {sh[2]:+.2f}]"
                + (" -> carries the world effect" if carries and X != "resetA" else ""))
        kd = fd - E(r, "announced", "keepA", 0)
        ks = boot_ratio(kd, fd - fs, g) if abs(G6[0]) > 1e-6 else (float("nan"),) * 3
        say(f"      keepA   e(fdiff48) - e(keepA) {f3(boot(kd, g))} | keep share {ks[0]:+.2f} [{ks[1]:+.2f}, {ks[2]:+.2f}]")
        out[f"{a}/A2"] = dict(G6=G6, assessed=bool(assessed), **res, keepA_share=ks)

    say("\n== secondary (no rules): same48 - P0, 4-class mean, by cell / point / r")
    for a, r in R.items():
        if r is None:
            continue
        cells = []
        for ann in ("announced", "unannounced"):
            for n_t in (0, 4, 12):
                cells.append(f"{ann[:3]} n_t={n_t} {(E(r, ann, 'same48', n_t) - E(r, ann, 'P0', n_t)).mean():+.3f}")
        pts = [f"n={n} {(E(r, 'announced', 'same48', 0, metric=lambda e, n=n: at(e, n)) - E(r, 'announced', 'P0', 0, metric=lambda e, n=n: at(e, n))).mean():+.3f}" for n in (5, 10)]
        d = E(r, "announced", "same48", 0) - E(r, "announced", "P0", 0)
        rr = torch.stack([r[f"r:{c}"] for c in CLS])
        byr = [f"r={k} {d[rr == k].mean():+.3f}" for k in (1, 2)]
        say(f"   {a:6s} " + " | ".join(cells + pts + byr))
    if ref is not None:
        rr = torch.stack([ref[f"{c}/r"] for c in CLS])
        gc = torch.stack([early(ref[f"{c}/fresh"]) - early(ref[f"{c}/agop/same/P48/n0"]) for c in CLS])
        ce = torch.stack([early(ref[f"{c}/fresh"]) - early(ref[f"{c}/oracle"]) for c in CLS])
        say("   refs   by r: " + " ".join(f"r={k} g_c {gc[rr == k].mean():+.3f} ceiling {ce[rr == k].mean():+.3f}" for k in (1, 2)))

    open(f"{R6}/report.txt", "w").write("\n".join(L) + "\n")
    json.dump(out, open(f"{R6}/report.json", "w"), indent=1, default=lambda o: o if not torch.is_tensor(o) else o.tolist())
    print("\n".join(L))


if __name__ == "__main__":
    main()
