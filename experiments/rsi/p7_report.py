"""Phase 7 pilot report: applies research/rsi_phase7_plan.md (fixed before training) unchanged.
Usage: .venv/bin/python p7_report.py -> results/rsi/p7/report.txt, report.json
Statistics as p6_report (paired per stream, 1,000 bootstrap resamples; 4-class mean resamples the same streams in every class).
"""
import json
import os

import torch

import p6_report as P6
import p6_tasks as W

R7 = os.path.normpath(os.path.join(P6.R6, "../p7"))
CLS = W.HELD
L = []
say = lambda *a: L.append(" ".join(str(x) for x in a))
f3, boot, early = P6.f3, P6.boot, P6.early


def E(r, cond, n_t=0, ann="announced", cls=CLS):
    return P6.E(r, ann, cond, n_t, cls=cls)


def delta(r, **k):
    return E(r, "same48", **k) - E(r, "P0", **k)


def main():
    g = torch.Generator().manual_seed(7)
    R = {"Q7": P6.load(f"{R7}/cross/Q7.pt"), "Q7r": P6.load(f"{R7}/cross/Q7r.pt"), "N7": P6.load(f"{R7}/cross/N7.pt"),
         "L6": P6.load(f"{P6.R6}/cross/L6.pt"), "Q7init": P6.load(f"{R7}/cross/Q7init.pt")}
    ref = P6.load(f"{P6.R6}/refs.pt")
    out = {}
    say("PHASE 7 PILOT (seed 0, single seed: exploratory). Rules: research/rsi_phase7_plan.md, fixed before training.")
    say("Primary cell: announced, n_t = 0, early error (n = 1-3) / D, held-out classes. Delta = e(same48) - e(P0); negative = experience helps.")
    import p4_tasks as _T
    say(f"n_t counts TARGET-FAMILY TASKS read before the probe, each of {_T.SHORT} examples: n_t = 0 / 4 / 12 means 0 / {4 * _T.SHORT} / {12 * _T.SHORT} examples of the")
    say("held-out family already seen. Only n_t = 0 is transfer to an unseen family; n_t > 0 is a new task within a now-experienced family.")
    say("n = 1-3 counts examples of the probe task itself.\n")
    say("== early error by condition, 4-class mean | Delta per class")
    for a, r in R.items():
        if r is None:
            say(f"   {a:4s} missing"); continue
        say(f"   {a:4s} " + " ".join(f"{c} {E(r, c).mean():.3f}" for c in ("P0", "same12", "same48", "diff48"))
            + " | " + " ".join(f"{c} {delta(r, cls=[c]).mean():+.3f}" for c in CLS))

    q = R["Q7"]
    if q is None:
        say("\nQ7 missing: rules not assessed"); return finish(out)
    say("\n== S1 positive transfer (Q7): Delta <= -0.02 with upper < 0 on >= 3 of 4 held-out classes   [other arms for information]")
    for a, r in R.items():
        if r is None:
            continue
        rows, npass = [], 0
        for c in CLS:
            t = boot(delta(r, cls=[c]), g)
            ok = t[0] <= -0.02 and t[2] < 0
            npass += ok
            rows.append(f"{c} {f3(t)}{' *' if ok else ''}")
        s1 = npass >= 3
        out[f"{a}/S1"] = dict(pass_=s1, n=npass, all=boot(delta(r), g))
        say(f"   {a:4s} {'PASS' if s1 else 'fail'} ({npass}/4) | 4-class {f3(out[f'{a}/S1']['all'])} | " + " | ".join(rows))

    say("\n== B1 vs conventional AGOP subspace learner: g - g_c >= 0.02, interval excluding 0 (g = e(P0) - e(same48))")
    fr = torch.stack([early(ref[f"{c}/fresh"]) for c in CLS]); orc = torch.stack([early(ref[f"{c}/oracle"]) for c in CLS])
    ag = torch.stack([early(ref[f"{c}/agop/same/P48/n0"]) for c in CLS])
    gc, ceil = fr - ag, fr - orc
    say(f"   g_c {f3(boot(gc, g))} | ceiling {f3(boot(ceil, g))}")
    for a, r in R.items():
        if r is None:
            continue
        gm = -delta(r)
        t = boot(gm - gc, g)
        ok = t[0] >= 0.02 and t[1] > 0
        out[f"{a}/B1"] = dict(pass_=ok, g_minus_gc=t, g_over_c=(gm.mean() / ceil.mean()).item())
        say(f"   {a:4s} g {gm.mean():+.3f} (g / ceiling {gm.mean() / ceil.mean():+.2f}) | g - g_c {f3(t)} -> {'PASS' if ok else 'fail'}"
            f" | absolute e(same48) - e_AGOP(same48) {f3(boot(E(r, 'same48') - ag, g))}")

    say("\n== M1 mechanism (Q7): (a) Macc capture same - diff >= 0.10, interval excluding 0; (b) G6 lower > 0 and swapQ share >= 0.5, "
        "interval of e(swapQ) - e(fsame48) excluding 0")
    for a in ("Q7", "Q7r", "Q7init"):
        r = R[a]
        if r is None or "qcap:quad/announced/same" not in r:
            continue
        cap = lambda k, key="qcap": torch.stack([r[f"{key}:{c}/announced/{k}"] for c in CLS])
        cs, cd, cu = cap("same"), cap("diff"), cap("diffU2")
        ta = boot(cs - cd, g)
        ma = ta[0] >= 0.10 and ta[1] > 0
        qs, qd = cap("Qsame"), cap("Qdiff")
        fs, fd, sq = E(r, "fsame48"), E(r, "fdiff48"), E(r, "swapQ")
        G6 = boot(fd - fs, g)
        dq = boot(sq - fs, g)
        sh = P6.boot_ratio(sq - fs, fd - fs, g)
        mb = G6[1] > 0 and sh[0] >= 0.5 and (dq[1] > 0 or dq[2] < 0)
        out[f"{a}/M1"] = dict(pass_=bool(ma and mb), a=ta, a_pass=bool(ma), G6=G6, swapQ=dq, share=sh, b_pass=bool(mb))
        say(f"   {a:4s} (a) Macc capture same {cs.mean():.3f} diff {cd.mean():.3f} diffU2 {cu.mean():.3f} (chance ~0.375) | same - diff {f3(ta)}"
            f" -> {'pass' if ma else 'fail'} | secondary Q capture same {qs.mean():.3f} diff {qd.mean():.3f}")
        say(f"        (b) G6 {f3(G6)} | swapQ e - e(fsame48) {f3(dq)} | share {f3(sh)} -> {'pass' if mb else 'fail'}"
            f"  => M1 {'PASS' if ma and mb else 'fail'}")
        for k in ("swapA", "resetA", "swapMu", "swapSig", "swapN"):
            say(f"        {k:7s} e - e(fsame48) {f3(boot(E(r, k) - fs, g))} | share {f3(P6.boot_ratio(E(r, k) - fs, fd - fs, g))}")

    say("\n== M2 accumulation: Delta(Q7) - Delta(Q7r) <= -0.02, interval excluding 0;  M3 Q vs objective: Delta(Q7) - Delta(N7) <= -0.02")
    for name, b in (("M2", "Q7r"), ("M3", "N7")):
        if R[b] is None:
            say(f"   {name} {b} missing"); continue
        t = boot(delta(q) - delta(R[b]), g)
        ok = t[0] <= -0.02 and t[2] < 0
        out[name] = dict(pass_=ok, diff=t)
        say(f"   {name} Q7 - {b}: {f3(t)} -> {'PASS' if ok else 'fail'}")

    say("\n== secondary (no rules)")
    if R["N7"] is not None and R["L6"] is not None:
        say(f"   Delta(N7) - Delta(L6) (new-family objective without Q) {f3(boot(delta(R['N7']) - delta(R['L6']), g))}")
        say(f"   Delta(Q7) - Delta(L6) {f3(boot(delta(q) - delta(R['L6']), g))}")
    if R["Q7init"] is not None:
        say(f"   Delta(Q7) - Delta(Q7init) (what training adds to the same mechanism) {f3(boot(delta(q) - delta(R['Q7init']), g))}"
            f" | P0 Q7 - Q7init {f3(boot(E(q, 'P0') - E(R['Q7init'], 'P0'), g))}")
    for a, r in R.items():
        if r is not None:
            say(f"   {a:4s} Delta by cell: " + " | ".join(f"{ann[:3]} n_t={n} {delta(r, n_t=n, ann=ann).mean():+.3f}"
                                                     for ann in ("announced", "unannounced") for n in (0, 4, 12))
                + f" | P0 {E(r, 'P0').mean():.3f}")
    for a in ("Q7", "N7"):
        d = P6.load(f"{R7}/diag_train/{a}.pt")
        if d is not None:
            dt = lambda c: P6.E(d, "announced", c, 0, cls=W.TRAIN)
            say(f"   training classes {a}: Delta {f3(boot(dt('same48') - dt('P0'), g))} | per class "
                + " ".join(f"{c} {(dt('same48')[i] - dt('P0')[i]).mean():+.3f}" for i, c in enumerate(W.TRAIN))
                + f" | world effect diff48 - same48 {f3(boot(dt('diff48') - dt('same48'), g))}")

    s1, b1 = out.get("Q7/S1", {}).get("pass_"), out.get("Q7/B1", {}).get("pass_")
    m1, m2, m3 = out.get("Q7/M1", {}).get("pass_"), out.get("M2", {}).get("pass_"), out.get("M3", {}).get("pass_")
    rung = (1 if s1 and b1 and m1 and m2 else 2 if s1 and m1 else 3 if s1 else 4)
    out["verdict"] = dict(rung=rung, S1=s1, B1=b1, M1=m1, M2=m2, M3=m3)
    text = {1: "mechanism worth building on (single seed; replication needed)", 2: "self-written mechanism, but trails the conventional learner",
            3: "positive transfer not attributable to Q", 4: "not a mechanism worth building on in this form"}[rung]
    say(f"\n== VERDICT (ladder fixed before training): rung {rung}: {text} | S1 {s1} B1 {b1} M1 {m1} M2 {m2} M3 {m3}")
    finish(out)


def finish(out):
    os.makedirs(R7, exist_ok=True)
    open(f"{R7}/report.txt", "w").write("\n".join(L) + "\n")
    conv = lambda v: [float(x) for x in v] if isinstance(v, tuple) else (bool(v) if isinstance(v, (bool,)) else v)
    json.dump({k: ({kk: conv(vv) for kk, vv in v.items()} if isinstance(v, dict) else v) for k, v in out.items()},
              open(f"{R7}/report.json", "w"), indent=1, default=float)
    print("\n".join(L))


if __name__ == "__main__":
    main()
