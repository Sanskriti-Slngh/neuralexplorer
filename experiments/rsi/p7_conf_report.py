"""Phase 7 Claim 3 report: applies research/rsi_phase7_plan.md addendum 2 (2026-12-25), fixed before the evaluation ran, unchanged.
Claim 3: at first contact with an unseen family (n_t = 0, announced), is the WHOLE probe learning curve (mean error / D over
probe examples 1..10) better with a 48-task same-world history? Rules T1-T8, each of seeds 0, 1, 2 judged separately.

Usage: .venv/bin/python p7_conf_report.py [DIR=results/rsi/p7/conf] [LABEL]
       (DIR holds refs.pt and cross/{Q7,Q7r,N7,Q7init}_{seed}.pt; pass results/rsi/p7/rep for the exploratory dry run)
"""
import json
import sys

import torch

import p6_report as P6
import p7_report as R

CLS = R.CLS
L = []
say = lambda *a: L.append(" ".join(str(x) for x in a))
f3, boot = P6.f3, P6.boot
curve = lambda e: e[:, 1:11].mean(1)      # the pre-registered measure: whole curve, probe examples 1..10
first2 = lambda e: e[:, 1:3].mean(1)
late = lambda e: e[:, 6:11].mean(1)


def E(r, cond, metric=curve, ann="announced", cls=CLS):
    return P6.E(r, ann, cond, 0, metric=metric, cls=cls)


def refE(ref, key, metric=curve, cls=CLS):
    return torch.stack([metric(ref[f"{c}/{key}"]) for c in cls])


def assess(seed, D, ref, out):
    g = torch.Generator().manual_seed(7300 + seed)
    A = {a: P6.load(f"{D}/cross/{a}_{seed}.pt") for a in ("Q7", "Q7r", "N7", "Q7init")}
    A = {a: r for a, r in A.items() if r is not None}
    if len(A) < 4:
        say(f"\n################ SEED {seed}: missing {sorted(set(('Q7', 'Q7r', 'N7', 'Q7init')) - set(A))}"); return None
    q = A["Q7"]
    d = lambda r, **k: E(r, "same48", **k) - E(r, "P0", **k)
    ok_neg = lambda t, thr=-0.02: bool(t[0] <= thr and t[2] < 0)
    P = lambda b: "PASS" if b else "fail"
    say(f"\n################ SEED {seed}")
    rows, npass = [], 0
    for c in CLS:
        t = boot(d(q, cls=[c]), g)
        k = ok_neg(t)
        npass += k
        rows.append(f"{c} {f3(t)}{' *' if k else ''}")
    T1 = npass >= 3
    ag0, ag48 = refE(ref, "fresh"), refE(ref, "agop/same/P48/n0")
    t2 = boot(-d(q) - (ag0 - ag48), g); T2 = bool(t2[0] >= 0.02 and t2[1] > 0)
    t3 = boot(E(q, "same48") - ag48, g); T3 = bool(t3[2] < 0)
    t4 = boot(E(q, "same48") - E(A["N7"], "P0"), g); T4 = bool(t4[2] < 0)
    t5, t6, t7 = (boot(d(q) - d(A[b]), g) for b in ("Q7init", "Q7r", "N7"))
    T5, T6, T7 = ok_neg(t5), ok_neg(t6), ok_neg(t7)
    tw = boot(E(q, "diff48") - E(q, "same48"), g)
    fs, fd, sq = E(q, "fsame48"), E(q, "fdiff48"), E(q, "swapQ")
    dq, sh = boot(sq - fs, g), P6.boot_ratio(sq - fs, fd - fs, g)
    T8 = bool(tw[1] > 0 and sh[0] >= 0.5 and (dq[1] > 0 or dq[2] < 0))
    allp = bool(T1 and T2 and T3 and T4 and T5 and T6 and T7 and T8)
    say("== Claim 3 (n_t = 0, curve error = mean over probe examples 1-10)")
    say(f"   T1 {P(T1)} ({npass}/4) 4-class Delta {f3(boot(d(q), g))} | " + " | ".join(rows))
    say(f"   T2 {P(T2)} g - g_c {f3(t2)} (g {(-d(q)).mean():+.3f}, g_c {(ag0 - ag48).mean():+.3f}) | T3 {P(T3)} e(same48) - e_AGOP(same48) {f3(t3)}"
        f" | T4 {P(T4)} e(same48, Q7) - e(P0, N7) {f3(t4)}")
    say(f"   T5 {P(T5)} Q7 - Q7init {f3(t5)} | T6 {P(T6)} Q7 - Q7r {f3(t6)} | T7 {P(T7)} Q7 - N7 {f3(t7)}")
    say(f"   T8 {P(T8)} e(diff48) - e(same48) {f3(tw)} | swapQ e - e(fsame48) {f3(dq)} | share {f3(sh)}   => Claim 3 {P(allp)}")
    # ---- reported without rules
    n1 = npass
    npass = 0
    for c in CLS:
        t = boot(E(q, "same48", P6.early, cls=[c]) - E(q, "P0", P6.early, cls=[c]), g)
        npass += ok_neg(t)
    de = E(q, "same48", P6.early) - E(q, "P0", P6.early)
    gce = refE(ref, "fresh", P6.early) - refE(ref, "agop/same/P48/n0", P6.early)
    tb = boot(-de - gce, g)
    say(f"   [no rule] original window (examples 1-3): S1 {P(npass >= 3)} ({npass}/4) Delta {f3(boot(de, g))} | B1 {P(tb[0] >= 0.02 and tb[1] > 0)} g - g_c {f3(tb)}")
    say(f"   [no rule] Delta(Q7) on examples 1-2 {f3(boot(E(q, 'same48', first2) - E(q, 'P0', first2), g))} | on examples 6-10 "
        f"{f3(boot(E(q, 'same48', late) - E(q, 'P0', late), g))} | unannounced, curve {f3(boot(E(q, 'same48', ann='unannounced') - E(q, 'P0', ann='unannounced'), g))}")
    say(f"   [no rule] curve error P0 / same48 / diff48: " + " | ".join(
        f"{a} {E(r, 'P0').mean():.3f} / {E(r, 'same48').mean():.3f} / {E(r, 'diff48').mean():.3f}" for a, r in A.items())
        + f" | AGOP fresh {ag0.mean():.3f} same48 {ag48.mean():.3f} diff48 {refE(ref, 'agop/diff/P48/n0').mean():.3f} | oracle {refE(ref, 'oracle').mean():.3f}")
    full = lambda r, cond: torch.stack([r[f"cross:{c}/announced/{cond}/n0"] for c in CLS]).mean((0, 1))
    fm = lambda v: " ".join(f"{x:.3f}" for x in v.tolist()[1:])
    say("   [no rule] error by probe example k = 1..10:")
    say(f"     Q7 no history    {fm(full(q, 'P0'))}")
    say(f"     Q7 same-world 48 {fm(full(q, 'same48'))}")
    say(f"     Q7 diff-world 48 {fm(full(q, 'diff48'))}")
    say(f"     N7 no history    {fm(full(A['N7'], 'P0'))}")
    say(f"     N7 same-world 48 {fm(full(A['N7'], 'same48'))}")
    say(f"     AGOP same-world  {fm(torch.stack([ref[f'{c}/agop/same/P48/n0'] for c in CLS]).mean((0, 1)))}")
    say(f"     oracle           {fm(torch.stack([ref[f'{c}/oracle'] for c in CLS]).mean((0, 1)))}")
    out[f"seed{seed}"] = dict(T1=T1, T1_n=int(n1), T2=T2, T3=T3, T4=T4, T5=T5, T6=T6, T7=T7, T8=T8, claim3=allp,
                              delta=boot(d(q), g), g_minus_gc=t2, vs_agop=t3, vs_n7_fresh=t4)
    return allp


def main(D, label):
    ref = P6.load(f"{D}/refs.pt")
    out = {}
    say(f"PHASE 7 CLAIM 3 ({label}). Rules: research/rsi_phase7_plan.md addendum 2, fixed before the evaluation ran.")
    say("First contact with an unseen family: announced, n_t = 0, 4 held-out classes, N = 300 streams per class, paired across arms.")
    say("Measure: curve error = mean error / D over probe examples 1-10. Delta = e(same48) - e(P0); negative = the same-world history helps.")
    res = {s: assess(s, D, ref, out) for s in (0, 1, 2)}
    done = [s for s in res if res[s] is not None]
    if len(done) == 3 and all(res.values()):
        v = "CONFIRMED on these worlds for the three existing trained networks (T1-T8 pass on seeds 0, 1, 2). Claim 1 (examples 1-3) is judged separately above."
    else:
        v = f"NOT confirmed (Claim 3 per seed: { {s: res[s] for s in res} })"
    out["verdict"] = v
    say(f"\n== CLAIM 3 VERDICT (fixed before the run): {v}")
    open(f"{D}/claim3_report.txt", "w").write("\n".join(L) + "\n")
    json.dump(out, open(f"{D}/claim3_report.json", "w"), indent=1, default=str)
    print("\n".join(L))


if __name__ == "__main__":
    torch.set_num_threads(1)
    D = sys.argv[1] if len(sys.argv) > 1 else f"{R.R7}/conf"
    main(D, sys.argv[2] if len(sys.argv) > 2 else "confirmatory evaluation, worlds cross-rep7b")
