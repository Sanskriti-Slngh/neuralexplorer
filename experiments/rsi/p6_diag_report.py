"""Report for the Phase 6 training-class diagnostic (p6_diag_train.py; evaluation only, no pre-registered rules).
Same statistics as p6_report.py (paired per stream, 1,000 bootstrap resamples), primary cell announced n_t = 0, early error n = 1-3.
-> results/rsi/p6/diag_train/report.txt
"""
import os
import torch
import p6_tasks as W
import p6_report as P

D6 = f"{P.R6}/diag_train"
CLS = W.TRAIN
ARMS = ("L6", "fixL6", "omL6", "L5")


def main():
    g = torch.Generator().manual_seed(6)
    L = []
    say = lambda *a: L.append(" ".join(str(x) for x in a))
    E = lambda r, cond, cls=CLS, n_t=0, ann="announced": P.E(r, ann, cond, n_t, cls=cls)
    say("PHASE 6 DIAGNOSTIC: same-world transfer on the TRAINING classes (evaluation only; no decision rules; seed 0, exploratory).")
    say("Primary cell announced, n_t = 0, early error (n = 1-3) / D; negative = experience helps.\n")
    ref = P.load(f"{D6}/refs.pt")
    if ref is not None:
        fr = torch.stack([P.early(ref[f"{c}/fresh"]) for c in CLS]); orc = torch.stack([P.early(ref[f"{c}/oracle"]) for c in CLS])
        ag = torch.stack([P.early(ref[f"{c}/agop/same/P48/n0"]) for c in CLS]); agd = torch.stack([P.early(ref[f"{c}/agop/diff/P48/n0"]) for c in CLS])
        say(f"== references: fresh GP {fr.mean():.3f} | oracle {orc.mean():.3f} | AGOP same48 {ag.mean():.3f} diff48 {agd.mean():.3f}"
            f" | AGOP same48 - fresh {P.f3(P.boot(ag - fr, g))} | oracle - fresh {P.f3(P.boot(orc - fr, g))}")
        say("   per class fresh/oracle/AGOP48: " + " ".join(f"{c} {fr[i].mean():.3f}/{orc[i].mean():.3f}/{ag[i].mean():.3f}" for i, c in enumerate(CLS)))
    for a in ARMS:
        r = P.load(f"{D6}/{a}.pt")
        if r is None:
            say(f"\n== {a}: missing"); continue
        p0, s48, d48 = E(r, "P0"), E(r, "same48"), E(r, "diff48")
        say(f"\n== {a}: P0 {p0.mean():.3f} same12 {E(r, 'same12').mean():.3f} same48 {s48.mean():.3f} diff48 {d48.mean():.3f}")
        say(f"   same48 - P0 (transfer)        {P.f3(P.boot(s48 - p0, g))} | per class "
            + " ".join(f"{c} {P.f3(P.boot(s48[i] - p0[i], g))}" for i, c in enumerate(CLS)))
        say(f"   diff48 - same48 (world effect) {P.f3(P.boot(d48 - s48, g))}")
        say(f"   unannounced same48 - P0         {P.f3(P.boot(E(r, 'same48', ann='unannounced') - E(r, 'P0', ann='unannounced'), g))}"
            f" | n_t=12 announced {P.f3(P.boot(E(r, 'same48', n_t=12) - E(r, 'P0', n_t=12), g))}")
        fs, fd = E(r, "fsame48"), E(r, "fdiff48")
        say(f"   G6 = fdiff48 - fsame48 {P.f3(P.boot(fd - fs, g))}; shares of G6:")
        for k in ("swapA", "resetA", "swapMu", "swapSig", "swapN"):
            say(f"      {k:7s} e - e(fsame48) {P.f3(P.boot(E(r, k) - fs, g))} | share {P.f3(P.boot_ratio(E(r, k) - fs, fd - fs, g))}")
        cs = torch.stack([r[f"cap:{c}/announced/same"] for c in CLS]); cd = torch.stack([r[f"cap:{c}/announced/diff"] for c in CLS])
        cu = torch.stack([r[f"cap:{c}/announced/diffU2"] for c in CLS])
        say(f"   adapter capture same {cs.mean():.3f} diff {cd.mean():.3f} diffU2 {cu.mean():.3f} | same-diff {P.f3(P.boot(cs - cd, g))}")
    open(f"{D6}/report.txt", "w").write("\n".join(L) + "\n")
    print("\n".join(L))


if __name__ == "__main__":
    main()
