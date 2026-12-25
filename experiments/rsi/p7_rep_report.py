"""Phase 7 replication report: applies the 2026-12-24 addendum of research/rsi_phase7_plan.md (sections D, E), fixed before training, unchanged.
Evaluation worlds: RSI_CROSS_TAG=cross-rep7 (independent of the pilot), refs rebuilt on them (results/rsi/p7/rep/refs.pt).
Seeds 1 and 2 are judged separately; seed 0 (pilot weights on the new worlds) is shown as exploratory and never pooled.
n_t counts target-family TASKS (5 examples each): n_t = 0 / 4 / 12 = 0 / 20 / 60 examples of the held-out family before the probe.

Usage: .venv/bin/python p7_rep_report.py -> results/rsi/p7/rep/report.txt, report.json
"""
import json

import torch

import p6_report as P6
import p7_report as R

REP = f"{R.R7}/rep"
CLS = R.CLS
L = []
say = lambda *a: L.append(" ".join(str(x) for x in a))
f3, boot, early = P6.f3, P6.boot, P6.early


def le(t, thr):   # "<= thr with interval excluding 0" for a difference where negative is good
    return bool(t[0] <= thr and t[2] < 0)


def assess(seed, ref, out):
    g = torch.Generator().manual_seed(700 + seed)
    A = {a: P6.load(f"{REP}/cross/{a}_{seed}.pt") for a in ("Q7", "Q7r", "N7", "Q7init")}
    q = A["Q7"]
    res = {}
    say(f"\n################ SEED {seed}{' (pilot weights on the new worlds: exploratory, not part of any verdict)' if seed == 0 else ''}")
    ag = lambda P, n: torch.stack([early(ref[f"{c}/agop/same/P{P}/n{n}"]) for c in CLS])

    # ---- Claim 1: immediate cross-family transfer, n_t = 0 (S1, B1 as in the original plan)
    rows, npass = [], 0
    for c in CLS:
        t = boot(R.delta(q, cls=[c]), g)
        ok = le(t, -0.02)
        npass += ok
        rows.append(f"{c} {f3(t)}{' *' if ok else ''}")
    s1 = npass >= 3
    fr = torch.stack([early(ref[f"{c}/fresh"]) for c in CLS])
    gc0 = fr - ag(48, 0)
    tb = boot(-R.delta(q) - gc0, g)
    b1 = bool(tb[0] >= 0.02 and tb[1] > 0)
    say(f"== Claim 1, n_t = 0 (unseen family). S1: Delta <= -0.02, upper < 0, on >= 3 of 4 classes; B1: g - g_c >= 0.02, interval excluding 0")
    say(f"   S1 {'PASS' if s1 else 'fail'} ({npass}/4) | 4-class Delta {f3(boot(R.delta(q), g))} | " + " | ".join(rows))
    say(f"   B1 {'PASS' if b1 else 'fail'} | g {(-R.delta(q)).mean():+.3f} vs g_c {gc0.mean():+.3f} | g - g_c {f3(tb)}")

    # ---- R7 mechanism at n_t = 0
    fs, fd, sq = R.E(q, "fsame48"), R.E(q, "fdiff48"), R.E(q, "swapQ")
    G6, dq, sh = boot(fd - fs, g), boot(sq - fs, g), P6.boot_ratio(sq - fs, fd - fs, g)
    r7 = bool(G6[1] > 0 and sh[0] >= 0.5 and (dq[1] > 0 or dq[2] < 0))
    say(f"   R7 mechanism {'PASS' if r7 else 'fail'} | G6 {f3(G6)} | swapQ e - e(fsame48) {f3(dq)} | share {f3(sh)}"
        f" | swapSig share {f3(P6.boot_ratio(R.E(q, 'swapSig') - fs, fd - fs, g))}")
    res.update(S1=s1, S1_n=npass, B1=b1, R7=r7, claim1=bool(s1 and b1 and r7))

    # ---- Claim 2: improvement after accumulated target-family experience, n_t = 4 and 12
    say("== Claim 2, n_t = 4 and 12 (20 / 60 examples of the family already seen): R1-R6 at both cells")
    for n in (4, 12):
        d = lambda r, **k: R.delta(r, n_t=n, **k)
        rows, npass = [], 0
        for c in CLS:
            t = boot(d(q, cls=[c]), g)
            ok = le(t, -0.02)
            npass += ok
            rows.append(f"{c} {f3(t)}{' *' if ok else ''}")
        r1 = npass >= 3
        gcn = ag(0, n) - ag(48, n)
        t2 = boot(-d(q) - gcn, g)
        r2 = bool(t2[0] >= 0.02 and t2[1] > 0)
        t3 = boot(R.E(q, "same48", n_t=n) - ag(48, n), g)
        r3 = bool(t3[0] < 0 and t3[2] < 0)
        t4, t5, t6 = (boot(d(q) - d(A[b]), g) for b in ("Q7init", "Q7r", "N7"))
        r4, r5, r6 = le(t4, -0.02), le(t5, -0.02), le(t6, -0.02)
        cell = bool(r1 and r2 and r3 and r4 and r5 and r6)
        res[f"n{n}"] = dict(R1=r1, R1_n=npass, R2=r2, R3=r3, R4=r4, R5=r5, R6=r6, all=cell)
        P = lambda b: "PASS" if b else "fail"
        say(f"   n_t = {n:2d}: R1 {P(r1)} ({npass}/4) 4-class {f3(boot(d(q), g))} | " + " | ".join(rows))
        say(f"            R2 {P(r2)} g - g_c {f3(t2)} (g {(-d(q)).mean():+.3f}, g_c {gcn.mean():+.3f}) | R3 {P(r3)} e(same48) - e_AGOP {f3(t3)}")
        say(f"            R4 {P(r4)} Q7 - Q7init {f3(t4)} | R5 {P(r5)} Q7 - Q7r {f3(t5)} | R6 {P(r6)} Q7 - N7 {f3(t6)}  => cell {P(cell)}")
    res["claim2"] = bool(res["n4"]["all"] and res["n12"]["all"] and r7)

    # ---- absolute errors and controls at every cell (check 5; no rule)
    say("   absolute early error (P0 / same48 / diff48), all arms, with references:")
    for n in (0, 4, 12):
        say(f"     n_t = {n:2d} | AGOP P0 {ag(0, n).mean():.3f} same48 {ag(48, n).mean():.3f} | " + " | ".join(
            f"{a} {R.E(r, 'P0', n_t=n).mean():.3f} / {R.E(r, 'same48', n_t=n).mean():.3f} / {R.E(r, 'diff48', n_t=n).mean():.3f}" for a, r in A.items()))
    say(f"   Delta at n_t = 0, other arms: " + " | ".join(f"{a} {f3(boot(R.delta(r), g))}" for a, r in A.items() if a != "Q7"))
    say(f"   unannounced Delta(Q7): " + " | ".join(f"n_t={n} {f3(boot(R.delta(q, n_t=n, ann='unannounced'), g))}" for n in (0, 4, 12)))
    out[f"seed{seed}"] = res
    return res


def main():
    ref = P6.load(f"{REP}/refs.pt")
    out = {}
    say("PHASE 7 REPLICATION (seeds 1 and 2; rules: research/rsi_phase7_plan.md addendum 2026-12-24 sections D-E, fixed before training).")
    say("Independent evaluation worlds (cross-rep7), N = 300 streams per class, paired across arms. Announced; early error (probe examples 1-3) / D.")
    say("n_t = target-family TASKS before the probe, 5 examples each. Delta = e(same48) - e(P0); negative = the 48-task same-world prefix helps.")
    s = {k: assess(k, ref, out) for k in (1, 2)}
    c1 = s[1]["claim1"] and s[2]["claim1"]
    c2 = s[1]["claim2"] and s[2]["claim2"]
    n12_both = all(s[k]["n12"]["all"] and s[k]["R7"] for k in (1, 2))
    one_seed = s[1]["claim2"] or s[2]["claim2"]
    if c1:
        v = "rung 1: replicated immediate cross-family transfer (Claim 1 on both seeds)"
    elif c2:
        v = "rung 2: Claim 1 fails; Claim 2 replicated in full on both seeds (improvement after family experience; does NOT meet the goal statement)"
    elif n12_both or one_seed:
        v = "rung 3: suggestive, not replicated (Claim 2 at n_t = 12 only, or on one seed only)"
    else:
        v = "rung 4: the pilot's secondary effect does not survive independent worlds and fresh seeds"
    out["verdict"] = v
    assess(0, ref, out)
    say(f"\n== VERDICT (ladder fixed before training, seeds 1-2 only): {v}")
    say("   " + " | ".join(f"seed {k}: Claim 1 {s[k]['claim1']} (S1 {s[k]['S1']}, B1 {s[k]['B1']}), R7 {s[k]['R7']}, "
                           f"Claim 2 {s[k]['claim2']} (n4 {s[k]['n4']['all']}, n12 {s[k]['n12']['all']})" for k in (1, 2)))
    open(f"{REP}/report.txt", "w").write("\n".join(L) + "\n")
    json.dump(out, open(f"{REP}/report.json", "w"), indent=1, default=lambda o: o.tolist() if hasattr(o, "tolist") else str(o))
    print("\n".join(L))


if __name__ == "__main__":
    torch.set_num_threads(1)
    main()
