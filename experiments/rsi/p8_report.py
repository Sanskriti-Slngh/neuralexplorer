"""Phase 8 Option A report: applies research/rsi_phase8_plan.md (committed before any evaluation) unchanged.
Three bank conditions (normal, entry, off) x Claims 1-3 (rules exactly as in rsi_phase7_plan.md) + A1 + the bank-contribution comparisons.
Each seed judged separately; a claim holds in a condition only if it holds on all three seeds.

Usage: .venv/bin/python p8_report.py -> results/rsi/p8/report.txt, report.json
"""
import json
import os

import torch

import p6_report as P6
import p6_tasks as W
import p7_report as R7

R8 = os.environ.get("P8_DIR") or os.path.normpath(os.path.join(P6.R6, "../p8"))
CLS = W.HELD
CONDS = tuple(os.environ.get("P8_CONDS", "normal,entry,off").split(","))
L = []
say = lambda *a: L.append(" ".join(str(x) for x in a))
f3, boot, ratio = P6.f3, P6.boot, P6.boot_ratio
early = lambda e: e[:, 1:4].mean(1)
curve = lambda e: e[:, 1:11].mean(1)
P = lambda b: "PASS" if b else "fail"
neg = lambda t, thr=-0.02: bool(t[0] <= thr and t[2] < 0)
pos = lambda t, thr=0.02: bool(t[0] >= thr and t[1] > 0)


def X(r, c, h, n=0, met=early, ann="announced", cls=CLS):
    return torch.stack([met(r[f"p8:{k}/{ann}/{c}/{h}/n{n}"]) for k in cls])


def d(r, c, n=0, met=early, **k):
    return X(r, c, "same48", n, met, **k) - X(r, c, "P0", n, met, **k)


def refs(ref, key, met=early, cls=CLS):
    return torch.stack([met(ref[f"{k}/{key}"]) for k in cls])


def classes(r, c, n, met, g):
    rows, npass = [], 0
    for k in CLS:
        t = boot(d(r, c, n, met, cls=[k]), g)
        npass += neg(t)
        rows.append(f"{k} {f3(t)}{' *' if neg(t) else ''}")
    return npass, " | ".join(rows)


def assess(seed, ref, out):
    A = {a: P6.load(f"{R8}/eval/{a}_{seed}.pt") for a in ("Q7", "Q7r", "N7", "Q7init")}
    q = A["Q7"]
    res = {}
    say(f"\n################################ SEED {seed}")
    for c in CONDS:
        g = torch.Generator().manual_seed(8000 + 10 * seed + CONDS.index(c))
        o = {}
        say(f"\n==== seed {seed}, condition {c.upper()}")
        # ---------------- Claim 1 (n_t = 0, examples 1-3), A1, R7
        n1, rows = classes(q, c, 0, early, g)
        gc = refs(ref, "fresh") - refs(ref, "agop/same/P48/n0")
        tb = boot(-d(q, c) - gc, g)
        ta = boot(X(q, c, "same48") - refs(ref, "agop/same/P48/n0"), g)
        fs, fd, sq = X(q, c, "fsame48"), X(q, c, "fdiff48"), X(q, c, "swapQ")
        G6, dq, sh = boot(fd - fs, g), boot(sq - fs, g), ratio(sq - fs, fd - fs, g)
        o.update(S1=n1 >= 3, S1_n=n1, B1=pos(tb), A1=bool(ta[2] < 0), R7=bool(G6[1] > 0 and sh[0] >= 0.5 and (dq[1] > 0 or dq[2] < 0)))
        o["claim1"] = bool(o["S1"] and o["B1"])
        say(f"  Claim 1 (n_t = 0, examples 1-3): S1 {P(o['S1'])} ({n1}/4) 4-class Delta {f3(boot(d(q, c), g))} | {rows}")
        say(f"     B1 {P(o['B1'])} g - g_c {f3(tb)} (g {(-d(q, c)).mean():+.3f}, g_c {gc.mean():+.3f})  => Claim 1 {P(o['claim1'])}"
            f" | A1 {P(o['A1'])} e(same48) - e_AGOP(same48) {f3(ta)}")
        say(f"     R7 {P(o['R7'])} G6 {f3(G6)} | swapQ - fsame48 {f3(dq)} | share {f3(sh)}" + ("" if c == "normal" else "   [share = 1 by construction in this condition]"))
        # ---------------- Claim 2 (n_t = 4, 12; examples 1-3)
        for n in (4, 12):
            nr, rows = classes(q, c, n, early, g)
            gcn = refs(ref, f"agop/same/P0/n{n}") - refs(ref, f"agop/same/P48/n{n}")
            t2 = boot(-d(q, c, n) - gcn, g)
            t3 = boot(X(q, c, "same48", n) - refs(ref, f"agop/same/P48/n{n}"), g)
            t4, t5, t6 = (boot(d(q, c, n) - d(A[b], c, n), g) for b in ("Q7init", "Q7r", "N7"))
            cell = bool(nr >= 3 and pos(t2) and t3[2] < 0 and neg(t4) and neg(t5) and neg(t6))
            o[f"n{n}"] = cell
            say(f"  Claim 2, n_t = {n:2d}: R1 {P(nr >= 3)} ({nr}/4) {f3(boot(d(q, c, n), g))} | R2 {P(pos(t2))} {f3(t2)} | R3 {P(t3[2] < 0)} {f3(t3)}"
                f" | R4 {P(neg(t4))} {f3(t4)} | R5 {P(neg(t5))} {f3(t5)} | R6 {P(neg(t6))} {f3(t6)}  => {P(cell)}")
        o["claim2"] = bool(o["n4"] and o["n12"] and o["R7"])
        # ---------------- Claim 3 (n_t = 0, examples 1-10)
        n3, rows = classes(q, c, 0, curve, g)
        ag48 = refs(ref, "agop/same/P48/n0", curve)
        t2 = boot(-d(q, c, 0, curve) - (refs(ref, "fresh", curve) - ag48), g)
        t3 = boot(X(q, c, "same48", 0, curve) - ag48, g)
        t4 = boot(X(q, c, "same48", 0, curve) - X(A["N7"], "normal", "P0", 0, curve), g)
        t5, t6, t7 = (boot(d(q, c, 0, curve) - d(A[b], c, 0, curve), g) for b in ("Q7init", "Q7r", "N7"))
        tw = boot(X(q, c, "diff48", 0, curve) - X(q, c, "same48", 0, curve), g)
        fsc, fdc, sqc = X(q, c, "fsame48", 0, curve), X(q, c, "fdiff48", 0, curve), X(q, c, "swapQ", 0, curve)
        dqc, shc = boot(sqc - fsc, g), ratio(sqc - fsc, fdc - fsc, g)
        T = dict(T1=n3 >= 3, T2=pos(t2), T3=bool(t3[2] < 0), T4=bool(t4[2] < 0), T5=neg(t5), T6=neg(t6), T7=neg(t7),
                 T8=bool(tw[1] > 0 and shc[0] >= 0.5 and (dqc[1] > 0 or dqc[2] < 0)))
        o.update(T)
        o["claim3"] = all(T.values())
        say(f"  Claim 3 (n_t = 0, examples 1-10): T1 {P(T['T1'])} ({n3}/4) {f3(boot(d(q, c, 0, curve), g))} | {rows}")
        say(f"     T2 {P(T['T2'])} g - g_c {f3(t2)} | T3 {P(T['T3'])} e(same48) - e_AGOP {f3(t3)} | T4 {P(T['T4'])} e(same48) - e(N7 no history) {f3(t4)}")
        say(f"     T5 {P(T['T5'])} Q7 - Q7init {f3(t5)} | T6 {P(T['T6'])} Q7 - Q7r {f3(t6)} | T7 {P(T['T7'])} Q7 - N7 {f3(t7)} | T8 {P(T['T8'])} diff48 - same48 {f3(tw)}, share {f3(shc)}"
            f"  => Claim 3 {P(o['claim3'])}")
        # ---------------- no rule: against control arms run normally, unannounced
        if c != "normal":
            say(f"  [no rule] Delta(Q7, {c}) - Delta(arm run normally), examples 1-3 / 1-10: " + " | ".join(
                f"{b} {f3(boot(d(q, c) - d(A[b], 'normal'), g))} / {f3(boot(d(q, c, 0, curve) - d(A[b], 'normal', 0, curve), g))}" for b in ("Q7r", "N7")))
        say(f"  [no rule] unannounced Delta(Q7): examples 1-3 {f3(boot(d(q, c, ann='unannounced'), g))} | examples 1-10 {f3(boot(d(q, c, 0, curve, ann='unannounced'), g))}"
            f" | n_t=4 {f3(boot(d(q, c, 4, ann='unannounced'), g))} | n_t=12 {f3(boot(d(q, c, 12, ann='unannounced'), g))}")
        res[c] = o

    # ---------------- the bank's contribution (plan section 4)
    g = torch.Generator().manual_seed(8900 + seed)
    say(f"\n==== seed {seed}, THE BANK'S CONTRIBUTION (trained Q7, announced, n_t = 0; primary = examples 1-10)")
    H = {}
    for name, a, b, what in (("H-carry", "normal", "entry", "carrying the bank into the unseen family"),
                             ("H-build", "off", "entry", "building Q without the bank"),
                             ("H-mark", "marked", "entry", "per-family-start resets during the history"))[:3 if "marked" in CONDS else 2]:
        tc = boot(X(q, a, "same48", 0, curve) - X(q, b, "same48", 0, curve), g)
        te = boot(X(q, a, "same48") - X(q, b, "same48"), g)
        H[name] = tc
        say(f"  {name}: e(same48, {a}) - e(same48, {b}) = {f3(tc)} on examples 1-10 | {f3(te)} on examples 1-3   (positive = {what} costs)")
    say("  within the new family (no rule), e(same48, off) - e(same48, entry), examples 1-3: " + " | ".join(
        f"n_t={n} {f3(boot(X(q, 'off', 'same48', n) - X(q, 'entry', 'same48', n), g))}" for n in (0, 4, 12)))
    cap = lambda c, k: torch.stack([q[f"qcap:{x}/announced/{c}/{k}"] for x in CLS])
    say(f"  Macc subspace capture after the history: bank active same {cap('normal', 'same').mean():.3f} diff {cap('normal', 'diff').mean():.3f}"
        f" | bank off same {cap('off', 'same').mean():.3f} diff {cap('off', 'diff').mean():.3f} | off - active (same) {f3(boot(cap('off', 'same') - cap('normal', 'same'), g))}")
    res["H"] = H

    # ---------------- absolute errors and curves (no rule)
    say(f"\n==== seed {seed}, ABSOLUTE ERRORS (no rule). history: none / same-world 48 / different-world 48")
    for nm, met in (("examples 1-3", early), ("examples 1-10", curve)):
        say(f"  n_t = 0, {nm} | fresh GP {refs(ref, 'fresh', met).mean():.3f} | oracle {refs(ref, 'oracle', met).mean():.3f} | AGOP none {refs(ref, 'agop/same/P0/n0', met).mean():.3f}"
            f" same {refs(ref, 'agop/same/P48/n0', met).mean():.3f} diff {refs(ref, 'agop/diff/P48/n0', met).mean():.3f}")
        for a, r in A.items():
            say(f"     {a:6s} " + " | ".join(f"{c}: {X(r, c, 'P0', 0, met).mean():.3f} / {X(r, c, 'same48', 0, met).mean():.3f} / {X(r, c, 'diff48', 0, met).mean():.3f}" for c in CONDS))
    for n in (4, 12):
        say(f"  n_t = {n}, examples 1-3 | AGOP none {refs(ref, f'agop/same/P0/n{n}').mean():.3f} same {refs(ref, f'agop/same/P48/n{n}').mean():.3f} diff {refs(ref, f'agop/diff/P48/n{n}').mean():.3f}")
        for a, r in A.items():
            say(f"     {a:6s} " + " | ".join(f"{c}: {X(r, c, 'P0', n).mean():.3f} / {X(r, c, 'same48', n).mean():.3f} / {X(r, c, 'diff48', n).mean():.3f}" for c in CONDS))
    full = lambda r, c, h: torch.stack([r[f"p8:{k}/announced/{c}/{h}/n0"] for k in CLS]).mean((0, 1))
    rfull = lambda key: torch.stack([ref[f"{k}/{key}"] for k in CLS]).mean((0, 1))
    fm = lambda v: " ".join(f"{x:.3f}" for x in v.tolist()[1:])
    say(f"\n==== seed {seed}, LEARNING CURVES at first contact (n_t = 0), error after probe example k = 1..10")
    say(f"     Q7 no history                 {fm(full(q, 'normal', 'P0'))}")
    for c in CONDS:
        say(f"     Q7 {c:6s} same-world 48      {fm(full(q, c, 'same48'))}")
    for c in CONDS:
        say(f"     Q7 {c:6s} different-world 48 {fm(full(q, c, 'diff48'))}")
    for c in CONDS:
        say(f"     untrained Q7 {c:6s} same 48  {fm(full(A['Q7init'], c, 'same48'))}")
    say(f"     N7 no history                 {fm(full(A['N7'], 'normal', 'P0'))}")
    say(f"     N7 normal same-world 48       {fm(full(A['N7'], 'normal', 'same48'))}")
    say(f"     fresh GP                      {fm(rfull('fresh'))}")
    say(f"     AGOP same-world 48            {fm(rfull('agop/same/P48/n0'))}")
    say(f"     AGOP different-world 48       {fm(rfull('agop/diff/P48/n0'))}")
    say(f"     oracle                        {fm(rfull('oracle'))}")

    # ---------------- cost on families the lifetime already knows (no rule)
    tr = P6.load(f"{R8}/train_classes/Q7_{seed}.pt") if os.path.exists(f"{R8}/train_classes/Q7_{seed}.pt") else None
    if tr is not None:
        TC = W.TRAIN
        say(f"\n==== seed {seed}, COST ON KNOWN FAMILIES (no rule): training classes as targets, trained Q7, examples 1-3")
        for n in (0, 4, 12):
            say(f"     n_t = {n:2d} | " + " | ".join(
                f"{c}: none {X(tr, c, 'P0', n, cls=TC).mean():.3f} same {X(tr, c, 'same48', n, cls=TC).mean():.3f} Delta {f3(boot(d(tr, c, n, cls=TC), g))}" for c in CONDS))
        say(f"     e(same48, off) - e(same48, normal): " + " | ".join(
            f"n_t={n} {f3(boot(X(tr, 'off', 'same48', n, cls=TC) - X(tr, 'normal', 'same48', n, cls=TC), g))}" for n in (0, 4, 12))
            + f" | examples 1-10 at n_t=0 {f3(boot(X(tr, 'off', 'same48', 0, curve, cls=TC) - X(tr, 'normal', 'same48', 0, curve, cls=TC), g))}")
        say(f"     per class, Delta at n_t = 0 (normal / entry / off): " + " | ".join(
            f"{k} {d(tr, 'normal', cls=[k]).mean():+.3f} / {d(tr, 'entry', cls=[k]).mean():+.3f} / {d(tr, 'off', cls=[k]).mean():+.3f}" for k in TC))
    out[f"seed{seed}"] = res
    return res


def main():
    ref = P6.load(f"{R8}/refs.pt")
    out = {}
    say(os.environ.get("P8_TITLE", "PHASE 8 OPTION A (evaluation only; rules: research/rsi_phase8_plan.md, committed before any evaluation)."))
    say("Existing Phase 7 checkpoints, seeds 0-2. Fourth independent world set (cross-rep8), N = 300 streams per class, paired. Announced unless stated.")
    say("Conditions: normal = bank active throughout | entry = bank reset once on entering the held-out family | off = bank reset at every task of the lifetime.")
    say("n_t = target-family TASKS before the probe (5 examples each). Delta = e(same48) - e(P0) within a condition; negative = the same-world history helps.")
    S = {s: assess(s, ref, out) for s in (0, 1, 2)}
    say("\n################################ VERDICTS (fixed before the run; a claim holds in a condition only if it holds on all three seeds)")
    V = {}
    for c in CONDS:
        al = lambda k: all(S[s][c][k] for s in S)
        c1, a1, c2, c3 = al("claim1"), al("A1"), al("claim2"), al("claim3")
        rung = ("rung 1: Claim 1 and A1 on all three seeds" if c1 and a1 else
                "rung 2: Claim 1 without A1 (larger gain than the conventional learner, not lower error on first contact)" if c1 else
                "rung 3: Claim 3 without Claim 1 (better over ten examples, not over three)" if c3 else "rung 4: not met in this condition")
        V[c] = dict(rung=rung, claim1=c1, A1=a1, claim2=c2, claim3=c3)
        say(f"  {c.upper():6s} {rung}")
        say(f"         per seed 0/1/2: S1 {'/'.join(str(S[s][c]['S1_n']) for s in S)} of 4 | B1 {'/'.join(P(S[s][c]['B1']) for s in S)} | A1 {'/'.join(P(S[s][c]['A1']) for s in S)}"
            f" | Claim 2 {'/'.join(P(S[s][c]['claim2']) for s in S)} | Claim 3 {'/'.join(P(S[s][c]['claim3']) for s in S)}"
            f" (failed T rules: {'/'.join(','.join(k for k in ('T1', 'T2', 'T3', 'T4', 'T5', 'T6', 'T7', 'T8') if not S[s][c][k]) or '-' for s in S)})")
    for name, a, b in (("H-carry", "carrying the bank into an unseen family HARMS", "HELPS"), ("H-build", "the bank HELPS build Q", "the bank DEGRADES Q"),
                       ("H-mark", "per-family-start resets DEGRADE Q", "per-family-start resets IMPROVE Q"))[:3 if "marked" in CONDS else 2]:
        ts = [S[s]["H"][name] for s in S]
        v = a if all(pos(t) for t in ts) else b if all(neg(t) for t in ts) else "no material contribution" if name == "H-build" else "no material effect"
        V[name] = v
        say(f"  {name}: {v} | per seed " + " ; ".join(f3(t) for t in ts))
    out["verdicts"] = V
    open(f"{R8}/report.txt", "w").write("\n".join(L) + "\n")
    json.dump(out, open(f"{R8}/report.json", "w"), indent=1, default=str)
    print("\n".join(L))


if __name__ == "__main__":
    torch.set_num_threads(1)
    main()
