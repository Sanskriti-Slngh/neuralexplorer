"""Overnight continuation report: Branch 3 (late-weighted objective pilot) and supplementary evaluation-only diagnostics.
Usage: .venv/bin/python p5_branch_report.py  -> results/rsi/p5/branch_report.txt

Everything here is single-seed for the pilots (seed 0) and exploratory. The branch was selected by p5_branch.py with the rule
fixed in research/rsi_phase5_branches.md; the measures in sections B-D were chosen after seeing the Part 1 and pilot results
(post hoc) and are labelled so. Evaluation streams are seeded per stream by name, so all arms see identical streams and the
bootstrap below resamples streams jointly (paired).
"""
import json
import os

import torch

from p5_report import BKINDS, POINTS, R5, P4, bayes, early, load, settled

KS = ("relu", "sine", "relu-wide", "sine-two")
LATE = [POINTS.index(n) for n in (25, 50, 100)]
NB = 1000
L = []


def say(*a):
    L.append(" ".join(str(x) for x in a))


ARMS = {"S": (f"{P4}/diag5k/main_p4-bankAI_0", f"{R5}/eval/p4-bankAI-0_5k.pt", "60-example streams, full gradient"),
        "L": (f"{R5}/pilot/L_0", f"{R5}/eval/pilot-L-0.pt", "480-example streams, same hazard, full gradient"),
        "Lc": (f"{R5}/pilot/Lc_0", f"{R5}/eval/pilot-Lc-0.pt", "480-example streams, family runs matched to S"),
        "Llate": (f"{R5}/pilot/Llate_0", f"{R5}/eval/pilot-Llate-0.pt", "480-example streams as L, late-weighted loss")}


def gain(e):
    """e [N, P, 11] -> per-stream early error [N, P]."""
    return early(e)


def curve(e):
    ea = early(e).mean(0)
    return ea, 100 * (ea[0] - ea) / ea[0]


def paired(eA, eB, g, fn):
    """Bootstrap over streams of fn(eA[idx], eB[idx]) -> (point, lo, hi)."""
    pt = fn(eA, eB)
    n = eA.shape[0]
    bs = torch.tensor([fn(eA[i], eB[i]) for i in torch.randint(n, (NB, n), generator=g)])
    return pt, bs.quantile(0.025).item(), bs.quantile(0.975).item()


def dgain(eA, eB):
    """Mean over n = 25, 50, 100 of (gain% of A - gain% of B); each arm's gain relative to its own fresh error."""
    ga = [(lambda m: 100 * (m[0] - m) / m[0])(early(x).mean(0)) for x in (eA, eB)]
    return (ga[0] - ga[1])[LATE].mean().item()


def derr(eA, eB):
    """Mean over n = 25, 50, 100 of absolute early-error difference A - B (negative = A better)."""
    return (early(eA).mean(0) - early(eB).mean(0))[LATE].mean().item()


def main():
    g = torch.Generator().manual_seed(0)
    br = json.load(open(f"{R5}/branch.json"))
    say("PHASE 5 OVERNIGHT CONTINUATION (single seed for all pilots: exploratory)")
    say(f"== A. Branch selection (rule fixed before pilot evaluation, research/rsi_phase5_branches.md): branch {br['branch']}")
    say(f"   dU = {br['dU']:.1f} points, 95% interval [{br['dU_ci'][0]:.1f}, {br['dU_ci'][1]:.1f}]; L gain% by n {br['G']}; "
        f"decline (peak over n<=50 minus n=100) {br['decline']:.1f}; rise {br['rise']:.1f}")
    say("   Branch 1 needed dU >= 10 AND lower bound > 0 AND decline < 5: the point estimate passed, the interval did not.")
    say("   Branch 2 needed L's decline >= 5: L does not decline. -> Branch 3 (late-weighted objective pilot).")

    say("\n== B. Bayes reference sanity (post hoc): U's denominator e(0) - B_train(n)")
    for k in BKINDS:
        b = bayes(k)
        bk, bt = early(b["B_kind"]).mean(0), early(b["B_train"]).mean(0)
        up = max((bk[i] - bk[:i].min()).item() for i in range(1, len(POINTS)))
        say(f"   {k:9s} B_kind early {[round(v, 3) for v in bk.tolist()]} largest rise above its running minimum {up:+.3f}"
            f" -> {'NOT monotone: reference not converged for this kind' if up > 0.03 else 'monotone within 0.03'}")
    say("   An exact Bayes learner under its own prior cannot get worse in expectation with more data; rises mean the particle")
    say("   reference is unreliable there (relu, relu-wide, sine-two at mid n). With e(0) - B_train(n) near 0 or negative, U and dU")
    say("   are ratios with unstable denominators, which is why dU's interval is several hundred points wide.")

    E = {a: load(e) for a, (_, e, _) in ARMS.items()}
    say("\n== C. Pilot arms: compute, observation budget, adaptation (500 streams per kind)")
    for a, (d, e, desc) in ARMS.items():
        j = json.load(open(f"{d}/done.json")) if os.path.exists(f"{d}/done.json") else None
        if j is None:
            say(f"   {a:6s} ({desc}): not finished")
            continue
        say(f"   {a:6s} {desc}: objective {j.get('objective', 'full')} | cpu h {j['cpu_seconds'] / 3600:.2f} | examples {j.get('examples_seen', 96 * 60 * j['steps']):,} | "
            f"final val (Phase 4 60-ex streams) {j['val'][-1][1]}")
    for k in KS + ("tree",):
        for a, e in E.items():
            if e is None:
                continue
            ea, gp = curve(e[f"within:{k}"]["err"])
            say(f"   {k:9s} {a:6s} early {[round(v, 3) for v in ea.tolist()]} gain% {[round(v, 1) for v in gp.tolist()]}")

    say("\n== D. Paired arm differences (post hoc measures; bootstrap over the same 500 streams; mean over n = 25, 50, 100)")
    say("   dGain = difference in gain % of own fresh error (positive = first arm adapts more)")
    say("   dErr  = difference in absolute early error (negative = first arm better)")
    pairs = [("L", "S"), ("Lc", "S"), ("L", "Lc"), ("Llate", "L"), ("Llate", "S")]
    for A, Bn in pairs:
        if E.get(A) is None or E.get(Bn) is None:
            continue
        parts = []
        dg_all, de_all = [], []
        for k in KS:
            eA, eB = E[A][f"within:{k}"]["err"], E[Bn][f"within:{k}"]["err"]
            pg = paired(eA, eB, g, dgain)
            pe = paired(eA, eB, g, derr)
            dg_all.append(pg[0]), de_all.append(pe[0])
            parts.append(f"{k} dGain {pg[0]:+.1f} [{pg[1]:+.1f},{pg[2]:+.1f}] dErr {pe[0]:+.3f} [{pe[1]:+.3f},{pe[2]:+.3f}]")
        say(f"   {A} vs {Bn}: mean of 4 kinds dGain {sum(dg_all) / 4:+.1f}, dErr {sum(de_all) / 4:+.3f}")
        for p in parts:
            say(f"      {p}")
    say("   fresh (n = 0) early error, mean of 4 kinds: " + ", ".join(
        f"{a} {sum(early(E[a][f'within:{k}']['err']).mean(0)[0].item() for k in KS) / 4:.3f}" for a in E if E[a] is not None))

    say("\n   writes per task end (relative to |W|), task bins 1-4, 5-12, 13-25, 26-50, 51-100, mean of 4 kinds:")
    bins = [(0, 4), (4, 12), (12, 25), (25, 50), (50, 99)]
    for a, e in E.items():
        if e is None:
            continue
        for key in ("dW_inplace", "drift"):
            v = torch.stack([e[f"write:{k}"][key] for k in KS]).mean(0)
            say(f"   {a:6s} {key:10s} {[round(v[x:y].mean().item(), 4) for x, y in bins]}")
    say("   negative transfer (mean over old relu/tree/sine and new relu-wide/sine-two/tree-deep/mixture), n_old 4, 12, 50, 100:")
    for a, e in E.items():
        if e is None:
            continue
        for ann in ("announced", "unannounced"):
            x = torch.stack([e[f"switch:{o}/{n}/{ann}"]["err"] for o in ("relu", "tree", "sine") for n in ("relu-wide", "sine-two", "tree-deep", "mixture")])
            ea, sa = early(x).mean((0, 1)), settled(x).mean((0, 1))
            say(f"   {a:6s} {ann:11s}", " ".join(f"{100 * (ea[i] - ea[0]) / ea[0]:+.1f}%/{sa[i] - sa[0]:+.3f}" for i in range(1, 5)))

    say("\n== E. Supplementary evaluation-only diagnostics of the decline (not the selected branch; no training; weights unchanged)")
    say("   variants: cap = editor count inputs clamped to training range (N<=12, slot counts<=13); freeze-X from task 25 on keeps")
    say("   X unchanged at task ends (adapter = A,B; prior = mu,Sig; alloc = no slot resets, i.e. fix A; a no-op for bankAI models).")
    say("   gain % of own fresh error at n = 12, 25, 50, 100, mean of relu/sine/relu-wide/sine-two; decline = max(n<=50) - n=100")
    base = {"p4-bank-0": f"{R5}/eval/p4-bank-0.pt", "p4-bank-1": f"{R5}/eval/p4-bank-1.pt", "p4-bank-2": f"{R5}/eval/p4-bank-2.pt",
            "S": ARMS["S"][1], "L": ARMS["L"][1], "Lc": ARMS["Lc"][1]}
    out = {}
    for m, bp in base.items():
        for v in ("base", "cap", "freeze-adapter", "freeze-prior", "freeze-alloc"):
            e = load(bp) if v == "base" else load(f"{R5}/diag/{m}.{v}.pt")
            if e is None:
                say(f"   {m:10s} {v:15s} missing")
                continue
            G = torch.stack([curve(e[f"within:{k}"]["err"])[1] for k in KS]).mean(0)
            ea = torch.stack([early(e[f"within:{k}"]["err"]).mean(0) for k in KS]).mean(0)
            peak = max(G[POINTS.index(n)].item() for n in (4, 8, 12, 25, 50))
            x = torch.stack([e[f"switch:{o}/{n}/unannounced"]["err"] for o in ("relu", "tree", "sine") for n in ("relu-wide", "sine-two", "tree-deep", "mixture")])
            h = early(x).mean((0, 1))
            harm = 100 * (h[4] - h[0]) / h[0]
            out[(m, v)] = dict(G=G, ea=ea, decline=peak - G[-1].item(), harm=harm.item())
            say(f"   {m:10s} {v:15s} gain% {[round(G[POINTS.index(n)].item(), 1) for n in (12, 25, 50, 100)]} early@100 {ea[-1]:.3f} "
                f"decline {peak - G[-1].item():+.1f} | unannounced harm after 100 old tasks {harm:+.1f}%")
    # bank seeds averaged
    for v in ("base", "cap", "freeze-adapter", "freeze-prior", "freeze-alloc"):
        r = [out.get((f"p4-bank-{s}", v)) for s in range(3)]
        if all(r):
            say(f"   bank mean  {v:15s} gain%@100 {sum(x['G'][-1].item() for x in r) / 3:.1f} decline {sum(x['decline'] for x in r) / 3:+.1f} "
                f"harm {sum(x['harm'] for x in r) / 3:+.1f}% (per seed decline {[round(x['decline'], 1) for x in r]})")

    open(f"{R5}/branch_report.txt", "w").write("\n".join(L) + "\n")
    print("\n".join(L))


if __name__ == "__main__":
    main()
