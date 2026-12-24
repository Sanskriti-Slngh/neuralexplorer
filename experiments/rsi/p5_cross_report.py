"""Report for the paired cross-family lifetime evaluation (p5_cross.py). Usage: .venv/bin/python p5_cross_report.py
-> results/rsi/p5/cross_report.txt

Effect of unrelated prior experience = experienced minus fresh, per stream (identical target family, target tasks and probe),
on early error (probe error after 1-3 examples, / D); 95% interval from 1,000 bootstrap resamples of streams.
Negative = prior experience helps (positive cross-family transfer); positive = it hurts (negative transfer).
"""
import os

import torch

R5 = os.path.normpath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "../../results/rsi/p5"))
KINDS = ("relu", "sine", "relu-wide", "sine-two", "tree")
MODELS = ["p4-bank-0", "p4-bank-1", "p4-bank-2", "p4-bankfix-0", "p4-bankfix-1", "p4-bankfix-2", "p4-om-0", "p4-om-1", "p4-om-2",
          "S", "L", "Lc", "Llate", "Ltrunc", "omS", "omL", "fixS", "fixL",
          *[f"rep-{x}-{s}" for s in (1, 2) for x in ("S", "L", "omL", "fixS", "fixL")]]
REP_ARMS = ("S", "L", "omL", "fixS", "fixL")
name_of = lambda arm, seed: arm if seed == 0 else f"rep-{arm}-{seed}"
NB = 1000
early = lambda e: e[:, 1:4].mean(1)
L = []


def say(*a):
    L.append(" ".join(str(x) for x in a))


def boot(d, g):
    n = len(d)
    bs = d[torch.randint(n, (NB, n), generator=g)].mean(1)
    return d.mean().item(), bs.quantile(0.025).item(), bs.quantile(0.975).item()


def main():
    g = torch.Generator().manual_seed(0)
    say("PAIRED CROSS-FAMILY LIFETIME EVALUATION (same target family, target tasks and probe; only unrelated prior experience differs)")
    say("cells: experienced minus fresh early error, mean [95% CI], over 300 streams; 5k-step arms are single seed (exploratory)")
    for ann in ("unannounced", "announced"):
        say(f"\n== {ann}")
        for name in MODELS:
            p = f"{R5}/cross/{name}.pt"
            if not os.path.exists(p):
                say(f"   {name:13s} missing")
                continue
            r = torch.load(p, weights_only=False)
            for n_t in (0, 4, 12):
                cells, all48 = [], []
                for k in KINDS:
                    f0 = early(r[f"cross:{k}/{ann}/P0/n{n_t}"])
                    d48 = early(r[f"cross:{k}/{ann}/P48/n{n_t}"]) - f0
                    all48.append(d48)
                    m, lo, hi = boot(d48, g)
                    cells.append(f"{k} {m:+.3f}[{lo:+.3f},{hi:+.3f}]")
                d12 = torch.stack([early(r[f"cross:{k}/{ann}/P12/n{n_t}"]) - early(r[f"cross:{k}/{ann}/P0/n{n_t}"]) for k in KINDS]).mean(0)
                m48 = boot(torch.stack(all48).mean(0), g)
                m12 = boot(d12, g)
                fresh = torch.stack([early(r[f"cross:{k}/{ann}/P0/n{n_t}"]).mean() for k in KINDS]).mean().item()
                say(f"   {name:13s} n_t={n_t:2d} fresh {fresh:.3f} | P12-P0 {m12[0]:+.3f} [{m12[1]:+.3f},{m12[2]:+.3f}] | P48-P0 {m48[0]:+.3f} "
                    f"[{m48[1]:+.3f},{m48[2]:+.3f}] | P48 per kind: " + " ".join(cells))
    summary(g)
    open(f"{R5}/cross_report.txt", "w").write("\n".join(L) + "\n")
    print("\n".join(L))


def harm(r, n_t, ann="unannounced"):
    """Per-stream lasting harm P48 - P0, mean of the 5 target kinds."""
    return torch.stack([early(r[f"cross:{k}/{ann}/P48/n{n_t}"]) - early(r[f"cross:{k}/{ann}/P0/n{n_t}"]) for k in KINDS]).mean(0)


def summary(g):
    """Per-seed table for the replicated arms and paired between-arm differences of the harm (identical streams for every model)."""
    say("\n== replication summary: unannounced P48 - P0 (mean of 5 target kinds), per seed")
    R = {}
    for s in (0, 1, 2):
        for arm in REP_ARMS:
            p = f"{R5}/cross/{name_of(arm, s)}.pt"
            if os.path.exists(p):
                R[arm, s] = torch.load(p, weights_only=False)
    for n_t in (0, 4, 12):
        for arm in REP_ARMS:
            cells = []
            for s in (0, 1, 2):
                if (arm, s) in R:
                    m, lo, hi = boot(harm(R[arm, s], n_t), g)
                    cells.append(f"seed {s} {m:+.3f} [{lo:+.3f},{hi:+.3f}]")
                else:
                    cells.append(f"seed {s} missing")
            say(f"   n_t={n_t:2d} {arm:5s} " + " | ".join(cells))
    say("\n== paired between-arm differences of the harm, A - B (negative = A suffers less lasting harm), unannounced")
    for a, b in (("L", "omL"), ("L", "fixL"), ("L", "S"), ("fixL", "fixS"), ("fixL", "omL")):
        for n_t in (0, 4, 12):
            cells = []
            for s in (0, 1, 2):
                if (a, s) in R and (b, s) in R:
                    m, lo, hi = boot(harm(R[a, s], n_t) - harm(R[b, s], n_t), g)
                    cells.append(f"seed {s} {m:+.3f} [{lo:+.3f},{hi:+.3f}]")
                else:
                    cells.append(f"seed {s} missing")
            say(f"   {a:4s} - {b:4s} n_t={n_t:2d} " + " | ".join(cells))


if __name__ == "__main__":
    main()
