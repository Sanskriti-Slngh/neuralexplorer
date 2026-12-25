"""Phase 7 by-cell table: absolute early error and matched gains at every n_t, with the different-world and untrained controls.
Addendum 2026-12-24 checks 1, 2, 5, 6. Pre-registered rules live in p7_report.py; nothing here changes a rule or a verdict.

n_t counts TARGET-FAMILY TASKS read before the probe (p4_tasks.SHORT = 5 examples each), not examples:
n_t = 0 / 4 / 12 means 0 / 20 / 60 examples of the held-out family already seen. Only n_t = 0 is transfer to a family the
lifetime has never seen; n_t > 0 is a new task drawn from a family the lifetime has by then experienced.
AGOP reference: same streams, same 48-task prefix and same n_t target tasks (p6_refs: Ap[:, PMAX-P:].sum(1) + At[:, :n_t].sum(1)),
so g and g_c isolate the same thing at each cell: the effect of the 48-task same-world prefix with target history held fixed.

Usage: RSI_OUT=<p4 dir> .venv/bin/python p7_cells.py [OUT.txt] [REFS_DIR] [ARM=PATH ...]
"""
import os
import sys

import torch

import p4_tasks as T
import p6_report as P6
import p6_tasks as W
import p7_report as R

L = []
say = lambda *a: (print(*a, flush=True), L.append(" ".join(str(x) for x in a)))


def main(out_path, refs_dir, arms):
    g = torch.Generator().manual_seed(7)
    ref = P6.load(f"{refs_dir}/refs.pt")
    A = {k: P6.load(p) for k, p in arms.items()}
    A = {k: v for k, v in A.items() if v is not None}
    say("PHASE 7 BY-CELL TABLE (secondary, no pre-registered rule applies here; single seed unless stated).")
    say(f"Streams: evaluation worlds '{W.CROSS_TAG}'. Refs: {refs_dir}. Announced; 4 held-out classes; early error = probe examples 1-3, / D.")
    say(f"n_t = TARGET-FAMILY TASKS before the probe, {T.SHORT} examples each -> " +
        ", ".join(f"n_t={n} is {n * T.SHORT} examples" for n in (0, 4, 12)) + ".")
    say("n_t = 0: transfer to an unseen family. n_t = 4, 12: a new task inside a family the lifetime has already experienced.\n")
    for n in (0, 4, 12):
        ag0 = torch.stack([P6.early(ref[f"{c}/agop/same/P0/n{n}"]) for c in R.CLS])
        ag48 = torch.stack([P6.early(ref[f"{c}/agop/same/P48/n{n}"]) for c in R.CLS])
        agd = torch.stack([P6.early(ref[f"{c}/agop/diff/P48/n{n}"]) for c in R.CLS])
        fresh = torch.stack([P6.early(ref[f"{c}/fresh"]) for c in R.CLS])
        orac = torch.stack([P6.early(ref[f"{c}/oracle"]) for c in R.CLS])
        kind = "TRANSFER to an unseen family" if n == 0 else f"a new task after {n * T.SHORT} examples of the family"
        say(f"-- n_t = {n} ({n * T.SHORT} target-family examples seen): {kind}")
        say(f"   refs: fresh GP {fresh.mean():.3f} | oracle {orac.mean():.3f} | AGOP P0 {ag0.mean():.3f} same48 {ag48.mean():.3f} "
            f"diff48 {agd.mean():.3f} | g_c {(ag0 - ag48).mean():+.3f}")
        say(f"   {'arm':7s} {'P0':>6s} {'same48':>7s} {'diff48':>7s} | {'gain g':>7s} | g - g_c            | same48 - AGOP same48")
        for a, r in A.items():
            p0, s48, d48 = R.E(r, "P0", n_t=n), R.E(r, "same48", n_t=n), R.E(r, "diff48", n_t=n)
            say(f"   {a:7s} {p0.mean():6.3f} {s48.mean():7.3f} {d48.mean():7.3f} | {(p0 - s48).mean():+7.3f} | "
                f"{P6.f3(P6.boot((p0 - s48) - (ag0 - ag48), g)):18s} | {P6.f3(P6.boot(s48 - ag48, g))}")
        say("   same-world vs different-world prefix (world effect, e(diff48) - e(same48)):")
        for a, r in A.items():
            say(f"   {a:7s} {P6.f3(P6.boot(R.E(r, 'diff48', n_t=n) - R.E(r, 'same48', n_t=n), g))}")
        if "Q7" in A and "Q7init" in A:
            say(f"   training effect on the same mechanism, Delta(Q7) - Delta(Q7init): "
                f"{P6.f3(P6.boot(R.delta(A['Q7'], n_t=n) - R.delta(A['Q7init'], n_t=n), g))}")
        say("")
    os.makedirs(os.path.dirname(os.path.abspath(out_path)), exist_ok=True)
    open(out_path, "w").write("\n".join(L) + "\n")


if __name__ == "__main__":
    torch.set_num_threads(1)
    a = [x for x in sys.argv[1:] if "=" not in x]
    out = a[0] if a else f"{R.R7}/cells.txt"
    refs = a[1] if len(a) > 1 else P6.R6
    arms = dict(x.split("=", 1) for x in sys.argv[1:] if "=" in x) or {
        "Q7": f"{R.R7}/cross/Q7.pt", "Q7r": f"{R.R7}/cross/Q7r.pt", "N7": f"{R.R7}/cross/N7.pt",
        "Q7init": f"{R.R7}/cross/Q7init.pt", "L6": f"{P6.R6}/cross/L6.pt"}
    main(out, refs, arms)
