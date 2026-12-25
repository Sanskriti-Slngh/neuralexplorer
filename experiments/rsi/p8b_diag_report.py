"""Phase 8b diagnostic report (research/rsi_phase8b_plan.md section 3; separate from every verdict and from the branch decision).
Variable family lengths (var9), four reset schedules: none / genuine / periodic / random. Comparisons D1-D4 on trained Q7, each seed.
Usage: .venv/bin/python p8b_diag_report.py -> results/rsi/p8b/diag/report.txt
"""
import os

import torch

import p6_report as P6
import p6_tasks as W

D = os.path.normpath(os.path.join(P6.R6, "../p8b/diag"))
CLS = W.HELD
SCH = ("none", "genuine", "periodic", "random")
L = []
say = lambda *a: L.append(" ".join(str(x) for x in a))
f3, boot = P6.f3, P6.boot
early = lambda e: e[:, 1:4].mean(1)
curve = lambda e: e[:, 1:11].mean(1)


def X(r, s, h, n=0, met=early, ann="announced", cls=CLS):
    return torch.stack([met(r[f"p8d:{k}/{ann}/{s}/{h}/n{n}"]) for k in cls])


def verdict(ts):
    if all(t[0] <= -0.02 and t[2] < 0 for t in ts):
        return "LOWER error by >= 0.02 on all three seeds"
    if all(t[0] >= 0.02 and t[1] > 0 for t in ts):
        return "HIGHER error by >= 0.02 on all three seeds"
    return "neither"


def main():
    ref = P6.load(f"{D}/refs.pt")
    say("PHASE 8b DIAGNOSTIC (separate; enters no verdict and no branch decision). Variable family lengths 2-6 (worlds var9), N = 300 per class.")
    say("Bank reset schedules: none | genuine (every true family start, incl. the target entry) | periodic (every 4 positions, random phase) | random (matched count).")
    s0 = P6.load(f"{D}/Q7_0.pt")
    for s in ("R_genuine", "R_periodic", "R_random"):
        R = torch.cat([s0[f"sched:{k}/{s}"] for k in CLS])
        G = torch.cat([s0[f"sched:{k}/R_genuine"] for k in CLS])
        say(f"   {s[2:]:8s} resets per stream {R.sum(1).float().mean():.2f} | at a genuine boundary {((R & G).sum() / R.sum()).item():.3f}"
            f" | at the target entry {R[:, 48].float().mean():.3f} | inside the target family (49-60) {R[:, 49:].sum(1).float().mean():.2f}")
    A = {(a, s): P6.load(f"{D}/{a}_{s}.pt") for a in ("Q7", "N7", "Q7init") for s in (0, 1, 2)}
    cells = (("n_t = 0, examples 1-3", 0, early), ("n_t = 0, examples 1-10", 0, curve), ("n_t = 4, examples 1-3", 4, early), ("n_t = 12, examples 1-3", 12, early))
    for ann in ("announced", "unannounced"):
        say(f"\n######## {ann.upper()}" + ("  (pre-registered comparisons)" if ann == "announced" else "  (reported)"))
        for name, a, b in (("D1", "genuine", "none"), ("D2", "genuine", "periodic"), ("D3", "genuine", "random"), ("D4", "periodic", "random")):
            say(f"  {name}: e({a}) - e({b}), trained Q7, same-world history")
            for cn, n, met in cells:
                ts = []
                for s in (0, 1, 2):
                    g = torch.Generator().manual_seed(9100 + 10 * s + n)
                    r = A[("Q7", s)]
                    ts.append(boot(X(r, a, "same48", n, met, ann) - X(r, b, "same48", n, met, ann), g))
                say(f"     {cn:22s} " + " ; ".join(f3(t) for t in ts) + f"   -> {verdict(ts)}")
        say(f"  absolute early error (examples 1-3), averages of seeds 0-2, history none / same-world / different-world:")
        for n in (0, 4, 12):
            ag = lambda key: torch.stack([early(ref[f"{k}/{key}"]) for k in CLS]).mean().item()
            say(f"   n_t = {n:2d} | AGOP none {ag(f'agop/same/P0/n{n}'):.3f} same {ag(f'agop/same/P48/n{n}'):.3f} diff {ag(f'agop/diff/P48/n{n}'):.3f}"
                + (f" | fresh GP {ag('fresh'):.3f} | oracle {ag('oracle'):.3f}" if n == 0 else ""))
            for a in ("Q7", "N7", "Q7init"):
                say(f"     {a:6s} " + " | ".join(f"{sc}: " + " / ".join(f"{sum(X(A[(a, s)], sc, h, n, early, ann).mean().item() for s in (0, 1, 2)) / 3:.3f}" for h in ("P0", "same48", "diff48")) for sc in SCH))
        say(f"  examples 1-10 at n_t = 0, same-world history: " + " | ".join(
            f"{a} " + " ".join(f"{sc} {sum(X(A[(a, s)], sc, 'same48', 0, curve, ann).mean().item() for s in (0, 1, 2)) / 3:.3f}" for sc in SCH) for a in ("Q7", "N7")))
        say(f"  Delta = e(same48) - e(no history), trained Q7, examples 1-3, per seed: " + " | ".join(
            f"{sc}: " + "/".join(f"{(X(A[('Q7', s)], sc, 'same48', 0, early, ann) - X(A[('Q7', s)], sc, 'P0', 0, early, ann)).mean():+.3f}" for s in (0, 1, 2)) for sc in SCH))
    open(f"{D}/report.txt", "w").write("\n".join(L) + "\n")
    print("\n".join(L))


if __name__ == "__main__":
    torch.set_num_threads(1)
    main()
