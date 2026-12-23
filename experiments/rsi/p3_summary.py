"""Editor swaps and fresh-family robustness: summary tables.  Usage: RSI_OUT=<p3> .venv/bin/python p3_summary.py"""
import glob
import os

import torch

from p3_model import P3

early = lambda e: e[:, 1:4].mean(1)  # per-stream early error from [N, 7]


def boot_mean(x, R=1000, seed=0):
    g = torch.Generator().manual_seed(seed)
    idx = torch.randint(len(x), (R, len(x)), generator=g)
    m = x[idx].mean(1)
    return x.mean().item(), m.quantile(0.025).item(), m.quantile(0.975).item()


def swaps():
    print("=== Editor swap: early error on a new task of the same family (linked: a new family of the stream)")
    print("    strategy effect = error(S fresh) - error(S experienced), same knowledge K; second-order = error(writer fresh) - error(writer experienced)")
    for v in ("full", "gate", "rate", "const"):
        fs = [f"{P3}/main_{v}_switch_{s}/swap.pt" for s in (0, 1, 2)]
        if not all(os.path.exists(f) for f in fs):
            continue
        R = [torch.load(f, weights_only=False) for f in fs]
        for test in R[0]:
            r = [x[test] for x in R]
            fresh = sum(early(x["Kfresh/Sfresh"]).mean().item() for x in r) / 3
            row = []
            for K in ("Kfresh", "Kexp"):
                d = [boot_mean(early(x[f"{K}/Sfresh"]) - early(x[f"{K}/Sexp"])) for x in r]
                row.append(f"{K}: " + "/".join(f"{100 * a / fresh:.0f}[{100 * lo / fresh:.0f},{100 * hi / fresh:.0f}]" for a, lo, hi in d))
            kn = sum((early(x["Kfresh/Sexp"]) - early(x["Kexp/Sexp"])).mean().item() for x in r) / 3
            line = f"{v:6s} {test:20s} strategy effect, % of fresh early error, seeds 0/1/2: {row[0]}  {row[1]} | knowledge effect {100 * kn / fresh:.0f}%"
            if "writer_exp" in r[0]:
                d = [boot_mean(early(x["writer_fresh"]) - early(x["writer_exp"])) for x in r]
                line += " | second-order " + "/".join(f"{100 * a / fresh:.1f}[{100 * lo / fresh:.1f},{100 * hi / fresh:.1f}]" for a, lo, hi in d)
            print(line)


def fresh():
    print("\n=== Fresh families (never seen by any model or ideal): gain after 4 and 12 tasks (% of fresh early error);"
          " harm after 8 training-kind tasks (announced early %, unannounced settled)")
    files = sorted(glob.glob(f"{P3}/fresh/*.pt"))
    groups = {}
    for f in files:
        n = os.path.basename(f)[:-3]
        groups.setdefault(n.rsplit("_", 1)[0] if n[-1].isdigit() else n, []).append(torch.load(f, weights_only=False))
    kinds = ("volume", "offset-plane", "three-lines", "axis-lines")
    for name, rs in groups.items():
        cells = []
        for k in kinds:
            w = [r[f"within:{k}"][:, :, 1].mean(0) for r in rs]
            g4 = "/".join(f"{100 * (1 - x[1] / x[0]):.0f}" for x in w)
            g12 = "/".join(f"{100 * (1 - x[2] / x[0]):.0f}" for x in w)
            ann = [sum((r[f"switch:{o}/{k}/announced"][:, 1, 1].mean() / r[f"switch:{o}/{k}/announced"][:, 0, 1].mean() - 1).item()
                       for o in ("line", "plane", "mean")) / 3 for r in rs]
            un = [sum((r[f"switch:{o}/{k}/unannounced"][:, 1, 2] - r[f"switch:{o}/{k}/unannounced"][:, 0, 2]).mean().item()
                      for o in ("line", "plane", "mean")) / 3 for r in rs]
            ent = "/".join(f"{r[f'within:{k}'][:, 0, 2].mean():.3f}" for r in rs)
            cells.append(f"{k}: fresh-settled {ent} gain4 {g4} gain12 {g12} harm {'/'.join(f'{100 * a:.1f}' for a in ann)}% {'/'.join(f'{u:+.3f}' for u in un)}")
        print(f"{name:14s} " + "\n               ".join(cells))


if __name__ == "__main__":
    swaps()
    fresh()
