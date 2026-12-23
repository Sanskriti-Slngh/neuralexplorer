"""Writes the Phase 2 job lists.  Usage: python p2_lists.py tune|main|double|eval|curves SHORT [ARCH ...]"""
import glob
import json
import os
import sys

OUT = os.path.normpath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "../../results/rsi/p2"))
ARCHS, RATES, SEEDS = ("srwm", "delta", "tf"), ("0.0003", "0.001", "0.003"), (0, 1, 2)
TUNE_SEED = 9  # not used anywhere else


def chosen():
    """Learning rate with the lowest validation loss on training kinds."""
    best = {}
    for a in ARCHS:
        val = {r: json.load(open(f"{OUT}/tune_{a}_{r}/done.json"))["val"][-1][1] for r in RATES}
        best[a] = min(val, key=val.get)
        print(a, val, "->", best[a], file=sys.stderr)
    return best


def train(name, a, cond, seed, steps, lr, short):
    return f"{name}/done.json | p2_train.py {a} {cond} {seed} {steps} {lr} {short} {{P2}}/{name}"


def main():
    what, short, archs = sys.argv[1], sys.argv[2], sys.argv[3:] or ARCHS
    if what == "tune":
        rows = [train(f"tune_{a}_{r}", a, "switch", TUNE_SEED, 5000, r, short) for a in ARCHS for r in RATES]
    elif what in ("main", "double"):
        lr, steps = chosen(), 20000 if what == "main" else 40000
        conds = ("switch", "stay") if what == "main" else ("switch",)
        rows = [train(f"{what}_{a}_{c}_{s}", a, c, s, steps, lr[a], short) for s in SEEDS for c in conds for a in archs]
    else:
        rows = []
        for d in sorted(glob.glob(f"{OUT}/main_*/done.json") + glob.glob(f"{OUT}/double_*/done.json")):
            n = os.path.basename(os.path.dirname(d))
            w = sorted(glob.glob(os.path.dirname(d) + "/step_*.pt"))
            for f in (w[-1:] if what == "eval" else w):
                o = f"{n}/eval.pt" if what == "eval" else f"{n}/curve_{os.path.basename(f)[5:]}"
                rows.append(f"{o} | p2_eval.py {n.split('_')[1]} {short} {f} {{P2}}/{o}" + (" quick" if what == "curves" else ""))
    print("\n".join(rows))


if __name__ == "__main__":
    main()
