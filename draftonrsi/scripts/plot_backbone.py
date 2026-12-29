"""Figures for the Task 2 pilot report (static PNGs, light surface, validated slots 1-3)."""
import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
BLUE, ORANGE, AQUA = "#257de0", "#f47230", "#00b894"
TEXT, TEXT2, GRID = "#191919", "#666666", "#e6e6e6"
plt.rcParams.update({"font.size": 9, "axes.edgecolor": TEXT2, "axes.labelcolor": TEXT, "xtick.color": TEXT2,
                     "ytick.color": TEXT2, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6, "lines.linewidth": 2})


def main(run):
    run = ROOT / run
    log = json.loads((run / "log.json").read_text())
    ev = json.loads((run / "eval.json").read_text())
    figs = run / "figures"; figs.mkdir(exist_ok=True)

    # 1. training curves
    tr = log["train"]
    fig, ax = plt.subplots(1, 2, figsize=(9, 3.2))
    ax[0].plot([r["step"] for r in tr], [r["loss"] for r in tr], color=BLUE)
    ax[0].set_yscale("log"); ax[0].set_xlabel("step"); ax[0].set_ylabel("training loss (depth-weighted)")
    ax[0].set_title("Training loss", loc="left", color=TEXT)
    va = log["val"]
    cols = {1: "#9dc8f7", 4: "#519ced", 16: "#1757ac"}  # one hue, light -> dark = more loops
    for dpt, c in cols.items():
        xs = [r["t"] / 60 for r in va]; ys = [r[f"exact@{dpt}"] for r in va]
        ax[1].plot(xs, ys, color=c, marker="o", ms=4)
        ax[1].annotate(f"{dpt} loop{'s' if dpt > 1 else ''}", (xs[-1], ys[-1]), xytext=(5, 0),
                       textcoords="offset points", va="center", color=TEXT, fontsize=8)
    ax[1].set_xlabel("training minutes"); ax[1].set_ylabel("instval exact-grid accuracy")
    ax[1].set_title("Instance validation (familiar families)", loc="left", color=TEXT)
    ax[1].set_xlim(0, max(r["t"] for r in va) / 60 * 1.18)
    fig.tight_layout(); fig.savefig(figs / "training_curves.png", dpi=150); plt.close(fig)

    # 2. accuracy vs loops
    fig, ax = plt.subplots(1, 2, figsize=(9, 3.2))
    sets = [("instval", "instance val (familiar)", BLUE), ("heldout", "held-out instances (familiar)", ORANGE),
            ("devval", "dev families (unfamiliar)", AQUA)]
    for k, (metric, lab) in enumerate([("exact", "exact-grid accuracy"), ("cell", "cell accuracy")]):
        ends = []
        for name, label, c in sets:
            o = ev[name]["overall"]
            ys = [o[f"loops={t}"][metric] for t in range(1, 17)]
            ax[k].plot(range(1, 17), ys, color=c, marker="o", ms=3, label=label)
            ends.append([ys[-1], label])
            best = max(v[metric] for kk, v in o.items() if kk.startswith("base:"))
            ax[k].axhline(best, color=c, lw=1, ls=(0, (3, 3)))
        lo, hi = ax[k].get_ylim(); gap = 0.06 * (hi - lo)
        ends.sort()
        for i in range(1, len(ends)):  # spread end labels so they never collide
            ends[i][0] = max(ends[i][0], ends[i - 1][0] + gap)
        raw = [ev[n]["overall"]["loops=16"][metric] for n, _, _ in sets]
        if max(raw) - min(raw) < gap:  # tied lines: a legend is clearer than stacked labels
            ax[k].legend(frameon=False, fontsize=7, loc="center right")
        else:
            for y, label in ends:
                ax[k].annotate(label, (16, y), xytext=(5, 0), textcoords="offset points", va="center", fontsize=7, color=TEXT)
        ax[k].set_xscale("log", base=2); ax[k].set_xticks([1, 2, 4, 8, 16]); ax[k].set_xticklabels([1, 2, 4, 8, 16])
        ax[k].set_xlabel("reasoning loops at test time"); ax[k].set_ylabel(lab); ax[k].set_xlim(0.9, 60)
        ax[k].set_title(f"{lab.capitalize()} vs loops (dashed: best trivial baseline)", loc="left", color=TEXT, fontsize=8)
    fig.tight_layout(); fig.savefig(figs / "accuracy_vs_loops.png", dpi=150); plt.close(fig)

    # 3. per-family exact@1 vs exact@16
    fig, ax = plt.subplots(1, 2, figsize=(9, 5.2), gridspec_kw={"width_ratios": [3, 1]})
    for k, name in enumerate(["heldout", "devval"]):
        pf = ev[name]["per_family"]
        fams = sorted(pf, key=lambda f: pf[f]["loops=16"]["exact"])
        y = np.arange(len(fams))
        a1 = [pf[f]["loops=1"]["exact"] for f in fams]; a16 = [pf[f]["loops=16"]["exact"] for f in fams]
        for yy, x1, x2 in zip(y, a1, a16):
            ax[k].plot([x1, x2], [yy, yy], color=GRID, lw=2, zorder=1)
        ax[k].scatter(a1, y, color="#9dc8f7", s=30, zorder=2, label="1 loop", edgecolor="white", linewidth=1)
        ax[k].scatter(a16, y, color="#1757ac", s=30, zorder=3, label="16 loops", edgecolor="white", linewidth=1)
        ax[k].set_yticks(y); ax[k].set_yticklabels([f[4:14] for f in fams], fontsize=7)
        ax[k].set_xlim(-0.02, 1.02); ax[k].set_xlabel("exact-grid accuracy")
        ax[k].set_title("Held-out instances, 24 familiar families" if k == 0 else "Dev families (unfamiliar)",
                        loc="left", color=TEXT, fontsize=9)
    ax[0].legend(frameon=False, loc="lower right", fontsize=8)
    fig.tight_layout(); fig.savefig(figs / "per_family_loops.png", dpi=150); plt.close(fig)
    print("figures ->", figs)


if __name__ == "__main__":
    main(sys.argv[1])
