"""Learning-curve figure for the doubled (40,000-step, `switch`) runs.
Usage: .venv/bin/python p2_figures.py  -> results/rsi/p2/curves_double.png
Lines are the mean over 3 seeds; the band spans the lowest and highest seed. Dashed lines are the training-kinds ideal."""
import glob
import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

from p2_lists import OUT, SEEDS
from p2_tasks import HELD_OUT

NETS = (("tf", "Transformer", "#257de0"), ("delta", "DeltaNet", "#f47230"), ("srwm", "SRWM", "#00b894"))
INK, INK2, GRID = "#191919", "#666666", "#e6e6e6"


def ideal_gain(test):
    """Training-kinds ideal: share of fresh early error removed after 12 tasks."""
    x = torch.load(glob.glob(f"{OUT}/ideal_{test.split(':')[0]}_{test.split(':')[1]}.pt")[0], weights_only=False)["tests"][test]
    e = x["train"][..., 1:4].mean(-1).mean(0)
    return 100 * (1 - e[-1] / e[0]).item()


def series(arch):
    early = lambda t: t[..., 1:4].mean(-1)
    gain = lambda t: 100 * (1 - early(t)[-1] / early(t)[0]).item()
    out = {}
    for s in SEEDS:
        d = f"{OUT}/double_{arch}_switch_{s}"
        val = dict((st, v) for st, v in json.load(open(f"{d}/done.json"))["val"])
        for f in sorted(glob.glob(f"{d}/curve_*.pt")):
            st = int(os.path.basename(f)[6:12])
            c = torch.load(f, weights_only=False)
            row = {"val": val[st], "line": gain(c["within"]["line"]), "plane": gain(c["within"]["plane"]),
                   "two-lines": gain(c["within"]["two-lines"]), "ellipse": gain(c["linked"]["ellipse"]),
                   "harm": np.mean([(c["switch"][f"line/{k}/unannounced"][1, 6] - c["switch"][f"line/{k}/unannounced"][0, 6]).item()
                                    for k in HELD_OUT])}
            for k, v in row.items():
                out.setdefault(k, {}).setdefault(st, []).append(v)
    return out


def main():
    data = {a: series(a) for a, _, _ in NETS}
    panels = [("val", "Validation loss, training kinds", None, None),
              ("line", "Gain after 12 tasks: line (trained), %", ideal_gain("within:line"), None),
              ("plane", "Gain after 12 tasks: plane (trained), %", ideal_gain("within:plane"), None),
              ("two-lines", "Gain after 12 tasks: two-lines (held out), %", ideal_gain("within:two-lines"), None),
              ("ellipse", "Gain after 4 linked families: ellipse (held out), %", ideal_gain("linked:ellipse"), None),
              ("harm", "Added settled error after 8 line tasks,\nunannounced switch to a held-out kind", None, 0.05)]
    plt.rcParams.update({"font.size": 9, "axes.edgecolor": GRID, "axes.labelcolor": INK2, "xtick.color": INK2, "ytick.color": INK2,
                         "text.color": INK})
    fig, axes = plt.subplots(2, 3, figsize=(12, 6.6), facecolor="white")
    for ax, (key, title, ideal, bar) in zip(axes.flat, panels):
        for arch, name, color in NETS:
            st = sorted(data[arch][key])
            v = np.array([data[arch][key][s] for s in st])
            x = np.array(st) / 1000
            ax.fill_between(x, v.min(1), v.max(1), color=color, alpha=0.15, linewidth=0)
            ax.plot(x, v.mean(1), color=color, linewidth=2, label=name)
            if key == "val":
                ax.annotate(name, (x[-1], v.mean(1)[-1]), xytext=(4, 0), textcoords="offset points", va="center", color=INK, fontsize=8)
        if ideal is not None:
            ax.axhline(ideal, color=INK2, linestyle="--", linewidth=1)
            ax.annotate(f"training-kinds ideal {ideal:.0f}%", (0.5, ideal), xytext=(0, -10), textcoords="offset points", color=INK2, fontsize=8)
        if bar is not None:
            ax.axhline(bar, color=INK2, linestyle="--", linewidth=1)
            ax.annotate("harm threshold 0.05", (0.5, bar), xytext=(0, 3), textcoords="offset points", color=INK2, fontsize=8)
        ax.set_title(title, fontsize=9, loc="left", color=INK)
        ax.set_xlabel("training steps, thousands")
        ax.grid(True, color=GRID, linewidth=0.6)
        ax.set_axisbelow(True)
        for s in ("top", "right"):
            ax.spines[s].set_visible(False)
        ax.set_xlim(0, 46 if key == "val" else 41)
    axes.flat[1].legend(frameon=False, loc="lower right")
    fig.suptitle("Phase 2, doubled training (40,000 steps, families switch). Mean of 3 seeds; band = lowest to highest seed",
                 x=0.01, ha="left", fontsize=10, color=INK)
    fig.tight_layout(rect=(0, 0, 1, 0.96))
    fig.savefig(f"{OUT}/curves_double.png", dpi=150)
    print(f"{OUT}/curves_double.png")


if __name__ == "__main__":
    main()
