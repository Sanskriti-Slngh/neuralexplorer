"""Task 4A figures (static PNGs, light surface, fixed slot order; frozen = neutral grey)."""
import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
R = ROOT / "runs4"
COL = {"lora_sgd": "#257de0", "lora_adamw": "#f47230", "full_adamw": "#00b894", "frozen": "#666666"}
LAB = {"lora_sgd": "LoRA-SGD", "lora_adamw": "LoRA-AdamW", "full_adamw": "full AdamW", "frozen": "frozen"}
TEXT, TEXT2, GRID = "#191919", "#666666", "#e6e6e6"
plt.rcParams.update({"font.size": 9, "axes.edgecolor": TEXT2, "axes.labelcolor": TEXT, "xtick.color": TEXT2,
                     "ytick.color": TEXT2, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6, "lines.linewidth": 2})
M = ["lora_sgd", "lora_adamw", "full_adamw"]
STEPS = [0, 1, 2, 4, 8, 16]


def labels(ax, ends, x):
    lo, hi = ax.get_ylim(); gap = 0.06 * (hi - lo)
    ends = sorted(ends)
    for i in range(1, len(ends)):
        ends[i][0] = max(ends[i][0], ends[i - 1][0] + gap)
    for y, lab in ends:
        ax.annotate(lab, (x, y), xytext=(6, 0), textcoords="offset points", va="center", fontsize=7, color=TEXT)


def curve(C, m, s, t, k):
    return C[f"frozen|0|{t}"][k] if s == 0 else C[f"{m}|{s}|{t}"][k]


def main():
    A = json.loads((R / "analysis.json").read_text())
    figs = R / "figures"; figs.mkdir(exist_ok=True)
    s1, s2 = A["setting1_changed_rule"], A["setting2_unfamiliar"]

    # 1. accuracy vs adaptation steps (depth 16)
    fig, ax = plt.subplots(1, 3, figsize=(12, 3.4))
    panels = [(s2["curves"]["exact"], "exact_episode", "Unfamiliar families: exact episode"),
              (s2["curves"]["exact"], "cell_pred", "Unfamiliar families: cell accuracy"),
              (None, None, "Changed rule: new (solid) vs old (dashed) rule exact")]
    x = np.arange(len(STEPS))
    for a, (C, k, title) in zip(ax, panels):
        ends = []
        if C is not None:
            for m in M:
                ys = [curve(C, m, s, 16, k) for s in STEPS]
                a.plot(x, ys, color=COL[m], marker="o", ms=3); ends.append([ys[-1], LAB[m]])
        else:
            for m in M:
                yn = [curve(s1["curves"]["new"], m, s, 16, "exact_episode") for s in STEPS]
                yo = [curve(s1["curves"]["old"], m, s, 16, "exact_episode") for s in STEPS]
                a.plot(x, yn, color=COL[m], marker="o", ms=3); a.plot(x, yo, color=COL[m], ls=(0, (3, 2)), lw=1.5)
                ends.append([yo[-1], LAB[m] + " (old)"])
        a.set_xticks(x); a.set_xticklabels(STEPS); a.set_xlabel("adaptation optimizer steps (4 examples each)")
        a.set_title(title, loc="left", color=TEXT, fontsize=9); a.set_xlim(-0.2, len(STEPS) + 0.9)
        labels(a, ends, x[-1])
    fig.tight_layout(); fig.savefig(figs / "1_accuracy_vs_adaptation_steps.png", dpi=150); plt.close(fig)

    # 2. accuracy vs reasoning depth after 16 steps (unfamiliar families)
    fig, ax = plt.subplots(1, 2, figsize=(9.5, 3.3))
    C = s2["curves"]["exact"]
    for a, k, ttl in zip(ax, ["exact_episode", "cell_pred"], ["exact episode", "cell accuracy"]):
        ends = []
        for m in ["frozen"] + M:
            ys = [C[f"frozen|0|{t}"][k] if m == "frozen" else C[f"{m}|16|{t}"][k] for t in range(1, 17)]
            a.plot(range(1, 17), ys, color=COL[m], marker="o", ms=2.5, ls=(0, (3, 2)) if m == "frozen" else "-")
            ends.append([ys[-1], LAB[m]])
        a.set_xscale("log", base=2); a.set_xticks([1, 2, 4, 8, 16]); a.set_xticklabels([1, 2, 4, 8, 16]); a.set_xlim(0.9, 40)
        a.set_xlabel("reasoning loops"); a.set_title(f"Unfamiliar families after 16 steps: {ttl}", loc="left", color=TEXT, fontsize=9)
        labels(a, ends, 16)
    fig.tight_layout(); fig.savefig(figs / "2_accuracy_vs_depth_after_adaptation.png", dpi=150); plt.close(fig)

    # 3. per-family results (unfamiliar families; exploratory)
    pf = s2["per_family"]
    fams = sorted(pf, key=lambda f: pf[f]["lora_adamw_cell16"] - pf[f]["frozen_cell16"])
    fig, ax = plt.subplots(1, 2, figsize=(10, 4.2), sharey=True)
    y = np.arange(len(fams))
    for a, k, ttl in zip(ax, ["cell16", "exact16"], ["cell accuracy @16", "exact episode @16"]):
        for m in ["frozen"] + M:
            xs = [pf[f][f"frozen_{k}"] if m == "frozen" else pf[f][f"{m}_{k}"] for f in fams]
            a.scatter(xs, y, color=COL[m], s=26, zorder=3, edgecolor="white", linewidth=1, label=LAB[m])
        a.set_yticks(y); a.set_yticklabels([f[4:12] for f in fams], fontsize=7)
        a.set_xlabel(ttl); a.set_title(f"Per family, after 16 steps: {ttl}", loc="left", color=TEXT, fontsize=9)
    ax[1].legend(frameon=False, fontsize=7, loc="lower right")
    fig.tight_layout(); fig.savefig(figs / "3_per_family.png", dpi=150); plt.close(fig)

    # 4. retention on familiar families (adapter active)
    rt = A["retention"]
    fig, ax = plt.subplots(1, 2, figsize=(8.5, 2.8))
    for a, k, fk, ttl in zip(ax, ["mean_exact16", "mean_cell16"], ["frozen_exact16", "frozen_cell16"], ["exact episode", "cell accuracy"]):
        names = ["frozen"] + M
        vals = [rt[fk]] + [rt["by_method"][m][k] for m in M]
        a.barh(range(len(names)), vals, color=[COL[n] for n in names], height=0.6)
        a.set_yticks(range(len(names))); a.set_yticklabels([LAB[n] for n in names]); a.invert_yaxis()
        for i, v in enumerate(vals):
            a.annotate(f"{v:.3f}", (v, i), xytext=(4, 0), textcoords="offset points", va="center", fontsize=7, color=TEXT)
        a.set_xlim(0, max(vals) * 1.25); a.set_title(f"Retention, familiar families: {ttl}", loc="left", color=TEXT, fontsize=9)
    fig.tight_layout(); fig.savefig(figs / "4_retention.png", dpi=150); plt.close(fig)

    # 5. adaptation loss (mean over sessions)
    rep = json.loads(__import__("gzip").open(R / "main_report.json.gz", "rt").read())["sessions"]
    fig, ax = plt.subplots(1, 2, figsize=(9, 3.0), sharey=False)
    for a, s, ttl in zip(ax, ("setting1", "setting2"), ("Changed rule", "Unfamiliar families")):
        ends = []
        for m in M:
            L = np.mean([v["loss"] for k, v in rep.items() if k.startswith(s) and k.endswith(m)], 0)
            a.plot(range(1, len(L) + 1), L, color=COL[m]); ends.append([L[-1], LAB[m]])
        a.set_xlabel("adaptation step"); a.set_ylabel("depth-weighted loss (batch before update)")
        a.set_title(f"{ttl}: adaptation loss", loc="left", color=TEXT, fontsize=9); a.set_xlim(0.5, 21)
        labels(a, ends, 16)
    fig.tight_layout(); fig.savefig(figs / "5_adaptation_loss.png", dpi=150); plt.close(fig)
    print("figures ->", figs)


if __name__ == "__main__":
    main()
