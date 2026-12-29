"""Task 3 figures (static PNGs, light surface, palette slots in fixed order)."""
import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
R = ROOT / "runs3"
S1, S2, S3, S4, S5 = "#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac"
TEXT, TEXT2, GRID = "#191919", "#666666", "#e6e6e6"
plt.rcParams.update({"font.size": 9, "axes.edgecolor": TEXT2, "axes.labelcolor": TEXT, "xtick.color": TEXT2,
                     "ytick.color": TEXT2, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6, "lines.linewidth": 2})
LOOPS = list(range(1, 17))


def labels(ax, ends, x):
    lo, hi = ax.get_ylim(); gap = 0.055 * (hi - lo)
    ends = sorted(ends)
    for i in range(1, len(ends)):
        ends[i][0] = max(ends[i][0], ends[i - 1][0] + gap)
    for y, lab in ends:
        ax.annotate(lab, (x, y), xytext=(6, 0), textcoords="offset points", va="center", fontsize=7, color=TEXT)


def logx(ax):
    ax.set_xscale("log", base=2); ax.set_xticks([1, 2, 4, 8, 16]); ax.set_xticklabels([1, 2, 4, 8, 16]); ax.set_xlim(0.9, 60)


def main():
    sens = json.loads((R / "sensitivity.json").read_text())["sets"]["instval"]["summary"]["overall"]
    probe = json.loads((R / "probe_query_only_relabel.json").read_text())["instval"]
    H = json.loads((R / "halting.json").read_text()); L = json.loads((R / "latency.json").read_text())
    figs = R / "figures"; figs.mkdir(exist_ok=True)

    # 1. demonstration sensitivity vs loops
    fig, ax = plt.subplots(1, 2, figsize=(10.5, 3.6))
    dep = [("original", "original", S1), ("shuffled", "shuffled pairings", S2), ("same_family", "same-family demos", S3),
           ("removed", "no demos", S4), ("other_family", "other-family demos", S5)]
    ends = []
    for c, lab, col in dep:
        ys = [sens[c][str(t)]["exact"] for t in LOOPS]
        ax[0].plot(LOOPS, ys, color=col, marker="o", ms=2.5); ends.append([ys[-1], lab])
    logx(ax[0]); labels(ax[0], ends, 16)
    ax[0].set_xlabel("reasoning loops"); ax[0].set_ylabel("exact query accuracy (vs true target)")
    ax[0].set_title("Dependence on demonstrations (instval)", loc="left", color=TEXT)
    ad = [(lambda t: sens["original"][str(t)]["exact"], "original rule", S1),
          (lambda t: sens["cf_relabel"][str(t)]["exact"], "relabel all: follows pi", S2),
          (lambda t: probe[str(t)]["follows_pi_target"], "relabel query only: follows pi", S3),
          (lambda t: sens["cf_output"][str(t)]["exact"], "output-rule change: new rule", S4),
          (lambda t: sens["cf_output"][str(t)]["exact_orig_target"], "output-rule change: old rule", S5)]
    ends = []
    for fn, lab, col in ad:
        ys = [fn(t) for t in LOOPS]
        ax[1].plot(LOOPS, ys, color=col, marker="o", ms=2.5); ends.append([ys[-1], lab])
    logx(ax[1]); ax[1].set_xlim(0.9, 110); labels(ax[1], ends, 16)
    ax[1].set_xlabel("reasoning loops"); ax[1].set_ylabel("fraction of queries")
    ax[1].set_title("Response to consistent counterfactual colour rules", loc="left", color=TEXT)
    fig.tight_layout(); fig.savefig(figs / "1_demo_sensitivity.png", dpi=150); plt.close(fig)

    # 2. accuracy-compute frontier (Part B) with policies (Part C)
    B, C = H["partB"], H["partC"]["summary"]
    fig, ax = plt.subplots(figsize=(6.8, 3.8))
    fx = [B["fixed"][str(t)]["loops"] for t in LOOPS]; fy = [B["fixed"][str(t)]["exact_query"] for t in LOOPS]
    ax.plot(fx, fy, color=S1, marker="o", ms=3)
    ax.plot(B["frontier"]["loops"], B["frontier"]["exact_query"], color=TEXT2, lw=1.2, ls=(0, (3, 2)))
    pts = [("learned", "learned halting", S2), ("stability", "stability stop", S3), ("confidence", "confidence stop", S4),
           ("random_matched", "random (matched loops)", S5), ("oracle", "oracle stop (privileged)", TEXT2)]
    for k, lab, col in pts:
        ax.scatter([C[k]["loops"]], [C[k]["exact_query"]], color=col, s=46, zorder=3, edgecolor="white", linewidth=1.5)
        ax.annotate(lab, (C[k]["loops"], C[k]["exact_query"]), xytext=(7, -3), textcoords="offset points", fontsize=7, color=TEXT)
    ax.annotate("fixed depth 1..16", (fx[-1], fy[-1]), xytext=(6, 6), textcoords="offset points", fontsize=7, color=TEXT)
    ax.text(1.25, 0.035, "oracle frontier (dashed)", fontsize=7, color=TEXT2, va="center")
    ax.set_xlabel("mean loops per query"); ax.set_ylabel("exact query accuracy (instval)"); ax.set_xlim(0, 19)
    ax.set_title("Accuracy-compute: fixed depth, policies, oracle frontier", loc="left", color=TEXT)
    fig.tight_layout(); fig.savefig(figs / "2_accuracy_compute_frontier.png", dpi=150); plt.close(fig)

    # 3. accuracy vs measured latency (real early exit)
    fig, ax = plt.subplots(figsize=(6.8, 3.6))
    fxl = [L["fixed_ms_per_query"][str(t)] for t in (1, 2, 4, 8, 16)]
    fyl = [B["fixed"][str(t)]["exact_query"] for t in (1, 2, 4, 8, 16)]
    ax.plot(fxl, fyl, color=S1, marker="o", ms=4)
    for t, x, y in zip((1, 2, 4, 8, 16), fxl, fyl):
        ax.annotate(f"fixed {t}", (x, y), xytext=(0, 7), textcoords="offset points", fontsize=6.5, color=TEXT2, ha="center")
    name = {"learned": ("learned halting", S2), "stability": ("stability", S3), "confidence": ("confidence", S4),
            "random_matched(1 draw)": ("random", S5), "oracle": ("oracle (privileged)", TEXT2)}
    for k, (lab, col) in name.items():
        p = L["policies"][k]
        ax.scatter([p["ms_per_query"]], [p["exact_query"]], color=col, s=46, zorder=3, edgecolor="white", linewidth=1.5)
        ax.annotate(lab, (p["ms_per_query"], p["exact_query"]), xytext=(7, -3), textcoords="offset points", fontsize=7, color=TEXT)
    ax.set_xlabel("measured latency, ms per query (real early exit, M5 MPS)"); ax.set_ylabel("exact query accuracy")
    ax.set_xlim(0, 9); ax.set_title("Accuracy vs measured inference latency (instval)", loc="left", color=TEXT)
    fig.tight_layout(); fig.savefig(figs / "3_accuracy_vs_latency.png", dpi=150); plt.close(fig)

    # 4. earliest correct / earliest stable correct
    fig, ax = plt.subplots(1, 2, figsize=(9, 2.9))
    for a, (key, lab, col) in zip(ax, [("earliest_correct_hist", "earliest correct loop", S1),
                                          ("earliest_stable_correct_hist", "earliest stable-correct loop", S2)]):
        h = {int(k): v for k, v in B[key].items()}
        a.bar(LOOPS, [h.get(t, 0) for t in LOOPS], color=col, width=0.8)
        a.set_xlabel(lab); a.set_ylabel("queries"); a.set_xticks([1, 2, 4, 8, 12, 16])
        a.set_title(f"{lab} (never correct: {B['never_correct']} of {H['n_queries']})" if "stable" not in key else lab,
                    loc="left", color=TEXT, fontsize=9)
    fig.tight_layout(); fig.savefig(figs / "4_earliest_correct.png", dpi=150); plt.close(fig)
    print("figures ->", figs)


if __name__ == "__main__":
    main()
