"""Task 2B figures (static PNGs; light surface; validated categorical slots 1-3)."""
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
SETS = [("instval_selection_set", "instval (selection set)", BLUE), ("heldout", "held-out instances", ORANGE),
        ("devval", "dev families (unfamiliar)", AQUA)]
LOOPS = list(range(1, 17))
plt.rcParams.update({"font.size": 9, "axes.edgecolor": TEXT2, "axes.labelcolor": TEXT, "xtick.color": TEXT2,
                     "ytick.color": TEXT2, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6, "lines.linewidth": 2})


def end_labels(ax, ends, x):
    lo, hi = ax.get_ylim(); gap = 0.055 * (hi - lo)
    ends = sorted(ends)
    for i in range(1, len(ends)):
        ends[i][0] = max(ends[i][0], ends[i - 1][0] + gap)
    for y, lab in ends:
        ax.annotate(lab, (x, y), xytext=(6, 0), textcoords="offset points", va="center", fontsize=7, color=TEXT)


def loops_fig(ev, metric_key, ylabel, path, title, baseline_metric=None):
    fig, ax = plt.subplots(figsize=(6.4, 3.4))
    ends = []
    for k, lab, c in SETS:
        m = ev[k]["groups"]["all"]["metrics"]
        ys = [m[f"loops={t}"][metric_key] for t in LOOPS]
        ax.plot(LOOPS, ys, color=c, marker="o", ms=3)
        ends.append([ys[-1], lab])
        if baseline_metric:
            bv = max(v[baseline_metric] for kk, v in m.items() if kk.startswith("base:") and v.get(baseline_metric) is not None)
            ax.axhline(bv, color=c, lw=1, ls=(0, (3, 3)))
    ax.set_xscale("log", base=2); ax.set_xticks([1, 2, 4, 8, 16]); ax.set_xticklabels([1, 2, 4, 8, 16])
    ax.set_xlim(0.9, 48); ax.set_xlabel("reasoning loops at test time"); ax.set_ylabel(ylabel)
    lo, hi = ax.get_ylim(); ax.set_ylim(min(0, lo), max(hi, 0.05))
    end_labels(ax, ends, 16)
    ax.set_title(title, loc="left", color=TEXT, fontsize=9)
    fig.tight_layout(); fig.savefig(path, dpi=150); plt.close(fig)


def main():
    log = json.loads((ROOT / "runs2b/train/log.json").read_text())
    ev = json.loads((ROOT / "runs2b/eval/final_eval.json").read_text())
    figs = ROOT / "runs2b/figures"; figs.mkdir(parents=True, exist_ok=True)

    # 1. convergence
    tr, va = log["train"], log["val"]
    fig, ax = plt.subplots(1, 3, figsize=(11, 3.2))
    st = [r["step"] for r in tr]
    ax[0].plot(st, [r["loss"] for r in tr], color=BLUE, lw=1.5)
    ax[0].plot(st, [r["cell_loss@16"] for r in tr], color=ORANGE, lw=1.2)
    ax[0].plot(st, [r["size_loss@16"] for r in tr], color=AQUA, lw=1.2)
    ax[0].set_yscale("log"); ax[0].set_xlabel("optimizer step"); ax[0].set_ylabel("training loss (per batch)")
    end_labels(ax[0], [[tr[-1]["loss"], "total (depth-weighted)"], [tr[-1]["cell_loss@16"], "cell CE @16"],
                       [tr[-1]["size_loss@16"], "size CE @16"]], st[-1])
    ax[0].set_xlim(0, st[-1] * 1.45); ax[0].set_title("Training loss", loc="left", color=TEXT)
    tm = [v["t"] / 60 for v in va]
    for key, lab, c in [("exact_episode@16", "exact episode @16", BLUE), ("exact_true_dims_query@16", "exact w/ true dims @16", ORANGE),
                        ("dims_query@16", "dims @16", AQUA)]:
        ax[1].plot(tm, [v[key] for v in va], color=c, marker="o", ms=3)
    end_labels(ax[1], [[va[-1]["exact_episode@16"], "exact episode"], [va[-1]["exact_true_dims_query@16"], "exact, true dims"],
                       [va[-1]["dims_query@16"], "dims"]], tm[-1])
    ax[1].set_xlim(0, tm[-1] * 1.4); ax[1].set_xlabel("training minutes"); ax[1].set_ylabel("instval accuracy (loop 16)")
    ax[1].set_title("Validation accuracy", loc="left", color=TEXT)
    ax[2].plot(tm, [v["loss@16"] for v in va], color=BLUE, marker="o", ms=3)
    ax[2].set_xlabel("training minutes"); ax[2].set_ylabel("instval loss @16"); ax[2].set_title("Validation loss", loc="left", color=TEXT)
    sel = ev["selected"]["step"]
    for a in ax[1:]:
        a.axvline(next(v["t"] for v in va if v["step"] == sel) / 60, color=TEXT2, lw=1, ls=(0, (2, 2)))
    fig.tight_layout(); fig.savefig(figs / "1_convergence.png", dpi=150); plt.close(fig)

    # 2-4. accuracy vs loops
    loops_fig(ev, "exact_episode", "exact episode accuracy", figs / "2_exact_vs_loops.png",
              "Exact episode accuracy vs loops (dashed: best trivial baseline)", "exact_episode")
    loops_fig(ev, "dims", "output-dimension accuracy", figs / "3_dims_vs_loops.png",
              "Dimension accuracy vs loops (dashed: best trivial baseline)", "dims")
    loops_fig(ev, "exact_true_dims", "exact with true dims (scoring only)", figs / "4_truedims_vs_loops.png",
              "Transformation accuracy given true dimensions vs loops")

    # 5. first stable correct loop
    fig, ax = plt.subplots(1, 2, figsize=(9, 3.0), sharey=False)
    for a, (k, lab, c) in zip(ax, SETS[1:]):
        dyn = ev[k]["groups"]["all"]["dynamics"]
        h = {int(x): y for x, y in dyn["first_stable_loop_hist"].items()}
        xs = LOOPS; ys = [h.get(t, 0) for t in xs]
        a.bar(xs, ys, color=c, width=0.8)
        a.set_xlabel("first loop after which every prediction to 16 is correct"); a.set_ylabel("episodes")
        a.set_title(f"{lab}: {dyn['solved_at_16']} of {dyn['n']} solved at 16", loc="left", color=TEXT, fontsize=9)
        a.set_xticks([1, 2, 4, 8, 12, 16])
    fig.tight_layout(); fig.savefig(figs / "5_first_stable_loop.png", dpi=150); plt.close(fig)

    # 6. per-generator loop improvement (exploratory)
    fig, ax = plt.subplots(1, 2, figsize=(9.5, 5.4), gridspec_kw={"width_ratios": [3, 1.2]})
    for a, (k, lab, c) in zip(ax, SETS[1:]):
        pg = ev[k]["per_generator"]
        fams = sorted(pg, key=lambda f: pg[f]["loop_gain"]["16-1"]["gain"])
        y = np.arange(len(fams))
        g = [pg[f]["loop_gain"]["16-1"]["gain"] for f in fams]
        lo = [pg[f]["loop_gain"]["16-1"]["ci95"][0] for f in fams]; hi = [pg[f]["loop_gain"]["16-1"]["ci95"][1] for f in fams]
        a.hlines(y, lo, hi, color=GRID, lw=3, zorder=1)
        a.scatter(g, y, color=c, s=28, zorder=2, edgecolor="white", linewidth=1)
        a.axvline(0, color=TEXT2, lw=1)
        a.set_yticks(y); a.set_yticklabels([f[4:12] + ("_1" if f.endswith("_1") else "") for f in fams], fontsize=7)
        a.set_xlabel("exact@16 - exact@1 (95% CI)")
        a.set_title(lab, loc="left", color=TEXT, fontsize=9)
    fig.suptitle("Per-generator loop gain (exploratory)", x=0.01, ha="left", fontsize=9, color=TEXT)
    fig.tight_layout(); fig.savefig(figs / "6_per_generator_loop_gain.png", dpi=150); plt.close(fig)

    # 7. accuracy vs measured inference time
    tms = ev["timing_ms_per_episode"]
    fig, ax = plt.subplots(figsize=(6.4, 3.4))
    ends = []
    for k, lab, c in SETS[1:]:
        m = ev[k]["groups"]["all"]["metrics"]
        xs = [tms[str(t)] for t in LOOPS]; ys = [m[f"loops={t}"]["exact_episode"] for t in LOOPS]
        ax.plot(xs, ys, color=c, marker="o", ms=3)
        ends.append([ys[-1], lab])
        for t in (1, 4, 16):
            ax.annotate(str(t), (tms[str(t)], m[f"loops={t}"]["exact_episode"]), xytext=(0, 6), textcoords="offset points",
                        fontsize=6, color=TEXT2, ha="center")
    ax.set_xlabel("measured inference time per episode (ms, fixed-depth pass, M5 MPS)"); ax.set_ylabel("exact episode accuracy")
    lo, hi = ax.get_ylim(); ax.set_ylim(min(0, lo), max(hi, 0.05))
    ax.set_xlim(0, max(tms.values()) * 1.35)
    end_labels(ax, ends, tms["16"])
    ax.set_title("Accuracy vs inference compute (numbers: loops)", loc="left", color=TEXT, fontsize=9)
    fig.tight_layout(); fig.savefig(figs / "7_accuracy_vs_time.png", dpi=150); plt.close(fig)
    print("figures ->", figs)


if __name__ == "__main__":
    main()
