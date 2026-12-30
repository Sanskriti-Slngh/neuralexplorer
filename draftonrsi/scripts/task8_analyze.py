"""Task 8 analysis (CPU): aggregates runs8/lifetimes/*/result.json (excluding the pilot) into runs8/analysis.json and
runs8/fig_*.png. Charged to runs8/cpu_ledger.json. Prequential = each experience's queries answered before learning."""
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from srsi_meta.stats import hier_bootstrap  # noqa: E402
from srsi_model.budget import CPUBudget  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent; OUT = ROOT / "runs8"
ARMS = ["S0", "C1", "EPI", "CONV", "GENU", "PSV"]
LABEL = {"S0": "frozen S0", "C1": "fixed C1", "EPI": "episodic generator", "CONV": "persistent conventional (Adam)",
         "GENU": "persistent generator, ungated", "PSV": "persistent generator + PSV"}
COL = {"S0": "#000000", "C1": "#E69F00", "EPI": "#56B4E9", "CONV": "#D55E00", "GENU": "#CC79A7", "PSV": "#009E73"}   # Okabe-Ito
F_LOOP, ALPHA0 = 0.0630e9, 0.8952734375


def tdep(acc_by_loop):
    return next((t + 1 for t, a in enumerate(acc_by_loop) if a >= ALPHA0), None)


def load(include_pilot=False):
    runs = {}
    for p in sorted((OUT / "lifetimes").glob("*/result.json")):
        if p.parent.name.startswith("pilot") and not include_pilot:
            continue
        runs[p.parent.name] = json.loads(p.read_text())
    return runs


def roll(x, w=50):
    x = np.asarray(x, float); c = np.cumsum(np.r_[0, x]); i = np.arange(1, len(x) + 1); lo = np.maximum(0, i - w)
    return (c[i] - c[lo]) / (i - lo)


def analyze(include_pilot=False):
    runs = load(include_pilot); res = {"lifetimes": {}, "comparisons": {}}
    for name, R in runs.items():
        S = R["summary"]; rec = R["rec"]; L = len(rec["S0"]); q = L // 4
        row = {"status": S["status"], "t_done": S["t_done"], "order": S["order"], "seed": S["seed"]}
        for a in ARMS:
            if a not in rec:
                continue
            c = np.array([x["correct"] for x in rec[a]]); ex = np.array([x["exit"] for x in rec[a]]); W = np.array([x["W"] for x in rec[a]])
            led = S["ledgers"][a]; fl = led["flops"]
            ev = R["evals"][a]
            row[a] = {"preq_correct_all": float(c.mean()), "preq_correct_last_quarter": float(c[-q:].mean()), "preq_exit_all": float(ex.mean()),
                      "preq_exit_last_quarter": float(ex[-q:].mean()), "preq_W_all": float(W.mean()),
                      "flops": fl, "seconds": led["seconds"], "wall_s": S["timing_s"][a],
                      "eval_final": ev[-1]["eval"], "retention_final": ev[-1]["retention"]["correct"], "retention_start": ev[0]["retention"]["correct"],
                      "drift_final": ev[-1]["drift"], "Tdep_eval_final": tdep(ev[-1]["eval"]["acc_by_loop"]),
                      "eval_curve": [(e["t"], e["eval"]["correct"], e["eval"]["exit"], e["retention"]["correct"], e["drift"], tdep(e["eval"]["acc_by_loop"])) for e in ev]}
        ref = row["S0"]["flops"].get("inference", 0.0)
        for a in ARMS:
            if a in row:
                f = row[a]["flops"]; inf = f.get("inference", 0.0); oh = sum(v for k, v in f.items() if k != "inference")
                row[a]["net_compute_vs_S0_GFLOPs"] = (ref - inf - oh) / 1e9
                row[a]["net_compute_vs_C1_GFLOPs"] = (row["C1"]["flops"].get("inference", 0.0) - inf - oh) / 1e9 if "C1" in row else None
                row[a]["total_GFLOPs"] = (inf + oh) / 1e9; row[a]["inference_GFLOPs"] = inf / 1e9; row[a]["overhead_GFLOPs"] = oh / 1e9
        if "psv" in S:
            row["psv"] = {"counts": S["psv"]["counts"], "versions": S["psv"]["versions"], "alpha_spent": S["psv"]["alpha_spent"], "trust_final": S["psv"]["trust"]["tau"],
                          "events": [e for e in S["psv"]["events"] if e["event"] != "window_progress"],
                          "progress": [e for e in S["psv"]["events"] if e["event"] == "window_progress"]}
        res["lifetimes"][name] = row
    # paired comparisons across lifetimes (unit = lifetime)
    names = list(res["lifetimes"])

    def diff(a, b, key):
        v = [res["lifetimes"][n][a][key] - res["lifetimes"][n][b][key] for n in names if a in res["lifetimes"][n] and b in res["lifetimes"][n]]
        return hier_bootstrap([v]) if v else None
    for a, b in (("PSV", "EPI"), ("PSV", "C1"), ("PSV", "S0"), ("EPI", "C1"), ("CONV", "EPI"), ("GENU", "EPI"), ("GENU", "C1"), ("CONV", "S0")):
        res["comparisons"][f"{a} - {b}"] = {k: diff(a, b, k) for k in ("preq_correct_all", "preq_correct_last_quarter", "preq_exit_all", "preq_exit_last_quarter",
                                                                     "retention_final", "total_GFLOPs")}
    res["n_lifetimes"] = len(names)
    (OUT / "analysis.json").write_text(json.dumps(res, indent=1, default=float))
    plots(runs, res)
    return res


def plots(runs, res):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    orders = sorted({r["summary"]["order"] for r in runs.values()})
    for metric, ylab, fn in (("correct", "correct at exit (rolling 50, before learning)", "fig_learning_correct.png"),
                             ("exit", "loops used per query (rolling 50)", "fig_inference_loops.png")):
        fig, axes = plt.subplots(1, len(orders), figsize=(6.0 * len(orders) + 2.6, 4.2), squeeze=False)
        for ax, o in zip(axes[0], orders):
            for a in ARMS:
                curves = [roll([x[metric] for x in r["rec"][a]]) for r in runs.values() if r["summary"]["order"] == o and a in r["rec"]]
                if not curves:
                    continue
                n = min(len(c) for c in curves); m = np.mean([c[:n] for c in curves], 0)
                ax.plot(np.arange(n), m, color=COL[a], lw=2.6 if a == "EPI" else 1.8, ls="--" if a == "EPI" else "-", label=LABEL[a], zorder=3 if a == "PSV" else 2)
            ax.set_title(f"{o} order ({sum(r['summary']['order'] == o for r in runs.values())} seeds)"); ax.set_xlabel("experience"); ax.set_ylabel(ylab)
            ax.grid(alpha=0.25)
        axes[0][-1].legend(fontsize=8, frameon=False, loc="upper left", bbox_to_anchor=(1.01, 1.0)); fig.tight_layout(); fig.savefig(OUT / fn, dpi=130); plt.close(fig)
    for idx, ylab, fn in ((3, "retention: correct on fixed base-distribution suite", "fig_retention.png"), (4, "drift: mean ||W - W0|| / ||W0||", "fig_drift.png"),
                          (1, "fresh evaluation set: correct (persistent state alone)", "fig_eval_correct.png")):
        fig, axes = plt.subplots(1, len(orders), figsize=(6.0 * len(orders) + 2.6, 4.2), squeeze=False)
        for ax, o in zip(axes[0], orders):
            for a in ARMS:
                cs = [np.array([(e[0], e[idx]) for e in res["lifetimes"][n][a]["eval_curve"]]) for n in res["lifetimes"] if res["lifetimes"][n]["order"] == o and a in res["lifetimes"][n]]
                if not cs:
                    continue
                k = min(len(c) for c in cs); m = np.mean([c[:k, 1] for c in cs], 0)
                ax.plot(cs[0][:k, 0], m, color=COL[a], lw=2.6 if a == "EPI" else 1.8, ls="--" if a == "EPI" else "-", marker="o", ms=3, label=LABEL[a])
            ax.set_title(f"{o} order"); ax.set_xlabel("experience"); ax.set_ylabel(ylab); ax.grid(alpha=0.25)
        axes[0][-1].legend(fontsize=8, frameon=False, loc="upper left", bbox_to_anchor=(1.01, 1.0)); fig.tight_layout(); fig.savefig(OUT / fn, dpi=130); plt.close(fig)
    # cumulative compute: stacked totals per arm (mean over lifetimes), TFLOPs
    cats = ["inference", "adaptation", "verification", "learning"]
    fig, ax = plt.subplots(figsize=(8, 4.2)); x = np.arange(len(ARMS)); bottom = np.zeros(len(ARMS))
    shades = {"inference": "#4D4D4D", "adaptation": "#0072B2", "verification": "#009E73", "learning": "#E69F00"}
    for c in cats:
        v = np.array([np.mean([res["lifetimes"][n][a]["flops"].get(c, 0.0) for n in res["lifetimes"] if a in res["lifetimes"][n]]) / 1e12 for a in ARMS])
        ax.bar(x, v, bottom=bottom, color=shades[c], label=c, edgecolor="white", linewidth=1); bottom += v
    ax.set_xticks(x, [LABEL[a] for a in ARMS], rotation=20, ha="right", fontsize=8); ax.set_ylabel("cumulative learner compute per lifetime (TFLOPs)")
    ax.legend(frameon=False, fontsize=8); ax.grid(axis="y", alpha=0.25); fig.tight_layout(); fig.savefig(OUT / "fig_compute.png", dpi=130); plt.close(fig)


if __name__ == "__main__":
    with CPUBudget(OUT / "cpu_ledger.json", 3600, "task8:analyze"):
        r = analyze(include_pilot="--pilot" in sys.argv)
        for n, row in r["lifetimes"].items():
            print(n, row["status"], {a: (round(row[a]["preq_correct_all"], 3), round(row[a]["preq_exit_all"], 2), round(row[a]["retention_final"], 3), round(row[a]["drift_final"], 3)) for a in ARMS if a in row})
            if "psv" in row:
                print("   PSV", row["psv"]["counts"], row["psv"]["versions"])
