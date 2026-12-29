"""Task 5B analysis: one scored dev evaluation of the selected checkpoint (raw per-episode report),
group-level bootstrap CIs, preregistered criteria, figures. Dev only; the sealed eval pool is untouched.

Checkpoint selection (fixed before training results were seen): the periodic checkpoint with the
highest dev exact-episode accuracy at loop 16 (ties -> later step).
Primary depth: loop 16 (other depths reported).
"""
import gzip
import json
import sys
import time
from collections import defaultdict
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from srsi_data.loader import ARCData  # noqa: E402
from srsi_model.budget import CPUBudget, GPUBudget  # noqa: E402
from srsi_model.model import LoopedReasoner, ModelConfig  # noqa: E402
from scripts.task5b_train import CFG, DATA, DEPTHS, OUT, ROOT, dev_predictions, dev_score, summarise  # noqa: E402

N_BOOT = 4000


def boot_units(units, fn, seed=0):
    """Resample units (groups / single episodes) with replacement; fn(list of units) -> scalar."""
    rng = np.random.default_rng(seed)
    vals = [fn([units[i] for i in rng.integers(0, len(units), len(units))]) for _ in range(N_BOOT)]
    vals = [v for v in vals if v is not None and not np.isnan(v)]
    if not vals:
        return None  # nothing to resample (e.g. no originally correct predictions to condition on)
    return [float(np.percentile(vals, 2.5)), float(np.percentile(vals, 97.5))]


def main():
    p2 = json.loads((OUT / "p2.json").read_text())
    evals = p2["evals"]
    sel = max(evals, key=lambda e: (e["metrics"]["16"]["original:exact_episode"], e["step"]))
    ck_path = OUT / f"ckpt_step{sel['step']}.pt"
    dev = torch.device(CFG["device"])
    d = ARCData(DATA); meta = d.research_metadata("dev")
    with GPUBudget(ROOT / CFG["p2_ledger"], CFG["p2_cap_s"], "task5b:analysis-eval"), \
            CPUBudget(ROOT / CFG["cpu_ledger"], CFG["cpu_cap_s"], "task5b:analyse"):
        ck = torch.load(ck_path, map_location="cpu", weights_only=False)
        model = LoopedReasoner(ModelConfig(**ck["model_config"])).to(dev); model.load_state_dict(ck["model"]); model.eval()
        preds = dev_predictions(model, d, dev, CFG["max_tokens"])
        rep = dev_score(preds)
        with gzip.open(OUT / "selected_dev_report.json.gz", "wt") as fh:
            fh.write(json.dumps({u: {"metrics": r["metrics"]} for u, r in rep.items()}, default=float))
        S = summarise(rep, preds, meta)
        # units for bootstrap
        by_unit = defaultdict(list)
        for u, m in meta.items():
            by_unit[m["unit"]].append(u)
        units = list(by_unit.values())
        def ex(u, c="original", t=16):
            return rep[u]["metrics"][f"{c}|{t}"][0]["exact"]
        def kind(us):
            return meta[us[0]]["kind"]
        ci = {}
        for t in DEPTHS:
            c = {}
            c["single_exact"] = boot_units([g for g in units if kind(g) == "single"], lambda gs: np.mean([ex(g[0], t=t) for g in gs]))
            for k in ("contrastive", "pairing"):
                c[f"{k}_complete_group"] = boot_units([g for g in units if kind(g) == k], lambda gs: np.mean([all(ex(u, t=t) for u in g) for g in gs]))
                def cf(gs, t=t):
                    v = [ex(j, t=t) for g in gs for i in g for j in g if i != j and ex(i, t=t)]
                    return np.mean(v) if v else np.nan
                c[f"{k}_counterfactual_given_correct"] = boot_units([g for g in units if kind(g) == k], cf)
            ci[str(t)] = c
        # per op over all episodes (single + group members), held-out vs seen
        ops = {}
        for op in ("R", "H", "V", "S", "C", "RECOL"):
            ops[op] = {str(t): float(np.mean([ex(u, t=t) for u, m in meta.items() if m["op_type"] == op])) for t in DEPTHS}
        rec_seen = [u for u, m in meta.items() if m["op_type"] == "RECOL" and not m["heldout_param"]]
        rec_ho = [u for u, m in meta.items() if m["op_type"] == "RECOL" and m["heldout_param"]]
        best_t = max(DEPTHS, key=lambda t: S[str(t)]["original:exact_episode"])
        s16 = S["16"]
        crit = {
            "single exact >= 0.50": {"value": s16["single:exact_episode"], "ci95": ci["16"]["single_exact"], "pass": s16["single:exact_episode"] >= 0.5},
            "every op type >= 0.25": {"value": {k: v["16"] for k, v in ops.items()}, "pass": all(v["16"] >= 0.25 for v in ops.values())},
            "contrastive complete-group >= 0.25": {"value": s16["contrastive:complete_group"], "ci95": ci["16"]["contrastive_complete_group"],
                                                   "pass": s16["contrastive:complete_group"] >= 0.25},
            "pairing complete-group >= 0.25": {"value": s16["pairing:complete_group"], "ci95": ci["16"]["pairing_complete_group"],
                                               "pass": s16["pairing:complete_group"] >= 0.25},
            "counterfactual | original correct >= 0.50 (pairing)": {"value": s16["pairing:counterfactual_given_original_correct"],
                                                                   "n": s16["pairing:n_counterfactual_given_correct"],
                                                                   "ci95": ci["16"]["pairing_counterfactual_given_correct"],
                                                                   "pass": (s16["pairing:counterfactual_given_original_correct"] or 0) >= 0.5},
            "counterfactual | original correct >= 0.50 (contrastive)": {"value": s16["contrastive:counterfactual_given_original_correct"],
                                                                       "n": s16["contrastive:n_counterfactual_given_correct"],
                                                                       "ci95": ci["16"]["contrastive_counterfactual_given_correct"],
                                                                       "pass": (s16["contrastive:counterfactual_given_original_correct"] or 0) >= 0.5},
            "held-out recolour exact >= 0.5 x seen": {"seen": s16["recol_seen"], "heldout": s16["recol_heldout"], "n_seen": len(rec_seen), "n_heldout": len(rec_ho),
                                                       "pass": s16["recol_seen"] > 0 and s16["recol_heldout"] >= 0.5 * s16["recol_seen"]},
            "pairing better than unordered-demo control": {"pairing_complete_group": s16["pairing:complete_group"], "ci95": ci["16"]["pairing_complete_group"],
                                                            "unordered_control_complete_group": 0.0,
                                                            "note": "any predictor of the unordered demos gives both members the same answer, so its complete-group accuracy is 0 by construction",
                                                            "pass": bool(ci["16"]["pairing_complete_group"] and ci["16"]["pairing_complete_group"][0] > 0)},
        }
        out = {"selected_checkpoint": str(ck_path.relative_to(ROOT)), "selected_step": sel["step"], "selection_rule": __doc__.split("\n")[3].strip(),
               "summary_by_depth": S, "ci_by_depth": ci, "per_op_all_episodes": ops, "best_depth": best_t, "criteria_depth16": crit,
               "training": p2["summary"], "profile": p2["profile"]}
        (OUT / "analysis.json").write_text(json.dumps(out, indent=1, default=float))
    figures(p2, out)
    print(json.dumps({k: {kk: vv for kk, vv in v.items() if kk != "value" or not isinstance(vv, dict)} for k, v in crit.items()}, indent=1, default=float))
    print("selected step", sel["step"], "best depth", best_t)


def figures(p2, A):
    figs = OUT / "figures"; figs.mkdir(exist_ok=True)
    C1, C2, C3, C4, C5 = "#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac"
    TEXT, GRID = "#191919", "#e6e6e6"
    plt.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True, "grid.color": GRID})
    log = p2["train_log"]; ev = p2["evals"]
    fig, ax = plt.subplots(1, 2, figsize=(10, 3.4))
    st = [r["step"] for r in log]
    ax[0].plot(st, [r["loss"] for r in log], color=C1, lw=1, label="total")
    ax[0].plot(st, [r["cell_loss"] for r in log], color=C2, lw=1, label="cell")
    ax[0].plot(st, [r["size_loss"] for r in log], color=C3, lw=1, label="size")
    ax[0].set_yscale("log"); ax[0].set_xlabel("step"); ax[0].set_ylabel("training loss (sampled depth)"); ax[0].legend(frameon=False, fontsize=7)
    tm = [e["train_s"] / 60 for e in ev]
    for key, lab, c in [("single:exact_episode", "single exact", C1), ("contrastive:complete_group", "contrastive complete-group", C2),
                        ("pairing:complete_group", "pairing complete-group", C3), ("removed:exact_episode", "removed demos exact", C4)]:
        ys = [e["metrics"]["16"][key] for e in ev]
        ax[1].plot(tm, ys, color=c, marker="o", ms=3, label=lab)
    ax[1].set_xlabel("training minutes"); ax[1].set_ylabel("dev accuracy (loop 16)"); ax[1].legend(frameon=False, fontsize=7)
    fig.tight_layout(); fig.savefig(figs / "1_learning_curves.png", dpi=150); plt.close(fig)
    S = A["summary_by_depth"]
    fig, ax = plt.subplots(figsize=(6.4, 3.4))
    for key, lab, c in [("single:exact_episode", "single exact", C1), ("contrastive:complete_group", "contrastive complete-group", C2),
                        ("pairing:complete_group", "pairing complete-group", C3), ("original:exact_episode", "all episodes exact", C5)]:
        ax.plot(DEPTHS, [S[str(t)][key] for t in DEPTHS], color=c, marker="o", ms=3, label=lab)
    ax.set_xscale("log", base=2); ax.set_xticks(DEPTHS); ax.set_xticklabels(DEPTHS); ax.set_xlabel("reasoning loops")
    ax.set_ylabel("dev accuracy"); ax.legend(frameon=False, fontsize=7); ax.set_title("Selected checkpoint: accuracy vs loops", loc="left", fontsize=9)
    fig.tight_layout(); fig.savefig(figs / "2_accuracy_vs_loops.png", dpi=150); plt.close(fig)
    fig, ax = plt.subplots(figsize=(6.4, 3.0))
    ops = A["per_op_all_episodes"]
    ax.bar(range(len(ops)), [v["16"] for v in ops.values()], color=C1)
    ax.axhline(0.25, color="#666666", lw=1, ls=(0, (3, 2)))
    ax.set_xticks(range(len(ops))); ax.set_xticklabels(list(ops)); ax.set_ylabel("dev exact (loop 16)")
    ax.set_title("Exact accuracy per operation (dashed: 0.25 criterion)", loc="left", fontsize=9)
    fig.tight_layout(); fig.savefig(figs / "3_per_operation.png", dpi=150); plt.close(fig)


if __name__ == "__main__":
    main()
