"""Consolidated tables for the S1 diagnostic (reads runs_lrsi/s1/diag/results.jsonl and extra.jsonl; no model, no data).
Prints markdown; `--json` writes runs_lrsi/s1/diag/summary.json."""
import json
import sys
from pathlib import Path

import numpy as np

D = Path(__file__).resolve().parents[1] / "runs_lrsi" / "s1" / "diag"


def rows(name):
    p = D / name
    return [json.loads(l) for l in p.read_text().splitlines() if l.strip()] if p.exists() else []


def pooled(recs, key):
    """Pool per-pair exact/valid/loss/pass2 over tasks: (exact, n_exact, n_seq, valid, loss, pass2_count, n_examples)."""
    ex, va, lo, p2 = [], [], [], []
    for r in recs:
        for pp in r:
            ex += pp["exact"]; va += pp["valid"]; lo += pp["loss"]; p2.append(pp["pass2"])
    return {"exact": float(np.mean(ex)), "n_exact": int(sum(ex)), "n_seq": len(ex), "valid": float(np.mean(va)),
            "loss": float(np.mean(lo)), "pass2": int(sum(p2)), "n_examples": len(p2)} if ex else None


def main():
    res, ext = rows("results.jsonl"), rows("extra.jsonl")
    out = {}
    # check 1 (step 16): e1 units for tasks 1-5, X1 step 16 for the rest; consistency on the overlap
    e1 = {r["uid"]: r for r in res if r["unit"] == "e1"}
    x1 = {r["uid"]: r for r in ext if r["unit"] == "e1s"}
    x2 = [r for r in ext if r["unit"] == "m1s"]
    cons = []
    for u in sorted(set(e1) & set(x1)):
        for k in ("own_row_ema", "own_row_live", "a0_prefix"):
            a = [e for pp in e1[u][k]["per_pair"] for e in pp["exact"]]
            b = [e for pp in x1[u][k]["per_pair"] for e in pp["steps"][-1]["exact"]]
            la = np.array([l for pp in e1[u][k]["per_pair"] for l in pp["loss"]])
            lb = np.array([l for pp in x1[u][k]["per_pair"] for l in pp["steps"][-1]["loss"]])
            cons.append({"uid": u, "prefix": k, "exact_equal": a == b, "loss_max_abs_diff": float(np.abs(la - lb).max())})
    out["x1_step16_vs_check1"] = cons
    c1 = {}
    for k in ("own_row_ema", "own_row_live", "a0_prefix"):
        per = []
        for u in x1 if x1 else e1:
            if u in x1:
                per.append([{"exact": pp["steps"][-1]["exact"], "valid": pp["steps"][-1]["valid"], "loss": pp["steps"][-1]["loss"],
                             "pass2": None} for pp in x1[u][k]["per_pair"]])
        pe = [e for r in per for pp in r for e in pp["exact"]]
        c1[k] = {"n_tasks": len(per), "exact": float(np.mean(pe)) if pe else None, "n_exact": int(sum(pe)), "n_seq": len(pe),
                 "valid": float(np.mean([v for r in per for pp in r for v in pp["valid"]])) if pe else None,
                 "loss": float(np.mean([l for r in per for pp in r for l in pp["loss"]])) if pe else None}
    out["check1_step16_arcagi1"] = c1

    def step_table(units):
        t = {}
        for k in ("own_row_ema", "own_row_live", "a0_prefix"):
            S = [u[k]["summary"] for u in units]
            if not S:
                continue
            n = [s["n_seq"] for s in S]; w = np.array(n) / sum(n)
            t[k] = {"per_step": [{"step": i + 1, "exact": float(sum(wi * s["per_step"][i]["exact"] for wi, s in zip(w, S))),
                                  "valid": float(sum(wi * s["per_step"][i]["valid"] for wi, s in zip(w, S))),
                                  "loss": float(sum(wi * s["per_step"][i]["loss"] for wi, s in zip(w, S)))} for i in range(16)],
                    "halting_step_exact (deployable)": float(sum(wi * s["halt_exact"] for wi, s in zip(w, S))),
                    "halting_step_valid": float(sum(wi * s["halt_valid"] for wi, s in zip(w, S))),
                    "halting_step_mean": float(sum(wi * s["halt_step_mean"] for wi, s in zip(w, S))),
                    "retrospective_best_step_exact (oracle)": None, "n_seq": int(sum(n))}
            ps = t[k]["per_step"]
            t[k]["retrospective_best_step_exact (oracle)"] = max(p["exact"] for p in ps)
            t[k]["retrospective_best_step"] = int(np.argmax([p["exact"] for p in ps]) + 1)
            t[k]["any_step_exact (oracle)"] = float(sum(wi * s["any_step_exact"] for wi, s in zip(w, S)))
        return t
    out["X1_arcagi1"] = step_table(list(x1.values()))
    out["X2_arcmini"] = step_table(x2)
    out["X2_exposure"] = [{"uid": r["uid"], "rows_never_updated": r["rows_never_updated"],
                           "row_norm_mean": float(np.mean(r["row_norms"])), "max_side": r["max_side"],
                           "own_row_ema_step16_exact": r["own_row_ema"]["summary"]["per_step"][-1]["exact"],
                           "own_row_ema_halt_exact": r["own_row_ema"]["summary"]["halt_exact"]} for r in x2]
    out["X1_exposure"] = [{"uid": r["uid"], "rows_never_updated": r["rows_never_updated"],
                           "row_norm_mean": float(np.mean(r["row_norms"])), "max_side": r["max_side"]} for r in x1.values()]
    # adaptation comparison (completed tasks only)
    full = [u for u in dict.fromkeys(r["uid"] for r in res) if all(any(r["uid"] == u and r["unit"] == c for r in res) for c in "abcd")]
    ad = {}
    for c in ("pre", "a", "b", "c", "d"):
        R = [r for r in res if r["unit"] == c and r["uid"] in full]
        ad[c] = {"demos": pooled([r["demos_V"]["per_pair"] for r in R], "demos_V"),
                 "heldout": pooled([r["heldout_V"]["per_pair"] for r in R], "heldout_V"),
                 "per_task_heldout_loss": {r["uid"]: r["heldout_V"]["summary"]["loss"] for r in R}}
    out["adaptation"] = {"tasks": full, "conditions": ad}
    if "--json" in sys.argv:
        (D / "summary.json").write_text(json.dumps(out, indent=1))
    print(json.dumps(out, indent=1)[:20000])


if __name__ == "__main__":
    main()
