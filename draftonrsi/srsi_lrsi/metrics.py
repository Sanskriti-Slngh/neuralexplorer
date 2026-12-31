"""S0 metrics (design §7): P1 future-task accuracy, P2 retention, M1 alignment join, diversity and collapse flags.
Target-dependent numbers come only from the evaluator report, read after close in the analysis."""
from __future__ import annotations

import numpy as np
import torch


def p1(report, uids):
    return {u: report["primary"][u][0]["pass2"] for u in uids if u in report["primary"]}


def p2(report):
    out = {}
    for tag, rows in report["checkpoints"].items():
        if tag.startswith("P2|"):
            out[tag] = {u: {"now": r[0]["pass2"], "first": report["primary"].get(u, [{"pass2": None}])[0]["pass2"]} for u, r in rows.items()}
    return out


def m1(report, records):
    """For every paired comparison: the demonstration-based gain (system side) and the true pass@2 gain (evaluator only)."""
    cp = report["checkpoints"]
    rows = []
    for r in records:
        for key, units in (("V1", r.get("v1_units") or []), ("V2", [r["v2_unit"]] if "v2_unit" in r else []), ("E", [r["e_unit"]] if "e_unit" in r else [])):
            for u in units:
                tag = None
                for t in cp:
                    if t.endswith(f"|{key}|base") and u["uid"] in cp[t] and f"{t[:-5]}|cand" in cp and u["uid"] in cp[f"{t[:-5]}|cand"]:
                        tag = t[:-5]
                if tag is None:
                    continue
                tb, tc = cp[f"{tag}|base"][u["uid"]][0]["pass2"], cp[f"{tag}|cand"][u["uid"]][0]["pass2"]
                rows.append({"pos": r["pos"], "kind": key, "uid": u["uid"], "demo_gain": u["gain"], "true_pass2_gain": int(tc) - int(tb)})
    return rows


def diversity(edits):
    """Pairwise cosine (off-diagonal mean), participation ratio of the stacked proposals."""
    X = torch.stack([e.double() for e in edits])
    n = X.norm(dim=1, keepdim=True).clamp_min(1e-300)
    C = (X / n) @ (X / n).T
    k = len(edits)
    off = C[~torch.eye(k, dtype=torch.bool)] if k > 1 else torch.tensor([1.0])
    lam = torch.linalg.svdvals(X) ** 2
    pr = float(lam.sum() ** 2 / (lam ** 2).sum()) if lam.sum() > 0 else 0.0
    return {"mean_pairwise_cos": float(off.mean()), "max_pairwise_cos": float(off.max()), "participation_ratio": pr, "n": k}


def collapse_flags(div, swap_units):
    own = np.array([u["gain_own"] for u in swap_units]) if swap_units else np.array([])
    mis = np.array([u["gain_mismatched"] for u in swap_units]) if swap_units else np.array([])
    return {"cos_gt_0.95": div["mean_pairwise_cos"] > 0.95, "pr_lt_2": div["participation_ratio"] < 2,
            "own_minus_mismatched_mean": float((own - mis).mean()) if len(own) else None,
            "own_not_better": bool(len(own) and (own - mis).mean() <= 0)}
