"""Statistics with task-level AND training-seed uncertainty (Task 6B correction 7).

values[seed] = per-task scores for one meta-training seed (tasks may differ between seeds).
Hierarchical bootstrap: resample seeds with replacement, then tasks within each resampled seed; the
statistic is the mean over resampled seeds of the per-seed task means. With one seed this reduces to the
ordinary task bootstrap (and the report must say that seed variance is unmeasured).
"""
from __future__ import annotations

import numpy as np


def hier_bootstrap(values, n=10_000, seed=0, alpha=0.05):
    rng = np.random.default_rng(seed)
    vals = [np.asarray(v, float) for v in values]
    point = float(np.mean([v.mean() for v in vals]))
    S = len(vals); stats = np.empty(n)
    for b in range(n):
        ss = rng.integers(0, S, S)
        stats[b] = np.mean([vals[s][rng.integers(0, len(vals[s]), len(vals[s]))].mean() for s in ss])
    lo, hi = np.quantile(stats, [alpha / 2, 1 - alpha / 2])
    return {"mean": point, "lo": float(lo), "hi": float(hi), "n_seeds": S, "n_tasks": [len(v) for v in vals],
            "seed_variance_measured": S > 1}


def paired_difference(a, b, **kw):
    """a[seed][task] - b[seed][task] on the SAME tasks (matched support), hierarchically bootstrapped."""
    return hier_bootstrap([np.asarray(x, float) - np.asarray(y, float) for x, y in zip(a, b)], **kw)
