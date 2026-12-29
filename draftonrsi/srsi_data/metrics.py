"""Per-query metric definitions shared by training-side validation and the evaluator.

Inputs: `grid` = the model's prediction cropped to its *predicted* dimensions; `canvas` =
the uncropped C x C colour canvas (optional); `target` = the true output grid. The true
dimensions are used only here, at scoring time; they never enter a forward pass.

  exact            grid == target (shape and every cell)
  dims             grid.shape == target.shape
  cell_pred        fraction of target cells reproduced at the same position by `grid`;
                   target cells outside the predicted dimensions count as wrong
  cell_true_region fraction of target cells reproduced by canvas[:h, :w]  (needs canvas)
  exact_true_dims  canvas[:h, :w] == target, i.e. transformation correct when the true
                   dimensions are supplied at scoring time only        (needs canvas)
"""
from __future__ import annotations

import numpy as np

METRICS = ("exact", "dims", "cell_pred", "cell_true_region", "exact_true_dims")


def query_metrics(grid, target, canvas=None) -> dict:
    g = np.asarray(grid); t = np.asarray(target)
    h, w = t.shape
    if g.ndim == 2:
        oh, ow = min(g.shape[0], h), min(g.shape[1], w)
        hit = int((g[:oh, :ow] == t[:oh, :ow]).sum())
        exact = bool(g.shape == t.shape and np.array_equal(g, t))
        dims = g.shape == t.shape
    else:
        hit, exact, dims = 0, False, False
    out = {"exact": exact, "dims": bool(dims), "cell_pred": hit / t.size,
           "cell_true_region": None, "exact_true_dims": None}
    if canvas is not None:
        c = np.asarray(canvas)
        if c.shape[0] >= h and c.shape[1] >= w:
            reg = c[:h, :w] == t
            out["cell_true_region"] = float(reg.mean())
            out["exact_true_dims"] = bool(reg.all())
        else:
            out["cell_true_region"], out["exact_true_dims"] = 0.0, False
    return out


def dim_preserving(query_input_shape, target) -> bool:
    return tuple(query_input_shape) == tuple(np.asarray(target).shape)
