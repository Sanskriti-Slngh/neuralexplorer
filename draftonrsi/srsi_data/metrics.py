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

Execution metrics (extended=True; all on the true-dimension region R = canvas[:h, :w], colour 0 =
background; None when the denominator is empty; added after the Task 5B review):
  bg_frac          fraction of target cells that are background: the cell accuracy of an
                   all-background prediction with the true dimensions (a free baseline)
  bg_acc           P(R == 0 | target == 0)
  fg_precision     P(R == target | R != 0)       colour-correct, of predicted foreground cells
  fg_recall        P(R == target | target != 0)  colour-correct, of true foreground cells
  fg_detect_prec   P(target != 0 | R != 0)       location only (colour ignored)
  fg_detect_rec    P(R != 0 | target != 0)       location only (colour ignored)
"""
from __future__ import annotations

import numpy as np

METRICS = ("exact", "dims", "cell_pred", "cell_true_region", "exact_true_dims")
EXEC_METRICS = ("bg_frac", "bg_acc", "fg_precision", "fg_recall", "fg_detect_prec", "fg_detect_rec")
BACKGROUND = 0


def _ratio(num, den):
    return float(num) / float(den) if den else None


def execution_metrics(target, canvas) -> dict:
    """Foreground / background metrics on the true-dimension region (see module docstring)."""
    t = np.asarray(target)
    h, w = t.shape
    if canvas is None:
        return {k: None for k in EXEC_METRICS}
    c = np.asarray(canvas)
    r = np.full((h, w), -1, np.int64)                       # cells outside the canvas count as wrong
    oh, ow = min(c.shape[0], h), min(c.shape[1], w)
    r[:oh, :ow] = c[:oh, :ow]
    tf = t != BACKGROUND; pf = (r != BACKGROUND) & (r >= 0); ok = r == t
    return {"bg_frac": float((~tf).mean()),
            "bg_acc": _ratio((ok & ~tf).sum(), (~tf).sum()),
            "fg_precision": _ratio((ok & pf).sum(), pf.sum()),
            "fg_recall": _ratio((ok & tf).sum(), tf.sum()),
            "fg_detect_prec": _ratio((pf & tf).sum(), pf.sum()),
            "fg_detect_rec": _ratio((pf & tf).sum(), tf.sum())}


def query_metrics(grid, target, canvas=None, extended=False) -> dict:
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
    if extended:
        out.update(execution_metrics(t, canvas))
    return out


def dim_preserving(query_input_shape, target) -> bool:
    return tuple(query_input_shape) == tuple(np.asarray(target).shape)
