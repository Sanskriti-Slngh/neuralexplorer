"""Metric definitions (shared by training-side validation and the evaluator)."""
import numpy as np
import torch

from srsi_data.evaluator import start_evaluator
from srsi_data.loader import ARCData, V2_ROOT
from srsi_data.metrics import dim_preserving, query_metrics
from srsi_model.train import batch_metrics


def test_query_metrics_definitions():
    t = np.array([[1, 2], [3, 4]])
    canvas = np.zeros((10, 10), int); canvas[:2, :2] = t
    m = query_metrics(t, t, canvas)
    assert m == {"exact": True, "dims": True, "cell_pred": 1.0, "cell_true_region": 1.0, "exact_true_dims": True}
    # wrong predicted dims but correct transformation on the true region
    m = query_metrics(canvas[:3, :3], t, canvas)
    assert (m["exact"], m["dims"], m["cell_pred"], m["exact_true_dims"]) == (False, False, 1.0, True)
    # too-small predicted grid: target cells outside the prediction count as wrong
    m = query_metrics(canvas[:1, :2], t, canvas)
    assert m["cell_pred"] == 0.5 and m["cell_true_region"] == 1.0
    m = query_metrics(np.zeros((2, 2), int), t, None)
    assert m["cell_true_region"] is None and m["cell_pred"] == 0.0
    assert dim_preserving((2, 2), t) and not dim_preserving((3, 2), t)


def test_training_metrics_match_shared_definitions():
    rng = np.random.default_rng(0)
    B, C = 6, 10
    cells = torch.randn(B, C, C, 10); hl = torch.randn(B, 30); wl = torch.randn(B, 30)
    shapes = [(2, 3), (10, 10), (1, 1), (4, 7), (5, 5), (3, 3)]
    tgt = torch.full((B, C, C), -100, dtype=torch.long); H = torch.zeros(B, dtype=torch.long); W = torch.zeros(B, dtype=torch.long)
    targets = []
    for i, (h, w) in enumerate(shapes):
        y = rng.integers(0, 10, (h, w)); targets.append(y)
        if i % 2 == 0:  # make some predictions exact
            cells[i, :h, :w] = torch.nn.functional.one_hot(torch.tensor(y), 10).float() * 10
            hl[i] = -10; hl[i, h - 1] = 10; wl[i] = -10; wl[i, w - 1] = 10
        tgt[i, :h, :w] = torch.tensor(y); H[i], W[i] = h - 1, w - 1
    batch = {"canvas_side": C, "target_cells": tgt, "target_h": H, "target_w": W}
    m = batch_metrics((cells, hl, wl), batch)
    for i in range(B):
        ph, pw = int(hl[i, :C].argmax()) + 1, int(wl[i, :C].argmax()) + 1
        canvas = cells[i].argmax(-1).numpy()
        ref = query_metrics(canvas[:ph, :pw], targets[i], canvas)
        for k in ("exact", "dims", "cell_pred", "cell_true_region", "exact_true_dims"):
            assert abs(float(m[k][i]) - float(ref[k])) < 1e-6, (k, i)


def test_evaluator_structured_predictions():
    d = ARCData(V2_ROOT)
    learner, control = start_evaluator(V2_ROOT, "devval")
    try:
        u = d.uids("devval", "eval")[0]
        e = d.episodes("devval", uids=[u])[0]
        canvas = np.zeros((10, 10), np.int8)
        r = learner.submit(u, {"loops=1": [{"grid": e.queries[0], "canvas": canvas}], "base": [e.queries[0]]})
        assert r == {"recorded": True}
        control.close()
        rep = control.report()[u]
        assert rep["metrics"]["loops=1"][0]["cell_true_region"] is not None
        assert rep["metrics"]["base"][0]["cell_true_region"] is None
        assert set(rep["queries"][0]) == {"dim_preserving", "target_shape"}
    finally:
        control.shutdown()
