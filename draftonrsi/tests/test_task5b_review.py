"""Tests for the fixes and diagnostics added after the independent review of Task 5B (0dd8120).
Synthetic inputs only; CPU; no dev or eval data."""
import numpy as np
import torch

from scripts.task5b_train import exact_on
from srsi_data.metrics import METRICS, execution_metrics, query_metrics
from srsi_model.data import UNKNOWN_EXTENT, collate, sample_length, token_budget_batches, tokens_for
from srsi_model.diagnostics import loop_trace, per_sample_metrics
from srsi_model.model import (ROLE_CANVAS, ROLE_SIZE, LoopedReasoner, ModelConfig, count_parameters, decode)

TINY = ModelConfig(d_model=32, n_heads=2, d_ffn=64, n_blocks=2, max_loops=3)


def _grid(rng, h, w):
    return rng.integers(0, 10, (h, w)).astype(np.int8)


def _samples_unsorted(rng):
    """Samples whose lengths are deliberately NOT in increasing order."""
    sides = [9, 2, 6, 1, 8, 3, 7, 4]
    return [(f"u{i}", 0, ((_grid(rng, s, s), _grid(rng, s, s)),), _grid(rng, s, s), None) for i, s in enumerate(sides)]


def _self_consistent_targets(model, samples, depth):
    """Target = the model's own prediction (made one sample at a time) for even i, a corrupted copy for odd i."""
    out = []
    for i, s in enumerate(samples):
        b = collate([s], 10, "cpu")
        with torch.no_grad():
            g = decode(*model(b, depth)[depth], 10)[0][0].copy()
        if i % 2:
            g[0, 0] = (g[0, 0] + 1) % 10
        out.append((*s[:4], g))
    return out


def test_exact_on_restores_sample_order():
    torch.manual_seed(0)
    model = LoopedReasoner(TINY).eval()
    samples = _self_consistent_targets(model, _samples_unsorted(np.random.default_rng(0)), 2)
    order = [i for b in token_budget_batches(samples, 10, 8192) for i in b]
    assert order != list(range(len(samples)))           # batching really does reorder: the test can bite
    expect = [float(i % 2 == 0) for i in range(len(samples))]
    assert exact_on(model, samples, "cpu", depths=[2], max_tokens=8192)[2] == expect
    # small token budget -> many batches, still in original order
    assert exact_on(model, samples, "cpu", depths=[2], max_tokens=600)[2] == expect
    ps = per_sample_metrics(model, samples, "cpu", [2], 8192)
    assert [float(r["exact"]) for r in ps[2]] == expect
    assert all(r["exact_true_dims"] is not None and r["fg_recall"] is not None or r["bg_acc"] is not None for r in ps[2])


def test_execution_metrics():
    t = np.array([[0, 1], [2, 0]])
    m = execution_metrics(t, np.zeros((10, 10), int))                     # all-background prediction
    assert m["bg_frac"] == 0.5 and m["bg_acc"] == 1.0 and m["fg_recall"] == 0.0 and m["fg_precision"] is None
    c = np.zeros((10, 10), int); c[:2, :2] = t
    m = execution_metrics(t, c)
    assert all(m[k] == 1.0 for k in ("bg_acc", "fg_precision", "fg_recall", "fg_detect_prec", "fg_detect_rec"))
    c = np.zeros((10, 10), int); c[0, 1] = 5; c[1, 0] = 5; c[0, 0] = 3          # right places, wrong colours
    m = execution_metrics(t, c)
    assert m["fg_detect_rec"] == 1.0 and m["fg_recall"] == 0.0 and m["fg_detect_prec"] == 2 / 3 and m["bg_acc"] == 0.5
    m = execution_metrics(np.ones((3, 3), int), np.ones((2, 2), int))      # canvas smaller than target
    assert m["fg_recall"] == 4 / 9 and m["bg_acc"] is None
    # the default metric set is unchanged (earlier reports and tests rely on it)
    assert set(query_metrics(t, t)) == set(METRICS)
    assert set(query_metrics(t, t, c, extended=True)) > set(METRICS)


def test_dim_aware_encoding_preserves_visible_extents():
    rng = np.random.default_rng(1)
    demos = ((_grid(rng, 3, 7), _grid(rng, 5, 2)), (_grid(rng, 4, 4), _grid(rng, 1, 9)))
    q = _grid(rng, 6, 3)
    colour, row, col, role, pair, rr, rc = tokens_for(demos, q, 10, dim_aware=True)
    base = tokens_for(demos, q, 10)
    assert len(base) == 5 and all(np.array_equal(a, b) for a, b in zip(base, (colour, row, col, role, pair)))
    shapes = {(0, 0): (3, 7), (1, 0): (5, 2), (0, 1): (4, 4), (1, 1): (1, 9), (2, 6): (6, 3)}
    for (ro, pa), (H, W) in shapes.items():
        m = (role == ro) & (pair == pa)
        assert m.sum() == H * W
        assert set(row[m] + rr[m] + 1) == {H} and set(col[m] + rc[m] + 1) == {W}   # extent recoverable per token
    hidden = (role == ROLE_CANVAS) | (role == ROLE_SIZE)
    assert (rr[hidden] == UNKNOWN_EXTENT).all() and (rc[hidden] == UNKNOWN_EXTENT).all()


def test_dim_aware_encoding_does_not_expose_target_dims():
    rng = np.random.default_rng(2)
    demos = ((_grid(rng, 3, 3), _grid(rng, 3, 3)),); q = _grid(rng, 4, 5)
    a = collate([("u", 0, demos, q, _grid(rng, 3, 7))], 10, "cpu", dim_aware=True)
    b = collate([("u", 0, demos, q, _grid(rng, 9, 2))], 10, "cpu", dim_aware=True)
    inputs = [k for k in a if not k.startswith("target_")]
    assert {"rrow", "rcol"} <= set(inputs)
    for k in inputs:                                     # every model input identical across target shapes
        va, vb = a[k], b[k]
        assert (torch.equal(va, vb) if torch.is_tensor(va) else va == vb), k
    torch.manual_seed(0)
    m = LoopedReasoner(ModelConfig(**{**TINY.__dict__, "dim_aware": True})).eval()
    with torch.no_grad():
        assert torch.equal(m.embed(a), m.embed(b))
        # but the encoding does carry the (visible) query's extent
        c = collate([("u", 0, demos, _grid(rng, 4, 8), None)], 10, "cpu", dim_aware=True)
        qa = a["role"][0] == 2; qc = c["role"][0] == 2
        assert not torch.equal(m.embed(a)[0][qa][:20], m.embed(c)[0][qc][:20])


def test_default_model_unchanged():
    m = LoopedReasoner(ModelConfig())
    assert count_parameters(m) == 409_030 and not any("extent" in k for k in m.state_dict())
    assert "rrow" not in collate([("u", 0, (), np.zeros((2, 2), np.int8), None)], 10, "cpu")


def test_loop_trace_reproduces_model_states():
    torch.manual_seed(0)
    model = LoopedReasoner(TINY).eval()
    samples = _samples_unsorted(np.random.default_rng(3))[:4]
    batch = collate(samples, 10, "cpu")
    with torch.no_grad():
        outs = model(batch, 3, read_at=[1, 2, 3])
    rows, states = loop_trace(model, batch, 3)
    assert len(rows) == 3 and {"all", "demo", "query", "canvas", "size"} <= set(rows[0])
    for t in (1, 2, 3):
        cells, hl, wl = model.read(states[t - 1], batch, 10)
        assert torch.allclose(cells, outs[t][0], atol=1e-5) and torch.allclose(hl, outs[t][1], atol=1e-5)
    assert rows[1]["all"]["x_over_hprev"] > 0 and "readout_change" in rows[1]
