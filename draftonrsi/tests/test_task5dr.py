"""Task 5D-R: recurrence variants A (original) / B (norm) / C (gated). CPU, synthetic data only."""
from pathlib import Path

import numpy as np
import pytest
import torch

from scripts.task5dr import (BINS, CANVAS, build, flood, flood_eval_set, flood_train_batch, loop_gradients, predict,
                             sample_flood, _rng)
from scripts.task5b_train import loss_per_example
from srsi_model.data import collate
from srsi_model.diagnostics import loop_trace
from srsi_model.model import RECURRENCES, LoopedReasoner, ModelConfig, count_parameters

TINY = dict(d_model=32, n_heads=2, d_ffn=64, n_blocks=2, max_loops=16)
CKPT_5B = Path("runs5b/ckpt_step9460.pt")


def _batch(n=4, targets=True, seed=0):
    rng = _rng("test", seed)
    s = [(f"u{i}", 0, (), *sample_flood(rng, i % len(BINS))[:2]) for i in range(n)]
    return collate(s if targets else [(*x[:4], None) for x in s], CANVAS, "cpu"), s


def _legacy_forward(m, batch, T, canvas=CANVAS):
    """The pre-5D-R recurrence, written out: h_t = B2(B1(h_{t-1} + x))."""
    x = m.embed(batch); mask = batch["valid"][:, None, None, :]; h = torch.zeros_like(x)
    for _ in range(T):
        h = h + x
        for blk in m.blocks:
            h = blk(h, mask)
    return m.read(h, batch, canvas)


def test_shared_initialisation_and_parameter_counts():
    torch.manual_seed(0); a = LoopedReasoner(); ra = torch.rand(3)
    extra = {"original": set(), "norm": {"rec_norm.weight"}, "gated": {"rec_norm.weight", "gate.weight", "gate.bias"}}
    for v in RECURRENCES:
        torch.manual_seed(0); b = LoopedReasoner(ModelConfig(recurrence=v)); rb = torch.rand(3)
        sa, sb = a.state_dict(), b.state_dict()
        assert set(sb) - set(sa) == extra[v] and all(torch.equal(sa[k], sb[k]) for k in sa)
        assert torch.equal(ra, rb)                                              # global RNG untouched
    assert [count_parameters(LoopedReasoner(ModelConfig(recurrence=v))) for v in RECURRENCES] == [409_030, 409_158, 409_415]


def test_original_is_backward_compatible():
    m = build("original", TINY).eval(); b, _ = _batch()
    with torch.no_grad():
        new = m(b, 5)[5]; old = _legacy_forward(m, b, 5)
    assert all(torch.equal(p, q) for p, q in zip(new, old))
    if CKPT_5B.exists():                                                        # a real Task 5B checkpoint loads strictly
        ck = torch.load(CKPT_5B, map_location="cpu", weights_only=False)
        m5 = LoopedReasoner(ModelConfig(**{**ck["model_config"], "checkpoint_loops": False})); m5.load_state_dict(ck["model"])
        m5.eval()
        b10 = collate([(*x[:4], None) for x in _batch()[1]], 10, "cpu")
        with torch.no_grad():
            assert torch.equal(m5(b10, 4)[4][0], _legacy_forward(m5, b10, 4, 10)[0])
        with pytest.raises(RuntimeError):                                       # but not silently into a new variant
            LoopedReasoner(ModelConfig(**{**ck["model_config"], "recurrence": "norm"})).load_state_dict(ck["model"])


def test_variant_checkpoint_roundtrip_and_strictness(tmp_path):
    b, _ = _batch()
    for v in ("norm", "gated"):
        m = build(v, TINY).eval()
        with torch.no_grad():
            m.rec_norm.weight.mul_(1.5)
            if v == "gated":
                m.gate.weight.normal_(0, 0.1)
        torch.save({"model": m.state_dict(), "model_config": m.cfg.__dict__}, tmp_path / f"{v}.pt")
        ck = torch.load(tmp_path / f"{v}.pt", weights_only=False)
        m2 = LoopedReasoner(ModelConfig(**ck["model_config"])); m2.load_state_dict(ck["model"]); m2.eval()
        with torch.no_grad():
            assert torch.equal(m(b, 3)[3][0], m2(b, 3)[3][0])
        with pytest.raises(RuntimeError):
            LoopedReasoner(ModelConfig(**TINY)).load_state_dict(ck["model"])     # extra keys are not dropped silently


def test_gated_starts_exactly_as_norm():
    b, _ = _batch()
    mb, mc = build("norm", TINY).eval(), build("gated", TINY).eval()
    with torch.no_grad():
        assert torch.allclose(mb(b, 6)[6][0], mc(b, 6)[6][0], atol=1e-6)
        rows, _ = loop_trace(mc, b, 6)
    assert all(abs(r["all"]["gate_mean"] - 1.0) < 1e-6 and r["all"]["gate_saturated"] == 0.0 for r in rows)


def test_normalisation_bounds_the_state():
    b, _ = _batch(6)
    growth = {}
    for v in RECURRENCES:
        m = build(v, TINY).eval()
        with torch.no_grad():
            rows, states = loop_trace(m, b, 16)
        if v != "original":
            assert all(abs(r["all"]["u_rms"] - 1.0) < 1e-3 for r in rows)          # block input is RMS-normalised
        growth[v] = rows[15]["all"]["h_norm"] / rows[1]["all"]["h_norm"]
    assert growth["original"] > 5 and growth["norm"] < 2 and growth["gated"] < 2  # A accumulates; B, C do not


def test_gradient_flow_across_loops_and_into_gate():
    b, _ = _batch(4)
    for v in RECURRENCES:
        m = build(v, TINY)
        g = loop_gradients(m, b, 8)
        assert len(g) == 8 and all(x > 0 and np.isfinite(x) for x in g), (v, g)  # every loop's state receives gradient
        names = {n for n, p in m.named_parameters() if p.grad is not None and float(p.grad.abs().sum()) > 0}
        assert {"blocks.0.qkv.base.weight", "blocks.1.qkv.base.weight", "cell_head.weight", "h_head.weight"} <= names
        if v != "original":
            assert "rec_norm.weight" in names
        if v == "gated":
            assert {"gate.weight", "gate.bias"} <= names                         # zero-initialised gate still learns


def test_lora_hooks_unchanged():
    ref = set(build("original", TINY).adaptable_linears())
    for v in RECURRENCES:
        m = build(v, TINY)
        assert set(m.adaptable_linears()) == ref                                # gate / norm are not adaptation targets
        lin = m.adaptable_linears()["blocks.0.qkv"]
        lin.set_delta(torch.zeros(2, 32), torch.zeros(96, 2)); m.clear_deltas(); assert lin.delta is None


def test_no_target_leakage():
    _, s = _batch(4)
    alt = [(*x[:4], np.zeros((1, 1), np.int8)) for x in s]                       # different targets, same inputs
    for v in RECURRENCES:
        m = build(v, TINY).eval()
        b1, b2, b0 = collate(s, CANVAS, "cpu"), collate(alt, CANVAS, "cpu"), collate([(*x[:4], None) for x in s], CANVAS, "cpu")
        with torch.no_grad():
            o1, o2, o0 = m(b1, 4)[4], m(b2, 4)[4], m(b0, 4)[4]
        assert all(torch.equal(p, q) and torch.equal(p, r) for p, q, r in zip(o1, o2, o0))
    assert all(len(x[2]) == 0 for x in flood_train_batch(1, frozenset()))     # no demonstrations


def test_flood_dataset():
    g = np.array([[2, 0, 5], [5, 0, 5], [0, 0, 0]], np.int8)
    y, d = flood(g)
    assert (y == np.array([[2, 2, 5], [5, 2, 5], [2, 2, 2]])).all() and d == 4
    ev, diff, ex = flood_eval_set(8)
    assert len(ev) == 40 and [sum(lo <= x <= hi for x in diff) for lo, hi in BINS] == [8] * 5
    for x, dd in zip(ev, diff):
        yy, d2 = flood(x[3]); assert np.array_equal(yy, x[4]) and d2 == dd and x[3].shape == x[4].shape
    from scripts.task5dr import _ghash
    tb = flood_train_batch(3, ex)
    assert not ({_ghash(x[3]) for x in tb} & ex)                               # held-out grids never trained on


def test_end_to_end_each_variant_learns_and_evaluates():
    _, s = _batch(8, seed=1)
    b = collate(s, CANVAS, "cpu")
    for v in RECURRENCES:
        m = build(v, TINY).train(); opt = torch.optim.AdamW(m.parameters(), lr=3e-3)
        losses = []
        for _ in range(30):
            loss = loss_per_example(m(b, 3, read_at=[3])[3], b)[0]
            opt.zero_grad(); loss.backward(); opt.step(); losses.append(float(loss))
        assert losses[-1] < 0.6 * losses[0], (v, losses[0], losses[-1])
        p = predict(m, s, [1, 3, 16], "cpu")
        assert all(len(p[t]) == 8 and p[t][0][1]["exact"] in (True, False) for t in p)
