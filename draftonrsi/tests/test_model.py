"""Architecture tests for the looped reasoner. Synthetic shape-only inputs; no task data."""
import numpy as np
import pytest
import torch

from srsi_model.data import collate, tokens_for
from srsi_model.model import (MAX_SIDE, AdaptableLinear, LoopedReasoner, ModelConfig, count_parameters, decode)

torch.manual_seed(0)


def synth(rng, shapes, out_shape):
    demos = [(rng.integers(0, 10, s).astype(np.int8), rng.integers(0, 10, t).astype(np.int8)) for s, t in shapes]
    q = rng.integers(0, 10, shapes[0][0]).astype(np.int8)
    return ("u", 0, demos, q, rng.integers(0, 10, out_shape).astype(np.int8))


@pytest.fixture(scope="module")
def model():
    m = LoopedReasoner(ModelConfig()).eval()
    return m


def test_config_and_param_count(model):
    c = model.cfg
    assert (c.d_model, c.n_heads, c.d_ffn, c.n_blocks, c.max_loops) == (128, 4, 512, 2, 16)
    n = count_parameters(model)
    assert 350_000 < n < 450_000
    # parameter count does not depend on the number of loops (weights are shared)
    assert count_parameters(LoopedReasoner(ModelConfig(max_loops=1))) == n
    assert not any("pe_" in k for k in model.state_dict())  # positions are parameter-free buffers


def test_shapes_variable_grids_and_masks(model):
    rng = np.random.default_rng(0)
    s = [synth(rng, [((3, 4), (2, 5)), ((6, 6), (6, 6))], (2, 5)),
         synth(rng, [((10, 10), (10, 10))] * 3, (10, 10)),
         synth(rng, [((1, 1), (1, 1))], (1, 1))]
    b = collate(s, 10, "cpu")
    L = b["colour"].shape[1]
    assert L == max(len(tokens_for(x[2], x[3], 10)[0]) for x in s)
    assert b["valid"].sum(1).tolist() == [len(tokens_for(x[2], x[3], 10)[0]) for x in s]
    assert (b["canvas_mask"].sum(1) == 100).all() and (b["size_mask"].sum(1) == 1).all()
    outs = model(b, 4, read_at=[1, 2, 4])
    for t in (1, 2, 4):
        cells, hl, wl = outs[t]
        assert cells.shape == (3, 10, 10, 10) and hl.shape == (3, MAX_SIDE) and wl.shape == (3, MAX_SIDE)
    assert b["target_cells"][0, 2:, :].eq(-100).all() and b["target_cells"][0, :2, :5].ne(-100).all()


def test_padding_invariance(model):
    rng = np.random.default_rng(1)
    short = synth(rng, [((3, 3), (3, 3))], (3, 3))
    long = synth(rng, [((10, 10), (10, 10))] * 4, (10, 10))
    alone = model(collate([short], 10, "cpu"), 3)[3]
    padded = model(collate([short, long], 10, "cpu"), 3)[3]
    for a, p in zip(alone, padded):
        assert torch.allclose(a[0], p[0], atol=1e-5)
    # contents of padding slots cannot influence real tokens
    b = collate([short, long], 10, "cpu")
    pad = ~b["valid"]
    o1 = model(b, 3)[3]
    b2 = dict(b); b2["colour"] = b["colour"].masked_fill(pad, 3); b2["row"] = b["row"].masked_fill(pad, 7)
    o2 = model(b2, 3)[3]
    assert all(torch.allclose(x, y, atol=1e-6) for x, y in zip(o1, o2))


def test_weights_shared_across_loops(model):
    calls = {id(blk): 0 for blk in model.blocks}
    hooks = [blk.register_forward_hook(lambda m, i, o: calls.__setitem__(id(m), calls[id(m)] + 1)) for blk in model.blocks]
    rng = np.random.default_rng(2)
    model(collate([synth(rng, [((4, 4), (4, 4))], (4, 4))], 10, "cpu"), 7)
    for h in hooks:
        h.remove()
    assert list(calls.values()) == [7, 7] and len(model.blocks) == 2


def test_gradients_flow_through_all_loops():
    m = LoopedReasoner(ModelConfig()).train()
    rng = np.random.default_rng(3)
    b = collate([synth(rng, [((5, 5), (5, 5))] * 2, (5, 5))], 10, "cpu")
    states = []
    orig = m._loop

    def spy(h, x, mask):
        h = orig(h, x, mask); h.retain_grad(); states.append(h); return h
    m._loop = spy
    cells, hl, wl = m(b, 16)[16]
    (cells.square().mean() + hl.square().mean()).backward()  # loss on the LAST loop only
    norms = [s.grad.norm().item() for s in states]
    assert len(norms) == 16 and all(n > 0 for n in norms)  # gradient reaches loop 1 through 15 later loops
    assert all(p.grad is not None and p.grad.abs().sum() > 0 for n, p in m.named_parameters()
               if "blocks" in n and "bias" not in n)


def test_30x30_synthetic_shapes_no_new_parameters(model):
    rng = np.random.default_rng(4)
    n_before = count_parameters(model)
    s = synth(rng, [((30, 30), (30, 30)), ((17, 23), (29, 30))], (30, 30))
    b = collate([s], 30, "cpu")
    cells, hl, wl = model(b, 2)[2]
    assert cells.shape == (1, 30, 30, 10)
    assert count_parameters(model) == n_before
    pos = torch.cat([model.pe_row[torch.arange(30)].repeat_interleave(30, 0), model.pe_col[torch.arange(30)].repeat(30, 1)], -1)
    assert torch.unique(pos.round(decimals=5), dim=0).shape[0] == 900  # all 900 positions distinct
    grids, H, W = decode(cells, hl, wl, 30)
    assert grids[0].shape == (int(H[0]), int(W[0]))


def test_lowrank_delta_hook(model):
    lin = model.adaptable_linears()
    assert len(lin) == 8 and all(isinstance(v, AdaptableLinear) for v in lin.values())
    rng = np.random.default_rng(5)
    b = collate([synth(rng, [((4, 4), (4, 4))], (4, 4))], 10, "cpu")
    base = model(b, 2)[2][0]
    name, mod = next(iter(lin.items()))
    A = torch.randn(4, mod.base.in_features, requires_grad=True)
    B = torch.zeros(mod.base.out_features, 4, requires_grad=True)
    mod.set_delta(A, B, 1.0)
    same = model(b, 2)[2][0]
    assert torch.allclose(base, same, atol=1e-6)  # zero delta: identical function
    with torch.no_grad():
        B.normal_()
    changed = model(b, 2)[2][0]
    changed.sum().backward()
    assert not torch.allclose(base, changed) and A.grad is not None and B.grad.abs().sum() > 0
    model.clear_deltas()
    assert torch.allclose(model(b, 2)[2][0], base, atol=1e-6)


def test_shared_head_every_loop(model):
    rng = np.random.default_rng(6)
    b = collate([synth(rng, [((4, 4), (4, 4))], (4, 4))], 10, "cpu")
    outs = model(b, 16, read_at=[1, 2, 4, 8, 16])
    assert sorted(outs) == [1, 2, 4, 8, 16]
    assert not torch.allclose(outs[1][0], outs[16][0])  # depth changes the read-out
    # the head is one set of modules (no per-depth heads)
    assert sum(1 for n, _ in model.named_modules() if n.endswith("cell_head")) == 1
