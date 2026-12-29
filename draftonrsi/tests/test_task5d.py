"""Task 5D: operation-conditioning token and conditional-execution data. CPU, synthetic only."""
import numpy as np
import torch

from scripts.task5b_train import loss_per_example
from scripts.task5d import (CANVAS, FN, OPS, _ghash, _rng, _same, build, eval_grids, evaluate, sample_grid, train_batch)
from srsi_model.data import collate
from srsi_model.model import ROLE_CANVAS, ROLE_SIZE, LoopedReasoner, ModelConfig, count_parameters

TINY = dict(d_model=32, n_heads=2, d_ffn=64, n_blocks=2, max_loops=4, n_ops=4)


def test_shared_init_and_parameter_difference():
    torch.manual_seed(0); a = LoopedReasoner(); ra = torch.rand(2)
    torch.manual_seed(0); b = LoopedReasoner(ModelConfig(n_ops=4)); rb = torch.rand(2)
    sa, sb = a.state_dict(), b.state_dict()
    assert set(sb) - set(sa) == {"op_embed.weight"} and all(torch.equal(sa[k], sb[k]) for k in sa) and torch.equal(ra, rb)
    assert count_parameters(b) - count_parameters(a) == 4 * 128 == 512


def test_operation_token_layout_and_embedding():
    g = np.array([[1, 0], [0, 2]], np.int8)
    s = [("a", 0, (), g, None), ("b", 0, (), g, None)]
    plain = collate(s, CANVAS, "cpu"); tok = collate(s, CANVAS, "cpu", ops=[3, None])
    assert "op_mask" not in plain and tok["op_mask"].sum() == 1                      # one token, only where given
    assert tok["valid"][0].sum() == plain["valid"][0].sum() + 1 and tok["valid"][1].sum() == plain["valid"][1].sum()
    for k in ("canvas_mask", "size_mask"):                                           # never counted as canvas / size
        assert tok[k][:, :plain[k].shape[1]].eq(plain[k]).all() and not tok[k][tok["op_mask"]].any()
    m = build(TINY)
    x = m.embed(tok)
    assert torch.equal(x[tok["op_mask"]][0], m.op_embed.weight[3])                  # whole embedding = op vector (no position)
    try:
        LoopedReasoner(ModelConfig(**{**TINY, "n_ops": 0})).embed(tok); raise AssertionError
    except KeyError:
        pass
    with torch.no_grad():                                                            # removed token: model still runs
        m.eval(); m(plain, 2)


def test_data_operation_not_inferable_and_matched():
    rng = _rng("test")
    for _ in range(200):
        g = sample_grid(rng)
        outs = [f(g) for f in FN]
        assert all(not _same(outs[i], outs[j]) for i in range(4) for j in range(i + 1, 4))
    smp, ops = train_batch(7, frozenset())
    assert [ops.count(k) for k in range(4)] == [8, 8, 8, 8]
    smp2, ops2 = train_batch(8, frozenset())
    assert all(len(s[2]) == 0 for s in smp)                                         # no demonstrations
    assert all(np.array_equal(s[4], FN[o](s[3])) for s, o in zip(smp, ops))
    # grids are drawn before / independently of the op: same step -> same grids whatever the op rotation
    rng_a = _rng("train", 7)
    assert all(np.array_equal(sample_grid(rng_a), s[3]) for s in smp)
    grids, ex = eval_grids(16)
    assert len({_ghash(g) for g in grids}) == 16
    assert not ({_ghash(s[3]) for s in smp} & ex)


def test_no_target_leakage():
    m = build(TINY).eval(); g = np.array([[1, 2, 0]], np.int8)
    a = collate([("u", 0, (), g, FN[1](g))], CANVAS, "cpu", ops=[1])
    b = collate([("u", 0, (), g, np.zeros((4, 4), np.int8))], CANVAS, "cpu", ops=[1])
    with torch.no_grad():
        assert all(torch.equal(p, q) for p, q in zip(m(a, 2)[2], m(b, 2)[2]))


def test_end_to_end_conditional_training_and_evaluation():
    m = build(TINY).train(); opt = torch.optim.AdamW(m.parameters(), lr=3e-3)
    smp, ops = train_batch(1, frozenset(), batch=8)
    b = collate(smp, CANVAS, "cpu", ops=ops)
    losses = []
    for _ in range(40):
        loss = loss_per_example(m(b, 2, read_at=[2])[2], b)[0]
        opt.zero_grad(); loss.backward(); opt.step(); losses.append(float(loss))
    assert losses[-1] < 0.6 * losses[0] and m.op_embed.weight.grad is not None
    grids, _ = eval_grids(6)
    e = evaluate(m, grids, "cpu")
    assert set(e["per_op"]) == set(OPS) and len(e["token_changed"]) == 12 and 0 <= e["complete_group"] <= 1
    assert set(e["token_removed"]["output_matches_op"]) == set(OPS) | {"none"}
