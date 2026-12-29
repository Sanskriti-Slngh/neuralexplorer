"""Task 5F: scaffolded relationship learning. CPU only; synthetic data."""
import numpy as np
import torch

from scripts.task5b_train import loss_per_example
from scripts.task5d import FN, _ghash, _same
from scripts.task5e import CANVAS, consistent_ordered, consistent_unordered, samples_of, state_hash
from scripts.task5f import (_rng, all_sets, grid, lambda_at, make_group, make_pair_ep, make_single, nmse, overfit_set,
                            previous_eval_hashes, setup, subsets, targets, train_batch)


def test_grids_and_square_episodes():
    rng = _rng("t")
    for sq in (False, True):
        for _ in range(100):
            g = grid(rng, frozenset(), sq)
            assert (g.shape[0] == g.shape[1]) or not sq
            outs = [f(g) for f in FN]
            assert all(not _same(outs[i], outs[j]) for i in range(4) for j in range(i + 1, 4))
    grp = make_group(rng, frozenset(), "g", square=True, n=1)
    assert len(grp) == 4 and all(e["square"] and e["n_demos"] == 1 and len(e["demos"]) == 1 for e in grp)
    assert all(e["target"].shape == e["query"].shape for e in grp)              # square: ROT90 keeps the shape
    for e in grp:
        assert consistent_ordered(e["xs"], [d[1] for d in e["demos"]]) == {e["op"]}   # one demo identifies the op
    p = make_pair_ep(rng, frozenset(), 2)
    assert len(consistent_unordered(p["xs"], [d[1] for d in p["demos"]])) >= 2


def test_batch_composition_and_exclusion():
    mon, fin, ex, nprev = all_sets()
    prev = previous_eval_hashes()
    assert nprev == len(prev) > 2000
    hm = {_ghash(x) for e in mon for x in list(e["xs"]) + [e["query"]]}
    hf = {_ghash(x) for e in fin for x in list(e["xs"]) + [e["query"]]}
    assert not (hm & hf) and not (hm & prev) and not (hf & prev)                 # fresh, disjoint sets
    S = subsets(fin)
    assert len(S["groups_square"]) == len(S["groups_mixed"]) == 256 and len(S["single_1demo"]) == 128 and len(S["pairing"]) == 120
    tb = train_batch(5, ex)
    assert len(tb) == 32 and not ({_ghash(x) for e in tb for x in list(e["xs"]) + [e["query"]]} & ex)
    assert sorted(e["op"] for e in tb if e["kind"] == "single") == [0, 0, 0, 1, 1, 1, 2, 2, 2, 3, 3, 3]
    ov = overfit_set(ex)
    assert [sum(e["op"] == o for e in ov) for o in range(4)] == [16] * 4


def test_target_only_from_op_and_encoder_input_is_demos():
    ind, Emb = setup("cpu")
    eps = train_batch(1, frozenset())[:8]
    t = targets([e["op"] for e in eps], Emb)
    assert torch.equal(t[0], ind.backbone.op_embed.weight[eps[0]["op"]])
    assert all(len(s) == 5 for s in samples_of(eps))                            # no metadata reaches the model
    r = ind.encoder([e["demos"] for e in eps], "cpu")                            # the encoder's only input
    assert r.shape == (8, 128)
    x = torch.randn(3, 128); assert torch.allclose(nmse(x, x), torch.zeros(3))
    assert torch.allclose(nmse(torch.zeros(2, 128), t[:2]), torch.ones(2))


def test_gradient_flow_and_frozen_backbone_both_phases():
    ind, Emb = setup("cpu"); h0 = state_hash(ind.backbone)
    opt = torch.optim.AdamW(ind.encoder.parameters(), lr=1e-3)
    eps = train_batch(2, frozenset())
    tgt = targets([e["op"] for e in eps], Emb)
    r = ind.encoder([e["demos"] for e in eps], "cpu"); loss = nmse(r, tgt).mean()        # Phase A
    opt.zero_grad(); loss.backward()
    assert all(p.grad is not None and float(p.grad.abs().sum()) > 0 for p in ind.encoder.parameters())
    assert all(p.grad is None for p in ind.backbone.parameters()); opt.step()
    outs, b = ind(samples_of(eps), 2, CANVAS, "cpu", read_at=[2]); b["rule_vec"].retain_grad()   # Phase B
    loss = loss_per_example(outs[2], b)[0] + 0.5 * nmse(b["rule_vec"], tgt).mean()
    opt.zero_grad(); loss.backward()
    assert float(b["rule_vec"].grad.norm()) > 0 and all(p.grad is None for p in ind.backbone.parameters())
    opt.step()
    assert state_hash(ind.backbone) == h0
    assert lambda_at(1, 1000) > 0.99 and lambda_at(600, 1000) == 0.0 and lambda_at(1000, 1000) == 0.0


def test_overfit_gate_can_decrease_representation_error():
    ind, Emb = setup("cpu")
    data = overfit_set(frozenset())[::4]; t = targets([e["op"] for e in data], Emb)
    opt = torch.optim.AdamW(ind.encoder.parameters(), lr=3e-3); first = None
    for _ in range(30):
        loss = nmse(ind.encoder([e["demos"] for e in data], "cpu"), t).mean()
        opt.zero_grad(); loss.backward(); opt.step(); first = first or float(loss)
    assert float(loss) < 0.8 * first
