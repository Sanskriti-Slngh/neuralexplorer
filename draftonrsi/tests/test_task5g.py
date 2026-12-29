"""Task 5G: unfamiliar rules, uniqueness, sets, adaptation arms. CPU; synthetic data only."""
import numpy as np
import torch

from scripts.task5b_train import loss_per_example
from scripts.task5d import FN, _ghash, _same
from scripts.task5e import CANVAS, samples_of, state_hash
from scripts.task5g import (D4, INV8, NEW, NEW_PAIRS, _rng, adapt_batch, all_sets, consistent8, grid8, hashes, make_arm,
                            new_group, new_pairing, unique8)
from srsi_env.ops import fliph, flipv, rot90


def test_d4_semantics_and_compositions():
    g = np.arange(6, dtype=np.int8).reshape(2, 3)
    for i in range(4):
        assert _same(D4[i](g), FN[i](g))                                      # familiar ops = Task 5D
    assert _same(D4[4](g), rot90(rot90(g)))                                   # ROT180 = ROT90^2
    assert _same(D4[5](g), rot90(rot90(rot90(g))))                            # ROT270 = ROT90^3
    assert _same(D4[6](g), fliph(rot90(g))) and D4[6](g)[1, 0] == g[0, 1]     # TRANSPOSE: O[r,c] = G[c,r]
    assert _same(D4[7](g), flipv(rot90(g)))                                   # ANTITRANSPOSE
    H, W = g.shape
    assert all(D4[7](g)[r, c] == g[H - 1 - c, W - 1 - r] for r in range(W) for c in range(H))
    for i in range(8):
        assert _same(D4[INV8[i]](D4[i](g)), g)


def test_semantic_uniqueness_and_episodes():
    rng = _rng("t")
    for sq in (True, False):
        for _ in range(50):
            x = grid8(rng, frozenset(), sq)
            assert unique8(x) and ((x.shape[0] == x.shape[1]) == sq)
    grp = new_group(rng, frozenset(), "g", False, 1)
    assert [e["op"] for e in grp] == NEW and len({_ghash(e["target"]) for e in grp}) == 4
    for e in grp:                                                             # one demonstration identifies the rule among all 8
        assert consistent8(e["xs"], [d[1] for d in e["demos"]], True) == {e["op"]}
    for k in range(len(NEW_PAIRS)):
        e = new_pairing(rng, frozenset(), k)
        a, b = NEW_PAIRS[k]; ys = [d[1] for d in e["demos"]]
        assert {a, b} <= consistent8(e["xs"], ys, False) and consistent8(e["xs"], ys, True) == {e["op"]}


def test_sets_fresh_disjoint_and_adaptation_separate():
    sets, ex = all_sets()
    hs = {k: hashes(v) for k, v in sets.items()}
    names = list(hs)
    for i in range(len(names)):
        for j in range(i + 1, len(names)):
            assert not (hs[names[i]] & hs[names[j]])
    bt = adapt_batch(0, 1, ex)
    assert len(bt) == 32 and sum(e["op"] >= 4 for e in bt) == 24 and not (hashes(bt) & set().union(*hs.values()))
    assert [sum(e["op"] == o for e in bt) for o in NEW] == [6, 6, 6, 6]
    assert [e["query"].shape for e in adapt_batch(0, 1, ex)] == [e["query"].shape for e in bt]   # matched across arms
    assert any(e["square"] for e in sets["unf_final"]) and any(not e["square"] for e in sets["unf_final"])


def test_arms_start_identical_and_train_the_right_parameters():
    outs = {}
    s = samples_of(adapt_batch(0, 2, frozenset())[:6])
    for arm in ("enc", "lora", "full"):
        ind, params = make_arm(arm, "cpu", 0); ind.eval()
        with torch.no_grad():
            outs[arm] = ind([(*x[:4], None) for x in s], 2, CANVAS, "cpu")[0][2][0]
        h0 = state_hash(ind.backbone)
        opt = torch.optim.AdamW(params, lr=1e-3); ind.train()
        o, b = ind(s, 2, CANVAS, "cpu", read_at=[2]); loss = loss_per_example(o[2], b)[0]
        opt.zero_grad(); loss.backward(); opt.step()
        n_bb = sum(p.numel() for p in ind.backbone.parameters())
        if arm == "enc":
            assert state_hash(ind.backbone) == h0 and len(params) == len(list(ind.encoder.parameters()))
        if arm == "lora":
            ind.backbone.clear_deltas(); assert state_hash(ind.backbone) == h0   # base weights untouched
        if arm == "full":
            assert state_hash(ind.backbone) != h0 and sum(p.numel() for p in params) > n_bb
    assert torch.equal(outs["enc"], outs["lora"]) and torch.equal(outs["enc"], outs["full"])   # identical start (LoRA B = 0)
