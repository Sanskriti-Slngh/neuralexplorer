"""Task 5E: demonstration encoder, latent rule token, episodes. CPU only; synthetic data."""
import numpy as np
import torch

from scripts.task5b_train import loss_per_example
from scripts.task5d import FN, _ghash, _same
from scripts.task5e import (CANVAS, PAIRS, _rng, build_inducer, consistent_ordered, consistent_unordered, eval_set,
                            make_group, make_pairing, samples_of, state_hash, train_batch)
from srsi_model.data import collate
from srsi_model.model import ROLE_DEMO_IN, ROLE_DEMO_OUT
from srsi_model.rule_encoder import DemoEncoder, RuleInducer


def _eps(n=8, seed=0):
    return train_batch(1000 + seed, frozenset())[:n]


def test_inputs_are_isolated():
    ind = build_inducer("5d")
    s = samples_of(_eps())
    b = ind.make_batch(s, CANVAS, "cpu")
    assert "op" not in b and b["rule_vec"].shape == (8, 128)                     # no operation id anywhere
    assert not ((b["role"] == ROLE_DEMO_IN) | (b["role"] == ROLE_DEMO_OUT))[b["valid"]].any()   # backbone sees no demos
    assert b["op_mask"].sum() == 8
    # the encoder's input is the demonstrations only (signature), and the sample carries no metadata
    assert all(len(x) == 5 and isinstance(x[2], tuple) for x in s)
    tok = DemoEncoder.tokens(s[0][2])
    assert len(tok[0]) == 1 + sum(a.size + c.size for a, c in s[0][2])


def test_rule_vector_lives_in_op_token_space():
    ind = build_inducer("5d").eval(); bb = ind.backbone
    q = [e["query"] for e in _eps(4)]
    for a in range(4):
        tok = collate([("u", 0, (), g, None) for g in q], CANVAS, "cpu", ops=[a] * 4)
        rv = collate([("u", 0, (), g, None) for g in q], CANVAS, "cpu", ops=[0] * 4); del rv["op"]
        rv["rule_vec"] = bb.op_embed.weight[a].expand(4, -1)
        with torch.no_grad():
            assert torch.allclose(bb(tok, 2)[2][0], bb(rv, 2)[2][0], atol=1e-5)
    both = collate([("u", 0, (), q[0], None)], CANVAS, "cpu", ops=[1]); both["rule_vec"] = torch.zeros(1, 128)
    try:
        bb(both, 2); raise AssertionError
    except KeyError:
        pass


def test_frozen_backbone_unchanged_and_gradient_reaches_rule_token():
    ind = build_inducer("5d"); ind.backbone.requires_grad_(False)
    h0 = state_hash(ind.backbone); e0 = {k: v.clone() for k, v in ind.encoder.state_dict().items()}
    opt = torch.optim.AdamW(ind.encoder.parameters(), lr=1e-3)
    s = samples_of(_eps())
    for _ in range(3):
        outs, b = ind(s, 2, CANVAS, "cpu", read_at=[2]); b["rule_vec"].retain_grad()
        loss = loss_per_example(outs[2], b)[0]; opt.zero_grad(); loss.backward()
        assert float(b["rule_vec"].grad.norm()) > 0
        assert all(p.grad is None for p in ind.backbone.parameters())
        assert all(p.grad is not None for n, p in ind.encoder.named_parameters()), [n for n, p in ind.encoder.named_parameters() if p.grad is None]
        opt.step()
    assert state_hash(ind.backbone) == h0
    assert any(not torch.equal(v, ind.encoder.state_dict()[k]) for k, v in e0.items())


def test_counterfactual_groups_and_pairing_episodes():
    rng = _rng("test")
    g = make_group(rng, frozenset(), "g0")
    assert [e["op"] for e in g] == [0, 1, 2, 3]
    assert all(all(_same(x, y) for x, y in zip(e["xs"], g[0]["xs"])) and _same(e["query"], g[0]["query"]) for e in g)
    assert len({_ghash(e["target"]) for e in g}) == 4                            # four distinct query answers
    for e in g:
        assert consistent_ordered(e["xs"], [d[1] for d in e["demos"]]) == {e["op"]}
    for k in range(6):
        e = make_pairing(rng, frozenset(), k)
        a, b = PAIRS[k]; ys = [d[1] for d in e["demos"]]
        assert {a, b} <= consistent_unordered(e["xs"], ys) and consistent_ordered(e["xs"], ys) == {e["op"]}
        other = b if e["op"] == a else a
        rep = [FN[other](x) for x in e["xs"]]                                    # re-paired demos = the other op
        assert sorted(map(_ghash, rep)) == sorted(map(_ghash, ys)) and consistent_ordered(e["xs"], rep) == {other}
        assert len(e["demos"]) == 4


def test_eval_grids_excluded_from_training():
    eps, ex = eval_set("t_eval", 4, 1)
    tb = train_batch(3, ex)
    assert not ({_ghash(x) for e in tb for x in list(e["xs"]) + [e["query"]]} & ex)
    kinds = [e["kind"] for e in tb]
    assert kinds.count("group") == 16 and kinds.count("single") == 12 and kinds.count("pairing") == 4
    assert sorted(e["op"] for e in tb if e["kind"] == "single") == [0, 0, 0, 1, 1, 1, 2, 2, 2, 3, 3, 3]


def test_no_target_leakage():
    ind = build_inducer("5d").eval()
    s = samples_of(_eps(4)); alt = [(*x[:4], np.zeros((1, 1), np.int8)) for x in s]
    with torch.no_grad():
        o1, _ = ind(s, 2, CANVAS, "cpu"); o2, _ = ind(alt, 2, CANVAS, "cpu"); o0, _ = ind([(*x[:4], None) for x in s], 2, CANVAS, "cpu")
    assert all(torch.equal(p, q) and torch.equal(p, r) for p, q, r in zip(o1[2], o2[2], o0[2]))


def test_end_to_end_scratch_and_removed_demos():
    torch.manual_seed(0)
    ind = build_inducer("scratch"); opt = torch.optim.AdamW(ind.parameters(), lr=2e-3)
    s = samples_of(_eps(8, seed=1)); losses = []
    for _ in range(25):
        outs, b = ind(s, 2, CANVAS, "cpu", read_at=[2]); loss = loss_per_example(outs[2], b)[0]
        opt.zero_grad(); loss.backward(); opt.step(); losses.append(float(loss))
    assert losses[-1] < 0.7 * losses[0]
    with torch.no_grad():
        ind.eval(); out, b = ind(s, 2, CANVAS, "cpu", demos_override=[()] * len(s))   # removed demonstrations
    assert torch.allclose(b["rule_vec"], b["rule_vec"][:1].expand_as(b["rule_vec"]))  # one constant rule vector
