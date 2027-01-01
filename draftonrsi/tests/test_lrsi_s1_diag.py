"""Tests for the S1 diagnostic adaptation variants (srsi_lrsi.diag). CPU, tiny model, synthetic grids."""
import numpy as np
import torch

from srsi_lrsi.act import adapt_act, stablemax_ce
from srsi_lrsi.diag import adapt_prefix, evaluate, prefixes_for, summarise
from srsi_lrsi.fast_state import augmentations
from srsi_lrsi.trm_lite import TRMConfig, TRMLite

torch.set_num_threads(2)
CFG = dict(side=11, d=32, heads=2, H_cycles=2, L_cycles=2, n_sup=1)


def _demos(n=3, seed=0):
    r = np.random.default_rng(seed)
    out = []
    for _ in range(n):
        x = r.integers(0, 10, (4, 5)).astype(np.int8)
        out.append((x, np.rot90(x).astype(np.int8)))
    return out


def _model():
    m = TRMLite(TRMConfig(**CFG), seed=0)
    with torch.no_grad():
        m.phi0.base.weight.normal_(0, 0.02)
    return m


def test_full_mode_is_bitwise_gate_b_adapt_act():
    m, d, augs = _model(), _demos(), augmentations(3, 7)
    e, l1 = adapt_act(m, d, augs, 6, 8, 1e-2, 4, 11)
    p, l2 = adapt_prefix(m, d, augs, 6, 8, 1e-2, 4, 11, mode="full")
    assert torch.equal(e, p) and l1["lm"] == l2["lm"]


def test_first_mode_changes_position_zero_only():
    m, d, augs = _model(), _demos(), augmentations(3, 7)
    p, _ = adapt_prefix(m, d, augs, 6, 8, 1e-2, 4, 11, mode="first")
    assert p.shape == (1, 32) and p.abs().sum() > 0
    pref = prefixes_for(m, p, "first", False, 3)
    phi0 = m.phi0.value.detach()
    assert torch.equal(pref[0][1:], phi0[1:]) and not torch.equal(pref[0][0], phi0[0])
    assert all(torch.equal(q, pref[0]) for q in pref)


def test_separate_vectors_with_one_augmentation_equal_the_shared_vector():
    m, d, augs = _model(), _demos(), augmentations(1, 7)
    p1, _ = adapt_prefix(m, d, augs, 5, 8, 1e-2, 4, 3, mode="first", separate=False)
    p2, _ = adapt_prefix(m, d, augs, 5, 8, 1e-2, 4, 3, mode="first", separate=True)
    assert torch.equal(p1, p2)


def test_separate_vectors_serve_their_own_augmentation():
    m, d, augs = _model(), _demos(), augmentations(3, 7)
    p, _ = adapt_prefix(m, d, augs, 8, 8, 1e-2, 4, 3, mode="first", separate=True)
    assert p.shape == (3, 32)
    pref = prefixes_for(m, p, "first", True, 3)
    assert not torch.equal(pref[0], pref[1])


def test_evaluate_counts_and_summary():
    m, d, augs = _model(), _demos(2), augmentations(3, 7)
    r = evaluate(m, [m.phi0.value.detach()] * 3, d, augs, 2)
    assert len(r) == 2 and all(len(x["exact"]) == len(x["valid"]) == len(x["loss"]) == 3 for x in r)
    s = summarise(r)
    assert s["n_examples"] == 2 and s["n_seq"] == 6 and 0 <= s["valid"] <= 1 and s["loss"] > 0


def test_stablemax_cpu_path_unchanged():
    torch.manual_seed(0)
    lg, lab = torch.randn(2, 5, 12), torch.randint(0, 12, (2, 5))
    ce, mask = stablemax_ce(lg, lab)
    assert ce.dtype == torch.float64 and mask.dtype == torch.bool


def test_evaluate_steps_final_step_matches_evaluate_and_halting_is_first_positive_q():
    from srsi_lrsi.diag import evaluate_steps, summarise_steps
    m, d, augs = _model(), _demos(2), augmentations(3, 7)
    pref = [m.phi0.value.detach()] * 3
    a = evaluate(m, pref, d, augs, 3)
    b = evaluate_steps(m, pref, d, augs, 3)
    for ra, rb in zip(a, b):
        last = rb["steps"][-1]
        assert ra["exact"] == last["exact"] and ra["valid"] == last["valid"] and np.allclose(ra["loss"], last["loss"])
        for j, h in enumerate(rb["halt"]):
            qs = [st["q"][j] for st in rb["steps"]]
            want = next((i + 1 for i, q in enumerate(qs) if q > 0), 3)
            assert h["step"] == want and h["exact"] == rb["steps"][want - 1]["exact"][j]
    s = summarise_steps(b)
    assert len(s["per_step"]) == 3 and s["n_seq"] == 6 and s["any_step_exact"] >= s["per_step"][-1]["exact"]


def test_micro_batch_accumulation_gives_the_full_batch_step():
    """One optimiser step from the same state: 2 x 4 accumulated == one batch of 8 (the first step's loss and gradient do not
    depend on the exploration draws, which only affect halting afterwards)."""
    m, d, augs = _model(), _demos(), augmentations(3, 7)
    for mode, sep in (("full", False), ("first", False), ("first", True)):
        p1, l1 = adapt_prefix(m, d, augs, 1, 8, 1e-2, 4, 11, mode=mode, separate=sep)
        p2, l2 = adapt_prefix(m, d, augs, 1, 8, 1e-2, 4, 11, mode=mode, separate=sep, micro=4)
        assert torch.allclose(p1, p2, atol=1e-6) and abs(l1["lm"][0] - l2["lm"][0]) < 1e-6
        p3, _ = adapt_prefix(m, d, augs, 6, 8, 1e-2, 4, 11, mode=mode, separate=sep, micro=4)      # multi-step runs and moves
        assert torch.isfinite(p3).all() and not torch.equal(p3, p2)
