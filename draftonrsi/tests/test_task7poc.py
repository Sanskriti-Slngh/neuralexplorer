"""Task 7-PoC: family B, the five-family stream, the C1 control's experience, attainability, alpha0, sealed final."""
import json

import numpy as np
import pytest
import torch

from scripts import task7poc as PC
from srsi_env import flood_families as FF


def test_family_b_covers_three_sided_grids_and_respects_exclusion():
    eps = [FF.base_episode(("t", i), 16, 32) for i in range(12)]
    three = np.mean([min(g.shape) == 3 for e in eps for g, _ in e.support + e.query])
    assert three > 0.15                                                     # 5D-R base rate: 149 / 512 in val_ret
    for e in eps:
        for g, y in e.support + e.query:
            assert np.array_equal(FF.flood(g)[0], y)
    ex = frozenset(FF.episode_hashes(eps[0]))
    assert not (ex & set(FF.episode_hashes(FF.base_episode(("t", 0), 16, 32, ex))))


def test_five_family_stream_shares_labels_hidden_and_cache_equals_generation(tmp_path, monkeypatch):
    monkeypatch.setattr(PC, "OUT", tmp_path)
    monkeypatch.setitem(PC.P, "meta_steps", 5); monkeypatch.setitem(PC.P, "n_S", 3); monkeypatch.setitem(PC.P, "n_Q", 3); monkeypatch.setitem(PC.P, "n_R", 2)
    monkeypatch.setattr(PC, "excl", lambda: frozenset())
    fams = [PC.stream_uncached(s, j, frozenset())["family"] for s in range(1, 6) for j in range(4)]
    assert fams.count("B") == 4 and len(fams) == 20                         # family B = 20% of meta-training episodes
    PC._C.clear(); PC.stage_cache(); PC._C.clear()
    for s in (1, 5):
        for j in range(4):
            a, b = PC.stream(frozenset())(s, j), PC.stream_uncached(s, j, frozenset())
            assert "family" not in a                                        # research-only label never passed on
            assert all(np.array_equal(x[0], y[0]) and np.array_equal(x[1], y[1]) for k in ("support", "query", "ret") for x, y in zip(a[k], b[k]))
    PC._C.clear()


def test_constant_edit_receives_the_same_query_and_retention_experience(monkeypatch):
    from srsi_meta import flood_adapt as FA
    from scripts import task7b as T
    seen = []
    real = FA.flood_objective

    def spy(m, sp, st, tr, hq, hr, rb, d, **kw):
        seen.append((hq.get(), hr.get())); return real(m, sp, st, tr, hq, hr, rb, d, **kw)
    monkeypatch.setattr(FA, "flood_objective", spy)
    m = T.load_model(T.S0_CKPT, torch.device("cpu")); sp = PC.edit_space(m)
    st = {"A": [a.clone().requires_grad_() for a in sp.A0], "B": [torch.zeros_like(b).requires_grad_() for b in sp.zeros()["B"]]}
    eps = [PC.stream_uncached(1, j, frozenset()) for j in range(2)]
    loss, parts = PC.c1_loss(m, sp, st, torch.device("cpu"))(eps)
    same = lambda a, b: len(a) == len(b) and all(x[0] is y[0] and x[1] is y[1] for x, y in zip(a, b))
    assert len(seen) == 2 and all(same(q, e["query"]) and same(r, e["ret"]) for (q, r), e in zip(seen, eps))
    assert "support" in parts and torch.isfinite(loss)
    loss.backward(); assert any(float(b.grad.abs().sum()) > 0 for b in st["B"])


def test_attainability_and_alpha0_from_s0_only():
    assert PC.attainable(4.36, 1.0) and not PC.attainable(0.55, 1.0)
    g = json.loads((PC.ROOT / "runs7b" / "generic.json").read_text())
    assert PC.alpha0() == pytest.approx(g["S0_val_in"]["pooled"]["acc_by_loop"]["8"] - 0.01, abs=1e-12)


def test_final_refuses_without_a_frozen_selection(tmp_path, monkeypatch):
    monkeypatch.setattr(PC, "OUT", tmp_path)
    with pytest.raises(SystemExit):
        PC.stage_final()


@pytest.mark.skipif(not torch.backends.mps.is_available(), reason="MPS only")
def test_monitored_adaptation_runs_on_mps():
    """Regression: the generator's saturation monitor used float64 on device tensors (unsupported on MPS)."""
    from scripts import task7b as T
    from srsi_meta import flood_adapt as FA
    from srsi_meta.meta_train import probe_flood
    d = torch.device("mps"); m = T.load_model(T.S0_CKPT, d); sp = PC.edit_space(m)
    ep = PC.stream_uncached(1, 0, frozenset())
    pr, st = probe_flood(m, sp, T.gen_new(sp, 1e-3), ep["support"], 2, d, 0.1, FA.adapt_flood)
    assert pr["inner_steps"] and all(np.isfinite(v) for s in pr["inner_steps"] for v in s.values() if isinstance(v, float))
