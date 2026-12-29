"""Task 3: counterfactual construction, causal halting features, real early exit (CPU, synthetic)."""
import numpy as np
import torch

from scripts.task3_lib import apply, build_conditions, colour_perm, verify_counterfactual
from srsi_data.loader import Episode
from srsi_model.data import collate
from srsi_model.halting import N_FEAT, HaltingHead, expected_utility_loss, loop_features, run_early_exit
from srsi_model.model import LoopedReasoner, ModelConfig


def ep(uid, rng, n=3, side=4):
    demos = []
    for _ in range(n):
        a = rng.integers(0, 4, (side, side)).astype(np.int8)
        demos.append((a, (a + 1).astype(np.int8) % 10))   # rule: colour + 1
    q = rng.integers(0, 4, (side, side)).astype(np.int8)
    return Episode(uid, tuple(demos), (q,)), ((q + 1) % 10).astype(np.int8)


def test_counterfactuals_consistent_and_verified():
    rng = np.random.default_rng(0)
    eps, tg, fam = [], {}, {}
    for i in range(6):
        e, t = ep(f"u{i}", rng); eps.append(e); tg[e.uid] = (t,); fam[e.uid] = "A" if i < 3 else "B"
    conds, _ = build_conditions(eps, tg, fam)
    assert len(conds["original"]) == 6 and len(conds["removed"]) == 6 and all(len(c[2]) == 0 for c in conds["removed"])
    for it in conds["cf_output"]:
        u, k, demos, q, new_t, t = it
        orig = next(e for e in eps if e.uid == u)
        assert verify_counterfactual(it, orig.demos, "cf_output")
        for (a0, b0), (a1, b1) in zip(orig.demos, demos):
            assert np.array_equal(a0, a1)                       # inputs untouched
        # tampering is detected: break one demo output cell
        bad = list(demos); a1, b1 = bad[0]; b1 = b1.copy(); b1[0, 0] = (b1[0, 0] + 1) % 10; bad[0] = (a1, b1)
        assert not verify_counterfactual((u, k, tuple(bad), q, new_t, t), orig.demos, "cf_output")
        assert not np.array_equal(new_t, t)
    for it in conds["cf_relabel"]:
        assert verify_counterfactual(it, next(e for e in eps if e.uid == it[0]).demos, "cf_relabel")
    for it in conds["shuffled"]:
        orig = next(e for e in eps if e.uid == it[0])
        assert any(not np.array_equal(b0, b1) for (_, b0), (_, b1) in zip(orig.demos, it[2]))
    for it in conds["same_family"]:
        assert fam[it[0]] == fam[next(e.uid for e in eps if e.demos is it[2])]
    p = colour_perm(1, [3]); assert p[0] == 0 and p[3] != 3 and sorted(p) == list(range(10))


def _batch(rng, n=5):
    s = []
    for i in range(n):
        e, t = ep(f"x{i}", rng, n=2, side=3 + i % 3)
        s.append((e.uid, 0, e.demos, e.queries[0], None))
    return collate(s, 10, "cpu")


def test_features_are_causal_and_early_exit_matches_full_run():
    torch.manual_seed(0)
    m = LoopedReasoner(ModelConfig()).eval()
    b = _batch(np.random.default_rng(1))
    full = loop_features(m, b, 16)
    short = loop_features(m, b, 5)
    for t in range(5):  # features at loop t do not depend on how many loops follow
        assert torch.allclose(full[t][0], short[t][0], atol=1e-5)
    assert full[0][0].shape == (5, N_FEAT)
    stop_at = torch.tensor([1, 3, 3, 9, 16])
    st, grids, H, W = run_early_exit(m, b, lambda t, f, idx: stop_at[idx] == t)
    assert st.tolist() == stop_at.tolist()
    for i, t in enumerate(stop_at.tolist()):
        assert torch.equal(grids[i], full[t - 1][1][i]) and H[i] == full[t - 1][2][i] and W[i] == full[t - 1][3][i]


def test_expected_utility_prefers_waiting_for_correct_loop():
    correct = torch.zeros(2, 16); correct[0, 5:] = 1  # sample 0 becomes correct at loop 6; sample 1 never
    early = torch.zeros(2, 16); early[:, 0] = 1.0
    late = torch.zeros(2, 16); late[0, 5] = 1.0; late[1, 0] = 1.0
    l_early, loops_early = expected_utility_loss(early, correct, 0.1)
    l_late, loops_late = expected_utility_loss(late, correct, 0.1)
    assert l_late < l_early and loops_late > loops_early
    assert HaltingHead()(torch.randn(3, N_FEAT)).shape == (3,)
