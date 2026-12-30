"""Task 7S-B: speculative generator-verifier (trunk/decoder split of the frozen H1, candidate accounting, features,
verifier equivariance, acceptance rule and policy check counts, data roles)."""
from pathlib import Path

import numpy as np
import pytest
import torch

from scripts import task7b as T
from scripts import task7poc as PC
from srsi_meta import hyperlora as HL
from srsi_meta import speculative as SP

CPU = torch.device("cpu")
ROOT = Path(__file__).resolve().parent.parent
H1_CKPT = ROOT / "runs7hb" / "ckpt_slim" / "e2e_H1.pt"


def _setup(dtype=torch.float32, trained=True):
    m = T.load_model(T.S0_CKPT, CPU).to(dtype); sp = PC.edit_space(m)
    torch.manual_seed(0); H = HL.HyperLoRA(sp, "full")
    if trained and H1_CKPT.exists():
        H.load_state_dict(torch.load(H1_CKPT, map_location="cpu", weights_only=False)["gen"])
    H = H.to(dtype).eval()
    ep = PC.stream_uncached(1, 0, frozenset())
    return m, sp, H, HL.support_features(m, sp, ep["support"][:12], CPU)


def test_trunk_plus_decode_is_exactly_h1_forward():
    m, sp, H, f = _setup(torch.float64)
    with torch.no_grad():
        ref = H(f); out = SP.h1_decode(H, SP.h1_trunk(H, f))
    for k in ("A", "B"):
        for a, b in zip(ref[k], out[k]):
            assert torch.equal(a, b)


def test_candidate_set_has_eight_including_no_update_and_h1():
    m, sp, H, f = _setup()
    heads = SP.CandidateHeads(H, init_scale=0.0)
    with torch.no_grad():
        c, Z = SP.candidate_set(H, heads, f, sp, 0.1)
        ref = sp.project(H(f), 0.1)
    assert len(c) == SP.N_CAND == 8 and c[0] is None
    for k in ("A", "B"):
        for a, b in zip(c[1][k], ref[k]):
            assert torch.equal(a, b)                                     # c1 is H1's own edit
    for ck in c[2:]:                                                     # zero offsets reproduce H1 exactly
        for a, b in zip(ck["B"], ref["B"]):
            assert torch.allclose(a, b, atol=1e-6)
    ext = [ref] * 6
    c2, _ = SP.candidate_set(H, None, f, sp, 0.1, external=ext)
    assert len(c2) == 8
    with pytest.raises(AssertionError):
        SP.candidate_set(H, None, f, sp, 0.1, external=ext[:5])


def test_only_offset_parameters_receive_gradient():
    m, sp, H, f = _setup()
    heads = SP.CandidateHeads(H, init_scale=0.02)
    Z = SP.h1_trunk(H, f)
    loss = sum(sp.project(SP.h1_decode(H, z), 0.1)["B"][0].pow(2).sum() for z in heads(Z))
    loss.backward()
    assert all(p.grad is None for p in H.parameters())
    assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in heads.parameters())
    assert not any(n.startswith("H") for n, _ in heads.named_parameters())     # H1 is not part of the trainable module
    assert sum(p.numel() for p in heads.parameters()) == 6 * 128 + 6 * (128 * 128 * 2 + 128 * 2)


def test_taylor_term_matches_finite_difference():
    m, sp, H, f = _setup(torch.float64)
    with torch.no_grad():
        st = sp.project(H(f), 0.1)
    from srsi_meta import flood_adapt as FA
    ep = PC.stream_uncached(1, 0, frozenset()); sup = ep["support"][:12]
    b = FA.batch_of([g for g, _ in sup], [y for _, y in sup], CPU)

    def L(scale):
        D = [scale * d for d in sp.dense(st)]
        sp.apply({"D": D})
        try:
            with torch.no_grad():
                outs, _ = FA.run_loops(m, b, FA.T_MAX, range(1, FA.T_MAX + 1))
                Lt, _ = FA.per_loop_losses(outs, b, range(1, FA.T_MAX + 1))
                return float(FA.multi_depth(Lt))
        finally:
            sp.clear()
    eps = 1e-4
    fd = (L(eps) - L(-eps)) / (2 * eps)
    assert abs(float(SP.taylor(sp, f["G"], st).sum()) - fd) <= 1e-5 * max(1.0, abs(fd))
    assert torch.equal(SP.taylor(sp, f["G"], None), torch.zeros(sp.n, dtype=sp.dtype))


def test_candidate_features_dimension_and_no_update_flag():
    m, sp, H, f = _setup()
    with torch.no_grad():
        st = sp.project(H(f), 0.1)
    h1d = sp.dense(st)
    a, b = SP.cand_features(sp, f["G"], None, h1d), SP.cand_features(sp, f["G"], st, h1d)
    assert a.shape == b.shape == (35,)
    assert a[-1] == 1 and b[-1] == 0 and torch.count_nonzero(a[:-1]) == 0
    assert abs(float(b[25]) - 1.0) < 1e-5                                # cosine to H1 of H1's own edit


def test_verifier_is_permutation_equivariant_over_candidates():
    torch.manual_seed(0); V = SP.Verifier().eval()
    s = torch.randn(3, 128 + 2 * 144 + 8); c = torch.randn(3, 8, 35); perm = torch.randperm(8)
    with torch.no_grad():
        mu, lv = V(s, c); mu2, lv2 = V(s, c[:, perm])
    assert torch.allclose(mu[:, perm], mu2, atol=1e-5) and torch.allclose(lv[:, perm], lv2, atol=1e-5)
    y = torch.randn(3, 8, 3); loss, parts = SP.verifier_loss(mu, lv, y)
    assert torch.isfinite(loss) and parts["rank"] > 0


def _meas():
    # 8 candidates; c0 no-update. W_check: c3 best (0.6 better), c5 improves 0.3 but loses a correct check instance,
    # c6 improves 0.5 but loses 2 retention instances, c2 improves only 0.1 (< delta).
    return {"W_check": [3.0, 2.9, 2.9, 2.4, 3.1, 2.7, 2.5, 3.0], "c8_check": [3, 3, 3, 3, 3, 2, 3, 3],
            "c8_ret": [15, 15, 15, 14, 15, 15, 13, 15], "W_one": [3, 3, 2, 3, 1, 3, 2, 3],
            "taylor": [0.0, -0.1, -0.5, -0.2, -0.9, 0.0, -0.3, 0.1]}


def test_acceptance_rule_efficiency_correctness_retention():
    M = _meas()
    assert not SP.accept(M, 0) and not SP.accept(M, 2)                  # c2: 0.1 < delta
    assert SP.accept(M, 3)                                               # 0.6 >= delta, correct kept, retention -1 allowed
    assert not SP.accept(M, 5)                                           # loses a correct check instance
    assert not SP.accept(M, 6)                                           # loses two retention instances
    assert SP.choose(M, [5, 6]) == 0 and SP.choose(M, [2, 3]) == 3


def test_policy_check_accounting():
    M = _meas()
    pred = {"I_mu": [0, 0.1, 0.2, 0.9, 0.1, 0.8, 0.5, 0], "I_sd": [0.1] * 8, "dA_mu": [0] * 8, "dR_mu": [0] * 8}
    P = SP.policies(M, pred, np.random.default_rng(0), m=2, delta=0.25)
    assert P["no_update"] == (0, 0, 0) and P["H1_alone"] == (1, 0, 0)
    assert P["exhaustive"] == (3, 8, 0)                                  # exhaustive = 8 checks (c0 included)
    assert P["random_2"][1] == 3 and P["taylor_2"][1] == 3 and P["verifier_2"][1] == 3
    assert P["taylor_2"][0] == 0                                         # Taylor picks c4, c2: neither passes
    assert P["one_instance_2"] == (0, 3, 8)                              # ranks c4, c2 by one instance: neither passes
    assert P["verifier_2"][0] == 3                                       # LCB top-2 = c3, c5 -> c3 accepted
    assert P["verifier_only"] == (3, 0, 0)


def test_data_roles_are_disjoint_streams():
    from scripts import task7s as S
    assert S.P["offset"] == 400_000 and S.P["offset"] > PC.P["offset"] + PC.P["meta_steps"] * PC.P["meta_batch"]
    assert S.P["offset"] not in T.STREAM.values()
    assert S.P["n_adapt"] + S.P["n_check"] == 16                         # trunk pass and check set split the support
    a = S.base_set("retprobe", 0, 4, frozenset()); b = S.base_set("retlab", 0, 4, frozenset())
    assert [x[0].tobytes() for x in a] != [x[0].tobytes() for x in b]   # acceptance probe and retention labels: separate streams
    tr, va = S.episode_sets.__code__.co_varnames, None                     # validation enters only the reporting set
    src = Path(S.__file__).read_text()
    assert "M[\"train\"]" in src and "tensors(M[\"val\"])" in src and src.count("tensors(M[\"train\"])") == 1
