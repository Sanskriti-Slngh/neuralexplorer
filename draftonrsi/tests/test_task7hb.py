"""Task 7H-B: structured LoRA hypernetwork H1 (feature capture, initialisation, gradient flow, controls)."""
import numpy as np
import pytest
import torch

from scripts import task7b as T
from scripts import task7poc as PC
from srsi_meta import flood_adapt as FA
from srsi_meta import hyperlora as HL

CPU = torch.device("cpu")


def _setup(dtype=torch.float32):
    m = T.load_model(T.S0_CKPT, CPU).to(dtype); sp = PC.edit_space(m)
    return m, sp


def test_captured_pairs_reconstruct_the_support_gradient_with_masking_and_loops():
    m, sp = _setup(torch.float64)
    ep = PC.stream_uncached(1, 1, frozenset())                              # mixed grid sizes -> padding present
    f = HL.support_features(m, sp, ep["support"], CPU)
    assert all(n == FA.T_MAX for n in f["n_calls"])                          # one capture per shared-block call (8 loops)
    b = FA.batch_of([g for g, _ in ep["support"]], [y for _, y in ep["support"]], CPU)
    n_valid = int(b["valid"].sum())
    assert n_valid < b["valid"].numel()                                     # the episode really has padded positions
    for l, (U, D, G, t) in enumerate(zip(f["U"], f["D"], f["G"], f["loop"])):
        assert len(U) == len(D) == FA.T_MAX * n_valid
        assert torch.equal(torch.bincount(t, minlength=FA.T_MAX), torch.full((FA.T_MAX,), n_valid))
        assert torch.allclose(D.T @ U, G, rtol=1e-9, atol=1e-12), l          # sum_i delta_i u_i^T == autograd dL/d(dW)


def test_padding_tokens_carry_no_gradient():
    m, sp = _setup(torch.float64)
    ep = PC.stream_uncached(1, 1, frozenset())
    b = FA.batch_of([g for g, _ in ep["support"]], [y for _, y in ep["support"]], CPU)
    Dz = [torch.zeros(o, i, dtype=torch.float64, requires_grad=True) for o, i in sp.shapes]
    sp.apply({"D": Dz})
    from srsi_meta.adapt import Capture
    with Capture(sp, keep_graph=False) as cap:
        outs, _ = FA.run_loops(m, b, FA.T_MAX, range(1, FA.T_MAX + 1)); L, _ = FA.per_loop_losses(outs, b, range(1, FA.T_MAX + 1))
        torch.autograd.grad(FA.multi_depth(L), Dz)
    sp.clear()
    pad = ~b["valid"].reshape(-1)
    for l in range(sp.n):
        for d in cap.d[l]:
            assert float(d.reshape(-1, d.shape[-1])[pad].abs().max()) == 0.0


@pytest.mark.parametrize("mode", HL.MODES)
def test_initial_edit_is_exactly_zero_and_all_modes_run(mode):
    m, sp = _setup(); ep = PC.stream_uncached(1, 0, frozenset())
    torch.manual_seed(0); H = HL.HyperLoRA(sp, mode)
    st, lg = HL.hyper_edit(H, m, sp, ep["support"], CPU)
    assert all(float(B.abs().max()) == 0.0 for B in st["B"])
    assert all(float(x.abs().max()) == 0.0 for x in sp.dense(st))
    assert lg["fwd"] == (0 if mode == "const" else 1)


def test_gradient_flow_through_the_zero_B_scaler():
    """At init only s_B receives gradient (B = 0 blocks A's path and B's head is multiplied by s_B = 0); after one
    optimiser step every parameter group receives gradient."""
    m, sp = _setup(); ep = PC.stream_uncached(1, 0, frozenset())
    torch.manual_seed(0); H = HL.HyperLoRA(sp, "full"); opt = torch.optim.AdamW(H.parameters(), lr=1e-3)
    target = [torch.randn(o, i) * 0.05 for o, i in sp.shapes]
    def loss_and_grads():
        st, _ = HL.hyper_edit(H, m, sp, ep["support"], CPU)
        loss = sum((d - t).pow(2).sum() for d, t in zip(sp.dense(st), target))
        opt.zero_grad(); loss.backward()
        return {n: (p.grad.abs().sum().item() if p.grad is not None else 0.0) for n, p in H.named_parameters()}
    g0 = loss_and_grads()
    assert g0["s_B"] > 0 and all(v == 0 for n, v in g0.items() if n != "s_B")
    opt.step(); g1 = loss_and_grads()
    zero = [n for n, v in g1.items() if v == 0]
    assert not zero, zero


def test_constant_input_control_receives_no_episode_information():
    m, sp = _setup(); torch.manual_seed(0); H = HL.HyperLoRA(sp, "const")
    with torch.no_grad():
        H.s_B.fill_(0.7)
    e1, e2 = PC.stream_uncached(1, 0, frozenset()), PC.stream_uncached(3, 2, frozenset())
    s1, _ = HL.hyper_edit(H, m, sp, e1["support"], CPU); s2, _ = HL.hyper_edit(H, m, sp, e2["support"], CPU)
    assert all(torch.equal(a, b) for a, b in zip(s1["A"] + s1["B"], s2["A"] + s2["B"]))
    s3, _ = HL.hyper_edit(H, m, sp, None, CPU)                              # never reads the support at all
    assert all(torch.equal(a, b) for a, b in zip(s1["A"] + s1["B"], s3["A"] + s3["B"]))


def test_non_constant_modes_depend_on_the_support_and_refuse_metadata():
    m, sp = _setup(); e1, e2 = PC.stream_uncached(1, 0, frozenset()), PC.stream_uncached(3, 2, frozenset())
    for mode in ("full", "ud", "u", "gonly"):
        torch.manual_seed(0); H = HL.HyperLoRA(sp, mode)
        with torch.no_grad():
            H.s_B.fill_(0.7)
        a, _ = HL.hyper_edit(H, m, sp, e1["support"], CPU); b, _ = HL.hyper_edit(H, m, sp, e2["support"], CPU)
        assert any(not torch.equal(x, y) for x, y in zip(a["B"], b["B"])), mode
    with pytest.raises(TypeError):
        HL.hyper_edit(HL.HyperLoRA(sp, "full"), m, sp, {"support": e1["support"]}, CPU)
