import math
import os

import pytest
import torch

import icl
import known
import sine
from fwp import Learner, srwm_step
from garg_eval import ridge
from streams import KINDS, Family, examples

HERE = os.path.dirname(os.path.abspath(__file__))


def test_srwm_matches_authors_reference_loop():
    fx = torch.load(HERE + "/srwm_fixture.pt", weights_only=True)
    leaves = [a.clone().requires_grad_() for a in fx["leaves"]]
    x, Wy, Wq, Wk, wb = leaves
    B, H, N, E = x.shape
    W, out = torch.cat([Wy, Wq, Wk, wb], -1).flatten(0, 1), []
    xf = x.flatten(0, 1)
    for n in range(N):
        y, W = srwm_step(W, xf[:, n:n + 1], E)
        out.append(y[:, 0].view(B, H, E))
    out = torch.stack(out)
    assert torch.allclose(out, fx["out"], atol=1e-10)
    for g, ref in zip(torch.autograd.grad(out.square().sum(), leaves), fx["grads"]):
        assert torch.allclose(g, ref, atol=1e-8)


@pytest.mark.parametrize("arch", ["srwm", "delta", "tf"])
def test_no_leak_and_state_carries_over(arch):
    torch.manual_seed(0)
    m, g = Learner(arch, icl.D_IN).double(), torch.Generator().manual_seed(0)
    demos, q, _, _ = (a.double() for a in icl.batch("stream", 6, g))
    p, _ = m(demos, q)
    changed = demos.clone()
    changed[:, 20:] += 1.0  # answers given before example 20 must not move
    p2, _ = m(changed, q)
    assert torch.allclose(p[:, :21], p2[:, :21]) and not torch.allclose(p[:, 21:], p2[:, 21:])
    q2 = q.clone()
    q2[:, :, 1] += 1.0  # changing one query must not move the other
    assert torch.allclose(p[:, :, 0], m(demos, q2)[0][:, :, 0])
    a, s = m(demos[:, :13], q[:, :14])
    b, _ = m(demos[:, 13:], q[:, 13:], s)
    assert torch.allclose(m(demos[:, :0], q[:, 13:14], s)[0][:, 0], p[:, 13])  # no new examples
    assert torch.allclose(a, p[:, :14]) and torch.allclose(b, p[:, 13:])


def test_batch_targets_are_right():
    g = torch.Generator().manual_seed(3)
    for mode in ("fwd", "bwd", "stream", "sub"):
        demos, q, target, weight = icl.batch(mode, 12, g)
        assert (q[..., icl.D:icl.D + 2] == 0).all()  # queries never contain y
        K, T = icl.K, icl.T_TRAIN[mode]
        for b in range(demos.shape[0]):
            for n in range(1, T * K + 1):
                for j in range(2):
                    if weight[b, n, j] == 0:
                        continue
                    idq = q[b, n, j, icl.D + 2:]
                    rows = (demos[b, :, icl.D + 2:] == idq).all(1).nonzero()[:, 0]
                    shots = (rows < n).sum().item()
                    assert shots > 0 or n % K == 0
                    X, y = demos[b, rows, :icl.D], demos[b, rows, icl.D]
                    w = torch.linalg.lstsq(X, y[:, None]).solution[:, 0]
                    if torch.linalg.cond(X) < 5:
                        assert abs(q[b, n, j, :icl.D] @ w - target[b, n, j]) < 1.5  # noise 0.1 only
        if mode != "bwd":  # no training signal about finished tasks
            assert (weight[:, K + 1:2 * K, 1] == 0).all()


def test_families_have_equal_size_and_right_structure():
    g = torch.Generator().manual_seed(0)
    for kind in KINDS:
        w = Family(kind, 4000, 8, 2, g).tasks(6)
        assert abs(w.square().sum(-1).mean().item() / 8 - 1) < 0.05
        rank = torch.linalg.matrix_rank(w[0], atol=1e-4).item()
        assert rank == (2 if kind == "subspace" else 6)


def test_swap_equals_probe_for_linear_learners():
    g = torch.Generator().manual_seed(0)
    fam = Family("subspace", 50, known.D, known.R, g)
    st = known.run_stream("mP", fam.tasks(known.T), g)
    w, (s0, sT) = fam.tasks(4), (st[0], st[-1])
    swap = known.error((s0[0], *sT[1:]), w, 1, 2)
    probe = known.probe_error(sT, w - s0[0][:, None], 1, 2)
    assert torch.allclose(swap, probe, atol=1e-3)


def test_maltml_third_order_gradient():
    torch.set_default_dtype(torch.double)
    try:
        g = torch.Generator().manual_seed(0)
        ps = [p.detach().double() for p in sine.init(g)]
        xs, xq, xt = (sine.sample_x(2, 3, 5, gen=g) for _ in range(3))
        f = torch.sin

        def loss(flat):
            i, fam = 0, []
            for p in ps:
                fam.append(flat[i:i + p.numel()].view(p.shape).expand(2, *p.shape))
                i += p.numel()
            fam = sine.meta_update(fam, xs, f(xs), xq, f(xq), 0.02, 0.02)
            th = sine.spread(fam, 3)
            th = sine.grad_step(th, sine.mse(th, xs, f(xs)), 0.02, True)
            return sine.mse(th, xt, f(xt)).mean()

        flat = torch.cat([p.flatten() for p in ps]).requires_grad_()
        grad = torch.autograd.grad(loss(flat), flat)[0]
        v = torch.randn(flat.shape, generator=g)
        v /= v.norm()
        h = 1e-6
        num = (loss(flat.detach().requires_grad_() + h * v) - loss(flat.detach().requires_grad_() - h * v)) / (2 * h)
        assert abs((grad @ v - num).item()) < 1e-5 * max(1, abs(num.item()))
    finally:
        torch.set_default_dtype(torch.float)


def test_ridge_is_least_squares():
    g = torch.Generator().manual_seed(0)
    xs, w = torch.randn(3, 12, 5, generator=g), torch.randn(3, 5, 1, generator=g)
    ys = (xs @ w)[..., 0]
    assert torch.allclose(ridge(xs, ys, 0)[:, 6:], ys[:, 6:], atol=1e-4)


def test_srwm_state_swap_is_exact():
    torch.manual_seed(0)
    m, g = Learner("srwm", icl.D_IN), torch.Generator().manual_seed(0)
    demos, q, _, _ = icl.batch("stream", 6, g)
    s0, E = m.init_state(6), m.mix[0].E
    s1 = m(demos, q)[1]
    for a, b in zip(icl.swap_state(s1, s1, E), s1):
        assert torch.equal(a, b)
    for mixed, t, e in zip(icl.swap_state(s1, s0, E), s1, s0):
        assert torch.equal(mixed[..., :E], t[..., :E]) and torch.equal(mixed[..., E:], e[..., E:])
    # with no examples, a first-layer prediction depends on the target block only
    x = torch.randn(6, 1, 1, 64)
    none = torch.zeros(6, 0, 64)
    read = lambda s: m.mix[0](none, x, s)[1]
    assert torch.allclose(read(icl.swap_state(s1, s0, E)[0]), read(s1[0]))
    assert not torch.allclose(read(icl.swap_state(s0, s1, E)[0]), read(s1[0]))
