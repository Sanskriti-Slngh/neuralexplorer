"""Phase 3 tests. Run: RSI_OUT=<p3 dir> .venv/bin/python -m pytest -q test_p3.py"""
import torch

import fwp
from p2_tasks import D, D_IN, LONG, NOISE, random_ids, tokens
from p3_model import Split, build


def one_task(B=64, seed=0):
    g = torch.Generator().manual_seed(seed)
    w = torch.randn(B, D, generator=g)
    x = torch.randn(B, LONG, D, generator=g)
    y = (x * w[:, None]).sum(-1) + NOISE * torch.randn(B, LONG, generator=g)
    ids = random_ids(B, g)[:, 0]
    xq = torch.randn(B, LONG + 1, 5, D, generator=g)
    return x, y, ids, xq, tokens(x, y, ids[:, None], 1.0, 1.0, 0.0), tokens(xq, None, ids[:, None, None], 1.0, 1.0, 0.0)


def test_hand_is_exact_bayes_on_a_fresh_task():
    """Prior N(0, I), noise variance 0.01: the posterior mean after k examples, for every k."""
    m = Split("hand")
    x, y, ids, xq, demos, q = one_task()
    with torch.no_grad():
        p = m(demos, q)[0]
    for k in range(LONG + 1):
        X, Y = x[:, :k], y[:, :k]
        A = X.mT @ X / 0.01 + torch.eye(D)
        mean = torch.linalg.solve(A, (X.mT @ Y[..., None])[..., 0] / 0.01)
        assert torch.allclose(p[:, k], (xq[:, k] * mean[:, None]).sum(-1), atol=1e-3), k


def test_strategy_memory_cannot_change_a_tasks_first_prediction():
    """Same knowledge (mu after closing), different strategy memory: the same prediction before the first example."""
    torch.manual_seed(0)
    m = Split("full")
    with torch.no_grad():
        for p in m.parameters():
            p.add_(0.1 * torch.randn_like(p))
        x, y, ids, xq, demos, q = one_task()
        _, st = m(demos, q[:, :1].expand(-1, LONG + 1, -1, -1))
        fam = m.close(st, torch.zeros(len(x)))
        a = dict(st, on=torch.zeros_like(st["on"]), mu=fam["mu"])
        b = dict(a, Sf=torch.randn_like(a["Sf"]), Ss=torch.randn_like(a["Ss"]), n=a["n"] + 7, N=a["N"] + 3)
        ids2 = (ids + 1) % 24
        q2 = tokens(xq[:, :1], None, ids2[:, None, None], 0.0, 1.0, 0.0)
        pa, pb = m(demos[:, :0], q2, a)[0], m(demos[:, :0], q2, b)[0]
    assert torch.allclose(pa, pb, atol=1e-6)


def test_gated_delta_with_the_gate_open_is_deltanet():
    torch.manual_seed(0)
    gd, d = fwp.GDelta(64, 4), fwp.Delta(64, 4)
    with torch.no_grad():
        Wg = gd.slow.weight.view(4, 3 * 16 + 2, 64)
        d.slow.weight.copy_(Wg[:, :3 * 16 + 1].reshape(-1, 64))
        gd.slow.bias.zero_()
        gd.slow.bias.view(4, 3 * 16 + 2)[:, -1] = 60.0
        Wg[:, -1] = 0
        d.out.weight.copy_(gd.out.weight), d.ln.load_state_dict(gd.ln.state_dict())
        h, hq = torch.randn(3, 5, 64), torch.randn(3, 6, 2, 64)
        a, b = gd(h, hq, gd.init_state(3)), d(h, hq, d.init_state(3))
    assert torch.allclose(a[0], b[0], atol=1e-5) and torch.allclose(a[1], b[1], atol=1e-5)


def test_every_phase3_model_runs_the_phase2_evaluation():
    from p2_eval import Net, evaluate
    for arch in ("sp-full-0", "sp-fixed-0", "sp-const-0", "sp-rate-0", "sp-gate-0", "sp-hand", "lora-mark-0-0.1-5"):
        net = Net(arch)
        r = evaluate(net, 3, N=8, quick=True)
        assert torch.isfinite(r["within"]["line"]["all"]).all(), arch


def test_training_streams_run_and_backprop():
    from p2_tasks import batch
    from p2_train import loss_of
    for arch in ("sp-full-0", "sp-fixed-0", "gdelta"):
        m = __import__("p2_train").build(arch)
        l = loss_of(m, batch("switch", 8, 3, torch.Generator().manual_seed(1)))
        l.backward()
        assert torch.isfinite(l), arch
        assert any(p.grad is not None and p.grad.abs().sum() > 0 for p in m.parameters()), arch
