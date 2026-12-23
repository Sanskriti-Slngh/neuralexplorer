"""Phase 4 tests. Run: RSI_OUT=<p4 dir> .venv/bin/python -m pytest -q test_p4.py"""
import torch

import p4_refs as R
import p4_tasks as T
from p2_tasks import D, NOISE
from p4_model import Multi


def test_told_is_exact_bayes_and_reaches_the_noise():
    """With the structure known, a linear family is exact Bayesian regression: after 10 examples of a 1-weight task the error is at
    the noise level, and it equals a direct posterior-mean computation."""
    t = T.test_within("line", 400)
    c = R.components("line", t["S"])
    e = R.mixture_curve(c, t["xn"], t["yn"], t["xq"], t["yq"])
    assert e[:, 10].mean() < 0.01
    f, v = c[0]
    F, Fq = f(t["xn"]), f(t["xq"])
    A = F.mT @ F / NOISE ** 2 + torch.eye(1) / v
    w = torch.linalg.solve(A, F.mT @ t["yn"][..., None] / NOISE ** 2)[..., 0]
    direct = ((Fq @ w[..., None])[..., 0] - t["yq"]).square().mean(1) / D
    assert torch.allclose(direct, e[:, 10], atol=1e-4)


def test_mixture_told_identifies_the_component():
    """A two-skeleton family: after a few examples the told mixture is close to the told learner of the right component."""
    t = T.test_within("mixture", 300)
    e = R.mixture_curve(R.components("mixture", t["S"]), t["xn"], t["yn"], t["xq"], t["yq"])
    assert e[:, 10].mean() < e[:, 0].mean() * 0.5


def test_batch_targets_match_the_families():
    """In a training batch, a probe target equals the task's function: refit a task's own examples exactly when it is linear."""
    g = torch.Generator().manual_seed(3)
    d, q, yq, w = T.batch(64, g, kinds=("line",))
    x, y = d[..., :D], d[..., D]
    ids = d[..., 6:30].argmax(-1)
    # the first task of every stream: least squares on its examples predicts its queries
    first = ids == ids[:, :1]
    ok = first[:, :10].all(1)          # streams whose first task has 10 examples: least squares is well posed
    assert int(ok.sum()) > 10
    wls = torch.linalg.lstsq(x[:, :10], y[:, :10, None]).solution[..., 0]
    pred = (q[:, 1:10, 0, :D] * wls[:, None]).sum(-1)
    assert (pred - yq[:, 1:10, 0])[ok].square().mean() < 0.02


def test_bank_equals_om_at_initialisation():
    """The bank's editor networks start at zero, so the bank and the conventional online mixture make the same predictions."""
    g = torch.Generator().manual_seed(0)
    d, q, yq, w = T.batch(8, g)
    torch.manual_seed(5)
    om = Multi("om")
    torch.manual_seed(5)
    bank = Multi("bank")
    with torch.no_grad():
        po, pb = om(d, q)[0], bank(d, q)[0]
    assert torch.allclose(po, pb, atol=1e-4)


def test_every_phase4_model_runs_the_evaluation():
    import p4_eval as E
    from p4_train import build
    for arch in ("p3-full-0", "p3-hand", "p4-mos-0", "p4-om-0", "p4-bank-0", "p4-bank1-0", "p4-bankfix-0", "tf"):
        m = build(arch).eval()
        r = E.evaluate(m, "dev", 8, arch.startswith(("p3-full", "p4-")))
        assert torch.isfinite(r["within:relu"]["err"]).all(), arch
