import torch

import p2_ideal as I
import p2_tasks as P


def G(s=0):
    return torch.Generator().manual_seed(s)


def test_families_have_equal_size():
    for k in P.TRAIN_KINDS + P.HELD_OUT:
        w = P.draw(*P.make(k, torch.randn(6000, P.LATENTS[k], generator=G())), 4, G(1))
        assert abs(w.square().sum(-1).mean().item() / 4 - 1) < 0.05, k
    for k in ("line", "disc", "mix", "ellipse"):
        c, L = P.make_linked(k, torch.randn(4000, 8, generator=G()), torch.randn(4000, 3, 3, generator=G(1)))
        w = P.draw(c, L, 4, G(2))
        assert abs(w.square().sum(-1).mean().item() / 4 - 1) < 0.05
        assert torch.linalg.matrix_rank(w[0].flatten(0, 1), atol=1e-4) == 2  # all families share one plane


def test_batch_is_consistent():
    """Every question is answered by the task its id, history and marks say it belongs to."""
    for cond in ("stay", "switch"):
        demos, q, target, weight = P.batch(cond, 16, 3, G(3))
        id_of = lambda t: t[..., P.D + 2:P.D + 2 + P.IDS]
        assert demos.shape == (16, P.N_EX, P.D_IN) and (q[..., P.D:P.D + 2] == 0).all()
        assert (weight[:, 1:, 0] == 1).all() and (weight[:, 0] == torch.tensor([0.0, 1.0])).all()
        mark, use, linked = demos[..., -3], demos[..., -2], demos[..., -1]
        assert (mark <= use).all() and (linked[:8] == 1).all() and (linked[8:] == 0).all()
        for b in range(16):
            for n in range(1, P.N_EX + 1):
                assert (id_of(q[b, n, 0]) == id_of(demos[b, n - 1])).all()
                if weight[b, n, 1]:
                    assert (id_of(q[b, n, 1]) == id_of(demos[b, n])).all() and q[b, n, 1, -3] == mark[b, n]
                    assert not (id_of(demos[b, n]) == id_of(demos[b, n - 1])).all()
                rows = (id_of(demos[b, :n]) == id_of(q[b, n, 0])).all(1)
                if rows.sum() == 6:
                    X, y = demos[b, :n][rows][:, :4], demos[b, :n][rows][:, 4]
                    if torch.linalg.cond(X) < 5:
                        w = torch.linalg.lstsq(X, y[:, None]).solution[:, 0]
                        assert abs(q[b, n, 0, :4] @ w - target[b, n, 0]) < 1.5
            if cond == "stay" and use[b, 0]:
                first = (id_of(demos[b]) == id_of(demos[b, 0])).all(1)
                assert torch.equal(mark[b], first.float())  # one family, so only its first task is marked


def test_sampler_matches_exact_mean_kind():
    t = P.test_within("mean", 60)
    x, y, xn, yn = (t[k].double() for k in ("x", "y", "xn", "yn"))
    pts = (0, 2, 6)
    v = P.SPREAD**2
    W, Z = I.gaussian(1 - v, v, x, y, xn, yn, pts)
    new = tuple(a[:, 0] for a in I.stats(xn[:, None], yn[:, None]))
    Ws, Zs = I.sample(I.Model("mean", False), I.stats(x, y), new, pts, 800, 0)
    assert (W - Ws).square().sum(-1).mean() / 4 < 0.004
    assert (Z - Zs).abs().mean() < 0.5


def test_likelihood_matches_direct_formula():
    for kind in ("line", "plane", "ellipsoid", "two-lines", "offset-line"):
        z = torch.randn(1, 1, P.LATENTS[kind], generator=G(4), dtype=torch.double)
        c, L = P.make(kind, z)
        w = P.draw(c[0, 0], L[0, 0], 1, G(5))
        x, y = P.observe(w.float(), 3, G(6))
        x, y = x.double(), y.double()
        st = tuple(a[:, :, -1] for a in I.stats(x[None], y[None]))
        ll, wh = I.terms(c[:, :, None], L[:, :, None], *st, torch.tensor([3.0]))
        lp, ws = [], []
        for Lc in L[0, 0]:
            V = Lc @ Lc.T
            S = x[0] @ V @ x[0].T + 0.01 * torch.eye(3, dtype=torch.double)
            r = y[0] - x[0] @ c[0, 0]
            lp.append(torch.distributions.MultivariateNormal(x[0] @ c[0, 0], S).log_prob(y[0]))
            ws.append(c[0, 0] + V @ x[0].T @ torch.linalg.solve(S, r))
        lp, ws = torch.stack(lp), torch.stack(ws)
        assert torch.allclose(ll[0, 0, 0], torch.logsumexp(lp, 0) - torch.log(torch.tensor(float(len(lp)))), atol=1e-6)
        assert torch.allclose(wh[0, 0, 0], (lp.softmax(0)[:, None] * ws).sum(0), atol=1e-6)


import json
import os

import pytest

import p2_eval as E
import p2_train as T


@pytest.mark.parametrize("arch", ["srwm", "delta", "tf"])
def test_evaluation_is_matched_and_complete(arch):
    torch.manual_seed(0)
    net = E.Net(arch)
    assert 134_000 < sum(p.numel() for p in net.model.parameters()) < 140_500
    t = P.test_within("mean", 8)
    with torch.no_grad():
        st = E.history(net, t, [1.0] + [0.0] * 12, 1.0, 0.0, 3, {0, 2, 5})
        # memory carried over task by task is the same as reading everything at once
        ids = t["ids"][:, :2]
        x, y = t["x"][:, :2], t["y"][:, :2]
        d = P.tokens(x, y, ids[:, :, None], torch.tensor([1.0, 0.0])[None, :, None], 1.0, 0.0).flatten(1, 2)
        once = net.model(d, d.new_zeros(8, 7, 1, P.D_IN))[1]
        assert all(torch.allclose(a, b, atol=1e-4) for a, b in zip(once, st[2]))
        a = (t["w_new"], t["xn"], t["yn"], E.queries(8, 1), t["ids"][:, 12])
        plain = net.learn(st[5], *a, 0.0, 1.0, 0.0)[0]
        assert torch.allclose(plain, net.learn(st[5], *a, 0.0, 1.0, 0.0, (st[5], 0.0))[0], atol=1e-5)  # own target: no change
        e0 = net.learn(st[0], *a, 1.0, 1.0, 0.0, (st[5], 0.0))[0]
        assert torch.allclose(e0[:, 0], plain[:, 0], atol=1e-4)  # probe: both start from the same error
        r = E.evaluate(net, 3, 12, switch_news=("ellipsoid",))
        q = E.evaluate(net, 3, 12, quick=True)
    assert len(r["within"]) == 7 and len(r["linked"]) == 2 and len(r["switch"]) == 6 and len(q["switch"]) == 8
    s = r["switch"]["line/ellipsoid/announced"]
    assert s["tri"].shape == (12, 6, 3) and s["mech"].shape == (12, 3, 3) and s["after"].shape == (12, 2, 3, 3)
    assert r["within"]["plane"]["mech"].shape == (12, 6, 3, 3) and ("window" in s) == (arch == "tf")


def test_window_keeps_the_latest_examples():
    net = E.Net("tf")
    t = P.test_within("line", 4)
    with torch.no_grad():
        s = E.window_state(net, t, 8, [1.0] + [0.0] * 12, 1.0, 0.0, 3)
        assert s[0].shape[1] == 10
        want = net.model.inp(P.tokens(t["x"][:, 5:8, :3], t["y"][:, 5:8, :3], t["ids"][:, 5:8, None], 0.0, 1.0, 0.0)).flatten(1, 2)
        assert (s[0][:, 1:] - want).abs().max() < 1e-5


def test_resume_gives_the_same_weights(tmp_path, monkeypatch):
    monkeypatch.setattr(T, "SAVE", 3), monkeypatch.setattr(T, "B", 8), monkeypatch.setattr(T, "LOG", 2)
    monkeypatch.setattr(T, "validate", lambda *a: 0.0)
    T.train("delta", "switch", 0, 6, 1e-3, 3, str(tmp_path / "a"))
    real, calls = T.batch, []

    def stop(*a):
        calls.append(1)
        if len(calls) > 4:
            raise KeyboardInterrupt
        return real(*a)
    monkeypatch.setattr(T, "batch", stop)
    with pytest.raises(KeyboardInterrupt):
        T.train("delta", "switch", 0, 6, 1e-3, 3, str(tmp_path / "b"))
    monkeypatch.setattr(T, "batch", real)
    T.train("delta", "switch", 0, 6, 1e-3, 3, str(tmp_path / "b"))
    a, b = (torch.load(tmp_path / f"{d}/step_000006.pt") for d in "ab")
    assert all(torch.equal(a[k], b[k]) for k in a)
    assert json.load(open(tmp_path / "b/done.json"))["steps"] == 6 and os.path.exists(tmp_path / "b/step_000003.pt")
