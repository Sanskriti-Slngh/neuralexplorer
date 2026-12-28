"""Property tests for the R0 pilot (research/rsi_phase13_r0_plan.md). Run with RSI_D=16: .venv/bin/python test_p13_r0.py"""
import torch
import torch.nn as nn

import p12_lw as L
import p13_r0 as R

D = L.D
torch.manual_seed(0)


def rand_orth(det=1):
    Qm, _ = torch.linalg.qr(torch.randn(D, D, dtype=torch.float64))
    if torch.det(Qm) * det < 0:
        Qm[:, 0] = -Qm[:, 0]
    return Qm.float()


def inputs(B=6, n=5, M=None):
    x, y, g = torch.randn(B, n, D), torch.randn(B, n), torch.randn(B, n, D)
    if M is None:
        A_ = torch.randn(B, D, 3)
        M = A_ @ A_.mT
    gm = g
    Gnet = L.G.unitF(gm.mT @ gm)
    return x, y, g, M, Gnet


def test_equivariance():
    for cls in (L.DirWriter, R.DirWriterH):
        w = cls(0).eval()
        x, y, g, M, Gn = inputs()
        for det in (1, -1):                                                 # rotation and reflection (eigenvector sign flips)
            Rm = rand_orth(det)
            out = w(x, y, g, M, Gn)
            outR = w(x @ Rm, y, g @ Rm, Rm.T @ M @ Rm, Rm.T @ Gn @ Rm)
            err = (outR - Rm.T @ out @ Rm).abs().max().item()
            assert err < 2e-4, (cls.__name__, det, err)
    print("equivariance (rotations, reflections) ok")


def test_empty_and_repeated():
    w = R.DirWriterH(0).eval()
    x, y, g, _, Gn = inputs()
    out0 = w(x, y, g, torch.zeros(6, D, D), Gn)
    assert torch.isfinite(out0).all() and torch.allclose(out0.flatten(1).norm(dim=1), torch.ones(6), atol=1e-5)
    I = torch.eye(D).expand(6, D, D).clone()
    S_ = torch.randn(6, D, D)
    S_ = S_ + S_.mT
    o1, o2 = w(x, y, g, I, Gn), w(x, y, g, I + 1e-6 * S_, Gn)
    assert torch.isfinite(o1).all() and (o1 - o2).abs().max().item() < 1e-3
    M2 = torch.diag_embed(torch.tensor([1.0, 1.0] + [0.0] * (D - 2))).expand(6, D, D).clone()   # repeated top eigenvalue
    o3, o4 = w(x, y, g, M2, Gn), w(x, y, g, M2 + 1e-6 * S_, Gn)
    assert torch.isfinite(o3).all() and (o3 - o4).abs().max().item() < 1e-3
    print("empty geometry, repeated eigenvalues: finite and continuous")


def test_streams_identical():
    for env in ("stationary", "abrupt"):
        a = L.streams_train1(3, "test-tag/0/1", env, 0)
        b = R.streams_train1g(3, "test-tag/0/1", env, 0)
        for k in a:
            assert torch.equal(a[k], b[k]), (env, k)
        assert b["go"].shape == b["xp"].shape
    print("train_batch_g reproduces train_batch exactly (plus true gradients)")


class Stub(nn.Module):
    """Returns the T5 target of the task offset by `off` (alignment test)."""
    def __init__(self, go, off):
        super().__init__()
        self.go, self.off, self.m = go, off, None
        self.p = nn.Parameter(torch.zeros(()))

    def forward(self, x, y, g, Mcur, Gnet):
        j = min(self.m.j + self.off, self.go.shape[1] - 1)
        Tt, _ = R.t5_target(self.go[:, j:j + 1])
        return Tt[:, 0] + 0 * self.p


def test_alignment():
    s = R.streams_train1g(3, "test-tag/0/1", "abrupt", 0)
    out = {}
    for off in (0, 1):
        w = Stub(s["go"], off)
        m = L.load_lw(0, w)
        w.m = m
        L.traj(m, s, "w", train=True)
        assert len(m.Gwl) == s["xp"].shape[1], len(m.Gwl)
        out[off] = R.aux_loss(m.Gwl, s["go"]).item()
    assert out[0] < 1e-5 < out[1], out
    print(f"auxiliary target aligned with the flushed task: loss {out[0]:.1e} (aligned) vs {out[1]:.3f} (offset 1)")


def test_zero_targets_and_stability():
    B, T = 4, 72
    go = torch.randn(B, T, 5, D)
    go[:, ::3] = 0                                                           # zero-norm targets are excluded
    Gw = [torch.zeros(B, D, D, requires_grad=True) for _ in range(T)]       # a zero write: no NaN
    la = R.aux_loss(Gw, go)
    la.backward()
    assert torch.isfinite(la) and all(torch.isfinite(g.grad).all() for g in Gw)
    Tt, valid = R.t5_target(go)
    assert valid[:, ::3].sum() == 0 and valid[:, 1::3].all()
    Gw2 = [Tt[:, t].clone() for t in range(T)]
    assert R.aux_loss(Gw2, go).item() < 1e-6                                # exact targets give zero loss
    tiny = [1e-20 * torch.randn(B, D, D) for _ in range(T)]
    assert torch.isfinite(R.aux_loss(tiny, go * 1e-6))
    go0 = torch.zeros(B, T, 5, D)
    assert R.aux_loss([torch.randn(B, D, D) for _ in range(T)], go0).item() == 0.0
    print("zero-norm targets excluded; zero/tiny writes finite (values and gradients)")


def test_separation():
    assert all(R.ARMS[k][2] > 0 for k in ("dirA", "dirAH", "dirS")) and R.ARMS["dirH"][2] == 0
    s = L.train_batch(0, 1)
    assert "go" not in s                                                     # a future-error-only arm cannot see true gradients
    print("privileged supervision only in dirA, dirAH, dirS; future-error-only batches carry no true gradients")


if __name__ == "__main__":
    test_equivariance()
    test_empty_and_repeated()
    test_streams_identical()
    test_alignment()
    test_zero_targets_and_stability()
    test_separation()
    print("ALL R0 TESTS PASSED")
