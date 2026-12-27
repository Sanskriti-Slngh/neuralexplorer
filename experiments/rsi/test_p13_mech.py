"""Property tests for the Phase 13 mechanism interventions (p13_mech.py)."""
import torch
import p13_mech as Q
import p10_geom as G

torch.manual_seed(0)
B, D = 256, 4


def psd(rank):
    A = torch.randn(B, D, rank)
    return G.unitF(A @ A.mT)


class Fixed(torch.nn.Module):                                  # stands in for the writer: returns a fixed random PSD write
    def __init__(self, Gw):
        super().__init__()
        self.Gw = Gw

    def forward(self, x, y, g, Mcur, Gnet):
        return self.Gw


def perp_dist(Gm, u):
    P = torch.eye(D) - u[..., :, None] * u[..., None, :]
    X = P @ Gm @ P
    return X / torch.diagonal(X, dim1=-2, dim2=-1).sum(-1)[..., None, None]


def test_all():
    Mcur, Gn, Gw = psd(3), psd(4), psd(3)
    u, _ = Q._u(Mcur)
    x, y, g = torch.randn(B, 5, D), torch.randn(B, 5), torch.randn(B, 5, D)
    m = Q.Intervene(Fixed(Gw), "matched_u1")(x, y, g, Mcur, Gn)
    assert (Q.rho(m, u) - Q.rho(Gw, u)).abs().max() < 1e-4                     # the writer's exact strength along u
    assert (perp_dist(m, u) - perp_dist(Gn, u)).abs().max() < 1e-4            # the network's remaining distribution
    c = Q.Intervene(Fixed(Gw), "complement")(x, y, g, Mcur, Gn)
    assert (Q.rho(c, u) - Q.rho(Gn, u)).abs().max() < 1e-4
    assert (perp_dist(c, u) - perp_dist(Gw, u)).abs().max() < 1e-4
    e = Q.Intervene(Fixed(Gw), "eig_net")(x, y, g, Mcur, Gn)
    assert (torch.linalg.eigvalsh(e) - torch.linalg.eigvalsh(Gn)).abs().max() < 1e-4   # both unit Frobenius norm
    Vw = torch.linalg.eigh(Gw)[1][..., -1]; Ve = torch.linalg.eigh(e)[1][..., -1]
    assert ((Vw * Ve).sum(-1).abs() - 1).abs().max() < 1e-3                   # the writer's top eigenvector
    for k in ("perm_y", "perm_g", "no_history"):
        assert Q.Intervene(Fixed(Gw), k)(x, y, g, Mcur, Gn).shape == Gw.shape
    z = Q.Intervene(Fixed(Gw), "matched_u1")(x, y, g, torch.zeros_like(Mcur), Gn)
    assert torch.equal(z, Gn)                                                  # empty geometry: the network's write
    print("all p13_mech property tests passed")


if __name__ == "__main__":
    test_all()
