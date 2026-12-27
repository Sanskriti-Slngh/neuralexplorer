"""Phase 13 mechanism interventions (research/rsi_phase13_plan.md section 4). Evaluation-only writer wrappers around the frozen
direction writer; each isolates one component of the writer's write. Prepared and unit-tested; NOT run before approval.

Notation per write: u = dominant eigenvector of the accumulated geometry Mcur; Gn = the network's write; Gw = the writer's write;
rho(G) = u^T G u / tr G. Congruence C_s = I + (s - 1) u u^T rescales the weight on u and leaves the u-perp block unchanged.

  matched_u1   Gn congruence-rescaled so that rho = rho(Gw) exactly (the writer's exact per-task dominant-direction suppression or
               sharpening strength), with the NETWORK's distribution among the remaining directions (u-perp block) preserved.
  complement   Gw congruence-rescaled so that rho = rho(Gn): the WRITER's changes among the remaining directions, without its
               change along u.
  eig_net      the writer's eigenvectors with the network write's eigenvalue spectrum (sorted): directions without the writer's
               eigenvalue distribution.
  eig_writer   the network's eigenvectors with the writer's eigenvalue spectrum: eigenvalue distribution without directions.
  perm_y       labels permuted within the task before the writer reads them (gradients unchanged): the writer's use of labelled
               examples beyond the gradients.
  perm_g       gradients permuted across the task's examples before the writer reads them (labels unchanged): the writer's use of
               the pairing between each example and its prediction gradient.
  no_history   the writer reads Mcur = 0 (no experience); the accumulation itself is unchanged: does experience help or restrict
               the writer's discovery of new directions?
"""
import torch
import torch.nn as nn

import p10_geom as G
import p12_s0e as E

KINDS = ("matched_u1", "complement", "eig_net", "eig_writer", "perm_y", "perm_g", "no_history")


def _u(Mcur):
    lm, V = torch.linalg.eigh(E.sym(Mcur))
    return V[..., -1], lm[..., -1] > 1e-9


def rho(Gm, u):
    Gh = Gm / torch.diagonal(Gm, dim1=-2, dim2=-1).sum(-1).clamp(min=1e-12)[..., None, None]
    return (Gh @ u[..., None])[..., 0].mul(u).sum(-1)


def congruence_to(Gm, u, target):
    """C_s Gm C_s with s chosen so that rho = target (exactly; rho strictly inside (0, 1))."""
    r = rho(Gm, u).clamp(1e-6, 1 - 1e-6)
    t = target.clamp(1e-6, 1 - 1e-6)
    s = (t * (1 - r) / (r * (1 - t))).sqrt()
    C = torch.eye(Gm.shape[-1]) + (s - 1)[..., None, None] * u[..., :, None] * u[..., None, :]
    return G.unitF(C @ Gm @ C.mT)


def eig_swap(Gdir, Gspec):
    """Eigenvectors of Gdir with the sorted eigenvalues of Gspec."""
    _, V = torch.linalg.eigh(E.sym(Gdir))
    lam = torch.linalg.eigvalsh(E.sym(Gspec)).clamp(min=0)
    return G.unitF(V @ torch.diag_embed(lam) @ V.mT)


class Intervene(nn.Module):
    def __init__(self, inner, kind, seed=0):
        super().__init__()
        assert kind in KINDS, kind
        self.w, self.kind = inner, kind
        self.g = torch.Generator().manual_seed(10_000 + seed)

    def forward(self, x, y, g, Mcur, Gnet):
        k = self.kind
        if k == "perm_y":
            idx = torch.argsort(torch.rand(y.shape, generator=self.g), -1)
            return self.w(x, y.gather(-1, idx), g, Mcur, Gnet)
        if k == "perm_g":
            idx = torch.argsort(torch.rand(g.shape[:2], generator=self.g), -1)
            return self.w(x, y, g.gather(1, idx[..., None].expand_as(g)), Mcur, Gnet)
        if k == "no_history":
            return self.w(x, y, g, torch.zeros_like(Mcur), Gnet)
        Gw = self.w(x, y, g, Mcur, Gnet)
        u, ok = _u(Mcur)
        if k == "matched_u1":
            out = congruence_to(Gnet, u, rho(Gw, u))
        elif k == "complement":
            out = congruence_to(Gw, u, rho(Gnet, u))
        elif k == "eig_net":
            return eig_swap(Gw, Gnet)
        else:
            return eig_swap(Gnet, Gw)
        return torch.where(ok[:, None, None], out, Gnet if k == "matched_u1" else Gw)   # empty geometry: no u to act on
