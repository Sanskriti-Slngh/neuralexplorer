"""Phase 6 reference learners on the paired cross-family world streams (no training).

On exactly the streams p6_cross.py gives the networks (p6_tasks.cross_streams), the probe error after 0..10 examples, / D:
  fresh   GP regression on the raw inputs (RBF, signal variance 4, noise variance NOISE^2, lengthscale averaged by evidence over a grid).
          Uses only the probe task's own examples: no lifetime information.
  oracle  the same GP in the hidden subspace (metric P = U U^T): the privileged ceiling of what the world can give.
  agop    hand-coded ONLINE subspace learner (conventional statistics, no meta-learning): after every task it fits that task's GP on
          its examples (isotropic, lengthscale 1.2) and adds the outer products of the fitted function's input gradients at the
          examples to M (average gradient outer product, AGOP). The probe GP then uses the metric G = M / lambda_max(M) + 0.05 I.
          M sums over the last P prefix tasks and the first n_t target tasks; with nothing seen, G = I (= fresh).
          Run on the same-world prefix ("same") and the different-world prefix ("diff").
Output "<cls>/<learner>/<cond>/P<P>/n<n_t>" -> err [N, 11]; plus "U", "r" per class; and the AGOP subspace capture (fraction of
G - 0.05 I energy inside U) per condition.

Usage: .venv/bin/python p6_refs.py [N]  -> results/rsi/p6/refs.pt, refs.txt
"""
import math
import os
import sys

import torch

import p6_tasks as W
from p2_tasks import D, ERR_NORM, NOISE

OUT = os.path.normpath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "../../results/rsi/p6"))
ELLS = (0.5, 0.8, 1.2, 2.0, 3.0)
AMP, EPS, ELL_FIT = 4.0, 0.05, 1.2
PS, NTS = (0, 12, 48), (0, 4, 12)


def kern(A, B, ell):
    return AMP * torch.exp(-0.5 * torch.cdist(A, B).square() / ell ** 2)


def gp(X, y, Xq, ell):
    """Batched GP mean at Xq and log evidence. X [N, n, d], y [N, n]."""
    n = X.shape[1]
    if n == 0:
        return torch.zeros(Xq.shape[:2]), torch.zeros(X.shape[0])
    K = kern(X, X, ell) + NOISE ** 2 * torch.eye(n)
    L = torch.linalg.cholesky(K)
    al = torch.cholesky_solve(y[..., None], L)[..., 0]
    lev = -0.5 * (y * al).sum(1) - torch.log(torch.diagonal(L, dim1=1, dim2=2)).sum(1)
    return (kern(Xq, X, ell) @ al[..., None])[..., 0], lev


def probe_err(xn, yn, xq, yq, G):
    """Errors after 0..10 examples with metric G [N, D, D] (x -> x G^{1/2})."""
    ev, evec = torch.linalg.eigh(G)
    Gh = evec @ torch.diag_embed(ev.clamp(min=0).sqrt()) @ evec.mT
    zn, zq = xn @ Gh, xq @ Gh
    out = []
    for n in range(xn.shape[1] + 1):
        mus, levs = zip(*[gp(zn[:, :n], yn[:, :n], zq, ell) for ell in ELLS])
        w = torch.softmax(torch.stack(levs, 1), 1)
        m = (w[:, :, None] * torch.stack(mus, 1)).sum(1)
        out.append((m - yq).square().mean(1) / ERR_NORM)
    return torch.stack(out, 1)


def task_agop(x, y):
    """x [N, T, n, D], y [N, T, n] -> per-task AGOP [N, T, D, D] of each task's own GP fit (isotropic, ELL_FIT)."""
    N, Tn, n, _ = x.shape
    X, Y = x.reshape(N * Tn, n, D), y.reshape(N * Tn, n)
    K = kern(X, X, ELL_FIT) + NOISE ** 2 * torch.eye(n)
    al = torch.linalg.solve(K, Y[..., None])[..., 0]                      # [NT, n]
    k = kern(X, X, ELL_FIT) * al[:, None, :]                                # k(x_j, x_i) alpha_i
    grad = ((X[:, None, :, :] - X[:, :, None, :]) * k[..., None]).sum(2) / ELL_FIT ** 2   # [NT, n, D] at each x_j
    return (grad.mT @ grad).reshape(N, Tn, D, D)


def metric(M):
    lam = torch.linalg.eigvalsh(M)[:, -1].clamp(min=1e-12)
    G = M / lam[:, None, None] + EPS * torch.eye(D)
    none = (M.flatten(1).abs().sum(1) == 0)
    return torch.where(none[:, None, None], torch.eye(D).expand_as(G), G)


def capture(G, U):
    """Fraction of (G - EPS I)'s energy inside span(U)."""
    Gm = G - EPS * torch.eye(D)
    Pm = W.proj(U)
    return (torch.einsum("nij,nji->n", Pm, Gm) / torch.einsum("nii->n", Gm).clamp(min=1e-12))


def run(N=300):
    res, lines = {}, []
    for cls in W.HELD:
        s = W.cross_streams(cls, N)
        res[f"{cls}/U"], res[f"{cls}/r"] = s["U"], s["r"]
        I = torch.eye(D).expand(N, D, D)
        res[f"{cls}/fresh"] = probe_err(s["xn"], s["yn"], s["xq"], s["yq"], I)
        res[f"{cls}/oracle"] = probe_err(s["xn"], s["yn"], s["xq"], s["yq"], W.proj(s["U"]) + 1e-4 * torch.eye(D))
        At = task_agop(s["xt"], s["yt"])                                    # target tasks (world U)
        for cond, yp in (("same", s["yp_same"]), ("diff", s["yp_diff"])):
            Ap = task_agop(s["xp"], yp)
            for P in PS:
                for n_t in NTS:
                    M = Ap[:, W.PMAX - P:].sum(1) + At[:, :n_t].sum(1)
                    G = metric(M)
                    res[f"{cls}/agop/{cond}/P{P}/n{n_t}"] = probe_err(s["xn"], s["yn"], s["xq"], s["yq"], G)
                    nz = M.flatten(1).abs().sum(1) > 0
                    res[f"{cls}/agopcap/{cond}/P{P}/n{n_t}"] = torch.where(nz, capture(G, s["U"]), torch.full((N,), float("nan")))
        e = lambda k: res[k][:, 1:4].mean().item()
        lines.append(f"{cls:9s} early (n=1-3): fresh {e(cls + '/fresh'):.3f} oracle {e(cls + '/oracle'):.3f} | agop same P0/P12/P48 (n_t=0) "
                     + " ".join(f"{e(f'{cls}/agop/same/P{P}/n0'):.3f}" for P in PS)
                     + f" | agop diff P48 {e(f'{cls}/agop/diff/P48/n0'):.3f} | capture same P48 "
                     f"{res[f'{cls}/agopcap/same/P48/n0'].nanmean().item():.2f} diff P48 {res[f'{cls}/agopcap/diff/P48/n0'].nanmean().item():.2f} (chance ~0.375)")
        print(lines[-1], flush=True)
    return res, lines


if __name__ == "__main__":
    torch.set_num_threads(1)
    N = int(sys.argv[1]) if len(sys.argv) > 1 else 300
    out = sys.argv[2] if len(sys.argv) > 2 else OUT   # refs must be built with the same RSI_CROSS_TAG as the networks
    res, lines = run(N)
    os.makedirs(out, exist_ok=True)
    torch.save(res, f"{out}/refs.pt")
    open(f"{out}/refs.txt", "w").write("\n".join(lines) + "\n")
