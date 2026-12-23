"""Phase 4 references on the same fixed test sets as p4_eval (error after 0..10 probe examples, 16 queries, error / D).

Usage: .venv/bin/python p4_refs.py OUT.pt [dev|final] [N]
  told        privileged oracle: knows the family's shared structure S, exact Bayesian regression on f_S (a two- or more-component
              Bayesian mixture where tasks pick one of several structures). Not achievable by any learner from the data.
  fresh_gp    best fresh learner without family information: Gaussian-process regression (RBF), lengthscale and noise tuned on
              training kinds only.
  achievable  knows only the KIND (e.g. "3-unit ReLU features"), and must estimate the family's structure from the family's
              earlier tasks: type-II maximum likelihood over the structure's parameters (4 restarts), then exact Bayes on the
              fitted features; exact Bayesian model averaging over all skeletons for depth-2 trees. Computed after 4 and after 12
              tasks. Kinds without a tractable estimator are left out ("n/a"), never filled in.
"""
import math
import sys

import torch

import p4_tasks as T
from p2_tasks import D, NOISE

VAR_N = NOISE ** 2


def bayes(F_tr, y_tr, F_q, prior_var):
    """Exact Bayesian linear regression, weights ~ N(0, prior_var I). F [N, k, p]. Returns predictive mean at F_q and log evidence."""
    p = F_tr.shape[-1]
    A = F_tr.mT @ F_tr / VAR_N + torch.eye(p) / prior_var
    L = torch.linalg.cholesky(A)
    mean = torch.cholesky_solve((F_tr.mT @ y_tr[..., None]) / VAR_N, L)[..., 0]
    K = prior_var * F_tr @ F_tr.mT + VAR_N * torch.eye(F_tr.shape[-2])
    Lk = torch.linalg.cholesky(K)
    a = torch.cholesky_solve(y_tr[..., None], Lk)[..., 0]
    ev = -0.5 * (y_tr * a).sum(-1) - torch.log(torch.diagonal(Lk, dim1=-2, dim2=-1)).sum(-1) - 0.5 * y_tr.shape[-1] * math.log(2 * math.pi)
    return (F_q * mean[..., None, :]).sum(-1), ev


def components(kind, S):
    """List of (feature function x -> [N, n, p], prior variance) whose Bayesian mixture is the told learner."""
    s = T.scale(kind)
    if kind == "mixture":
        b = S["base"]
        return [(lambda x, P=P: T.features(b, P, x), T.scale(b) ** 2) for P in S["parts"]]
    if kind in ("axis-lines", "three-lines"):
        cols = S["P"].shape[-1]
        return [(lambda x, c=c: (x @ S["P"][..., c:c + 1]) * math.sqrt(cols), s ** 2) for c in range(cols)]
    return [(lambda x: T.features(kind, S, x), s ** 2)]


def mixture_curve(comps, xn, yn, xq, yq):
    """Errors after 0..LONG examples of the Bayesian mixture over components."""
    out = []
    for k in range(T.LONG + 1):
        preds, evs = [], []
        for f, v in comps:
            Ft, Fq = f(xn[:, :k]), f(xq)
            if k == 0:
                preds.append(torch.zeros(len(xq), xq.shape[1])), evs.append(torch.zeros(len(xq)))
            else:
                p, e = bayes(Ft, yn[:, :k], Fq, v)
                preds.append(p), evs.append(e)
        w = torch.softmax(torch.stack(evs, 1), 1)
        pred = (w[..., None] * torch.stack(preds, 1)).sum(1)
        out.append((pred - yq).square().mean(1) / D)
    return torch.stack(out, 1)


def gp_curve(xn, yn, xq, yq, ell, noise):
    out = []
    kern = lambda a, b: 4.0 * torch.exp(-0.5 * torch.cdist(a, b).square() / ell ** 2)
    for k in range(T.LONG + 1):
        if k == 0:
            out.append(yq.square().mean(1) / D)
            continue
        K = kern(xn[:, :k], xn[:, :k]) + noise * torch.eye(k)
        alpha = torch.linalg.solve(K, yn[:, :k, None])
        pred = (kern(xq, xn[:, :k]) @ alpha)[..., 0]
        out.append((pred - yq).square().mean(1) / D)
    return torch.stack(out, 1)


GRID = [(ell, nz) for ell in (0.5, 1.0, 2.0, 4.0) for nz in (0.01, 0.1, 1.0)]


def tune_gp():
    """Lengthscale and noise by early error on training kinds only (separate seed from every test)."""
    best = None
    for ell, nz in GRID:
        tot = 0.0
        for kind in T.TRAIN:
            g = torch.Generator().manual_seed(31337)
            S = T.draw_family(kind, 300, g)
            a, w = T.draw_tasks(kind, S, 300, 1, g)
            xn, yn = T.observe(kind, S, a, w, T.LONG, g)
            xq = torch.randn(300, 1, 16, D, generator=g)
            yq = T.task_values(kind, S, a, w, xq)[:, 0]
            tot += gp_curve(xn[:, 0], yn[:, 0], xq[:, 0], yq, ell, nz)[:, 1:].mean().item()
        if best is None or tot < best[0]:
            best = (tot, ell, nz)
    return best[1], best[2]


# ---------------------------------------------------------------------------------------------- achievable (knows the kind)

def fit_params(kind, x, y, restarts=4, steps=300, g=None):
    """Type-II ML for the structure of `kind` from earlier tasks x [N, n, k, D], y [N, n, k]. Returns a feature function."""
    N = x.shape[0]
    s2 = T.scale(kind) ** 2
    shapes = {"relu": {"W": (3, D), "b": (3,)}, "relu-wide": {"W": (5, D), "b": (5,)}, "relu-tanh": {"W": (3, D), "b": (3,)},
              "sine": {"u": (D,)}, "sine-two": {"u": (2, D)}, "sine-relu": {"u": (D,), "W": (2, D), "b": (2,)},
              "line": {"P": (D, 1)}, "plane": {"P": (D, 2)}}[kind]

    def feat(prm, xx):
        S = dict(prm)
        if "P" in S:
            S["P"] = S["P"]
        return T.features(kind, S, xx)

    best_nll, best = torch.full((N,), float("inf")), None
    for r in range(restarts):
        prm = {k: (torch.randn(N, *sh, generator=g) * (0.5 if k == "b" else 1.0)).requires_grad_(True) for k, sh in shapes.items()}
        if "u" in prm:
            with torch.no_grad():
                prm["u"].mul_(1.0 / prm["u"].norm(dim=-1, keepdim=True))
        opt = torch.optim.Adam(prm.values(), 0.05)
        for _ in range(steps):
            f = feat(prm, x)                                         # [N, n, k, p]
            K = s2 * f @ f.mT + VAR_N * torch.eye(f.shape[-2])
            L = torch.linalg.cholesky(K)
            a = torch.cholesky_solve(y[..., None], L)[..., 0]
            nll = (0.5 * (y * a).sum(-1) + torch.log(torch.diagonal(L, dim1=-2, dim2=-1)).sum(-1)).sum(-1)  # [N]
            opt.zero_grad(), nll.sum().backward(), opt.step()
        with torch.no_grad():
            f = feat(prm, x)
            K = s2 * f @ f.mT + VAR_N * torch.eye(f.shape[-2])
            L = torch.linalg.cholesky(K)
            a = torch.cholesky_solve(y[..., None], L)[..., 0]
            nll = (0.5 * (y * a).sum(-1) + torch.log(torch.diagonal(L, dim1=-2, dim2=-1)).sum(-1)).sum(-1)
        det = {k: v.detach() for k, v in prm.items()}
        if best is None:
            best = det
        else:
            better = nll < best_nll
            best = {k: torch.where(better.view(-1, *[1] * (v.dim() - 1)), det[k], v) for k, v in best.items()}
        best_nll = torch.minimum(best_nll, nll)
    return [(lambda xx, b=best: feat(b, xx), s2)]


def tree_bma(x, y, depth=2):
    """Exact Bayesian model averaging over every depth-2 skeleton (coordinate per node, sign splits), uniform prior."""
    import itertools
    skel = torch.tensor(list(itertools.product(range(D), repeat=2 ** depth - 1)))          # [64, 3]
    s2 = T.scale("tree") ** 2
    N = x.shape[0]
    comps = []
    total = torch.zeros(N, len(skel))
    for j, c in enumerate(skel):
        S = {"coord": c.expand(N, -1), "depth": depth}
        f = T.features("tree", S, x)                                  # [N, n, k, 4]
        K = s2 * f @ f.mT + VAR_N * torch.eye(f.shape[-2])
        L = torch.linalg.cholesky(K)
        a = torch.cholesky_solve(y[..., None], L)[..., 0]
        total[:, j] = -(0.5 * (y * a).sum(-1) + torch.log(torch.diagonal(L, dim1=-2, dim2=-1)).sum(-1)).sum(-1)
        comps.append(S)
    return skel, total


def achievable_curve(kind, t, n_hist, g):
    x, y = t["x"][:, :n_hist], t["y"][:, :n_hist]
    xn, yn, xq, yq = t["xn"], t["yn"], t["xq"], t["yq"]
    if kind == "tree":
        skel, logpost = tree_bma(x, y)
        w0 = torch.softmax(logpost, 1)                                 # posterior over skeletons from the history
        out = []
        for k in range(T.LONG + 1):
            preds, evs = [], []
            for j, c in enumerate(skel):
                S = {"coord": c.expand(len(x), -1), "depth": 2}
                if k == 0:
                    preds.append(torch.zeros_like(yq)), evs.append(torch.zeros(len(x)))
                else:
                    p, e = bayes(T.features("tree", S, xn[:, :k]), yn[:, :k], T.features("tree", S, xq), T.scale("tree") ** 2)
                    preds.append(p), evs.append(e)
            w = torch.softmax(torch.log(w0 + 1e-30) + torch.stack(evs, 1), 1)
            out.append(((w[..., None] * torch.stack(preds, 1)).sum(1) - yq).square().mean(1) / D)
        return torch.stack(out, 1)
    with torch.enable_grad():
        comps = fit_params(kind, x, y, g=g)
    return mixture_curve(comps, xn, yn, xq, yq)


ACHIEVABLE = ("relu", "tree", "sine", "line", "plane", "relu-wide", "sine-two", "relu-tanh", "sine-relu")


def main():
    torch.set_num_threads(1)
    out, which = sys.argv[1], sys.argv[2] if len(sys.argv) > 2 else "dev"
    N = int(sys.argv[3]) if len(sys.argv) > 3 else 1000
    ell, nz = tune_gp()
    res = {"gp": (ell, nz)}
    kinds = T.TRAIN + T.DEV if which == "dev" else T.FINAL
    g = torch.Generator().manual_seed(4)
    for kind in kinds:
        t = T.test_within(kind, N)
        r = {"told": mixture_curve(components(kind, t["S"]), t["xn"], t["yn"], t["xq"], t["yq"]),
             "fresh_gp": gp_curve(t["xn"], t["yn"], t["xq"], t["yq"], ell, nz)}
        if kind in ACHIEVABLE:
            for n in (4, 12):
                r[f"achievable_{n}"] = achievable_curve(kind, t, n, g)
        res[f"within:{kind}"] = r
        print(kind, {k: round(v[:, 1:4].mean().item(), 3) for k, v in r.items()}, flush=True)
    torch.save(res, out)


if __name__ == "__main__":
    main()
