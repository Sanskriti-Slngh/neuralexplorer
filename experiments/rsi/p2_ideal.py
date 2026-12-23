"""Ideal learners for the Phase 2 tests.

ceiling         knows the kind of family, not the particular one
training-kinds  knows only the kinds used in training, weighs them by how well they explain the data
told            is told the family exactly

The posterior over the family is sampled: particles move from the prior to the posterior one example at
a time, with resampling and random-walk moves that leave the posterior unchanged. `mean` and `none` are
exact, and the sampler is tested against the exact `mean` answer (test_p2.py).

Usage: .venv/bin/python p2_ideal.py OUT.pt N_STREAMS PARTICLES WORKERS SHORT TEST [TEST ...]
       TEST is within:KIND or linked:KIND
"""
import math
import sys
import time
from multiprocessing import get_context

import torch

from p2_tasks import (D, FAMS, LATENTS, LONG, NOISE, N_HIST, PER_FAM, SPREAD, TRAIN_KINDS, make, make_linked,
                      test_linked, test_within)

S2, MOVES = NOISE**2, 8
POINTS = {"within": (0, 1, 2, 3, 4, 8, 12), "linked": (0, 3, 6, 12)}


def stats(x, y):
    """Running sums after each example: x [B, T, K, D] -> G [B, T, K+1, D, D], h [B, T, K+1, D], yy [B, T, K+1]"""
    pad = lambda a: torch.cat([torch.zeros_like(a[:, :, :1]), a], 2).cumsum(2)
    return pad(x[..., None] * x[..., None, :]), pad(x * y[..., None]), pad(y.square())


def terms(c, L, G, h, yy, k):
    """c [B,S,T|1,D], L [B,S,T|1,C,D,r]; data [B,T,...]; k [T] -> log likelihood [B,S,T], mean of w [B,S,T,D]"""
    r, C = L.shape[-1], L.shape[-3]
    G, h = G[:, None], h[:, None]
    e = h - (G @ c[..., None])[..., 0]  # X'(y - Xc)
    quad = (yy[:, None] - (c * (h + e)).sum(-1)) / S2
    b = torch.einsum("...cdr,...d->...cr", L, e) / S2
    A = L.mT @ (G[..., None, :, :] @ L) / S2 + torch.eye(r, dtype=L.dtype)
    if r == 1:
        logdet, a = A[..., 0, 0].log(), b / A[..., 0]
    elif r == 2:
        p, q, s = A[..., 0, 0], A[..., 0, 1], A[..., 1, 1]
        det = p * s - q * q
        logdet = det.log()
        a = torch.stack([s * b[..., 0] - q * b[..., 1], p * b[..., 1] - q * b[..., 0]], -1) / det[..., None]
    else:
        R = torch.linalg.cholesky(A)
        logdet, a = 2 * R.diagonal(dim1=-2, dim2=-1).log().sum(-1), torch.cholesky_solve(b[..., None], R)[..., 0]
    ll = -0.5 * (quad[..., None] - (b * a).sum(-1) + logdet)
    w = c[..., None, :] + torch.einsum("...cdr,...cr->...cd", L, a)
    tot = torch.logsumexp(ll, -1)
    w = (w * (ll - tot[..., None]).exp()[..., None]).sum(-2)
    return tot - math.log(C) - 0.5 * k * math.log(2 * math.pi * S2), w


class Model:
    """Family latents -> (c, L) for each task slot."""

    def __init__(self, kind, linked):
        self.kind, self.linked = kind, linked
        self.n = 8 + 3 * (FAMS + 1) if linked else LATENTS[kind]
        cuts = [8] + [3] * (FAMS + 1) if linked else {"offset-line": [4, 4], "two-lines": [4, 4]}.get(kind, [self.n])
        self.blocks = torch.repeat_interleave(torch.arange(len(cuts)), torch.tensor(cuts))

    def params(self, z, T):
        if not self.linked:
            c, L = make(self.kind, z)
            return c[:, :, None], L[:, :, None]
        c, L = make_linked(self.kind, z[..., :8], z[..., 8:].unflatten(-1, (-1, 3)))
        f = torch.arange(T) // PER_FAM
        return c[:, :, f], L[:, :, f]


def resample(z, l0, l1, lw, g):
    B, S = lw.shape
    u = (torch.arange(S) + torch.rand(B, 1, generator=g, dtype=lw.dtype)) / S
    idx = torch.searchsorted(lw.softmax(1).cumsum(1).clamp(max=1), u.clamp(max=1 - 1e-12)).clamp(max=S - 1)
    return z.gather(1, idx[..., None].expand_as(z)), l0.gather(1, idx), l1.gather(1, idx)


def move(model, z, l0, l1, t, like, g):
    """Random-walk moves at temperature t [B, 1]: target = prior x old likelihood x (new / old)^t.
    Proposals z' = sqrt(1-b^2) z + b e keep the prior unchanged, so only the likelihood ratio matters."""
    nb = int(model.blocks.max()) + 1
    for _ in range(MOVES):
        b = torch.exp(math.log(0.003) + math.log(0.8 / 0.003) * torch.rand(*l0.shape, 1, generator=g, dtype=z.dtype))
        new = (1 - b * b).sqrt() * z + b * torch.randn(z.shape, generator=g, dtype=z.dtype)
        if nb > 1:  # half of the moves change a single block of latents
            one = torch.randint(nb, (*l0.shape, 1), generator=g) == model.blocks
            new = torch.where(one | (torch.rand(*l0.shape, 1, generator=g) < 0.5), new, z)
        n0, n1 = like(new)
        ok = torch.log(torch.rand(l0.shape, generator=g, dtype=z.dtype)) < (1 - t) * (n0 - l0) + t * (n1 - l1)
        z, l0, l1 = torch.where(ok[..., None], new, z), torch.where(ok, n0, l0), torch.where(ok, n1, l1)
    return z, l0, l1


def next_step(d, t):
    """Largest step in temperature that keeps half of the particles effective. d [B, S] = log new - log old."""
    ess = lambda s: (lambda p: 1 / p.square().sum(1))((s * d).softmax(1))
    lo, hi = torch.zeros_like(t), 1 - t
    full = ess(hi) >= d.shape[1] / 2
    for _ in range(18):
        mid = (lo + hi) / 2
        good = (ess(mid) >= d.shape[1] / 2)[:, None]
        lo, hi = torch.where(good, mid, lo), torch.where(good, hi, mid)
    return torch.where(full[:, None], 1 - t, lo.clamp(min=1e-4).minimum(1 - t))


def sample(model, hist, new, points, S, seed):
    """Posterior-mean prediction of the probe task and log evidence, after each history length and 0..LONG examples.
    Each example is added gradually, with as many resample-and-move rounds as it needs."""
    g = torch.Generator().manual_seed(seed)
    (G, h, yy), (Gn, hn, yn) = hist, new
    B, K = G.shape[0], G.shape[2] - 1
    z = torch.randn(B, S, model.n, generator=g, dtype=G.dtype)
    logZ, W, Z = z.new_zeros(B), [], []

    def data(n, part, ks):
        """The first n history tasks in full, then one slot per k in ks: the same task after k examples."""
        join = lambda a, b: torch.cat([a[:, :n, -1]] + [b[:, None, k] for k in ks], 1)
        return (*(join(a, b) for a, b in zip((G, h, yy), part)), torch.tensor([K] * n + list(ks), dtype=G.dtype))

    def params(z, n, slots):
        c, L = model.params(z, n + 1)
        if c.shape[2] == 1:
            return c, L
        at = list(range(n)) + [n] * slots
        return c[:, :, at], L[:, :, at]

    def add(z, logZ, n, part, k):
        """Account for example k of task n."""
        dt = data(n, part, (k - 1, k))

        def like(z):
            l = terms(*params(z, n, 2), *dt)[0]
            past = l[..., :n].sum(-1)
            return past + l[..., n], past + l[..., n + 1]
        l0, l1 = like(z)
        t = z.new_zeros(B, 1)
        while (t < 1).any():
            s = next_step(l1 - l0, t)
            lw = s * (l1 - l0)
            logZ = logZ + torch.logsumexp(lw, 1) - math.log(S)
            t = t + s
            t = torch.where(t > 1 - 1e-9, torch.ones_like(t), t)
            z, l0, l1 = resample(z, l0, l1, lw, g)
            z, l0, l1 = move(model, z, l0, l1, t, like, g)
        return z, logZ

    for n in range(max(points) + 1):
        if n in points:
            a, b, ws, zs = z, logZ, [], []
            for k in range(LONG + 1):
                if k:
                    a, b = add(a, b, n, (Gn, hn, yn), k)
                ws.append(terms(*params(a, n, 1), *data(n, (Gn, hn, yn), (k,)))[1][:, :, -1].mean(1)), zs.append(b)
            W.append(torch.stack(ws, 1)), Z.append(torch.stack(zs, 1))
        if n < max(points):
            for k in range(1, K + 1):
                z, logZ = add(z, logZ, n, (G[:, n], h[:, n], yy[:, n]), k)
    return torch.stack(W, 1), torch.stack(Z, 1)  # [B, P, LONG+1, D], [B, P, LONG+1]


def gaussian(cvar, wvar, x, y, xn, yn, points):
    """Exact version for c ~ N(0, cvar I), w ~ N(c, wvar I)."""
    B, I = x.shape[0], torch.eye(D, dtype=x.dtype)

    def cond(m, P, X, Y):  # joint of (c, w) given one task's examples
        k = X.shape[1]
        if k == 0:
            return m, P, m, x.new_zeros(B)
        V = P + wvar * I
        S = X @ V @ X.mT + S2 * torch.eye(k, dtype=x.dtype)
        r = (Y - (X @ m[..., None])[..., 0])[..., None]
        R = torch.linalg.cholesky(S)
        sol = torch.cholesky_solve(r, R)
        lz = -0.5 * ((r * sol).sum((1, 2)) + 2 * R.diagonal(dim1=1, dim2=2).log().sum(1) + k * math.log(2 * math.pi))
        return (m + (P @ X.mT @ sol)[..., 0], P - P @ X.mT @ torch.cholesky_solve(X @ P, R),
                m + (V @ X.mT @ sol)[..., 0], lz)

    m, P, lz, W, Z = x.new_zeros(B, D), (cvar * I).expand(B, D, D), x.new_zeros(B), [], []
    for n in range(max(points) + 1):
        if n in points:
            out = [cond(m, P, xn[:, :k], yn[:, :k]) for k in range(LONG + 1)]
            W.append(torch.stack([o[2] for o in out], 1)), Z.append(torch.stack([lz + o[3] for o in out], 1))
        if n < max(points):
            m, P, _, l = cond(m, P, x[:, n], y[:, n])
            lz = lz + l
    return torch.stack(W, 1), torch.stack(Z, 1)


def answer(kind, linked, t, short, S, seed, points):
    x, y = t["x"][:, :, :short].double(), t["y"][:, :, :short].double()
    xn, yn = t["xn"].double(), t["yn"].double()
    if kind in ("mean", "none") and not linked:
        v = SPREAD**2
        return gaussian(*((1 - v, v) if kind == "mean" else (0.0, 1.0)), x, y, xn, yn, points)
    new = tuple(a[:, 0] for a in stats(xn[:, None], yn[:, None]))
    return sample(Model(kind, linked), stats(x, y), new, points, S, seed)


def job(a):
    name, lo, hi, short, S = a
    torch.set_num_threads(1)
    group, kind = name.split(":")
    linked, points = group == "linked", POINTS[group]
    t = {k: v[lo:hi] for k, v in (test_linked if linked else test_within)(kind, 4000).items()}
    w = t["w_new"].double()[:, None, None]
    err = lambda W: (W - w).square().sum(-1) / D
    W, _ = answer(kind, linked, t, short, S, lo, points)
    kinds = ("mix",) if linked else TRAIN_KINDS
    outs = [answer(k, linked, t, short, S, lo + 1, points) for k in kinds]
    post = torch.stack([o[1] for o in outs], -1).softmax(-1)
    mix = (torch.stack([o[0] for o in outs], -2) * post[..., None]).sum(-2)
    new = tuple(a[:, 0].double() for a in stats(t["xn"].double()[:, None], t["yn"].double()[:, None]))
    told = [terms(t["c"].double()[:, None, None], t["L"].double()[:, None, None],
                  *(a[:, k][:, None] for a in new), torch.tensor([float(k)]))[1][:, 0, 0] for k in range(LONG + 1)]
    return name, lo, err(W), err(mix), (torch.stack(told, 1) - w[:, 0]).square().sum(-1) / D, post[:, :, 0]


def main():
    out, N, S, workers, short = sys.argv[1], *map(int, sys.argv[2:6])
    t0, names, step = time.time(), sys.argv[6:], 50
    jobs = [(n, lo, min(lo + step, N), short, S) for n in names for lo in range(0, N, step)]
    if workers == 1:  # in this process, so that the runner can pause it
        parts = [job(j) for j in jobs]
    else:
        with get_context("spawn").Pool(workers) as pool:
            parts = pool.map(job, jobs, chunksize=1)
    res = {"short": short, "streams": N, "particles": S, "seconds": time.time() - t0, "tests": {}}
    for n in names:
        p = sorted((q for q in parts if q[0] == n), key=lambda q: q[1])
        cat = lambda i: torch.cat([q[i] for q in p])
        res["tests"][n] = {"points": POINTS[n.split(":")[0]], "ceiling": cat(2), "train": cat(3), "told": cat(4),
                           "kind_weights": cat(5)}
    torch.save(res, out)
    for n, r in res["tests"].items():
        print(f"\n{n}  short={short}  (early error = mean after 1, 2, 3 examples; settled = after 6)")
        e = lambda a: (a[..., 1:4].mean(-1), a[..., 6])
        print("   told the family: early %.3f settled %.3f" % tuple(a.mean().item() for a in e(r["told"])))
        for who in ("ceiling", "train"):
            early, settled = e(r[who])
            base, se = early[:, 0].mean(), (early[:, 0:1] - early).std(0) / len(early) ** 0.5
            print(f"   {who:8s}", " ".join(f"n={p}: {early[:, i].mean():.3f} ({100 * (1 - early[:, i].mean() / base):+.0f}%"
                  f"±{196 * se[i] / base:.0f}) {settled[:, i].mean():.3f}" for i, p in enumerate(r["points"])))
        print("   weight on kinds at n=max:", [round(v, 2) for v in r["kind_weights"][:, -1].mean(0).tolist()])
    print("seconds", round(res["seconds"]))


if __name__ == "__main__":
    main()
