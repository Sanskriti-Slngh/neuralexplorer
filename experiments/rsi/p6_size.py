"""Phase 6 design sizing (no network training): how much positive cross-family transfer is AVAILABLE in a 'world' stream?

Question: in the current streams (families i.i.d., noise and scale fixed), the Bayes-optimal learner gains nothing on a new family from
unrelated earlier families. In a 'world' stream, a lifetime draws latent learning-relevant parameters that every family in that lifetime
shares (noise level sigma_w, signal scale s_w), redrawn per lifetime. A learner that infers them from earlier, unrelated families can
learn a NEW family faster: that is a gain from improving its own learning rule (its shrinkage / step size), not from family knowledge.

Reference learner: Bayesian linear regression on told features (k features), y = a . phi + sigma_w eps, a ~ N(0, s_w^2 / k I).
  - fresh:  posterior predictive marginalised over the lifetime prior of (sigma_w, s_w) (grid), using only the new task's examples
  - tuned:  knows (sigma_w, s_w) exactly (the limit of inferring them from many earlier families)
Metric as in Phase 5: early error = mean squared error on queries after n = 1, 2, 3 examples, / E[y^2]. Also n = 5, 10.
Usage: .venv/bin/python p6_size.py  -> results/rsi/p6/size.txt
"""
import math
import os

import torch

OUT = os.path.normpath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "../../results/rsi/p6"))
NS = (1, 2, 3, 5, 10)


def predictive(Phi, y, phiq, sig, s, k):
    """Bayesian LR predictive mean at phiq and log evidence. Phi [n, k], y [n]."""
    n = Phi.shape[0]
    if n == 0:
        return torch.zeros(phiq.shape[0]), torch.tensor(0.0)
    K = (s ** 2 / k) * Phi @ Phi.T + sig ** 2 * torch.eye(n)
    L = torch.linalg.cholesky(K)
    alpha = torch.cholesky_solve(y[:, None], L)[:, 0]
    mu = (s ** 2 / k) * phiq @ Phi.T @ alpha
    logev = -0.5 * y @ alpha - torch.log(torch.diagonal(L)).sum() - 0.5 * n * math.log(2 * math.pi)
    return mu, logev


def run(k, sig_rng, s_rng, N=800, nq=20, grid=9, seed=0):
    g = torch.Generator().manual_seed(seed)
    lg = lambda lo, hi, m: torch.exp(torch.linspace(math.log(lo), math.log(hi), m))
    SG, SS = lg(*sig_rng, grid), lg(*s_rng, grid)
    err = {"fresh": torch.zeros(len(NS)), "tuned": torch.zeros(len(NS))}
    for _ in range(N):
        u = torch.rand(2, generator=g)
        sig = math.exp(math.log(sig_rng[0]) + u[0].item() * math.log(sig_rng[1] / sig_rng[0]))
        s = math.exp(math.log(s_rng[0]) + u[1].item() * math.log(s_rng[1] / s_rng[0]))
        a = torch.randn(k, generator=g) * s / math.sqrt(k)
        Phi = torch.randn(max(NS), k, generator=g)
        y = Phi @ a + sig * torch.randn(max(NS), generator=g)
        phiq = torch.randn(nq, k, generator=g)
        fq = phiq @ a  # noiseless target; error normalised by signal power s^2
        for i, n in enumerate(NS):
            mt, _ = predictive(Phi[:n], y[:n], phiq, sig, s, k)
            err["tuned"][i] += ((mt - fq) ** 2).mean() / s ** 2
            mus, lev = [], []
            for sg in SG:
                for ss in SS:
                    m, l = predictive(Phi[:n], y[:n], phiq, sg.item(), ss.item(), k)
                    mus.append(m), lev.append(l)
            w = torch.softmax(torch.stack(lev), 0)
            mf = (w[:, None] * torch.stack(mus)).sum(0)
            err["fresh"][i] += ((mf - fq) ** 2).mean() / s ** 2
    return {a: (v / N).tolist() for a, v in err.items()}


def main():
    os.makedirs(OUT, exist_ok=True)
    lines = ["Phase 6 sizing: Bayes reference, fresh (marginal over the world prior) vs tuned (knows the world's sigma, s)",
             f"error / signal power, at n = {NS} examples of a NEW family; early = mean of n = 1, 2, 3", ""]
    for k in (4, 8):
        for name, sr, ssr in (("noise world   sigma in [0.05, 1.5], s fixed 2", (0.05, 1.5), (2.0, 2.0001)),
                              ("scale world   sigma 0.1, s in [0.5, 4]", (0.1, 0.1001), (0.5, 4.0)),
                              ("both          sigma in [0.05, 1.5], s in [0.5, 4]", (0.05, 1.5), (0.5, 4.0))):
            r = run(k, sr, ssr)
            ef, et = sum(r["fresh"][:3]) / 3, sum(r["tuned"][:3]) / 3
            lines.append(f"k={k} {name}: fresh {[round(v, 3) for v in r['fresh']]} | tuned {[round(v, 3) for v in r['tuned']]} "
                         f"| early gain {ef - et:+.3f} ({100 * (ef - et) / ef:.1f}%)")
            print(lines[-1], flush=True)
    open(f"{OUT}/size.txt", "w").write("\n".join(lines) + "\n")


if __name__ == "__main__":
    torch.set_num_threads(1)
    main()


# ---- subspace world: every family in a lifetime depends on x only through U^T x (U: D x r, redrawn per lifetime) ----
def gp_pred(X, y, Xq, ell, sig, amp=1.0):
    if X.shape[0] == 0:
        return torch.zeros(Xq.shape[0]), torch.tensor(0.0)
    k = lambda A, B: amp * torch.exp(-0.5 * torch.cdist(A, B) ** 2 / ell ** 2)
    n = X.shape[0]
    K = k(X, X) + sig ** 2 * torch.eye(n)
    L = torch.linalg.cholesky(K)
    al = torch.cholesky_solve(y[:, None], L)[:, 0]
    lev = -0.5 * y @ al - torch.log(torch.diagonal(L)).sum()
    return k(Xq, X) @ al, lev


def run_subspace(r, kind, N=500, nq=20, D=4, sig=0.1, seed=1):
    """kind: function class of the NEW family (unseen): 'tanh' (3 units), 'sine' (1 direction), 'quad' (sum of squares)."""
    g = torch.Generator().manual_seed(seed)
    ells = (0.3, 0.6, 1.0, 1.7, 3.0)
    err = {"fresh": torch.zeros(len(NS)), "tuned": torch.zeros(len(NS))}
    for _ in range(N):
        U, _ = torch.linalg.qr(torch.randn(D, r, generator=g))
        if kind == "tanh":
            W, b, c = torch.randn(3, r, generator=g), 0.5 * torch.randn(3, generator=g), torch.randn(3, generator=g)
            f = lambda X: torch.tanh((X @ U) @ W.T + b) @ c
        elif kind == "sine":
            w = torch.randn(r, generator=g); w = w / w.norm() * (0.5 + torch.rand(1, generator=g))
            ph = 6.283 * torch.rand(1, generator=g)
            f = lambda X: torch.sin(3 * (X @ U) @ w + ph)
        else:
            A = torch.randn(r, r, generator=g)
            f = lambda X: (((X @ U) @ A) ** 2).sum(1) - (A ** 2).sum()
        Xs = torch.randn(max(NS), D, generator=g); Xq = torch.randn(nq, D, generator=g)
        p = (f(torch.randn(2000, D, generator=g)) ** 2).mean().sqrt()  # normalise E[f^2] = 1
        fs, fq = f(Xs) / p, f(Xq) / p
        y = fs + sig * torch.randn(max(NS), generator=g)
        for i, n in enumerate(NS):
            for name, P in (("fresh", torch.eye(D)), ("tuned", U)):
                mus, lev = [], []
                for ell in ells:
                    m, l = gp_pred(Xs[:n] @ P, y[:n], Xq @ P, ell, sig)
                    mus.append(m), lev.append(l)
                w = torch.softmax(torch.stack(lev), 0)
                m = (w[:, None] * torch.stack(mus)).sum(0)
                err[name][i] += ((m - fq) ** 2).mean()
    return {a: (v / N).tolist() for a, v in err.items()}


def main_subspace():
    lines = ["", "Subspace world (D=4): GP with lengthscale averaged by evidence; fresh = all 4 inputs, tuned = knows the lifetime's subspace",
             "error / E[f^2] at n = " + str(NS)]
    for r in (1, 2):
        for kind in ("tanh", "sine", "quad"):
            rr = run_subspace(r, kind)
            ef, et = sum(rr["fresh"][:3]) / 3, sum(rr["tuned"][:3]) / 3
            lines.append(f"r={r} new family {kind:5s}: fresh {[round(v, 3) for v in rr['fresh']]} | tuned {[round(v, 3) for v in rr['tuned']]} "
                         f"| early gain {ef - et:+.3f} ({100 * (ef - et) / ef:.1f}%)")
            print(lines[-1], flush=True)
    open(f"{OUT}/size.txt", "a").write("\n".join(lines) + "\n")


if __name__ == "__main__" and os.environ.get("P6_SUB"):
    main_subspace()
