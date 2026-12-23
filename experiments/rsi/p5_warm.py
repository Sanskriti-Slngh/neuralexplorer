"""Phase 5 Part 1: warm-started fit W(n) -- the trained bank's knowledge with a generic optimiser (no learned update rule).

Usage: RSI_OUT=<p4 dir> .venv/bin/python p5_warm.py SEED KIND OUT.pt [N_STREAMS]
On the first N_STREAMS streams of p5_tasks.long_within(KIND, 500) (the streams the models and the Bayes references use): one slot
(adapter A, B of rank 2, prior mean mu, prior covariance L L^T) is fitted by maximum evidence to the stream's OWN first n tasks
(n = 4, 8, 12, 25, 50, 100; 5 examples each), starting from each of the 5 priors the trained Phase 4 bank holds: init 0 = its fresh
path's prior (mu = 0, L0; adapter 0.1 x random, as the Phase 4 capacity fit, because an all-zero adapter has zero gradient) and
inits 1-4 = its 4 meta-learned initial slots (A0_j, B0_j, mu0_j, L_j); always with the bank's backbone, base prediction and noise level. 20% of the n tasks (at least 2) are held out:
the fit keeps the step with the best held-out evidence (early stopping) and, per stream, the initial slot whose fit has the best
held-out evidence. Then the fitted slot alone learns the probe task: error after 0..10 probe examples (as p5_eval).
Same algorithm as the Phase 4 capacity fit (diag/p4_diag_capacity2.py), whose start was init 0 only.
"""
import os
import sys

import torch

import p5_tasks as Q
from p2_tasks import D
from p4_model import FEAT, HID, P4
from p4_train import build

torch.set_num_threads(1)
NFITS, STEPS, CH = (4, 8, 12, 25, 50, 100), 600, 100


class Slot:
    def __init__(self, m):
        self.W, self.b = m.bb.hid.weight.detach(), m.bb.hid.bias.detach()
        self.lam = m.log_lam.exp().item()
        self.bw, self.bb = m.bb.base.weight.detach()[0], m.bb.base.bias.detach()[0]

    def phi(self, x, A, B):  # x [n, T, k, D]; A [n, HID, R]; B [n, D, R]
        pre = x @ self.W.T + self.b + (x @ B[:, None]) @ A[:, None].mT
        return torch.cat([x, torch.tanh(pre)], -1)

    def post(self, f, y, mu, P):
        r = y - f @ self.bw - self.bb - (f @ mu[..., None])[..., 0]
        K = f @ P @ f.mT + self.lam * torch.eye(f.shape[-2])
        Lk = torch.linalg.cholesky(K)
        al = torch.cholesky_solve(r[..., None], Lk)
        nll = 0.5 * (r[..., None] * al).sum((-1, -2)) + torch.log(torch.diagonal(Lk, dim1=-2, dim2=-1)).sum(-1)
        return nll, mu + (P @ f.mT @ al)[..., 0]


def fit(sl, xf, yf, init):
    """Max evidence on 80% of the tasks from init (A, B, mu, L) [n, ...]; returns (params at the best held-out step, best held-out NLL)."""
    n, T_ = xf.shape[:2]
    nv = max(2, T_ // 5)
    xt, yt, xv, yv = xf[:, nv:], yf[:, nv:], xf[:, :nv], yf[:, :nv]
    ps = [p.clone().requires_grad_(True) for p in init]
    A, B, mu, L = ps
    opt = torch.optim.Adam(ps, lr=0.02)
    best = torch.full((n,), float("inf"))
    keep = [p.detach().clone() for p in ps]
    P_ = lambda L: L @ L.mT + 1e-3 * torch.eye(FEAT)
    for step in range(STEPS + 1):
        if step % 20 == 0:
            with torch.no_grad():
                v = sl.post(sl.phi(xv, A, B), yv, mu[:, None], P_(L)[:, None])[0].mean(1)
                better = v < best
                best = torch.where(better, v, best)
                for k, p in zip(keep, ps):
                    k[better] = p.detach()[better]
        if step == STEPS:
            break
        nll, _ = sl.post(sl.phi(xt, A, B), yt, mu[:, None], P_(L)[:, None])
        opt.zero_grad(), nll.mean().backward(), opt.step()
    return keep, best


@torch.no_grad()
def probe(sl, t, A, B, mu, L):
    P = L @ L.mT + 1e-3 * torch.eye(FEAT)
    fq = sl.phi(t["xq"][:, None], A, B)[:, 0]
    out = []
    for k in range(11):
        w = mu if k == 0 else sl.post(sl.phi(t["xn"][:, None, :k], A, B)[:, 0], t["yn"][:, :k], mu, P)[1]
        out.append((fq @ sl.bw + sl.bb + (fq @ w[..., None])[..., 0] - t["yq"]).square().mean(-1) / D)
    return torch.stack(out, 1)


def main():
    seed, kind, out = int(sys.argv[1]), sys.argv[2], sys.argv[3]
    NS = int(sys.argv[4]) if len(sys.argv) > 4 else 200
    m = build(f"p4-bank-{seed}").eval()
    m.load_state_dict(torch.load(f"{P4}/main_p4-bank_{seed}/step_020000.pt", weights_only=True))
    sl = Slot(m)
    full = Q.long_within(kind, 500)
    res = {"err": [], "init_chosen": []}
    for i in range(0, NS, CH):
        j = min(NS, i + CH)
        t = {k: full[k][i:j] for k in ("xn", "yn", "xq", "yq")}
        n = j - i
        errs, chosen = [], []
        for nf in NFITS:
            xf, yf = full["x"][i:j, :nf], full["y"][i:j, :nf]
            g = torch.Generator().manual_seed(1)
            fits = [fit(sl, xf, yf, [0.1 * torch.randn(n, HID, 2, generator=g), 0.1 * torch.randn(n, D, 2, generator=g),
                                     torch.zeros(n, FEAT), m.L0.detach().expand(n, -1, -1)])]   # init 0: the bank's fresh-path prior
            for s in range(m.M):
                init = [m.A0[s].detach().expand(n, -1, -1), m.B0[s].detach().expand(n, -1, -1),
                        m.mu0[s].detach().expand(n, -1), m.Lj[s].detach().expand(n, -1, -1)]
                fits.append(fit(sl, xf, yf, init))
            best = torch.stack([f[1] for f in fits], 1).argmin(1)          # per stream: the init with the best held-out evidence
            params = [torch.stack([f[0][q] for f in fits], 1)[torch.arange(n), best] for q in range(4)]
            errs.append(probe(sl, t, *params)), chosen.append(best)
            print(kind, f"seed {seed} streams {j} n={nf}: early {errs[-1][:, 1:4].mean():.3f}", flush=True)
        res["err"].append(torch.stack(errs, 1)), res["init_chosen"].append(torch.stack(chosen, 1))
    res = {k: torch.cat(v) for k, v in res.items()}
    res.update(points=NFITS, kind=kind, seed=seed, N=NS)
    os.makedirs(os.path.dirname(out), exist_ok=True)
    torch.save(res, out + ".tmp")
    os.replace(out + ".tmp", out)
    print("done", kind, seed)


if __name__ == "__main__":
    main()
