"""Diagnostic (no change to any trained model): is one slot expressive enough, in principle, for a family?

For each test stream (the same 1,000 families as the development evaluation), fit one slot's parameters directly to many tasks of
that stream's family: adapter A, B (rank R; R = 0 keeps the backbone's features; D = 4, so R = 4 is any change of the hidden weights),
prior mean mu and prior covariance L L^T, by maximising the slot's own Bayesian evidence (the quantity the slot's RLS computes).
The frozen backbone, base prediction and noise level are the trained bank's. Then the slot alone learns the probe task: early error
(after 1 to 3 examples, error / D as in p4_eval) next to the told oracle, the model's fresh learner and the trained bank after 12 tasks.
Two data sources: "family", 100 fresh tasks x 10 examples (capacity in principle); "history", the stream's own 12 tasks x 5 examples
(what a perfect optimiser could reach from the data the models actually saw).
Extended version (p4_diag_capacity2.py): limited experience. The slot is fitted to n = 12, 25, 50 or 100 tasks of 5 examples (the
models see 5 per task), holding out 20% of the tasks and keeping the step with the best held-out evidence (early stopping), so small
n cannot overfit; R = 0 and R = 2. "Capacity" = the 100 x 10 fit of p4_diag_capacity.py.
Usage: RSI_OUT=<p4 dir> .venv/bin/python diag/p4_diag_capacity2.py SEED KIND [EXAMPLES [OUT.txt]]
"""
import os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import torch
import p4_tasks as T
from p2_tasks import D
from p4_model import P4, FEAT, HID
from p4_train import build

torch.set_num_threads(1)
seed = int(sys.argv[1]) if len(sys.argv) > 1 else 0
KINDS = sys.argv[2].split(",") if len(sys.argv) > 2 else ["relu", "tree", "sine", "relu-wide", "tree-deep", "sine-two", "mixture"]
N, CH, STEPS = int(os.environ.get("DIAG_N", 1000)), 250, int(os.environ.get("DIAG_STEPS", 600))
OUTF = sys.argv[4] if len(sys.argv) > 4 else None
LINES = []
_print = print
def print(*a, **k):
    LINES.append(" ".join(str(x) for x in a))
    _print(*a, **k)
EX = int(sys.argv[3]) if len(sys.argv) > 3 else 5  # examples per task: 5 = what the models see; 10 = the capacity runs
NFITS, RS = (12, 25, 50, 100), (0, 2)
m = build(f"p4-bank-{seed}").eval()
m.load_state_dict(torch.load(f"{P4}/main_p4-bank_{seed}/step_020000.pt", weights_only=True))
W, b = m.bb.hid.weight.detach(), m.bb.hid.bias.detach()
lam = m.log_lam.exp().item()
base_w, base_b = m.bb.base.weight.detach()[0], m.bb.base.bias.detach()[0]


def phi(x, A, B):  # x [n, T, k, D]; A [n, HID, R]; B [n, D, R]
    pre = x @ W.T + b
    if A is not None:
        pre = pre + (x @ B[:, None]) @ A[:, None].mT
    return torch.cat([x, torch.tanh(pre)], -1)


def post(f, y, mu, P):
    """Bayesian linear regression in features f [.., k, F] around the base prediction; returns NLL and posterior mean."""
    r = y - f @ base_w - base_b - (f @ mu[..., None])[..., 0]
    K = f @ P @ f.mT + lam * torch.eye(f.shape[-2])
    Lk = torch.linalg.cholesky(K)
    al = torch.cholesky_solve(r[..., None], Lk)
    nll = 0.5 * (r[..., None] * al).sum((-1, -2)) + torch.log(torch.diagonal(Lk, dim1=-2, dim2=-1)).sum(-1)
    w = mu + (P @ f.mT @ al)[..., 0]
    return nll, w


def fit(xf, yf, R):
    """Max evidence on 80% of the tasks; returns the parameters at the step with the best evidence on the other 20%."""
    n, T_ = xf.shape[:2]
    nv = max(2, T_ // 5)
    xt, yt, xv, yv = xf[:, nv:], yf[:, nv:], xf[:, :nv], yf[:, :nv]
    g = torch.Generator().manual_seed(1)
    A = (0.1 * torch.randn(n, HID, R, generator=g)).requires_grad_(True) if R else None
    B = (0.1 * torch.randn(n, D, R, generator=g)).requires_grad_(True) if R else None
    mu = torch.zeros(n, FEAT, requires_grad=True)
    L = (m.L0.detach().clone().expand(n, -1, -1).clone()).requires_grad_(True)
    ps = [p for p in (A, B, mu, L) if p is not None]
    opt = torch.optim.Adam(ps, lr=0.02)
    best = torch.full((n,), float("inf"))
    keep = [p.detach().clone() if p is not None else None for p in (A, B, mu, L)]
    for step in range(STEPS + 1):
        if step % 20 == 0:
            with torch.no_grad():
                P = L @ L.mT + 1e-3 * torch.eye(FEAT)
                v, _ = post(phi(xv, A, B), yv, mu[:, None], P[:, None])
                v = v.mean(1)
                better = v < best
                best = torch.where(better, v, best)
                for k, p in zip(keep, (A, B, mu, L)):
                    if p is not None:
                        k[better] = p.detach()[better]
        if step == STEPS:
            break
        P = L @ L.mT + 1e-3 * torch.eye(FEAT)
        nll, _ = post(phi(xt, A, B), yt, mu[:, None], P[:, None])
        opt.zero_grad(), nll.mean().backward(), opt.step()
    return keep


@torch.no_grad()
def probe(t, A, B, mu, L, ns=(0, 1, 2, 3, 10)):
    P = L @ L.mT + 1e-3 * torch.eye(FEAT)
    fq = phi(t["xq"][:, None], A, B)[:, 0]
    out = []
    for k in ns:
        if k == 0:
            w = mu
        else:
            _, w = post(phi(t["xn"][:, None, :k], A, B)[:, 0], t["yn"][:, :k], mu, P)
        p = fq @ base_w + base_b + (fq @ w[..., None])[..., 0]
        out.append((p - t["yq"]).square().mean(-1) / D)
    return torch.stack(out, 1)


ref = torch.load(f"{P4}/refs_dev.pt", weights_only=False)
ev = torch.load(f"{P4}/main_p4-bank_{seed}/eval.pt", weights_only=False)
early = lambda e: e[..., 1:4].mean(-1)
kind = KINDS[0]
full = T.test_within(kind, N)
told = early(ref[f"within:{kind}"]["told"]).mean().item()
e0, e12 = early(ev[f"within:{kind}"]["err"][:, 0]).mean().item(), early(ev[f"within:{kind}"]["err"][:, 5]).mean().item()
print(f"{kind}: told {told:.3f}, trained bank fresh {e0:.3f}, after 12 tasks {e12:.3f} (share {(e0 - e12) / (e0 - told):.0%})", flush=True)
for nfit in NFITS:
    for R in RS:
        out = []
        for i in range(0, N, CH):
            idx = torch.arange(i, min(N, i + CH))
            t = {k: full[k][idx] for k in ("xn", "yn", "xq", "yq")}
            S = T.subset(full["S"], idx)
            g = torch.Generator().manual_seed(20_000 + i)
            a, wh = T.draw_tasks(kind, S, len(idx), nfit, g)
            xf, yf = T.observe(kind, S, a, wh, EX, g)
            out.append(probe(t, *fit(xf, yf, R)))
        v = torch.cat(out)
        e = v[:, 1:4].mean().item()
        print(f"  {kind} n={nfit:3d} tasks x {EX} R={R}: early {e:.3f} share of told gap {(e0 - e) / (e0 - told):.0%} settled {v[:, 4].mean():.3f}", flush=True)
if OUTF:
    with open(OUTF + ".tmp", "w") as f:
        f.write("\n".join(LINES) + "\n")
    os.replace(OUTF + ".tmp", OUTF)
