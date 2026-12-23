"""Diagnostic (no change to any trained model): is one slot expressive enough, in principle, for a family?

For each test stream (the same 1,000 families as the development evaluation), fit one slot's parameters directly to many tasks of
that stream's family: adapter A, B (rank R; R = 0 keeps the backbone's features; D = 4, so R = 4 is any change of the hidden weights),
prior mean mu and prior covariance L L^T, by maximising the slot's own Bayesian evidence (the quantity the slot's RLS computes).
The frozen backbone, base prediction and noise level are the trained bank's. Then the slot alone learns the probe task: early error
(after 1 to 3 examples, error / D as in p4_eval) next to the told oracle, the model's fresh learner and the trained bank after 12 tasks.
Two data sources: "family", 100 fresh tasks x 10 examples (capacity in principle); "history", the stream's own 12 tasks x 5 examples
(what a perfect optimiser could reach from the data the models actually saw).
Usage: RSI_OUT=<p4 dir> .venv/bin/python diag/p4_diag_capacity.py SEED [KINDS]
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
N, CH, NFIT, STEPS = 1000, 250, 100, 400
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
    n = len(xf)
    g = torch.Generator().manual_seed(1)
    A = (0.1 * torch.randn(n, HID, R, generator=g)).requires_grad_(R > 0) if R else None
    B = (0.1 * torch.randn(n, D, R, generator=g)).requires_grad_(R > 0) if R else None
    mu = torch.zeros(n, FEAT, requires_grad=True)
    L = (m.L0.detach().clone().expand(n, -1, -1).clone()).requires_grad_(True)
    ps = [p for p in (A, B, mu, L) if p is not None]
    opt = torch.optim.Adam(ps, lr=0.02)
    for _ in range(STEPS):
        P = L @ L.mT + 1e-3 * torch.eye(FEAT)
        nll, _ = post(phi(xf, A, B), yf, mu[:, None], P[:, None])
        loss = nll.mean()
        opt.zero_grad(), loss.backward(), opt.step()
    return [p.detach() if p is not None else None for p in (A, B, mu, L)]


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
print(f"seed {seed}: one slot fitted to {NFIT} tasks of each stream's family; early error (after 1-3 examples); settled after 10")
for kind in KINDS:
    full = T.test_within(kind, N)
    res = {(src, R): [] for src in ("family", "history") for R in (0, 2, 4)}
    for i in range(0, N, CH):
        idx = torch.arange(i, min(N, i + CH))
        t = {k: full[k][idx] for k in ("xn", "yn", "xq", "yq")}
        S = T.subset(full["S"], idx)
        g = torch.Generator().manual_seed(10_000 + i)
        a, wh = T.draw_tasks(kind, S, len(idx), NFIT, g)
        xf, yf = T.observe(kind, S, a, wh, T.LONG, g)
        for src, R in res:
            data = (xf, yf) if src == "family" else (full["x"][idx], full["y"][idx])  # history: the stream's own 12 tasks x 5 examples
            res[(src, R)].append(probe(t, *fit(*data, R)))
    told = early(ref[f"within:{kind}"]["told"]).mean().item()
    gp = early(ref[f"within:{kind}"]["fresh_gp"]).mean().item()
    e0, e12 = early(ev[f"within:{kind}"]["err"][:, 0]).mean().item(), early(ev[f"within:{kind}"]["err"][:, 5]).mean().item()
    line = f"{kind:10s} told {told:.3f} GP {gp:.3f} bank fresh {e0:.3f} bank after 12 {e12:.3f} |"
    for (src, R), v in res.items():
        v = torch.cat(v)
        e = v[:, 1:4].mean().item()
        line += f"\n    fitted to {src:7s} R={R}: early {e:.3f} (share of told gap {(e0 - e) / (e0 - told):.0%}) settled {v[:, 4].mean():.3f}"
    print(line, flush=True)
