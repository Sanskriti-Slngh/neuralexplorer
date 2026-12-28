"""Smoke and property tests for the Phase 13 I1 implementation (p13_arms.py, p13_icl.py, misleading environments). D = 4.
No result here is scientific; this only checks that each arm runs and has its defining property."""
import math
import sys

import numpy as np
import torch

import p12_head as H
import p12_lw as L
import p12_lwx as X
import p12_supp as P
import p13_arms as A
import p13_icl as I

torch.set_num_threads(1)
torch.manual_seed(0)
OK = []


def ok(name, cond, info=""):
    print(("PASS " if cond else "FAIL ") + name, info, flush=True)
    OK.append(bool(cond))


def small(s, n=8):
    N = len(s["xp"])
    return {k: (v[:n] if torch.is_tensor(v) and v.dim() >= 1 and len(v) == N else v) for k, v in s.items()}


# 1. existing environments unchanged after the p12_head edits (stored registered geometries reproduced)
for env, cls in (("abrupt", "quad"), ("rec3", "bump"), ("svs", "abs")):
    s = L.eval_streams(cls, "b", env)
    Ms, _ = L.traj(L.load_lw(0), s, "net")
    st = torch.load(L.fname_eval("b", 0, "net"), weights_only=True)[f"M/{env}/{cls}"]
    ok(f"existing env {env} unchanged", (Ms - st).abs().max().item() == 0.0)

# 2. stale-dominant worlds
H.SPLITS["p13-test"] = "p13-test"
s = H.streams("quad", "p13-test", "stale")
worst_old, worst_keep = 0.0, 0.0
g = torch.Generator().manual_seed(1)
U0, r = A.W.draw_world(64, g)
Un = A.stale_worlds(64, g, U0, r, 5)
for w in range(1, 5):
    old1 = Un[:, w - 1, :, 0]
    worst_old = max(worst_old, (Un[:, w].mT @ old1[..., None]).abs().max().item())
    r2 = r == 2
    keep = (Un[r2, w, :, 0] * Un[r2, w - 1, :, 1]).sum(-1).abs()
    worst_keep = max(worst_keep, (1 - keep).abs().max().item())
ok("stale: the previous first direction leaves the subspace", worst_old < 1e-5, f"max |U_new^T u_old| {worst_old:.1e}")
ok("stale: rank 2 keeps the previous second direction", worst_keep < 1e-5, f"max 1-|cos| {worst_keep:.1e}")
ok("stale: streams generate", s["xp"].shape[0] == 40 and torch.isfinite(s["yp"]).all())

# 3. decoy
a, om, G0 = A.calibrate_decoy()
sd = H.streams("quad", "p13-test", "decoy")
sa = H.streams("quad", "p13-test", "abrupt")
ok("decoy: calibration", 0 < a < 2 and 0 < om < 50, f"a {a:.3f} omega {om:.3f} G0 {G0:.3f}")
ok("decoy: streams generate", torch.isfinite(sd["yp"]).all(), f"E[y^2] decoy {sd['yp'].square().mean():.3f} vs abrupt {sa['yp'].square().mean():.3f}")

# 4. learned writers: forward and one training step each
for kind in ("dirng", "dirny", "fwp", "fixm", "lam"):
    wr = L.WRITERS[kind](0)
    m = L.load_lw(0, wr)
    tb = small(L.train_batch(0, 1), 6)
    _, Ml = L.traj(m, tb, "w", train=True)
    loss = L.lw_loss(Ml, tb)
    loss.backward()
    gn = sum(p.grad.norm().item() ** 2 for p in wr.parameters() if p.grad is not None) ** 0.5
    ok(f"writer {kind}: trains", math.isfinite(loss.item()) and gn > 0, f"loss {loss.item():.4f} grad {gn:.2e} params {sum(p.numel() for p in wr.parameters())}")

# 5. conventional rules
s8 = small(L.eval_streams("quad", "b", "abrupt"))
eps = L.load_lw(0).log_eps.exp().item()
Mg = A.metagrad_traj(s8["xp"], s8["yp"], 0.1)
ok("metagrad: runs, PSD", torch.isfinite(Mg).all() and torch.linalg.eigvalsh(Mg).min() > -1e-5, f"shape {tuple(Mg.shape)}")
Mf = A.fact_traj(s8["xp"], s8["yp"], 0.05, 0.5)
ok("fact (adapted): runs, PSD", torch.isfinite(Mf).all() and torch.linalg.eigvalsh(Mf).min() > -1e-5)
e = X.gp_curve(s8, Mf, eps)
ok("fact: GP evaluation runs", torch.isfinite(e).all(), f"e(1-10) {e[..., 1:11].mean():.3f}")

# 6. conditional suppression (continuous): theta = 0 -> lambda = 0.25 constant = SuppWriter(0.25)
std = [(0.0, 1.0)] * 4
Mc, _ = L.traj(L.load_lw(0, A.CondSupp2(np.zeros(5), std)), s8, "w")
Ms_, _ = L.traj(L.load_lw(0, P.SuppWriter(0.25)), s8, "w")
ok("CondSupp2 theta=0 equals fixed suppression 0.25", (Mc - Ms_).abs().max().item() < 1e-6, f"{(Mc - Ms_).abs().max().item():.1e}")
xb, fb, hist = A.cma_es(lambda x: float(((x - np.array([1.0, -2.0, 0.5])) ** 2).sum()), np.zeros(3), 0.5, 300)
ok("cma_es minimises a quadratic", fb < 1e-3, f"f {fb:.1e} x {np.round(xb, 3)}")

# 7. ICL Transformer: leak-free tokens, trains, identical probe protocol
v = I.eval_view(s8, 3)
tok, y, qs, pos = I.build_seq(v, 4)
nl = qs.start
ok("ICL: no label leakage at the predicted position", tok[:, 0, I.D + 1].sum() == 0 and torch.equal(tok[:, 1:nl + 1, I.D], y[:, :nl]))
model = I.ICL("small")
opt = torch.optim.Adam(model.parameters(), 1e-3)
gg = torch.Generator().manual_seed(0)
tb = small(L.train_batch(0, 1), 6)
l0 = None
for _ in range(3):
    loss = I.loss_step(model, tb, gg)
    opt.zero_grad(), loss.backward(), opt.step()
    l0 = loss.item() if l0 is None else l0
ok("ICL: trains", math.isfinite(loss.item()), f"loss {l0:.3f} -> {loss.item():.3f}")
cur = I.probe_curve(model, small(s8, 4))
ok("ICL: probe curve shape [N, 18, 11]", tuple(cur.shape) == (4, 18, 11) and torch.isfinite(cur).all())

print(f"{sum(OK)} of {len(OK)} passed")
sys.exit(0 if all(OK) else 1)
