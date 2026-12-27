"""Tests for p12_lw.py (learned geometry writer). Run: .venv/bin/python test_p12lw.py"""
import os
import sys

import torch

import p10_down as DN
import p10_geom as G
import p12_head as H
import p12_lw as L
import p12_s0 as S
import p12_s0e as E
import p6_refs as RF

torch.set_num_threads(1)
FAIL = []


def check(name, ok, info=""):
    print(("PASS " if ok else "FAIL ") + name, info, flush=True)
    if not ok:
        FAIL.append(name)


def small(s, n=8):
    return {k: (v[:n] if torch.is_tensor(v) and v.dim() > 0 and len(v) == len(s["xp"]) else v) for k, v in s.items()}


# 1. worlds and locks
check("confirmation worlds not registered at import", L.CONF_TAG not in H.SPLITS.values())
check("training tag differs from every split", all(L.TRAIN_TAG != t for t in H.SPLITS.values()))
try:
    if os.path.exists(f"{L.RL}/frozen.json"):
        raise AssertionError("frozen.json exists before the test")
    L.register_conf()
    check("confirmation locked before freeze", False)
except AssertionError as e:
    check("confirmation locked before freeze", "locked" in str(e), str(e)[:60])
tb = L.train_batch(0, 1)
check("training streams carry no privileged keys", not ({"Ut", "Up", "wid", "change", "seen", "k", "r", "go", "gf"} & set(tb)), sorted(tb))
tb2 = L.train_batch(0, 2)
check("training batches differ across steps", not torch.equal(tb["xp"], tb2["xp"]))
check("training batch shapes", tb["xe"].shape[1:] == (72, 10, 4) and tb["xq"].shape[1:] == (72, 16, 4), tb["xe"].shape)

# 2. the original network path is unchanged
s = small(H.streams("quad", "a", "abrupt"))
m = L.load_lw(0)
Mn, _ = L.traj(m, s, "net")
mE = E.load_net(0)
sx = small(S.streamsx("quad", "a", "abrupt"))
Me, _, _ = E.traj_e(mE, sx, "learned")
check("net mode == Stage 0-E learned trajectory (bit-identical)", torch.equal(Mn, Me))
stored = torch.load(E.fname_net("a", 0, 5), weights_only=True)["M/abrupt/quad"][:8]
check("net mode == stored Stage 0-E network geometry (stored with 40-stream batches: float noise only)", (Mn - stored).abs().max() < 1e-5,
      f"{(Mn - stored).abs().max():.2e}")

# 3. zero residual reproduces the network exactly; Gnet == task_agop
for kind in ("dir", "rw"):
    wr = L.WRITERS[kind](0, init_scale=0.0)
    m = L.load_lw(0, wr)
    Mw, _ = L.traj(m, s, "w")
    check(f"{kind}: zero residual == network", (Mw - Mn).abs().max() < 1e-4, f"{(Mw - Mn).abs().max():.2e}")
wr0 = L.WRITERS["dir"](0)
mw = L.load_lw(0, wr0)
Mu, _ = L.traj(mw, s, "w")
check("untrained dir writer differs from network (small)", 0 < (Mu - Mn).abs().max() < 0.5, f"{(Mu - Mn).abs().max():.3f}")


class Spy(L.LW):
    pass


mm = L.load_lw(0)
orig = mm.close
caught = []


def spy_close(st):
    if mm.flushing and mm.wmode == "net":
        g, msk = mm.ex_grads(st)
        gm = g * msk[..., None]
        caught.append(((G.unitF(gm.mT @ gm)) - mm.task_agop(st)).abs().max().item())
    return orig(st)


mm.close = spy_close
L.traj(mm, s, "net")
check("Gnet from per-example gradients == task_agop", max(caught) < 1e-6, f"{max(caught):.2e}")

# 4. differentiable readout and GP match the evaluation code
Ms = torch.load(E.fname_net("a", 0, 5), weights_only=True)["M/abrupt/quad"].flatten(0, 1)
A = torch.randn(64, 4, 1)
R1 = A @ A.mT
B2 = torch.randn(64, 4, 2)
R2 = B2 @ B2.mT
for nm, X in (("network", Ms), ("rank-1", R1), ("rank-2", R2)):
    d = (L.rstar_diff(X) - DN.down_G(X, 0.125, 0.5)).abs().max().item()
    check(f"rstar_diff == down_G(0.125, 0.5) on {nm} geometries", d < 2e-4, f"{d:.2e}")
sp = H.streams("bump", "a", "stationary")
Gm = DN.down_G(torch.load(E.fname_net("a", 0, 5), weights_only=True)["M/stationary/bump"][:, 5], 0.125, 0.5)
e1 = RF.probe_err(sp["xn"][:, 5], sp["yn"][:, 5], sp["xq"][:, 5], sp["yq"][:, 5], Gm)
e2 = L.gp_err_diff(sp["xn"][:, 5], sp["yn"][:, 5], sp["xq"][:, 5], sp["yq"][:, 5], Gm)
check("gp_err_diff == RF.probe_err", (e1 - e2).abs().max() < 1e-4, f"{(e1 - e2).abs().max():.2e}")
Xg = (B2 @ B2.mT)[:8].double().requires_grad_(True)
check("SqrtPSD gradient (gradcheck, rank-2)", torch.autograd.gradcheck(lambda X: L.SqrtPSD.apply(X + 0.3 * torch.eye(4, dtype=X.dtype)), (Xg,)))
Xr = (A @ A.mT)[:8].requires_grad_(True)
L.rstar_diff(Xr).sum().backward()
check("rstar_diff gradient finite at rank-1 (repeated zero eigenvalues)", torch.isfinite(Xr.grad).all().item())

# 5. gradients from future-task loss reach the writer; causality; network frozen
tbs = small(tb, 14)
for kind in ("dir", "rw"):
    wr = L.WRITERS[kind](0)
    m = L.load_lw(0, wr)
    check(f"{kind}: every network parameter frozen", all(not p.requires_grad for n, p in m.named_parameters() if not n.startswith("writer.")))
    _, Ml = L.traj(m, tbs, "w", train=True)
    Gw = m.Gwl
    loss = L.lw_loss(Ml, tbs)
    loss.backward(retain_graph=True)
    gn = sum(p.grad.norm() ** 2 for p in wr.parameters()).sqrt().item()
    check(f"{kind}: future-task loss gradient reaches the writer", gn > 0 and all(torch.isfinite(p.grad).all() for p in wr.parameters()),
          f"{gn:.2e}")
    k = 30
    Mk = Ml[k]
    gk = torch.autograd.grad(Mk.sum(), Gw, allow_unused=True, retain_graph=True)
    later = all(g is None or g.abs().max() == 0 for g in gk[k + 1:])
    earlier = gk[k] is not None and gk[k].abs().max() > 0 and gk[k - 5] is not None and gk[k - 5].abs().max() > 0
    check(f"{kind}: geometry after task {k} depends on writes <= {k} only (causal)", later and earlier)
    sd0 = {n: v.clone() for n, v in m.state_dict().items() if not n.startswith("writer.")}
    opt = torch.optim.Adam(wr.parameters(), lr=1e-2)
    opt.step()
    check(f"{kind}: optimiser step leaves the network unchanged", all(torch.equal(v, sd0[n]) for n, v in m.state_dict().items()
                                                                       if not n.startswith("writer.")))
    m.train_w = False
    try:
        L.traj(m, s, "w")
        check(f"{kind}: writer runs with Poison stream info", True)
    except S.LeakError:
        check(f"{kind}: writer runs with Poison stream info", False)

# 6. equivariance and the reweighting constraint
torch.manual_seed(0)
Bt, n = 16, 5
x, y, g = torch.randn(Bt, n, 4), torch.randn(Bt, n), torch.randn(Bt, n, 4)
Mc = torch.randn(Bt, 4, 2)
Mc = G.unitF(Mc @ Mc.mT)
Gn = G.unitF(g.mT @ g)
R, _ = torch.linalg.qr(torch.randn(4, 4))
for kind in ("dir", "rw"):
    wr = L.WRITERS[kind](0, init_scale=1.0).double()
    dd = lambda t: t.double()
    W1 = wr(dd(x), dd(y), dd(g), dd(Mc), dd(Gn))
    W2 = wr(dd(x @ R), dd(y), dd(g @ R), dd(R.mT @ Mc @ R), dd(R.mT @ Gn @ R))
    err = (W2 - R.double().mT @ W1 @ R.double()).abs().max().item()
    check(f"{kind}: rotation equivariant", err < 1e-6, f"{err:.1e}")
wr = L.WRITERS["rw"](0, init_scale=1.0)
W1 = wr(x, y, g, Mc, Gn)
check("rw: write commutes with the network's write (same eigen-directions)", (W1 @ Gn - Gn @ W1).abs().max() < 1e-5,
      f"{(W1 @ Gn - Gn @ W1).abs().max():.1e}")
wr = L.WRITERS["dir"](0, init_scale=1.0)
W1 = wr(x, y, g, Mc, Gn)
check("dir: write can change directions", (W1 @ Gn - Gn @ W1).abs().max() > 1e-2)

# 7. review additions: directional ablation, checkpoint hash verification, recovery fields
wr = L.WRITERS["dir"](0, init_scale=1.0)
ab = L.DiagAblate(wr)
W1 = ab(x, y, g, Mc, Gn)
check("ablation: write commutes with the original write", (W1 @ Gn - Gn @ W1).abs().max() < 1e-5, f"{(W1 @ Gn - Gn @ W1).abs().max():.1e}")
_, U = torch.linalg.eigh(Gn)
Wf = wr(x, y, g, Mc, Gn)
dg = torch.diagonal(U.mT @ Wf @ U, dim1=-2, dim2=-1)
check("ablation: keeps the diagonal in the original eigenbasis (renormalised)",
      (torch.diagonal(U.mT @ W1 @ U, dim1=-2, dim2=-1) - G.unitF(torch.diag_embed(dg)).diagonal(dim1=-2, dim2=-1)).abs().max() < 1e-5)
ab0 = L.DiagAblate(L.WRITERS["dir"](0, init_scale=0.0))
check("ablation of a zero-residual writer == network write", (ab0(x, y, g, Mc, Gn) - Gn).abs().max() < 1e-5)
import json, tempfile
old = L.RL
with tempfile.TemporaryDirectory() as tmp:
    L.RL = tmp + "/lw"
    os.makedirs(L.tdir(0, "dir"))
    torch.save(L.WRITERS["dir"](0).state_dict(), f"{L.tdir(0, 'dir')}/step_000250.pt")
    torch.save(L.WRITERS["dir"](0).state_dict(), f"{L.tdir(0, 'dir')}/step_000500.pt")
    pth = f"{L.tdir(0, 'dir')}/step_000250.pt"
    json.dump({"selected": {"0": {"dir": 250, "rw": 0}}, "sha256": {"train/dir_0/step_000250.pt": L.sha(pth)}}, open(f"{L.RL}/frozen.json", "w"))
    try:
        L.load_writer(0, "dir", 250, verify=True)
        check("hash verification accepts the frozen checkpoint", True)
    except L.HashMismatch as e:
        check("hash verification accepts the frozen checkpoint", False, str(e))
    try:
        L.load_writer(0, "dir", 500, verify=True)
        check("hash verification rejects a non-frozen step", False)
    except L.HashMismatch:
        check("hash verification rejects a non-frozen step", True)
    sd_ = torch.load(pth, weights_only=True)
    sd_["mlp.0.bias"] += 1e-3
    torch.save(sd_, pth)
    try:
        L.load_writer(0, "dir", 250, verify=True)
        check("hash verification rejects a modified checkpoint", False)
    except L.HashMismatch:
        check("hash verification rejects a modified checkpoint", True)
L.RL = old
check("real confirmation lock untouched", not os.path.exists(f"{L.RL}/frozen.json"))
sa = H.streams("quad", "a", "abrupt")
ch = sa["change"]
ok = True
for i in range(0, 40, 7):
    for p in S.PROBES:
        last = max([t for t in range(p + 1) if ch[i, t]] or [0])
        ok &= int(sa["k"][i, p]) == p - last
check("since (k at the probe) == tasks since the latest change", bool(ok))

# 8. ratio bootstrap (review item 4): unmasked == registered estimator; masked point == probe-weighted mean; dedup of arms
import p12_lw_analyse as AN
import p12_s0_report as SR
gg = torch.Generator().manual_seed(1)
sch = {(e, c): torch.arange(10).repeat_interleave(4) for e in ("x", "y") for c in ("p", "q")}
va = {k: torch.randn(40, 18, generator=gg) for k in sch}
vb = {k: torch.randn(40, 18, generator=gg) for k in sch}
SC = lambda v, m: ({k: (v[k] * m[k]).sum(1) for k in v}, {k: m[k].sum(1).float() for k in v})
full = {k: torch.ones(40, 18, dtype=torch.bool) for k in sch}
(sa, ca), (sb, cb) = SC(va, full), SC(vb, full)
r = AN.boot_ratio([(1, sa, ca), (-1, sb, cb)], sch)
pts, bs = SR.boot([{k: (va[k] - vb[k]).mean(1) for k in sch}], sch)
check("ratio bootstrap without a mask == registered estimator (point and CI)",
      abs(r[0] - pts[0]) < 1e-6 and abs(r[1] - SR.ci(bs[0])[0]) < 1e-6 and abs(r[2] - SR.ci(bs[0])[1]) < 1e-6)
msk = {k: torch.rand(40, 18, generator=gg) < 0.2 for k in sch}
(sa, ca), (sb, cb) = SC(va, msk), SC(vb, msk)
r = AN.boot_ratio([(1, sa, ca), (-1, sb, cb)], sch)
pw = torch.stack([(va[k] - vb[k])[msk[k]].mean() for k in sch]).mean().item()
check("ratio bootstrap with a mask: point == probe-weighted mean", abs(r[0] - pw) < 1e-6)
arms = AN.arms_for({"0": {"dir": 0, "rw": 0}}, 0, "b")
check("step-0 selection gives no duplicate arms", len(arms) == len(set(arms)) and arms.count("dir@0") == 1, arms)

print("\nALL PASS" if not FAIL else f"\nFAILED: {FAIL}")
sys.exit(1 if FAIL else 0)
