"""Engineering and leakage checks for p12_s0 (Phase 12 Stage 0), on scratch worlds only ('p12-unit'; never a and b and c0).
Run: .venv/bin/python test_p12s0.py"""
import copy

import torch

import p11_drift as DR
import p12_head as H
import p12_head2 as H2
import p12_s0 as S
import p6_tasks as W

torch.set_num_threads(1)
ok = True


def check(name, cond, extra=""):
    global ok
    ok &= bool(cond)
    print("PASS" if cond else "FAIL", name, extra, flush=True)


m0, mh, m2 = S.load_net(0), H.load_net(0), H2.load_net(0)
zs = H.zstats_for(0)

# ---- streams: the extended 0-B streams reproduce p12_head.streams1 exactly; true gradients match finite differences
for env in ("recurring", "abrupt"):
    a = H.streams1("quad", 6, "p12-unit", env, 0)
    b = S.streams1x("quad", 6, "p12-unit", env, 0)
    check(f"streams1x == streams1 ({env})", all(torch.equal(a[k], b[k]) for k in a))
    check(f"streams1x first 5 examples are the original ones ({env})", torch.equal(b["xm"][:, :, :5], a["xp"]) and torch.equal(b["ym"][:, :, :5], a["yp"]))
kk = W.TRAIN[0]
g = torch.Generator().manual_seed(1)
U, r = W.draw_world(3, g)
Sf = W.draw_family(kk, 3, g)
aa, ww = W.draw_tasks(kk, Sf, 3, 1, g)
x = torch.randn(3, 1, 4, W.D, generator=g, dtype=torch.float32)
gr = S.true_grad(kk, Sf, aa, ww, x, U, r)
h = 1e-3
fd = torch.zeros_like(x)
for d in range(W.D):
    e = torch.zeros_like(x)
    e[..., d] = h
    fd[..., d] = (W.values(kk, Sf, aa, ww, x + e, U, r) - W.values(kk, Sf, aa, ww, x - e, U, r)) / (2 * h)
check("true_grad matches central differences", torch.allclose(gr, fd, atol=2e-2, rtol=2e-2), f"max |diff| {(gr - fd).abs().max():.2e}")
Sf = W.draw_family("tree", 3, g)
aa, ww = W.draw_tasks("tree", Sf, 3, 1, g)
gt = S.true_grad("tree", Sf, aa, ww, x, U, r, torch.Generator().manual_seed(2))
gt2 = S.true_grad("tree", Sf, aa, ww, x, U, r, torch.Generator().manual_seed(3))
Pm = W.proj(U)
inside = (W.project(gt, Pm) - gt).abs().max()
rel = (gt - gt2).norm() / gt.norm().clamp(min=1e-9)
check("tree: smoothed gradient lies in the true subspace and is stable across Monte Carlo draws", inside < 1e-5 and rel < 0.35,
      f"outside {inside:.1e}, relative MC difference {rel:.2f}, |g| {gt.norm():.2f}")

# ---- the fast path reproduces the original controllers exactly
t = H.streams1("quad", 8, "p12-unit", "recurring", 0)
for ctl in ("learned", "const:0.3", "floor:0.3", "nassar:0.125:0.3:0.2"):
    Ma, _ = H.traj(mh, t, ctl)
    Mb, _, _ = S.traj0(m0, t, ctl)
    check(f"fast path == p12_head ({ctl})", torch.allclose(Ma, Mb, atol=1e-6), f"max {(Ma - Mb).abs().max():.1e}")

# ---- the fully privileged memory controller equals p12_head2's oracle retrieval after the first returning task
for cr in ("0", "0.1"):
    Ma, _ = H.traj(m2, t, f"lrecall2:a:{cr}")
    Mb, _, _ = S.traj0(m0, t, f"mem:o:o:o:{cr}:-:-:-")
    check(f"mem:o:o:o:{cr} == lrecall2:a:{cr}", torch.allclose(Ma, Mb, atol=1e-6), f"max {(Ma - Mb).abs().max():.1e}")
Ma, _, _ = S.traj0(m0, t, "learned")
Mb, _, _ = S.traj0(m0, H.streams1("quad", 8, "p12-unit", "abrupt", 0), "mem:o:o:o:0:-:-:-")
Mc, _, _ = S.traj0(m0, H.streams1("quad", 8, "p12-unit", "abrupt", 0), "learned")
check("privileged memory == learned when no world returns (abrupt)", torch.allclose(Mb, Mc, atol=1e-6))

# ---- leakage: every causal specification is classified causal, receives Poison and never touches it
causal = sum(S.GRID_A.values(), []) + [f"mem:c:c:{i}:0:evid:2.0:1.0" for i in "nrm"]
check("every 0-A grid / ablation spec is causal", all(S.is_causal(c) for c in causal))
priv = [f"mem:{A}:{T_}:{I}:0:evid:2.0:1.0" for A in "oc" for T_ in "oc" for I in "oe" if "o" in (A, T_, I)] + ["omean:rec", "lrecall2:i:0"]
check("every hybrid with an oracle component is privileged", not any(S.is_causal(c) for c in priv))
try:
    S.Poison()["wid"]
    check("Poison raises on access", False)
except S.LeakError:
    check("Poison raises on access", True)
try:
    "wid" in S.Poison()
    check("Poison raises on membership test", False)
except S.LeakError:
    check("Poison raises on membership test", True)
for ctl in ("mem:o:o:o:0:-:-:-", "mem:c:o:e:0:evid:2.0:-", "mem:c:c:o:0:evid:2.0:1.0", "omean:rec"):
    try:
        S.traj0(m0, t, ctl, zs, info=S.Poison())
        check(f"privileged controller fails without information ({ctl})", False)
    except S.LeakError:
        check(f"privileged controller fails without information ({ctl})", True)
for env in ("recurring", "rec3"):
    tt = H.streams1("quad", 8, "p12-unit", env, 1)
    for ctl in ("mem:c:c:e:0:evid:1.0:0.5", "mem:c:c:e:0.1:geo:2.0:0.0", "mem:c:d:n:0:evid:1.0:-", "mem:c:d:r:0:geo:1.0:-",
                "mem:c:d:m:0:evid:1.0:-", "mem:c:c:n:0:evid:1.0:0.5", "mem:c:c:m:0:evid:1.0:0.5"):
        Ma, ra, _ = S.traj0(m0, tt, ctl, zs, gen_seed=5)                          # Poison by default (raises on any use)
        # the same run with scrambled privileged information: identical
        bad = dict(k=tt["k"].flip(1), change=~tt["change"], seen=~tt["seen"], wid=(tt["wid"] + 1) % 3)
        Mb, rb, _ = S.traj0(m0, tt, ctl, zs, gen_seed=5, info=bad)
        same = torch.equal(Ma, Mb) and torch.equal(ra.nan_to_num(-7), rb.nan_to_num(-7))
        # future invariance: replace every observation from task j0 on (and the future worlds) -> nothing before j0 changes
        j0 = 40
        tf = copy.copy(tt)
        tf["xp"], tf["yp"] = tt["xp"].clone(), tt["yp"].clone()
        tf["xp"][:, j0:] = torch.randn_like(tf["xp"][:, j0:])
        tf["yp"][:, j0:] = torch.randn_like(tf["yp"][:, j0:])
        Mf, rf, _ = S.traj0(m0, tf, ctl, zs, gen_seed=5)
        pidx = [i for i, p in enumerate(H.PROBES) if p <= j0]
        fut = torch.equal(Ma[:, pidx], Mf[:, pidx]) and torch.equal(ra[:, :j0].nan_to_num(-7), rf[:, :j0].nan_to_num(-7))
        check(f"causal {ctl} [{env}]: no privileged information, no future observations", same and fut,
              f"retrievals {int(ra[..., 0].sum())}, allocations {int(ra[..., 1].sum())}")

# ---- memory mechanics
tt = H.streams1("quad", 8, "p12-unit", "recurring", 2)
Ma, ra, _ = S.traj0(m0, tt, "mem:c:c:e:0:evid:1.0:0.0", zs)
check("causal memory uses at most K slots", int(ra[..., 3].max()) < S.K)
Mo, ro, _ = S.traj0(m0, tt, "mem:o:c:e:0:evid:-:0.0", zs)
check("oracle allocation: slot == true world", torch.equal(ro[..., 3].long(), tt["wid"][:, :H.P11]))
ret = ro[..., 0] > 0
check("CR = 0: a retrieving close keeps the retrieved geometry (eta = 0)", bool((ro[..., 6][ret] == 0).all()) if ret.any() else True,
      f"{int(ret.sum())} retrievals")

# ---- oracle-mean accumulation: the network geometry at a probe is the mean of that world's writes
tx = S.streams1x("quad", 6, "p12-unit", "recurring", 0)
Mo, _, wr = S.traj0(m0, S.with_examples(tx, 5), "omean:rec")
Mm = S.oracle_mean(tx, wr)
ke = S.k_eff(tx)
check("omean geometry == oracle_mean of its own writes (probes with writes)", torch.allclose(Mo[ke > 0], Mm[ke > 0], atol=1e-5))
Mn, _, wn = S.traj0(m0, S.with_examples(tx, 10), "omean:nonrec")
check("10-example writes differ from 5-example writes", not torch.allclose(wr, wn))
iw = S.ideal_writes(tx, n_gp=(5,), conv=dict(eps=0.3, s=1.0))
nrm = {k: v.flatten(-2).norm(dim=-1) for k, v in iw.items()}
check("ideal writes have unit Frobenius norm (or are exactly zero: true gradient zero at every observed input)",
      all((((n - 1).abs() < 1e-4) | (n == 0)).all() for n in nrm.values()), f"zero writes: {int(sum((n == 0).sum() for n in nrm.values()))}")
Pt = tx["Ut"][:, :H.P11] @ tx["Ut"][:, :H.P11].mT
c64, c5 = S.capture(iw["T64"], Pt).mean(), S.capture(iw["GP5:nr"], Pt).mean()
check("true-gradient writes lie in the true subspace (capture ~ 1)", c64 > 0.999, f"T64 {c64:.4f}, GP5 {c5:.3f}")

# ---- volatility streams
tv = S.streams1v("quad", 4, "p12-unit", "vol-h2-fresh", 0)
check("volatility stream shapes (144 tasks, 36 probes)", tv["xp"].shape[1] == 144 and tv["xn"].shape[1] == 36)
nch = tv["change"].sum(1).float()
tr = S.streams1v("quad", 4, "p12-unit", "vol-h8-rec", 0)
check("hazard 1/2 has more changes than 1/8", nch.mean() > tr["change"].sum(1).float().mean(), f"{nch.mean():.1f} vs {tr['change'].sum(1).float().mean():.1f}")
check("rec variant alternates between two worlds", int(tr["wid"].max()) == 1)
Mv, rv, _ = S.traj0(m0, tv, "learned")
check("144-task trajectory runs", Mv.shape[1] == 36 and rv.shape[1] == 144)

print("ALL PASS" if ok else "SOME FAILED")
