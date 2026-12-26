"""Engineering checks for p12_head (scratch worlds only; no development-set result is read). Run: .venv/bin/python test_p12.py"""
import torch

import p11_drift as DR
import p12_head as H

torch.set_num_threads(1)
ok = True


def check(name, cond, extra=""):
    global ok
    ok &= bool(cond)
    print("PASS" if cond else "FAIL", name, extra, flush=True)


# 1-2: 'learned' reproduces Phase 11's Q7-drift trajectory exactly; 'floor:0' reproduces the rate transplant Q7-drift:rate
s = DR.drift_streams("quad", 20, "p12-unit", "abrupt", n_sched=2)
s.update(k=torch.zeros(20, DR.P11 + 1, dtype=torch.long), seen=torch.zeros(20, DR.P11 + 1, dtype=torch.bool),
         wid=torch.zeros(20, DR.P11 + 1, dtype=torch.long))
ref = DR.net_traj(DR.build_arm("Q7-drift", 0), s)
m = H.load_net(0)
M, rec = H.traj(m, s, "learned")
check("learned == Phase 11 Q7-drift (Macc at probes)", torch.equal(M, ref["M"]), f"max diff {(M - ref['M']).abs().max():.2e}")
check("learned eta == Phase 11 recorded eta", torch.allclose(rec[..., 6], ref["eta"]), f"max diff {(rec[..., 6] - ref['eta']).abs().max():.2e}")
check("recorded r == Phase 11 r", torch.allclose(rec[..., 5], ref["r"]))
ref2 = DR.net_traj(DR.build_arm("Q7-drift:rate", 0), s)
M2, _ = H.traj(m, s, "floor:0")
check("floor:0 == Phase 11 rate transplant (up to the first-write eta, 0.99987 vs 0.9999)", torch.allclose(M2, ref2["M"], atol=1e-4), f"max diff {(M2 - ref2['M']).abs().max():.2e}")

# 3: worlds bookkeeping on scratch streams
for env in H.ENVS12:
    t = H.streams1("quad", 8, "p12-unit", env, 0)
    k, ch, wid, seen = t["k"], t["change"], t["wid"], t["seen"]
    good = bool(((k == 0) == (ch | (torch.arange(DR.P11 + 1) == 0))).all()) if env not in ("stationary", "gradual") else not ch.any()
    if env in ("svs", "svs-rec"):
        nch = ch.sum(1)
        good &= bool((nch >= 4).all())
    if env in ("recurring", "svs-rec", "rec3"):
        good &= bool(wid.max() <= 2) and bool(seen.any())
    if env in ("abrupt", "svs"):
        good &= not bool(seen.any())
    check(f"worlds bookkeeping {env}", good, f"changes/stream {ch.sum(1).float().mean():.1f}")

# 4: orecall equals oreset when no world recurs (abrupt), and differs when worlds recur
t = H.streams1("quad", 8, "p12-unit", "abrupt", 0)
Ma, _ = H.traj(m, t, "oreset:0.2:1.0")
Mb, _ = H.traj(m, t, "orecall:0.2:1.0")
check("orecall == oreset without returns", torch.equal(Ma, Mb))
t = H.streams1("quad", 8, "p12-unit", "recurring", 0)
Ma, _ = H.traj(m, t, "oreset:0.2:0.3")
Mb, _ = H.traj(m, t, "orecall:0.2:0.3")
check("orecall != oreset with returns", not torch.equal(Ma, Mb))

# 5: causality of the controller input: the eta at task j does not change when tasks after j change
t = H.streams1("quad", 6, "p12-unit", "abrupt", 0)
zs = {sg: (torch.zeros(80), torch.ones(80)) for sg in H.SIGS}
_, r1 = H.traj(m, t, "reset:geo:0.2:1.0:0.5", zs)
t2 = dict(t)
t2["xp"], t2["yp"] = t["xp"].clone(), t["yp"].clone()
t2["xp"][:, 40:], t2["yp"][:, 40:] = torch.randn_like(t["xp"][:, 40:]), torch.randn_like(t["yp"][:, 40:])
_, r2 = H.traj(m, t2, "reset:geo:0.2:1.0:0.5", zs)
check("causal: eta before task 40 unaffected by later tasks", torch.equal(r1[:, :40], r2[:, :40]) and not torch.equal(r1[:, 40:], r2[:, 40:]))
zs = {sg: (torch.zeros(80), torch.ones(80)) for sg in H.ALLSIGS}
_, r3 = H.traj(m, t, "nassar:0.125:1.0:0.1", zs)
_, r4 = H.traj(m, t2, "nassar:0.125:1.0:0.1", zs)
check("nassar runs, eta in (0, 1], causal", bool(((r3[..., 0] > 0) & (r3[..., 0] <= 1)).all()) and torch.equal(r3[:, :40], r4[:, :40]))
# 6: analysis helpers (review points 4-5)
import p12_analyse as A
same = torch.full((7,), 0.3)
check("AUC = 0.5 exactly when positive and negative scores are identical", A.auc(same[:3], same) == 0.5, f"{A.auc(same[:3], same)}")
check("AUC = 1 for perfect separation, 0 for reversed", A.auc(torch.tensor([2., 3.]), torch.tensor([0., 1.])) == 1.0
      and A.auc(torch.tensor([0., 1.]), torch.tensor([2., 3.])) == 0.0)
check("AUC with partial ties = 0.875", abs(A.auc(torch.tensor([1., 2.]), torch.tensor([1., 0.])) - 0.875) < 1e-12)
ch = torch.zeros(1, 20, dtype=torch.bool); ch[0, 10] = ch[0, 11] = True
det = torch.zeros(1, 20, dtype=torch.bool); det[0, 11] = True
check("latency: a detection at 11 is not credited to the change at 10 when another change starts at 11",
      A.detected(det, ch, 3) == 0.5 and A.detected(det, ch, 0) == 0.5)
det2 = torch.zeros(1, 20, dtype=torch.bool); det2[0, 10] = True
check("latency: a detection at 10 credits only the change at 10", A.detected(det2, ch, 3) == 0.5)
ch3 = torch.zeros(1, 20, dtype=torch.bool); ch3[0, 5] = True
det3 = torch.zeros(1, 20, dtype=torch.bool); det3[0, 7] = True
check("latency: windows 0/1/3 for a detection 2 tasks after an isolated change", [A.detected(det3, ch3, w) for w in (0, 1, 3)] == [0.0, 0.0, 1.0])
print("ALL PASS" if ok else "SOME FAILED")
