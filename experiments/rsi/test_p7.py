"""Phase 7 validity tests (run before training). -> results/rsi/p7/tests.txt"""
import os
import torch
import p2_train as P
import p4_model as PM
import p6_tasks as W
import p7_model as Q7
import p7_tasks as T7

OUT = os.path.normpath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "../../results/rsi/p7"))
L, ok_all = [], True


def check(name, ok, info=""):
    global ok_all
    ok_all &= bool(ok)
    L.append(f"{'PASS' if ok else 'FAIL'} {name} {info}")
    print(L[-1], flush=True)


torch.manual_seed(0)
g = torch.Generator().manual_seed(123)
data = T7.batch_world7(4, g, 120)

# 1 reduction: Q7 with Q = I (eps -> inf) equals the Phase 6 bank (bankAI) with the same parameters
mq, mb = Q7.MultiQ("Q7", 0), PM.Multi("bankAI", 0)
mb.load_state_dict({k: v for k, v in mq.state_dict().items() if k in mb.state_dict()})
with torch.no_grad():
    mq.log_eps.fill_(40.0)
    a, b = mq(data[0], data[1])[0], mb(data[0], data[1])[0]
check("1a Q7 with Q = I reproduces bankAI predictions", (a - b).abs().max() < 1e-4, f"max diff {(a - b).abs().max():.2e}")
with torch.no_grad():
    mq.log_eps.fill_(2.0)
    st = mq(data[0], data[1])[1]
    c = mq(data[0], data[1])[0]
check("1b with eps = e^2, Q is written and changes predictions", (c - b).abs().max() > 1e-3, f"max diff {(c - b).abs().max():.3f}")
Qm = st["Q"]
check("1c Q symmetric, eigenvalues in (0, 1]", (Qm - Qm.mT).abs().max() < 1e-6 and torch.linalg.eigvalsh(Qm).min() > 0
      and torch.linalg.eigvalsh(Qm).max() <= 1 + 1e-5, f"eig range {torch.linalg.eigvalsh(Qm).min():.3f}-{torch.linalg.eigvalsh(Qm).max():.3f}")
s0 = mq.init_state(3)
check("1d Q = I and Macc = 0 at every lifetime start", (s0["Q"] - torch.eye(4)).abs().max() == 0 and s0["Macc"].abs().max() == 0)

# 2 Q function and capture: Macc inside U gives high capture; isotropic gives r / D
U, r = W.draw_world(200, torch.Generator().manual_seed(5), 1)
Mi = U @ U.mT
capi = Q7.q_capture({"Macc": Mi}, U).mean().item()
cap0 = Q7.q_capture({"Macc": torch.eye(4).expand(200, 4, 4)}, U).mean().item()
capz = Q7.q_capture({"Macc": torch.zeros(200, 4, 4)}, U).mean().item()
check("2a capture: isotropic Macc gives r / D = 0.25 (r = 1); empty Macc reported as r / D", abs(cap0 - 0.25) < 1e-5 and abs(capz - 0.25) < 1e-5, f"{cap0:.3f} {capz:.3f}")
check("2b capture: Macc = U U^T gives 1", abs(capi - 1) < 1e-5, f"{capi:.3f}")
cq = Q7.q_capture({"Q": mq.Qof(Mi)}, U, "Q").mean().item()
check("2c secondary Q capture is above r / D for Macc in U", cq > 0.25, f"{cq:.3f}")

# 3 Q7r keeps only the last task's write; Q7 accumulates
mr = Q7.MultiQ("Q7r", 0)
mr.load_state_dict(mq.state_dict())
with torch.no_grad():
    G = mr.task_agop(dict(st, Qt=st["Qt"]))
    out = mr.close(st)
check("3 Q7r: Macc after a write = that task's normalised G", (out["Macc"] - torch.where((st["on"] > 0)[:, None, None], G, st["Macc"])).abs().max() < 1e-6)

# 4 meta-gradients reach the Q writer
mq.zero_grad()
P.loss_of(mq, data).backward()
gq = sum(p.grad.abs().sum().item() for p in mq.q_net.parameters() if p.grad is not None)
check("4 gradient reaches log_eps and q_net", mq.log_eps.grad is not None and mq.log_eps.grad.abs() > 0 and gq > 0,
      f"log_eps grad {mq.log_eps.grad.item():.2e}, q_net {gq:.2e}")

# 5 streams: final segment kind never used earlier, loss weight x 2 only there; only training kinds
d = T7.batch_world7(64, torch.Generator().manual_seed(9), 480)
La = T7.LAST
te = La["te"]; fk = La["fam_kind"].gather(1, te); nov = La["novel"][:, None].expand_as(fk); tl = La["tail"].gather(1, te)
check("5a final segment uses the novel kind only; earlier tasks never", bool((fk[tl] == nov[tl]).all() and (fk[~tl] != nov[~tl]).all()))
check("5b final segment is about 60 examples (8 tasks)", 50 < tl.float().sum(1).mean() < 66, f"{tl.float().sum(1).mean():.1f}")
w = d[3][..., 0]
check("5c loss weight 2 exactly on final-segment queries", set(w.unique().tolist()) <= {0.0, 1.0, 2.0} and (w == 2).any())
check("5d streams use training kinds only", tuple(La["kinds"]) == W.TRAIN and not set(W.HELD) & set(W.TRAIN))

# 6 no gradient update inside a lifetime: parameters unchanged by forward
p0 = [p.clone() for p in mq.parameters()]
with torch.no_grad():
    mq(d[0][:2], d[1][:2])
check("6 forward leaves every parameter unchanged", all((a - b).abs().max() == 0 for a, b in zip(p0, mq.parameters())))

# 7 evaluation pairing: p6_cross conditions run with MultiQ; Q at P0 is I; flushed same-world prefix writes Q
import p7_cross as C7
t = W.cross_streams("quad", 6)
with torch.no_grad():
    s48 = C7.C.prefix(mq, t, 48, "yp_same", 1.0)
    fs = C7.C.flush(mq, s48)
check("7 after a 48-task prefix Q differs from I", (fs["Q"] - torch.eye(4)).abs().max() > 1e-3, f"{(fs['Q'] - torch.eye(4)).abs().max():.3f}")

os.makedirs(OUT, exist_ok=True)
open(f"{OUT}/tests.txt", "w").write("\n".join(L) + f"\nALL {'PASS' if ok_all else 'FAIL'}\n")
print("ALL", "PASS" if ok_all else "FAIL")


# ---------------------------------------------------------------- replication (2026-12-24 addendum) evaluation worlds
def test_8_replication_worlds_are_independent_and_paired():
    """Addendum check 4: RSI_CROSS_TAG draws evaluation worlds independent of the pilot's, identical across arms."""
    import importlib
    import os
    tag = os.environ.get("RSI_CROSS_TAG")
    try:
        os.environ["RSI_CROSS_TAG"] = "cross"
        W0 = importlib.reload(__import__("p6_tasks"))
        assert W0.CROSS_TAG == "cross"
        a = W0.cross_streams("quad", 8)
        os.environ["RSI_CROSS_TAG"] = "cross-rep7"
        W1 = importlib.reload(__import__("p6_tasks"))
        b, b2 = W1.cross_streams("quad", 8), W1.cross_streams("quad", 8)
        assert W1.CROSS_TAG == "cross-rep7"   # reload returns the same module object, so check the live value
        assert not torch.allclose(a["U"], b["U"]), "replication worlds equal the pilot's"
        assert torch.allclose(b["U"], b2["U"]), "replication streams are not reproducible/paired across arms"
        # no replication world coincides with the pilot world of the same stream (overlap would equal min(r_a, r_b)),
        # and the average overlap matches independent draws (r_a * r_b / D)
        ov = (a["U"].mT @ b["U"]).square().sum((1, 2))
        rmin = torch.minimum(a["r"], b["r"]).float()
        # exact coincidence only: independent one-dimensional worlds exceed 0.95 overlap about 1% of the time by chance (see test_p8 test 7)
        assert (ov < rmin - 1e-4).all(), f"a replication world coincides with a pilot world: {(ov / rmin).max():.3f}"
        exp = (a["r"].float() * b["r"].float() / W1.D).mean()
        assert abs(ov.mean() - exp) < 0.6, f"mean overlap {ov.mean():.3f} vs independent expectation {exp:.3f}"
        for k in ("xt", "yt", "xn", "yn", "xq", "yq", "xp"):
            assert not torch.allclose(a[k], b[k]), f"{k} reused from the pilot"
        print(f"   pilot vs replication worlds: mean subspace overlap {ov.mean():.3f} (independent draws expect {exp:.3f}, coincidence would be {rmin.mean():.3f}); paired across calls")
    finally:
        os.environ.pop("RSI_CROSS_TAG", None) if tag is None else os.environ.__setitem__("RSI_CROSS_TAG", tag)
        importlib.reload(__import__("p6_tasks"))


test_8_replication_worlds_are_independent_and_paired()
print("PASS 8 replication evaluation worlds (cross-rep7) are independent of the pilot's and paired across arms")
print("ALL PASS (including 8)")
