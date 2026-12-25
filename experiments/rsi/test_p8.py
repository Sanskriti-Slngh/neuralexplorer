"""Phase 8 Option A validity tests (evaluation harness only). Model outputs are checked on the ALREADY-SEEN cross-rep7 worlds;
the new cross-rep8 worlds are only generated (test 7), never evaluated here.
Usage: RSI_OUT=<p4 dir> .venv/bin/python test_p8.py
"""
import importlib
import os
import time

import torch

os.environ["RSI_CROSS_TAG"] = "cross-rep7"
import p6_cross as C
import p6_tasks as W
import p7_model as Q7
import p8_eval as E8

assert W.CROSS_TAG == "cross-rep7"
R7 = os.path.normpath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "../../results/rsi/p7"))
ok = lambda name, cond, info="": (print(("PASS " if cond else "FAIL ") + name, info, flush=True), cond)[1]
allok = True
torch.set_num_threads(1)

m = Q7.build("p7-Q7-1").eval()
m.load_state_dict(torch.load(f"{R7}/rep/Q7_1/step_005000.pt", weights_only=True))
before = {k: v.clone() for k, v in m.state_dict().items()}
t0 = time.time()
res = E8.evaluate(m, 300, ["quad"])
dt = time.time() - t0
old = torch.load(f"{R7}/rep/cross/Q7_1.pt", weights_only=False)
diag = torch.load(f"{R7}/diag_start/Q7_1.pt", weights_only=False)

# 1 normal condition = the stored Phase 7 replication evaluation
d = 0.0
for ann in ("announced", "unannounced"):
    for h in ("P0", "same48", "diff48"):
        for n in (0, 4, 12):
            d = max(d, (res[f"p8:quad/{ann}/normal/{h}/n{n}"] - old[f"cross:quad/{ann}/{h}/n{n}"]).abs().max().item())
    for h in ("fsame48", "fdiff48", "swapQ"):
        d = max(d, (res[f"p8:quad/{ann}/normal/{h}/n0"] - old[f"cross:quad/{ann}/{h}/n0"]).abs().max().item())
allok &= ok("1 normal condition reproduces the stored Phase 7 evaluation (30 result tensors)", d < 1e-5, f"max diff {d:.1e}")

# 2 entry condition at n_t = 0 = the stored diagnostic "Qonly"
d = (res["p8:quad/announced/entry/same48/n0"] - diag["diag:quad/Qonly"]).abs().max().item()
allok &= ok("2 entry condition at n_t = 0 reproduces the stored Q-only diagnostic", d < 1e-5, f"max diff {d:.1e}")

# 3 no history: off = entry = normal at n_t = 0 (nothing to reset before the first task)
d = max((res["p8:quad/announced/off/P0/n0"] - res["p8:quad/announced/normal/P0/n0"]).abs().max().item(),
        (res["p8:quad/announced/entry/P0/n0"] - res["p8:quad/announced/normal/P0/n0"]).abs().max().item())
allok &= ok("3 with no history the three conditions agree at n_t = 0", d < 1e-6, f"max diff {d:.1e}")
d = max((res[f"p8:quad/announced/entry/P0/n{n}"] - res[f"p8:quad/announced/normal/P0/n{n}"]).abs().max().item() for n in (4, 12))
allok &= ok("3b entry = normal with no history at n_t = 4, 12 (the bank is active after entry)", d < 1e-6, f"max diff {d:.1e}")

# 4 the per-task flush harness without the reset reproduces the standard pipeline
with torch.no_grad():
    full = W.cross_streams("bump", 12)
    a, b = {}, {}
    C.targets(m, C.prefix(m, full, 48, "yp_same", 1.0), full, 1.0, a, "x")
    E8.targets_off(m, E8.prefix_off(m, full, 48, "yp_same", 1.0, reset=False), full, 1.0, b, "x", reset=False)
    d = max((a[k][0] - b[k][0]).abs().max().item() for k in a)
    allok &= ok("4 flush-per-task harness with the reset switched off = standard pipeline", d < 1e-4, f"max diff {d:.1e}")

    # 5 in the off condition the bank holds its initial values at every task start; Q is still written
    st = E8.prefix_off(m, full, 48, "yp_same", 1.0)
    fl = E8.reset_bank(m, C.flush(m, st))
    init = m.init_state(12)
    d = max((fl[k] - init[k]).abs().max().item() for k in E8.BANK)
    qd = (fl["Q"] - torch.eye(Q7.D)).abs().max().item()
    cap = Q7.q_capture(fl, full["U"]).mean().item()
    allok &= ok("5 off: bank entries equal their initial values at task start; Q written without the bank", d == 0 and qd > 1e-3,
                f"bank diff {d:.1e}, |Q - I| {qd:.3f}, Macc capture {cap:.3f}, N {fl['N'].mean().item():.0f}")
    # 5b carried entries after a normal history differ from initial (the reset does something)
    fs = C.flush(m, C.prefix(m, full, 48, "yp_same", 1.0))
    d = max((fs[k] - init[k]).abs().max().item() for k in ("mu", "Sig", "n"))
    allok &= ok("5b after a normal history the bank differs from its initial values", d > 1e-3, f"max diff {d:.3f}")

# 6 no parameter changed
d = max((before[k] - v).abs().max().item() for k, v in m.state_dict().items())
allok &= ok("6 evaluation leaves every parameter unchanged", d == 0.0)

# 7 the Phase 8 worlds are independent of all three earlier sets and reproducible (worlds only; no model is evaluated on them here).
# Independent random subspaces overlap by r_a r_b / D on average; a one-dimensional pair exceeds 0.95 about 1% of the time by chance,
# so the check is statistical (mean overlap at the independent expectation, far from identity) plus "no stream is the same world".
Us = {}
for tag in ("cross", "cross-rep7", "cross-rep7b", "cross-rep8"):
    os.environ["RSI_CROSS_TAG"] = tag
    Wt = importlib.reload(W)
    Us[tag] = Wt.cross_streams("quad", 300)
    if tag == "cross-rep8":
        again = Wt.cross_streams("quad", 300)
new = Us["cross-rep8"]
good = torch.equal(new["U"], again["U"]) and torch.equal(new["xn"], again["xn"])
info = []
for tag in ("cross", "cross-rep7", "cross-rep7b"):
    o = Us[tag]
    ov = (o["U"].mT @ new["U"]).square().sum((1, 2))
    rmin = torch.minimum(o["r"], new["r"]).float()
    exp = (o["r"].float() * new["r"].float() / W.D).mean()
    good &= bool((ov < rmin - 1e-4).all()) and abs(ov.mean() - exp) < 0.08 and (rmin.mean() - ov.mean()) > 0.4
    good &= not torch.allclose(o["xn"], new["xn"]) and not torch.allclose(o["xp"], new["xp"]) and not torch.allclose(o["xt"], new["xt"])
    info.append(f"{tag}: mean overlap {ov.mean():.3f} (independent draws {exp:.3f}, same worlds {rmin.mean():.3f}), max {(ov / rmin).max():.4f}")
os.environ["RSI_CROSS_TAG"] = "cross-rep7"
importlib.reload(W)
allok &= ok("7 cross-rep8 worlds are reproducible and independent of the three earlier sets", good, "; ".join(info))

print(f"(one class, N = 300, both announcement settings: {dt:.0f} s)")
print("ALL PASS" if allok else "SOME FAILED")
