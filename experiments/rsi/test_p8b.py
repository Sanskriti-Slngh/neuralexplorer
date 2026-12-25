"""Phase 8b harness validity tests. Model outputs checked on the ALREADY-SEEN cross-rep8 worlds and on development variable streams
(tag var-dev); the evaluation worlds cross-rep9 / var9 are only generated here, never evaluated.
Usage: RSI_OUT=<p4 dir> .venv/bin/python test_p8b.py
"""
import importlib
import os
import time

import torch

os.environ["RSI_CROSS_TAG"] = "cross-rep8"
import p6_cross as C
import p6_tasks as W
import p7_model as Q7
import p8b_eval as E
import p8b_tasks as V

assert W.CROSS_TAG == "cross-rep8"
R7 = os.path.normpath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "../../results/rsi/p7"))
R8 = os.path.normpath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "../../results/rsi/p8"))
ok = lambda name, cond, info="": (print(("PASS " if cond else "FAIL ") + name, info, flush=True), cond)[1]
allok = True
torch.set_num_threads(1)
m = Q7.build("p7-Q7-1").eval()
m.load_state_dict(torch.load(f"{R7}/rep/Q7_1/step_005000.pt", weights_only=True))
before = {k: v.clone() for k, v in m.state_dict().items()}

t0 = time.time()
res = E.evaluate_main(m, 300, ["quad"])
dt = time.time() - t0
old = torch.load(f"{R8}/eval/Q7_1.pt", weights_only=False)
# 1 normal / entry / off reproduce the stored Phase 8 evaluation exactly
d, n = 0.0, 0
for k, v in old.items():
    if isinstance(k, str) and k.startswith("p8:quad/") and k in res:
        d = max(d, (res[k] - v).abs().max().item()); n += 1
for k in ("normal", "off"):
    for x in ("same", "diff"):
        kk = f"qcap:quad/announced/{k}/{x}"
        d = max(d, (res[kk] - old[kk]).abs().max().item()); n += 1
allok &= ok("1 the schedule harness reproduces the stored Phase 8 normal / entry / off results", d < 1e-5 and n == 76, f"{n} of 76 tensors (2 announcement settings x 3 conditions x 12, plus 4 capture), max diff {d:.1e}")
# 2 marked: unannounced = normal (no visible marks); with no history = normal at n_t = 0; after entry = entry's within-family path
d2 = max((res[f"p8:quad/unannounced/marked/{h}/n{k}"] - res[f"p8:quad/unannounced/normal/{h}/n{k}"]).abs().max().item()
         for h in ("P0", "same48", "diff48") for k in (0, 4, 12))
allok &= ok("2a marked = normal when unannounced (no marks are visible)", d2 < 1e-6, f"max diff {d2:.1e}")
d3 = max((res[f"p8:quad/announced/marked/P0/n{k}"] - res[f"p8:quad/announced/entry/P0/n{k}"]).abs().max().item() for k in (0, 4, 12))
allok &= ok("2b marked = entry with no history (the only mark is the entry)", d3 < 1e-6, f"max diff {d3:.1e}")
d4 = (res["p8:quad/announced/marked/same48/n0"] - res["p8:quad/announced/entry/same48/n0"]).abs().max().item()
allok &= ok("2c marked differs from entry after a history (resets at the 11 earlier family starts change the state)", d4 > 1e-4, f"max diff {d4:.3f}")

with torch.no_grad():
    # 3 resets happen exactly where scheduled: after a marked history the bank equals init; inside a family it does not
    full = V.cross_streams_var("bump", 24, tag="var-dev")
    full["marks"] = full["marks"]
    R = full["R_genuine"]
    st = E.history(m, full, "yp_same", 1.0, R)
    init = m.init_state(24)
    ent = E.entry_state(m, st, R)
    dz = max((ent[k] - init[k]).abs().max().item() for k in E.BANK)
    flushed = C.flush(m, st)
    dn = max((flushed[k] - init[k]).abs().max().item() for k in ("mu", "Sig"))
    allok &= ok("3a genuine schedule: the bank is at its initial values on entering the target family", dz == 0.0, f"diff {dz:.1e}")
    allok &= ok("3b genuine schedule: before the entry reset the bank carries the last family's content", dn > 1e-3, f"diff {dn:.3f}")
    # 4 with R = 0 the variable-stream harness equals the same harness with R = genuine except where a reset was scheduled:
    #   with no history, genuine and none agree at every n_t (no reset inside the target family)
    o1, o2 = {}, {}
    E.targets(m, None, full, 1.0, o1, "x", torch.zeros(24, E.NPOS, dtype=torch.bool))
    E.targets(m, None, full, 1.0, o2, "x", R)
    d5 = max((o1[k][0] - o2[k][0]).abs().max().item() for k in o1)
    allok &= ok("4 no history: genuine schedule = none at n_t = 0, 4, 12 (no genuine boundary inside a family)", d5 < 1e-6, f"max diff {d5:.1e}")
    o3 = {}
    E.targets(m, None, full, 1.0, o3, "x", full["R_random"])
    hit = bool(full["R_random"][:, 49:53].any())
    d6 = (o1["x/n4"][0] - o3["x/n4"][0]).abs().max().item()
    allok &= ok("4b random resets inside the target family change the n_t = 4 result where they occur", (d6 > 1e-4) == hit, f"resets in 49..52: {hit}, diff {d6:.3f}")
    # 5 every variable stream's family lengths lie in LMIN..LMAX and its marks match them
    mk = full["marks"][:, :48]
    good = True
    for i in range(24):
        s_ = torch.nonzero(mk[i]).flatten()
        gaps = (s_[1:] - s_[:-1])
        good &= bool(((gaps >= V.LMIN) & (gaps <= V.LMAX)).all()) and int(s_[0]) == 0
    allok &= ok("5 variable streams: marks at family starts, every family 2-6 tasks", good)

# 6 no parameter changed
d = max((before[k] - v).abs().max().item() for k, v in m.state_dict().items())
allok &= ok("6 evaluation leaves every parameter unchanged", d == 0.0)

# 7 evaluation worlds: cross-rep9 independent of the four earlier sets; var9 independent of var-dev and of all cross sets
Us = {}
for tag in ("cross", "cross-rep7", "cross-rep7b", "cross-rep8", "cross-rep9"):
    os.environ["RSI_CROSS_TAG"] = tag
    Us[tag] = importlib.reload(W).cross_streams("quad", 300)
os.environ["RSI_CROSS_TAG"] = "cross-rep8"
importlib.reload(W)
Us["var9"], Us["var-dev"] = V.cross_streams_var("quad", 300, tag="var9"), V.cross_streams_var("quad", 300, tag="var-dev")
good, info = True, []
for new in ("cross-rep9", "var9"):
    for tag in [k for k in Us if k != new]:
        o, nw = Us[tag], Us[new]
        ov = (o["U"].mT @ nw["U"]).square().sum((1, 2))
        rmin = torch.minimum(o["r"], nw["r"]).float()
        exp = (o["r"].float() * nw["r"].float() / W.D).mean()
        good &= bool((ov < rmin - 1e-4).all()) and abs(ov.mean() - exp) < 0.08 and not torch.allclose(o["xn"], nw["xn"])
        info.append(f"{new} vs {tag} {ov.mean():.2f}/{exp:.2f}")
allok &= ok("7 cross-rep9 and var9 worlds are independent of every earlier set (mean overlap / independent expectation)", good, "; ".join(info))
print(f"(main evaluation, one class, N = 300: {dt:.0f} s)")
print("ALL PASS" if allok else "SOME FAILED")
