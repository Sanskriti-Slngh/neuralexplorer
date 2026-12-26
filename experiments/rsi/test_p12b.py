"""Engineering checks for p12_head2 (scratch worlds only). Run: .venv/bin/python test_p12b.py"""
import torch

import p12_head as H
import p12_head2 as H2

torch.set_num_threads(1)
ok = True


def check(name, cond, extra=""):
    global ok
    ok &= bool(cond)
    print("PASS" if cond else "FAIL", name, extra, flush=True)


m1, m2 = H.load_net(0), H2.load_net(0)
t = H.streams1("quad", 8, "p12-unit", "abrupt", 0)
a, _ = H.traj(m1, t, "const:0.2")
b, _ = H.traj(m2, t, "opiece:0.2:0.2:0.2:0.2:0.2:0.2")
check("opiece constant == const", torch.equal(a, b))
a, _ = H.traj(m1, t, "oreset:0.2:1.0")
b, _ = H.traj(m2, t, "precall:0.2:1:0.3:a")
check("precall == oreset when no world returns (abrupt)", torch.equal(a, b))
a, _ = H.traj(m1, t, "learned")
b, _ = H.traj(m2, t, "lrecall2:i:0")
check("lrecall2 == learned when no world returns", torch.equal(a, b))
t = H.streams1("quad", 8, "p12-unit", "recurring", 0)
Ma, ra = H.traj(m2, t, "precall:0.2:1:0:a")
Mi, ri = H.traj(m2, t, "precall:0.2:1:0:i")
ret = (t["change"] & t["seen"])[:, :H.P11]
check("precall CR=0: eta = 0 at every returning task", bool((ra[..., 6][ret] == 0).all()) and bool(ret.any()), f"{int(ret.sum())} returns")
check("precall immediate != after-first-task", not torch.equal(Ma, Mi))
# immediate retrieval: at a returning probe position p, the geometry equals the accumulator stored when that world was last left
idx = torch.tensor(H.PROBES)
retp = ret[:, idx.clamp(max=H.P11 - 1)] & (idx < H.P11)
check("some probes fall at a return instant", bool(retp.any()), f"{int(retp.sum())}")
Mn, _ = H.traj(m2, t, "precall:0.2:1:0:a")
check("after-first-task retrieval leaves the return-instant probe geometry unretrieved (differs from immediate there)",
      not torch.equal(Mn[retp], Mi[retp]))
c = "opiece:1:0.6:0.35:0.2:0.2:0.2"
check("file names distinguish environments for an identical schedule (review)",
      H2.fname("b", 0, c, ("abrupt",)) != H2.fname("b", 0, c, ("svs",)) and H2.fname("a", 0, "lrecall2:i:0", H2.RETURNING).endswith("@returning.pt"))
print("ALL PASS" if ok else "SOME FAILED")
