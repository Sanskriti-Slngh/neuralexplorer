"""Phase 13 R0 attribution add-on: privileged supervision effect at fixed architecture (dirAH@sel - dirH@sel, dirA@sel - dir@sel),
split a, seed 0, paired cluster bootstrap. Eval only."""
import json, torch
import p12_lw as L, p12_lw_analyse as A, p12_lwx_analyse as XA, p13_r0 as R, p13_reach as RC
g = json.load(open(f"{R.ROOT}/gate.json"))["selected"]
rc = torch.load(f"{RC.ROOT}/s0.pt", weights_only=True)
ev = {k: torch.load(L.fname_eval("a", 0, f"{k}@{g[k]}"), weights_only=True) for k in g}
d = R.strata_from({"dir": (rc, "dir/{env}/{cls}"), **{k: (v, L.RSTAR + "/{env}/{cls}") for k, v in ev.items()}}, rc)
lines = [f"{a}@{g.get(a, 'T16a')} - {b}@{g.get(b, 'T16a')}: {A.f3(XA.con(d, a + '/{env}/{cls}', b + '/{env}/{cls}', raw=True))}"
         for a, b in (("dirA", "dir"), ("dirAH", "dirH"), ("dirH", "dir"), ("dirS", "dir"), ("dirS", "dirA"))]
print("\n".join(lines)); open(f"{R.ROOT}/supervision_contrasts.txt", "w").write("\n".join(lines) + "\n")
