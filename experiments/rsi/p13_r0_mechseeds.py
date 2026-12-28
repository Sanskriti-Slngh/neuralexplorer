"""Phase 13 R0, amendment 1: the D = 4 mechanism test (matched_u1, complement) for the T16a dir writer, seeds 0-2, at D = 16 on
split a (development worlds), at the T16a-selected checkpoints. Eval only, on the stored mech files.
Net reference: the stored native-path split-a net eval (p12_lw net.pt); for seed 0 the writer-path net of the reachability run is also
shown (the two paths differ by ~1e-6 mean). Paired cluster bootstrap CIs (XA.con) on each difference; R is the point ratio."""
import json
import torch
import p12_lw as L
import p12_lw_analyse as A
import p12_lwx_analyse as XA
import p13_r0 as R
import p13_reach as RC

out, lines = {}, []
for seed in (0, 1, 2):
    mf = torch.load(f"{R.ROOT}/mech_dir_s{seed}.pt", weights_only=True)
    net = torch.load(L.fname_eval("a", seed, "net"), weights_only=True)
    d = R.strata_from({"net": (net, L.RSTAR + "/{env}/{cls}"), "arm": (mf, "arm/{env}/{cls}"),
                       "mu": (mf, "matched_u1/{env}/{cls}"), "co": (mf, "complement/{env}/{cls}")}, mf)
    gain = XA.con(d, "net/{env}/{cls}", "arm/{env}/{cls}", raw=True)
    g_mu = XA.con(d, "net/{env}/{cls}", "mu/{env}/{cls}", raw=True)
    g_co = XA.con(d, "net/{env}/{cls}", "co/{env}/{cls}", raw=True)
    lost = XA.con(d, "mu/{env}/{cls}", "arm/{env}/{cls}", raw=True)
    cos = {t: sum(mf[f"cos/{t}/{e}/{c}"] for e in R.ENVS for c in R.CLS) / 28 for t in ("arm", "matched_u1", "complement")}
    row = dict(step=mf["meta"]["step"], gain=list(gain), net_minus_matched_u1=list(g_mu), net_minus_complement=list(g_co),
               matched_u1_minus_arm=list(lost), R_matched_u1=g_mu[0] / gain[0], R_complement=g_co[0] / gain[0], cos=cos)
    out[seed] = row
    lines.append(f"seed {seed} dir@{row['step']}: gain {A.f3(gain)}; net-mu {A.f3(g_mu)} (R {row['R_matched_u1']:+.2f}); "
                 f"net-co {A.f3(g_co)} (R {row['R_complement']:+.2f}); mu-arm {A.f3(lost)}; "
                 f"cos arm {cos['arm']:.3f} mu {cos['matched_u1']:.3f} co {cos['complement']:.3f}")
rc = torch.load(f"{RC.ROOT}/s0.pt", weights_only=True)
mf = torch.load(f"{R.ROOT}/mech_dir_s0.pt", weights_only=True)
net = torch.load(L.fname_eval("a", 0, "net"), weights_only=True)
d = R.strata_from({"wp": (rc, "net/{env}/{cls}"), "nat": (net, L.RSTAR + "/{env}/{cls}")}, mf)
lines.append(f"seed 0 check, writer-path net - native net: {A.f3(XA.con(d, 'wp/{env}/{cls}', 'nat/{env}/{cls}', raw=True))}")
print("\n".join(lines))
open(f"{R.ROOT}/mech_dir_seeds.txt", "w").write("\n".join(lines) + "\n")
json.dump(out, open(f"{R.ROOT}/mech_dir_seeds.json", "w"), indent=1)
