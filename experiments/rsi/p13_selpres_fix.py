"""Phase 13 correction (exploratory): selective presence of follow-up D (3e) with an explicit numerical tolerance.
For the identity geometry c_min(U^T Xhat U) and lambda_max(P_N Xhat P_N) are both exactly 0.25, so the strict comparison
c_min > lambda_max was decided by float32 eigensolver noise (11-12% 'present'). Corrected definition: c_min > lambda_max + TOL,
TOL = 1e-5 (trace-normalised weights; float32 eigenvalue error ~1e-7). Reads stored per-probe values; no recomputation of geometry."""
import json
import torch
import p12_supp as P
import p12_lw as L

TOL = 1e-5
ENVS, CLS, SEEDS = L.ENVS, L.CLS, L.SEEDS
out, lines = {}, []
for sp in ("c1", "b"):
    for sd in SEEDS:
        d = torch.load(f"{P.SR}/{sp}/mech_s{sd}.pt", weights_only=True)
        gs = list(P.ARMS) + (["I", "rand4", "rand2"] if sd == 0 else [])
        for g in gs:
            old, new, tie, n = 0, 0, 0, 0
            for e in ENVS:
                for c in CLS:
                    m = (d[f"r/{e}/{c}"] == 2)[:, None] & (d[f"keff/{e}/{c}"] >= 1)
                    cm, om, p2 = d[f"pg_cmin|{g}/{e}/{c}"][m], d[f"pg_offmax|{g}/{e}/{c}"][m], d[f"pg_present2|{g}/{e}/{c}"][m] > 0
                    old += int((p2 & (cm > om)).sum()); new += int((p2 & (cm > om + TOL)).sum())
                    tie += int(((cm - om).abs() <= TOL).sum()); n += int(m.sum())
            out[f"{sp}/{sd}/{g}"] = dict(old=old / n, new=new / n, ties=tie / n, n=n)
            lines.append(f"{sp} seed {sd} {g:7s} selective presence: strict {old / n:.4f} -> tolerance {new / n:.4f} (|c_min - max irrelevant| <= {TOL:g}: {tie / n:.4f}; n {n})")
open(f"{P.SR}/selpres_fix.txt", "w").write("\n".join(lines) + "\n")
json.dump(out, open(f"{P.SR}/selpres_fix.json", "w"), indent=1)
print("\n".join(lines))
