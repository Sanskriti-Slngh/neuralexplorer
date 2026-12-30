"""Task 7H-C inspection (inference only, CPU): do H1's generated edits vary across supports, before and after the
trust-region projection? The projection rescales B by one scalar per matrix, so DIRECTIONS are unchanged by it and only
MAGNITUDES can be suppressed. Measured on the 64 held-out val_in episodes (16 per family) used in Task 7H-B.
Output: runs7hc/h1_inspection.json. Charges runs7hc/cpu_ledger_checks.json.
"""
import itertools
import json
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from scripts import task7b as T  # noqa: E402
from scripts import task7hb as HB  # noqa: E402
from scripts import task7poc as PC  # noqa: E402
from srsi_meta import hyperlora as HL  # noqa: E402
from srsi_model.budget import CPUBudget  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "runs7hc"


def main():
    torch.set_num_threads(1); cpu = torch.device("cpu")
    m, sp = HB.base(cpu); D = PC.data(); eps, fams, sel, hold = HB.val_halves(D)
    H = HL.HyperLoRA(sp, "full"); H.load_state_dict(torch.load(ROOT / "runs7hb" / "ckpt_slim" / "e2e_H1.pt", weights_only=False)["gen"]); H.eval()
    lat = {}
    hooks = [H.pre[l].register_forward_hook(lambda mod, i, o, l=l: lat.__setitem__(l, o.detach().reshape(-1))) for l in range(sp.n)]
    raw, proj, Z, F = [], [], [], []
    with torch.no_grad():
        pass
    for i in hold:
        sup = eps[i][0]
        feats = HL.support_features(m, sp, sup, cpu)
        with torch.no_grad():
            st = H(feats)
        r = [x.detach() for x in sp.dense(st)]; p = [x.detach() for x in sp.dense(sp.project(st, 0.1))]
        raw.append(r); proj.append(p); Z.append([lat[l].clone() for l in range(sp.n)]); F.append(fams[i])
    for h in hooks:
        h.remove()
    W = sp.wnorm; n = len(raw); fam = sorted(set(F))
    res = {"n_episodes": n, "families": fam, "tau": 0.1, "per_matrix": {}}
    cos = lambda a, b: float(torch.nn.functional.cosine_similarity(a.reshape(-1), b.reshape(-1), 0))
    for l, name in enumerate(sp.names):
        rn = np.array([float(x[l].norm() / W[l]) for x in raw]); pn = np.array([float(x[l].norm() / W[l]) for x in proj])
        U = torch.stack([x[l].reshape(-1) / x[l].norm() for x in raw])                     # unit directions (identical pre / post)
        mean_u = U.mean(0)
        pair = [(cos(U[a], U[b]), F[a] == F[b]) for a, b in itertools.combinations(range(n), 2)]
        dev = [float((x[l] - torch.stack([y[l] for y in proj]).mean(0)).norm() / torch.stack([y[l] for y in proj]).mean(0).norm()) for x in proj]
        res["per_matrix"][name] = {
            "raw_rel_norm": {"mean": float(rn.mean()), "cv_across_episodes": float(rn.std() / rn.mean()), "min": float(rn.min()), "max": float(rn.max()),
                             "ratio_to_tau_mean": float(rn.mean() / 0.1)},
            "projected_rel_norm": {"mean": float(pn.mean()), "cv_across_episodes": float(pn.std() / max(pn.mean(), 1e-30))},
            "projection_binding_share": float((rn > 0.1).mean()),
            "direction_pairwise_cos": {"mean": float(np.mean([c for c, _ in pair])), "min": float(np.min([c for c, _ in pair])),
                                       "within_family_mean": float(np.mean([c for c, s in pair if s])), "across_family_mean": float(np.mean([c for c, s in pair if not s]))},
            "constant_direction_index": float(mean_u.norm()),                                # 1 = identical directions in every episode
            "projected_edit_relative_deviation_from_mean": {"mean": float(np.mean(dev)), "max": float(np.max(dev))},
            "latent_relative_deviation_from_mean": float(np.mean([float((z[l] - torch.stack([y[l] for y in Z]).mean(0)).norm() / torch.stack([y[l] for y in Z]).mean(0).norm()) for z in Z]))}
    # whole edit (matrices concatenated after per-matrix normalisation by ||W_l||)
    flat = lambda xs: torch.cat([x.reshape(-1) / w for x, w in zip(xs, W)])
    Fr = torch.stack([flat(x) for x in raw]); Fp = torch.stack([flat(x) for x in proj])
    Ur = Fr / Fr.norm(dim=1, keepdim=True); Up = Fp / Fp.norm(dim=1, keepdim=True)
    res["whole_edit"] = {"raw_pairwise_cos_mean": float(((Ur @ Ur.T).sum() - n) / (n * (n - 1))), "projected_pairwise_cos_mean": float(((Up @ Up.T).sum() - n) / (n * (n - 1))),
                         "raw_constant_direction_index": float(Ur.mean(0).norm()), "projected_constant_direction_index": float(Up.mean(0).norm()),
                         "projected_relative_deviation_from_mean_edit": float(((Fp - Fp.mean(0)).norm(dim=1) / Fp.mean(0).norm()).mean()),
                         "family_centroid_cos": {f"{a}|{b}": cos(Fp[[k for k in range(n) if F[k] == a]].mean(0), Fp[[k for k in range(n) if F[k] == b]].mean(0)) for a, b in itertools.combinations(fam, 2)},
                         "family_centroid_distance_over_within_spread": {f: float((Fp[[k for k in range(n) if F[k] == f]].mean(0) - Fp.mean(0)).norm() /
                                                                                   (Fp[[k for k in range(n) if F[k] == f]] - Fp[[k for k in range(n) if F[k] == f]].mean(0)).norm(dim=1).mean().clamp_min(1e-30)) for f in fam}}
    c1 = torch.load(ROOT / "runs7poc" / "ckpt" / "C1.pt", weights_only=False)["edit"]; Dc1 = flat([c1["B"][l] @ c1["A"][l] for l in range(sp.n)])
    res["whole_edit"]["cos_mean_H1_edit_vs_C1"] = cos(Fp.mean(0), Dc1)
    (OUT / "h1_inspection.json").write_text(json.dumps(res, indent=1))
    for k, v in res["per_matrix"].items():
        print(f"{k:14s} raw/tau {v['raw_rel_norm']['ratio_to_tau_mean']:.2f} rawCV {v['raw_rel_norm']['cv_across_episodes']:.3f} projCV {v['projected_rel_norm']['cv_across_episodes']:.4f} bind {v['projection_binding_share']:.2f} "
              f"cos mean/min {v['direction_pairwise_cos']['mean']:.4f}/{v['direction_pairwise_cos']['min']:.4f} within/across {v['direction_pairwise_cos']['within_family_mean']:.4f}/{v['direction_pairwise_cos']['across_family_mean']:.4f} "
              f"dev {v['projected_edit_relative_deviation_from_mean']['mean']:.4f} latdev {v['latent_relative_deviation_from_mean']:.4f}")
    print(json.dumps(res["whole_edit"], indent=1))


if __name__ == "__main__":
    OUT.mkdir(exist_ok=True)
    with CPUBudget(OUT / "cpu_ledger_checks.json", 120, "task7hc:h1_inspection"):
        main()
