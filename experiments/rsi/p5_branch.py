"""Branch selection for the overnight continuation, exactly as fixed in research/rsi_phase5_branches.md (before any pilot evaluation).
Usage: .venv/bin/python p5_branch.py  -> prints the inputs and the branch; writes results/rsi/p5/branch.json"""
import json

import torch

from p5_report import R5, POINTS, U, bayes, boot_idx, early, load

KS, NSUB = ("relu", "sine", "relu-wide", "sine-two"), 200
LATE = [POINTS.index(n) for n in (25, 50, 100)]


def main():
    S, Lm, Lc = (load(f"{R5}/eval/{n}.pt") for n in ("p4-bankAI-0_5k", "pilot-L-0", "pilot-Lc-0"))
    g = torch.Generator().manual_seed(0)
    dU, dUb, G = [], [], []
    for k in KS:
        b = bayes(k)["B_train"]
        idx = boot_idx(NSUB, g)
        eL, eS = Lm[f"within:{k}"]["err"][:NSUB], S[f"within:{k}"]["err"][:NSUB]
        dU.append((U(eL, b) - U(eS, b))[LATE].mean())
        dUb.append((U(eL, b, idx) - U(eS, b, idx))[:, LATE].mean(1))
        ea = early(Lm[f"within:{k}"]["err"]).mean(0)
        G.append(100 * (ea[0] - ea) / ea[0])
    dU = 100 * torch.stack(dU).mean().item()
    dUb = 100 * torch.stack(dUb).mean(0)
    lo, hi = dUb.quantile(0.025).item(), dUb.quantile(0.975).item()
    G = torch.stack(G).mean(0)
    peak = max(G[POINTS.index(n)].item() for n in (4, 8, 12, 25, 50))
    decline = peak - G[POINTS.index(100)].item()
    rise = peak - G[POINTS.index(4)].item()
    if dU >= 10 and lo > 0 and decline < 5:
        br = 1
    elif decline >= 5 and rise >= 5:
        br = 2
    else:
        br = 3
    out = dict(dU=dU, dU_ci=[lo, hi], G=[round(v, 2) for v in G.tolist()], peak=peak, decline=decline, rise=rise, branch=br)
    print(json.dumps(out, indent=1))
    json.dump(out, open(f"{R5}/branch.json", "w"), indent=1)


if __name__ == "__main__":
    main()
