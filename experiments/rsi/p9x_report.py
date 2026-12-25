"""Phase 9 section X report: geometry x learner, crossed (research/rsi_phase9_plan.md section X, fixed before the run).
Usage: .venv/bin/python p9x_report.py -> results/rsi/p9/cross/report.txt
"""
import json
import os

import torch

import p6_report as P6
import p6_tasks as W

D = os.path.normpath(os.path.join(P6.R6, "../p9/cross"))
SFX = os.environ.get("P9X_SUFFIX", "")          # "_wide": the logged sensitivity run (eps grid extended downward)
CLS = W.HELD
GEOS, LEARNERS = ("identity", "Q7", "AGOP", "oracle"), ("Q7", "GP")
L = []
say = lambda *a: L.append(" ".join(str(x) for x in a))
f3, boot = P6.f3, P6.boot
MET = {"examples 1-3": lambda e: e[:, 1:4].mean(1), "examples 1-10": lambda e: e[:, 1:11].mean(1)}


def X(r, lr, geo, met):
    return torch.stack([met(r[f"x:{k}/{lr}/{geo}"]) for k in CLS])


def verdict(ts):
    if all(t[0] <= -0.02 and t[2] < 0 for t in ts):
        return "LOWER on all three seeds"
    if all(t[0] >= 0.02 and t[1] > 0 for t in ts):
        return "HIGHER on all three seeds"
    return "neither"


def main():
    R = {s: P6.load(f"{D}/test{SFX}_{s}.pt") for s in (0, 1, 2)}
    T = {s: json.load(open(f"{D}/tune{SFX}_{s}.json")) for s in (0, 1, 2)}
    say(("SENSITIVITY RUN (logged deviation 02:09: eps grid extended to x1/16, x1/8). " if SFX else "") + "PHASE 9 SECTION X: geometry x learner (evaluation only). First task of an unseen family after a 48-task same-world history, announced.")
    say("Test worlds cross-rep10 (fresh), N = 300 per class; eps tuned per (learner, geometry) on development worlds cross-rep8 (examples 1-10).")
    say("Tuned eps multiples of the learned eps (seed 0 / 1 / 2): " + " | ".join(
        f"{k} " + "/".join(str(T[s]["best"][k]) for s in (0, 1, 2)) for k in sorted(T[0]["best"]) if not k.endswith("identity")))
    for mn, met in MET.items():
        say(f"\n== {mn}: mean error, averaged over seeds (per seed in brackets)")
        say("   learner \\ geometry   " + "  ".join(f"{g:>22s}" for g in GEOS))
        for lr in LEARNERS:
            say(f"   {lr:20s} " + "  ".join(
                f"{sum(X(R[s], lr, g, met).mean().item() for s in R) / 3:.3f} ({'/'.join(f'{X(R[s], lr, g, met).mean().item():.3f}' for s in R)})" for g in GEOS))
        contrasts = (
            ("representation (GP learner): Q7 geometry - AGOP geometry", lambda r: X(r, "GP", "Q7", met) - X(r, "GP", "AGOP", met)),
            ("representation (Q7 learner): Q7 geometry - AGOP geometry", lambda r: X(r, "Q7", "Q7", met) - X(r, "Q7", "AGOP", met)),
            ("learner at AGOP geometry: Q7 learner - GP", lambda r: X(r, "Q7", "AGOP", met) - X(r, "GP", "AGOP", met)),
            ("learner at Q7 geometry: Q7 learner - GP", lambda r: X(r, "Q7", "Q7", met) - X(r, "GP", "Q7", met)),
            ("learner at identity: Q7 learner - GP", lambda r: X(r, "Q7", "identity", met) - X(r, "GP", "identity", met)),
            ("learner at oracle geometry: Q7 learner - GP", lambda r: X(r, "Q7", "oracle", met) - X(r, "GP", "oracle", met)),
            ("interaction: (Q7,Q7) - (Q7,AGOP) - (GP,Q7) + (GP,AGOP)", lambda r: X(r, "Q7", "Q7", met) - X(r, "Q7", "AGOP", met) - X(r, "GP", "Q7", met) + X(r, "GP", "AGOP", met)),
            ("[no rule] Q7 geometry - oracle geometry, GP learner", lambda r: X(r, "GP", "Q7", met) - X(r, "GP", "oracle", met)),
            ("[no rule] Q7 geometry - oracle geometry, Q7 learner", lambda r: X(r, "Q7", "Q7", met) - X(r, "Q7", "oracle", met)),
            ("[no rule] the full systems: (Q7 learner, Q7 geometry) - (GP, AGOP geometry)", lambda r: X(r, "Q7", "Q7", met) - X(r, "GP", "AGOP", met)),
        )
        for name, fn in contrasts:
            ts = [boot(fn(R[s]), torch.Generator().manual_seed(4200 + s)) for s in R]
            say(f"   {name:78s} " + " ; ".join(f3(t) for t in ts) + ("" if name.startswith("[") else f"   -> {verdict(ts)}"))
    open(f"{D}/report{SFX}.txt", "w").write("\n".join(L) + "\n")
    print("\n".join(L))


if __name__ == "__main__":
    torch.set_num_threads(1)
    main()
