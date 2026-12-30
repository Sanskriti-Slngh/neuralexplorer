"""Task 10 Amendment 2: feasibility of the formal certification window (calculation only; no model, no data).

Window = intersection-union of three one-sided betting e-processes (srsi_persist.psv.BettingEProcess), each at level
alpha = 0.05 / 3 (experiment-wide FWER 0.05 over at most three F1 certification windows, Bonferroni):
  superiority   H0: E d_imp <= delta_min (0.01)      d_imp = paired imp@3 AULC-gain difference, range [-1.5, 1.5]
  K16           H0: E d_k16 <= -eps (0.02)           paired K16 difference, range set by the residual clip
  retention     H0: E d_ret <= -eps (0.02)           paired retention difference, same range
A component that crosses 1 / alpha stays rejected (Ville). The window certifies when all three have crossed.
Also reported: the hard lower bound srsi_persist.psv.min_units_noninferiority for the non-inferiority components.
Writes runs10/cert_feasibility.json.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from srsi_persist.psv import BettingEProcess, min_units_noninferiority  # noqa: E402

ALPHA = 0.05 / 3
DELTA, EPS = 0.01, 0.02
SUP_RANGE = (-1.5, 1.5)
N_GRID = (143, 200, 300, 400)


def units_to_certify(mu, sd_sup, sd_ni, ni_half, nmax, rng):
    lo_s, hi_s = SUP_RANGE; sp_s = hi_s - lo_s
    lo_n, hi_n = -ni_half, ni_half; sp_n = hi_n - lo_n
    e_sup = BettingEProcess((DELTA - lo_s) / sp_s)
    e_k = BettingEProcess((-EPS - lo_n) / sp_n); e_r = BettingEProcess((-EPS - lo_n) / sp_n)
    done = [False, False, False]
    for i in range(1, nmax + 1):
        xs = [float(np.clip(rng.normal(mu, sd_sup), lo_s, hi_s)), float(np.clip(rng.normal(0.0, sd_ni), lo_n, hi_n)), float(np.clip(rng.normal(0.0, sd_ni), lo_n, hi_n))]
        for j, (e, x, lo, sp) in enumerate(((e_sup, xs[0], lo_s, sp_s), (e_k, xs[1], lo_n, sp_n), (e_r, xs[2], lo_n, sp_n))):
            if not done[j] and e.update((x - lo) / sp) >= 1.0 / ALPHA:
                done[j] = True
        if all(done):
            return i
    return nmax + 1


def main():
    out = {"alpha_per_window": ALPHA, "delta_min": DELTA, "eps_certification": EPS, "hard_lower_bound": {}, "scenarios": []}
    for half, tag in ((1.5, "residual clip 1.5 (range [-1.5, 1.5])"), (0.5, "residual clip 0.5 (range [-0.5, 0.5])")):
        out["hard_lower_bound"][tag] = min_units_noninferiority(EPS, ALPHA, span=2 * half)
    rng = np.random.default_rng(20261230)
    for half in (1.5, 0.5):
        for mu in (0.03, 0.05, 0.10):
            for sd_sup in (0.10, 0.15):
                for sd_ni in (0.02, 0.05):
                    n = np.array([units_to_certify(mu, sd_sup, sd_ni, half, max(N_GRID), rng) for _ in range(200)])
                    row = {"ni_range_half": half, "mu_sup": mu, "sd_sup": sd_sup, "sd_ni": sd_ni, "median_units": int(np.median(n)),
                           **{f"p_certify_within_{N}": float(np.mean(n <= N)) for N in N_GRID}}
                    out["scenarios"].append(row)
                    print(row, flush=True)
    print("hard lower bounds:", out["hard_lower_bound"])
    p = Path(__file__).resolve().parent.parent / "runs10" / "cert_feasibility.json"
    p.write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    from srsi_model.budget import CPUBudget
    with CPUBudget(Path(__file__).resolve().parent.parent / "runs10" / "impl_ledger.json", 100.0, "task10_amend2:cert_feasibility"):
        main()
