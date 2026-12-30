# Task 9F report: expanding the recursive self-modification interface (I0 against I1)

**Status: accepted by the reviewer as a completed exploratory experiment, and closed (2026-12-30). I2 was not run; the remaining approved CPU budget (about 620 CPU-s) was not used.**

**Branch and rules.** Branch `impl/task9f`. The run follows `TASK9F_DESIGN_PREREG.md` (`43a9c26`), with the approval recorded in `50a421c` before substantive execution: I0 + I1, 3 seeds, 6 generations, about 2,000 CPU-s; **I2 deferred**.
- **Not done:** no ARC, no new verifier, no change to FiLM, the conventional update, the generator objective or the verifier.
- **Budget:** CPU only, **1,379.9 of 2,000 CPU-s** (`runs9f/exp_ledger.json`), plus 15.3 s of implementation and tests (`runs9f/cpu_ledger.json`).
- **Exploratory:** 3 seeds; provisional acceptance; **0 certified**.

## 1. Summary

**Hypothesis.** Giving the generator editable access to `coord2` (rank-2 LoRA, interface I1) improves its ability to modify itself. **Not supported under the tested conditions.**

| quantity | I0 (70 params) | I1 (198 params) |
|---|---|---|
| **External achievable improvement** (AdamW meta-training of the interface, 240 × 8 fresh tasks), AULC gain over G1 | +0.0168 [0.0140, 0.0193] | +0.0172 [0.0141, 0.0215] |
| **Autonomous improvement, C** (frozen learned updater) | +0.0040 [0.0000, 0.0094] | +0.0044 [0.0000, 0.0107] |
| **Autonomous improvement, D** (recursive updater) | +0.0040 [0.0000, 0.0094] | +0.0044 [0.0000, 0.0108] |
| **Fraction of external recovered, C / D** | 0.24 / 0.24 | 0.26 / 0.26 |
| **Recursive contribution D − C** (AULC) | +0.0000 [−0.0000, 0.0000] | +0.0000 [−0.0000, 0.0001] |
| External AdamW in the loop (B): gain / fraction | +0.0190 / 1.13 (K16 **−0.0041**) | +0.0189 / 1.10 (K16 **−0.0041**) |
| Calibrated GD (G): gain / fraction | +0.0030 / 0.18 (K16 +0.0007) | +0.0030 / 0.17 (K16 +0.0007) |
| Accepted / independently replicated / certified: C | 3 / 3 / 0 | 3 / 3 / 0 |
| Accepted / replicated / certified: D | 3 / 3 / 0 | 3 / 3 / 0 |
| Accepted / replicated / certified: B | 10 / 10 / 0 | 9 / 7 / 0 |
| Accepted / replicated / certified: G | 7 / 5 / 0 | 7 / 6 / 0 |

**Capacity against recursive feedback:**
- **Capacity:** C(I1) − C(I0) = +0.0004 [−0.0001, 0.0013], not significant. The external headroom difference is also small (+0.0004).
- **Recursive feedback:** (D − C) on I1 − (D − C) on I0 = **+0.0000 [−0.0000, 0.0000]**. The prerequisite of the interface hypothesis fails.

**Why** (the mechanism in brief):
1. **The expanded interface adds almost no achievable improvement** under the matched external budget: +0.0172 against +0.0168.
2. **Self-proposals stay almost updater-invariant:**
   - pairwise cosine of proposals from G1 and the external versions is 0.98–0.99 (minimum 0.977);
   - even externally trained I1 generators propose within cosine 0.98 of G1.
3. **The LoRA channel is influential only once its B factor is substantial:**
   - in the externally trained I1 version, a 5%-functional perturbation of B changes the self-proposal by **21%** (cosine 0.977), against ≤ 5% for any I0 group;
   - at G1 (B = 0) the change is 5.5%.
   - The accepted self-modifications changed D's updater too little to use this channel: D heads' proposals differ from G1's by 0–8% (I1), the same as for I0.
4. **At matched functional norm, I1 self-proposals from G1 are a worse descent direction** than I0's (cosine with the negative gradient 0.26 against 0.48), and they are slightly harmful on G1 (−0.0004 against +0.0005 AULC). A plausible cause: the A factor moves only through the learned residual while B = 0, since its gradient is exactly 0 (design §1).

**Per the reviewer's rules:**
- Not outperforming external supervision is **not** a failure: autonomous self-modification recovered about a quarter of the externally achievable improvement, consistently and with retention gains.
- **That recovery is not evidence of recursion:** C and D are indistinguishable.

## 2. Calibration and external headroom

**Gradient-descent calibration (S1; repairs the 9E overshoot).** On both interfaces, lr 0.03 **reversed** its second step on at least one batch and was excluded. lr 0.01 had the best held-out gain: I0 +0.00025, I1 +0.0008. Arm G therefore used {0.0033, 0.01, 0.03}.

**External headroom (S2; `runs9f/headroom/`).**
- **Meta-learning rate:** chosen by the pilot as 3e−3 for both interfaces (validation AULC: I0 0.370 against 0.383; I1 0.381 against 0.383).
- **On the fresh 9F final sets** (32 tasks per set, primary = 8 in-family cells, held-new = new subspaces H9F0–3 + orig_out):

  | interface | AULC | K8 | K16 | K1 | held-new AULC | retention (K8) |
  |---|---|---|---|---|---|---|
  | I0 | +0.0168 | +0.0050 | +0.0012 | +0.0048 | +0.0150 | +0.0064 |
  | I1 | +0.0172 | +0.0051 | +0.0019 | +0.0062 | +0.0153 | +0.0064 |

  These are references for **this** optimiser and budget. They are empirical achievable improvements, not upper bounds.

## 3. Sensitivity and proposal quality (S3; `runs9f/sensitivity.json`, `runs9f/recur9f.json`)

**(a) Proposal change under matched-relative (5%) perturbations.** Object G1, identical cached starting gradient:

| perturbed group | I0, updater G1 | I1, updater G1 | I1, updater external s0 |
|---|---|---|---|
| log α[1] | 0.034 | 0.034 | 0.022 |
| log σ[1] | 0.015 | 0.013 | 0.013 |
| coord_out.weight | 0.049 | 0.048 | 0.046 |
| coord_out.bias | 0.010 | 0.008 | 0.012 |
| coord2 LoRA, functional (‖BA‖ = 5% ‖W₂‖), at G1 | — | **0.055** | — |
| coord2.lora_B (external version, B ≠ 0) | — | — | **0.213** (cosine 0.977) |
| coord2.lora_A (external version) | — | — | 0.002 |

**(b) Updater × object matrix at matched functional edit norm** (target 1% relative change of induced solver edits; achieved 1.0–1.5%):
- **Proposals are updater-invariant:** pairwise cosine 0.988–0.993 (minimum 0.977), on both interfaces and both objects.
- **I0:**
  - on object G1, every updater gives about +0.00046–0.00048 AULC (alignment with the negative gradient 0.48–0.50);
  - on the externally trained I0 object, +0.00044–0.00046.
- **I1:**
  - on object G1, −0.00025 to −0.00039 (alignment 0.26–0.29; raw norms 0.63–0.71);
  - on the externally trained I1 object, +0.00077–0.00083.
- **Recursive potential C** (does U's self-modification make it a better proposer?): about 0 for every updater on both interfaces, ranging from −0.0002 to +0.00001. D heads' proposals have cosine 0.997–1.000 with G1's.

## 4. Recursive experiment (S4; `runs9f/run_*.json`; every version saved in `runs9f/versions/`)

**Per seed** (selected candidates and decisions in `runs9f/analysis.json`). "End vs G1" is measured on the fresh reporting tasks.

| interface, seed | C and D acceptances | recursion initiated | first numerical / functional divergence | D end vs G1 (AULC / K16 / retention) | C end vs G1 (AULC) |
|---|---|---|---|---|---|
| I0 s0 | none (6 candidates selected, all rejected) | no | — / — | 0 / 0 / 0 | 0 |
| I0 s1 | g1 | yes | g2 / none | +0.0030 / +0.0054 / +0.0019 | +0.0030 |
| I0 s2 | g0, g2 | yes | g1 / **g4** (D selected a candidate where C chose no-change; it was rejected) | +0.0104 / −0.0021 / +0.0022 | +0.0101 |
| I1 s0 | none | no | — / — | 0 / 0 / 0 | 0 |
| I1 s1 | g1 | yes | g2 / none | +0.0041 / +0.0037 / +0.0014 | +0.0041 |
| I1 s2 | g0, g2 | yes | g1 / none | +0.0114 / −0.0004 / +0.0010 | +0.0112 |

**What the per-seed results show:**
- **Recursion initiated** in 4 of 6 runs.
- **D and C never differed in a decision that changed the head.** They differ numerically in the final heads, by at most 0.0003 AULC.
- **All C/D acceptances replicated in sign** on the independent reporting tasks (6 of 6 per arm across interfaces).

**Final evaluation.** D − C = 0.0000 on both interfaces, for AULC, K8 and K16.

**Compute** (3 seeds, per interface; no equal-budget claim):

| arm | gradient evaluations | candidates per generation | generation CPU-s |
|---|---|---|---|
| C | 1,152 | 7 | about 104 |
| D | 1,152 | 7 | about 104–107 |
| B | 3,456 | 7 | about 119–130 |
| G | 3,456 | 7 | about 131–134 |

The external headroom training cost about 105 CPU-s per interface for 3 seeds.

**Trade-offs:**
- **B** exceeds the external reference in AULC (fraction 1.10–1.13), but at a **K16 cost of −0.0041**. It is selected on AULC, while the external reference improved K16.
- **C/D and G** do not degrade K16 significantly, and they improve retention.

## 5. Interpretation

1. **More editable capacity, in the form of rank-2 LoRA on the most influential internal layer, did not create a recursive channel.**
   - The available improvement barely grew (+0.0004 externally).
   - The accepted self-modifications remained too small to change later proposals.
   - The recursive learned updater (D) never made a different head-changing decision from the frozen one (C).
2. **The LoRA channel is a real lever,** with 21% proposal sensitivity once B is substantial (external version). The self-proposal process, however, did not move B far:
   - its A factor starts with zero gradient;
   - G1's update direction at matched functional norm is worse for I1 than for I0.
   - **What this suggests for future work (not tested here):** the bottleneck is reaching a regime where the updater's own modifications are large enough to change its behaviour, not access to influential weights per se.
3. **Autonomous self-modification reliably recovers about a quarter of the externally achievable improvement,** with every acceptance replicated and no K16 or retention harm. **Recursion did not contribute to that recovery:** C equals D.

## 6. Deviations and limitations

- **Final sets:** 32 tasks per set (the preregistered "smaller final sets" option).
- **Matched functional norm:** for I1 the achieved values were 1.0–1.5% against the 1% target (2 secant iterations).
- **The recursive-potential measure** (`recur9f`) was added during execution as a separate low-priority stage, implementing the preregistered "subsequent proposal ability" of S3, which the first S3 implementation had omitted. It ran after the final evaluation, within budget.
- **Statistics:** exploratory, 3 seeds; no certification; seed-level CIs are coarse.
- **I2:** deferred, per approval.

## 7. Files

- `reports/TASK9F_DESIGN_PREREG.md`, `reports/TASK9F_REPORT.md`
- `srsi_meta/gen_lora.py`, `srsi_meta/selfmod.py`, `scripts/task9f.py`, `scripts/task9f_analyze.py`, `tests/test_task9f.py`
- `runs9f/`:
  - `calibrate_gd_I{0,1}.json`
  - `headroom/` (external versions and pilots)
  - `sensitivity.json`, `recur9f.json`
  - `run_I{0,1}_s{0,1,2}.json`
  - `versions/` (every provisional and accepted generator version)
  - `final_eval.json`, `analysis.json`
  - `exp_ledger.json`, `cpu_ledger.json`, `log_*`, `err_*`
