# Task 6C-T preregistration: transferable learned weight modification

Frozen before any Task 6C-T training. Continues from `48ae25f`. Only checks have run so far (profiling and end-to-end smoke tests; `runs6ct/cpu_ledger_checks.json`).

**Preserved verdict:** Task 6C-R configuration C **did not pass** the 6C-R criteria (it failed H3). That verdict is unchanged. Its fixed-task evidence (residual 0.018, cos 0.992, healthy internal gradients, network ablations) is the reason for testing transferable meta-learning, as you decided, and it is not a pass.

**Question:** does the stabilised gradient-informed generator learn **task-dependent, transferable** weight-modification strategies on fresh tasks? This task does **not** test inference-compute reduction or recursive self-improvement. Adaptation speed is secondary.

## Amendments before execution (reviewer approval of `2e34031`; pushed before any training)

- **T1. The constant-correction index** ‖mean vector‖ / mean ‖vector‖ = 1 means the per-task learned corrections are **positively aligned**, pointing the same way. It does **not** mean identical magnitudes. Correction-magnitude variability across tasks (the coefficient of variation of the learned-component norms) is reported next to directional and sign-pattern diversity.
- **T2. Gradient-free is not feedback-free:** G0 receives no explicit gradients, but it does receive the **support residuals**, as its task representation and regression statistics, plus its own update history. A good G0 result therefore shows learning from error feedback without gradients, not learning without feedback.
- **T3. Failure mechanisms are hypotheses** unless the diagnostics establish them directly. In particular, a failure is **not** attributed to coordinate-wise representational limits merely because the other suspected causes were ruled out. Such an attribution needs positive evidence (for example, a direction-recovery deficit that remains when optimisation, saturation and the gradient approximation are controlled for). Otherwise the cause is reported as unresolved.
- **Selection fallback** (restated): if every meta-lr candidate for a variant is unhealthy, this is reported prominently. The finite fallback run is **diagnostic only** and is never described as healthy.

## 1. Environment (unchanged from Task 6C)

- **Model and edits:** a frozen 8×8 W₀; hidden rank-1 edits with relative norm ρ ~ U(0.2, 0.4), inside τ = 0.5.
- **Data:** 16 support and 64 independent evaluation inputs per task; noise-free targets; full-rank support.
- **Analytical solution and checks:** an analytical least-squares solution; attainability and isolation checks (`runs6c/env_validity.json`).
- **Splits:** separate task streams for train, val_in, val_out, val_unstr, test_in, test_out and test_unstr.
- **Family-overlap caveat (unchanged):** F_test overlaps F_train. The input subspaces share a direction within 13.9° (singular values 0.971, 0.626, 0.437), and the output subspaces 0.854, 0.434, 0.152. So **test_out is partially, not completely, unfamiliar**.

## 2. Generator and initialisation

- **Generator:** the stabilised configuration from Task 6C-R (`UpdateGenerator(..., stabilized=True)`), with **no** architectural change and **no** output-magnitude regulariser. Variants: G1, metasgd, conv_blind, G0.
- **Fresh initialisation:** every variant is trained from `torch.manual_seed(0)`, never from the 6C-R checkpoint.
- **Exact conventional equivalence at initialisation:** G1, metasgd and conv_blind equal LoRA-Adam bit-for-bit (tested).
- **lr₀** (the inner conventional rate) = the LoRA-Adam rate selected on validation at K = 8.

**Implementation changes in this task** (all numerical or diagnostic; the original path's 6B fingerprint is bit-identical):
1. **A bug fix found while preparing this task:** exact second-order meta-gradients were **NaN at exact initialisation**, for both the original and stabilised generators.
   - **Cause:** several features are identically zero there: A's first gradient, the previous update, B's initial value. Their RMS normalisation √(mean x²) has an infinite derivative at 0, which double-backward turns into NaN.
   - **Why earlier tests missed it:** they moved off initialisation before checking.
   - **Fix:** `_sqrt0`, whose forward pass is bit-identical to √ for every x ≥ 0, with a zero derivative at exactly 0.
   - **Effect:** first-order results are unaffected (features there are stop-gradient).
   - **Regression test:** `test_exact_second_order_meta_gradient_is_finite_and_correct_at_initialisation` (finite-difference agreement at initialisation).
2. **Optional learned-component vector logging** for the diversity diagnostics. It has no effect on updates (tested).
3. **`srsi_meta/transfer.py`:** the health rules, selection rule and diagnostics below.

## 3. Revised prospective health criteria (`transfer.health_6ct`)

Monitor: a fixed **validation** task (val_in/0) is probed every 25 meta-steps.

| id | rule |
|---|---|
| R1 (mandatory) | finite parameters, activations, updates, losses and gradients at every check, and no non-finite stop |
| R2 (failure; only for variants that use the internal network: G1, conv_blind, G0) | not (network meta-gradient < 1e-6 while the probe residual is ≥ 0.01) in ≥ 3 consecutive checks from step 10 |
| W (warnings only) | persistent widespread output saturation (> 50% of outputs with bound derivative < 0.01 in ≥ 3 consecutive checks); final output saturation share; final FiLM gain-bound saturation share; the individual α and σ multipliers and their maximum combined α × σ; multiplier-bound saturation |

**healthy** = R1 ∧ (R2, or not applicable). Saturation never fails a run here.

## 4. Protocol (run order; everything charges the original Task 6C training ledger)

1. **Conventional baseline tuning** (original Task 6C protocol plus amendment A1), on val_in (32 tasks) only.
   - **What is tuned:** for SGD_dense, Adam_dense, LoRA_SGD and LoRA_Adam, the rate for each K ∈ {1, 2, 4, 8, 16} from the original grids.
   - **Bounded extension:** at most two half-decade points beyond a selected boundary.
   - **Comparator:** the primary conventional comparator is chosen by validation score at K = 8 (A5).
   - **Analytical methods** (no tuning): projected-gradient step with exact line search, the least-squares oracle, and the rank-1 oracle.
2. **Meta-learning-rate pilot** (validation only):
   - **Runs:** for **each** variant, meta-lr ∈ {1e-3, 3e-3, 1e-2}, 300 meta-steps, meta-batch 8, K = 8, from identical fresh initialisation, on the identical train task stream (index = step × 8 + j).
   - **Schedule:** 5% warm-up and cosine over 300 steps.
   - **Score:** the val_in (32 tasks) mean normalised residual at K = 8.
   - **Selection** (`select_meta_lr`): the lowest validation residual among **healthy** candidates; ties go to the smaller rate. If none is healthy, take the lowest finite candidate and flag it.
   - **Fairness:** every variant gets the same three candidates. Test data is not touched.
3. **Main meta-training:**
   - **Runs:** each variant at its selected rate, 1,500 meta-steps, meta-batch 8, K = 8.
   - **Data:** fresh tasks every step; the identical stream across variants; independent outer evaluation examples.
   - **Objective (original 6C):** eval MSE(8)/frozen + 0.25 · eval MSE(1)/frozen + 0.1 · update-magnitude + 0.01 · update-smoothness.
   - **Optimiser:** AdamW (0.9, 0.95), 5% warm-up then cosine to 5%, clip 1.0.
   - **Checkpointing:** a resumable checkpoint every 50 steps. **The final checkpoint is evaluated**, with no early stopping.
4. **Held-out evaluation:**
   - **Splits and horizons:** 100 tasks each in test_in, test_out and test_unstr; K ∈ {0, 1, 2, 4, 8, 16}.
   - **Methods:** every method above, plus the support-shuffle control (G1).
   - **Equal wall-clock:** with floor allocation, using the measured cost (G1 3.41 ms against LoRA-Adam 0.61 ms and Adam_dense 0.53 ms per K = 8 adaptation): about 44 and 51 updates, capped at 64.
   - **Metrics:** normalised residual, recovery error, cos to ΔW*, cos to the same-K LoRA-Adam edit, component norms, saturation and latency.
5. **Task-dependence diagnostics** (§6), on the same held-out tasks, after the final evaluation.
6. **First- vs exact second-order** (G1, K = 2, at G1's selected meta-lr):
   - **Equal tasks:** two runs of 1,500 meta-steps from identical initialisation and stream.
   - **Equal compute:** a second-order run on the same 1,500-step schedule, stopped when its CPU time matches the first-order run.
   - **Gradient comparisons:** first- vs second-order meta-gradients at the end of each run (16 val_in tasks): cosine, relative error, per group.
   - **Evaluation:** test_in at K = 2 and 8, with paired CIs.
   - **"Materially helps":** a ≥ 10% relative residual reduction at K = 2 with a paired CI excluding 0, at both equal tasks **and** equal compute.
7. **Rank-4 extension** (secondary): run only if G1 passes C1 and C2 **and** ≥ 600 CPU-s remain. Otherwise it is not run.

## 5. Success criteria (unchanged from Task 6C: C1–C5; test_in, K = 8, 100 tasks)

| id | criterion |
|---|---|
| C1 | G1 mean normalised residual ≤ 0.20 |
| C2 | G1 ≤ 0.8 × the validation-selected best conventional baseline's test residual |
| C3 | paired task-level 95% CI of (best conventional − G1) has lower bound > 0 |
| C4 | paired 95% CI of (metasgd − G1) has lower bound > 0 |
| C5 | (1 − residual of shuffled-support G1) ≤ 0.5 × (1 − residual of G1) |

**Rules:**
- **Ceiling rule** (unchanged): if the best conventional residual is below 1e-6, C2 and C3 are reported as a ceiling.
- **Analytical methods** (projected-gradient step, oracles) are reported prominently and separately (A4). **Beating SGD or Adam is not claimed as beating optimisation in general,** and a gap to the analytical methods is reported as such.
- **Single seed:** one meta-training seed; task-level CIs only. This is preliminary evidence, not robust multi-seed generalisation.

## 6. Task-dependence diagnostics (reported evidence, **not** success thresholds; `srsi_meta/transfer.py`)

All of these are computed on test_in, test_out and test_unstr.

- **A. Support-target shuffle (100 tasks; G1 and LoRA-Adam):** the residual with shuffled support, and cos(edit from the original support, edit from the shuffled support).
- **B. Cross-task transfer** (the first 30 tasks; G1, metasgd, LoRA-Adam):
  - the 30 × 30 matrix M[i][j] = task j's residual under the edit from task i's support;
  - mean matched (diagonal) vs mismatched (off-diagonal) residual;
  - the share of pairs (i, i + 1) where matched beats mismatched;
  - the share of tasks whose best edit is their own.
- **C. Directional diversity (100 tasks; G1 and LoRA-Adam):**
  - the mean pairwise |cos| of true edits and of generated edits;
  - mean cos(generated, own true edit) vs mean |cos(generated, unrelated true edits)|.
  - For G1's learned residual component (last inner step): the mean pairwise |cos|, sign-pattern Hamming diversity, and a **constant-correction index** ‖mean vector‖ / mean ‖vector‖. An index of 1 means the same correction on every task.
- **D. Network ablations (100 tasks; G1, conv_blind, G0):**
  - forward-only runs: full; o₂ = 0 (no learned residual); o₁ = 0 (no step modulation); both zero (learned step sizes only);
  - compared against the independently meta-trained metasgd.

**Interpretation rule** (fixed now): a learned *algorithm* is claimed only if G1's edits are task-specific. That requires:
- matched residual clearly below mismatched;
- alignment with the own true edit well above unrelated true edits;
- a constant-correction index well below 1;
- a positive network contribution beyond step sizes, from both the ablations and C4.

A nonzero internal gradient or a fixed-task fit is not evidence of one.

## 7. If G1 fails to generalise

**First distinguish the possible causes, using the logged evidence:**
- **memorised fixed patterns:** high constant-correction index, matched ≈ mismatched;
- **failure to exploit gradients:** G1 ≈ G0 or conv_blind, and ablations showing no network contribution;
- **insufficient optimisation:** validation curve still falling, or a large training–validation gap;
- **harmful saturation:** the W warnings together with stalled curves;
- **the first-order approximation:** the meta-gradient discrepancy (stage 6);
- **coordinate-wise limits:** only with positive evidence (amendment T3), never by elimination; otherwise reported as unresolved.

**Then stop for review.** No architectural change (including rank-component pooling) is made in this task.

## 8. Compute (CPU only; GPU 0)

**Training ledger:** the **original Task 6C ledger** `runs6c/cpu_ledger.json`, cap 1,800 CPU-s. 1.31 s were used before 6C-T (the Task 6C overfit check), leaving **1,798.7 s**.

**Profile** (`runs6ct/profile.json`, 1 thread):
- **Per K = 8 adaptation:** G1 3.41 ms, conv_blind 3.34 ms, G0 3.30 ms, metasgd 1.07 ms, LoRA-Adam 0.61 ms.
- **First-order meta-step (8 tasks):** 47.6 ms at K = 8, 13.6 ms at K = 2.
- **Exact second-order meta-step (K = 2):** 24.1 ms.

| stage | estimate (CPU-s) |
|---|---|
| baseline tuning | about 15 |
| meta-lr pilot (12 runs × 300 steps) | about 160 |
| main training (4 × 1,500 steps) | about 250 |
| held-out evaluation | about 45 |
| task-dependence diagnostics | about 25 |
| first- vs second-order (first-order 1,500 + second-order 1,500 + equal-compute second-order, comparisons, evaluation) | about 80 |
| **planned total** | **about 575** |
| reserve: rank-4 (conditional) | ≤ 400 |

- **Order:** tuning → pilot → selection → main training → evaluation → diagnostics → first vs second order → (rank-4). If the cap would be exceeded, stop after the highest-priority completed stage and report. **The budget is not extended.**
- **Other ledgers:** checks go to `runs6ct/cpu_ledger_checks.json` (9.5 s used at freezing). Task 6C-R keeps its own ledger (11.03 s).
- **Cumulative project compute** is reported in the final report.

## Addendum R4: rank-4 scope (written after the primary stages, before any rank-4 run)

The rank-4 condition was met: G1 passed C1 and C2 at d = 8, and 1,298 of 1,800 CPU-s remained. This addendum fixes the scope **before** any rank-4 result exists.

- **Environment:** the original Task 6C definition (TASK6C_PREREG §7): d = 16, r = 4, n_S = 32. Every other EnvConfig field is unchanged, including m = 3. **Consequence:** structured (in-family and out-of-family) hidden edits have rank ≤ 3; unstructured ones have rank 4. Validity is checked first (`--rank4 validate`); an invalid environment ends the extension.
- **Cost:** profiled at rank 4 (`runs6ct/rank4/profile.json`), every per-step cost is 1.2–1.4× the d = 8 cost. The full protocol (four variants) is estimated at about 645 CPU-s, above the 400 CPU-s reserve.
- **Scope, in order:** validate → conventional tuning → pilots for **G1 and metasgd** (the two variants that C1–C5 require) → selection → main training of G1 and metasgd → evaluation (C1–C5, analytical methods) → diagnostics → first vs second order, only if the remaining reserve covers its estimate. **conv_blind and G0 are not run at rank 4.**
- **Budget enforcement:** every rank-4 stage charges the original Task 6C ledger, with the kernel watchdog cap set to (used at rank-4 start) + 400 (`runs6ct/rank4/reserve.json`). The reserve is not extended.
- **Unchanged:** all protocol settings (pilot candidates and steps, 1,500 main steps, K = 8, sizes, selection and health rules, C1–C5) are as for d = 8. Rank-4 results are **secondary** and do not alter the primary verdict.

**Recorded discrepancy (found here, not a protocol change):** §4.4 and §8 quote G1 = 3.41 ms per K = 8 adaptation from the first profile run. The profile was rerun after the `_sqrt0` fix, and the file committed in `2e34031` (which the evaluation reads) records G1 = 3.97 ms, LoRA-Adam 0.62 ms and Adam_dense 0.52 ms. The equal-wall-clock comparisons therefore used 50 (LoRA-Adam) and 60 (Adam_dense) updates rather than about 44 and 51. A post-hoc sensitivity check at 44 and 51 is reported.
