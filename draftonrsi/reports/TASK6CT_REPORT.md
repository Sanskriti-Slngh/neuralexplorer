# Task 6C-T report: transferable learned weight modification

Executed from `aa4f337` (the preregistration plus amendments T1–T3), on CPU only, with no GPU use. Every preregistered stage ran, and so did the conditional rank-4 extension (scope fixed in addendum R4 before it ran). The Task 6C-R verdict is unchanged: configuration C **failed** H3 there, and nothing here revisits it.

## 1. Verdict

**At d = 8, r = 1, the meta-trained gradient-informed generator G1 passes all five preregistered criteria (C1–C5) on 100 held-out in-family tasks at K = 8.** It also meets every condition of the preregistered interpretation rule for a *task-specific* learned update. The rank-4 extension (secondary) passes C1–C5 as well, with a smaller margin.

| | d = 8, r = 1 (primary) | d = 16, r = 4 (secondary) |
|---|---|---|
| G1 mean normalised residual, test_in, K = 8 | **0.037** | **0.057** |
| C1: G1 ≤ 0.20 | pass | pass |
| C2: G1 ≤ 0.8 × best conventional (SGD_dense, selected on validation) | pass (0.037 vs 0.156) | pass (0.057 vs 0.081; threshold 0.065) |
| C3: paired CI of (SGD_dense − G1), lower bound > 0 | pass: 0.119 [0.098, 0.140] | pass: 0.024 [0.013, 0.035] |
| C4: paired CI of (metasgd − G1), lower bound > 0 | pass: 0.374 [0.333, 0.417] | pass: 0.200 [0.184, 0.217] |
| C5: shuffled support removes ≥ half of G1's improvement | pass (shuffled residual 4.32, worse than no edit) | pass (3.88) |

**Read these limits first:**

1. **Analytical methods (A4).** The rank-r least-squares oracle reaches about 0 (1e-30) on every split, so G1's residual of 0.037 is 0.037 [0.029, 0.046] above the analytical optimum. The one-shot projected-gradient step with exact line search reaches 0.362, and G1 beats it by 0.325 [0.295, 0.356]. **G1 beats tuned iterative optimisers at an equal number of updates. It does not match the closed-form solution of this linear problem.**
2. **Equal compute.** A G1 update costs about 6.4× a LoRA-Adam update (3.97 vs 0.62 ms per K = 8 adaptation). At equal wall-clock, the conventional optimisers are about **10× more accurate**: LoRA-Adam with 50 updates reaches 0.003, and Adam_dense with 60 updates 0.002, against G1's 0.037. The same holds at rank 4 (0.002 and 0.001). **This environment gives no evidence that the learned updater reduces computation at matched accuracy. At matched compute it is clearly worse.**
3. **Training horizon.** G1's advantage is concentrated at its training horizon, K = 8. At K = 2 it is much *worse* than SGD_dense, by 0.40 [0.33, 0.47]. It remains better at K = 16 on d = 8, and is tied at rank 4.
4. **Rank-4 out-of-distribution failure.** On rank-4 *unstructured* tasks, G1 (0.165) is **worse** than SGD_dense (0.074), by −0.091 [−0.105, −0.079]. Those edits are rank 4, while every meta-training task was a rank-≤3 structured edit; see §9.
5. **One meta-training seed.** All CIs are over tasks only, and seed variance is unmeasured.
6. **Comparator rank.** SGD_dense is full-rank, not rank-matched. Against the rank-matched LoRA-Adam, G1 is better by 0.23 [0.21, 0.26].

## 2. What ran, compute and power

| stage | CPU-s | notes |
|---|---|---|
| conventional tuning (validation only) | 1.96 | ledger: original 6C `runs6c/cpu_ledger.json` |
| meta-lr pilots (4 variants × 3 rates × 300 steps) | 140.6 | |
| main training (4 × 1,500 steps) | 233.6 | |
| held-out evaluation | 26.0 | |
| diagnostics A–D | 21.5 | |
| first vs second order (K = 2) | 79.2 | |
| **primary total** | **≈ 500.4** | plus 1.31 from the earlier 6C overfit check, giving 501.74 |
| rank-4 (validate, tune, 2 pilots, 2 trainings, eval, diag, first vs second order) | 319.3 | 400 reserve, cap enforced by the kernel watchdog (`runs6ct/rank4/reserve.json`) |
| **Task 6C ledger final** | **821.0 / 1,800** | not extended |
| checks (profiles, smoke, post-hoc) | 15.8 / 300 | `runs6ct/cpu_ledger_checks.json` |

**GPU:** 0. **Cumulative project compute** (all draftonrsi ledgers): about 4.4 GPU-hours (Apple M5 MPS, Tasks 1–6B only) and about 2,620 CPU-seconds.

**Power (one-time battery exception):**
- **Logging:** `runs6ct/power_log.jsonl` has 171 records, taken before and after every stage and every 20 s in between, from 15:14 to 15:55.
- **What it shows:** battery power throughout, falling from 100% to 96%. Low Power Mode was never on, no thermal, performance or CPU-power warning was ever recorded, and no pause condition fired.
- **Latency:** the latency profiles were taken before the battery exception (the primary profile, `2e34031`) and on battery at 100% (the rank-4 profile). The power state is recorded for both.

## 3. Conventional baselines (validation only; selected rates and validation residual)

| method | K = 1 | K = 2 | K = 4 | K = 8 | K = 16 |
|---|---|---|---|---|---|
| SGD_dense | 3 / 0.336 | 3 / 0.213 | 3 / 0.147 | 1 / **0.115** | 1 / 0.046 |
| Adam_dense | 0.03 / 0.788 | 0.1 / 0.513 | 0.1 / 0.388 | 0.1 / 0.233 | 0.1 / 0.106 |
| LoRA_SGD | 9.49 / 0.944 | 9.49 / 0.667 | 3 / 0.649 | 3 / 0.245 | 3 / 0.132 |
| LoRA_Adam | 0.1 / 0.972 | 0.3 / 0.797 | 0.3 / 0.455 | 0.3 / 0.246 | 0.1 / 0.093 |

- **Grid edges:** no final selection is at a grid edge. 9.49 is the first bounded-extension point.
- **Primary comparator (A5):** SGD_dense, chosen by validation score at K = 8.
- **Generator inner rate:** lr₀ = LoRA-Adam's rate at K = 8, which is 0.3.
- **Rank 4:** SGD_dense 3.0 at every K, with validation score 0.081 at K = 8; lr₀ = 0.1.

## 4. Meta-learning-rate pilots and numerical stability at lr₀ = 0.3

You flagged lr₀ = 0.3 (against 0.01 in 6C-R) as a stability risk.

**Every one of the 12 primary pilots (and the 6 rank-4 pilots) was finite and healthy.** That is: R1 (finite parameters, activations, updates, losses and gradients at every check) held, and R2 (no persistent internal-gradient collapse) held wherever it applies. **No variant had all candidates unhealthy, so the fallback was never used.**

| variant | val residual at 1e-3 / 3e-3 / 1e-2 | selected | final FiLM-gain saturation share at 1e-3 / 3e-3 / 1e-2 |
|---|---|---|---|
| G1 | 0.123 / 0.064 / **0.051** | 1e-2 | 0.07 / 0.41 / 0.86 |
| metasgd | 0.217 / **0.199** / 0.229 | 3e-3 | – (no network) |
| conv_blind | **0.149** / 0.255 / 0.170 | 1e-3 | 0.01 / 0.20 / 0.83 |
| G0 | **0.9999** / 1.0000 / 0.9999 | 1e-3 (tie-level differences) | 0 / 0 / 0.25 |

**Stability observations (warnings, not failures, under the prospective rules):**
- **FiLM gain saturation** rises steeply with the meta-learning rate: G1 at 1e-2 ends with 86% of FiLM gain units at the bound.
- **Probe residual** on the monitored validation task oscillates at the higher rates. For G1 at 1e-2 it moved between 0.09 and 0.34 across checks, so single-task probes are noisy.
- **No saturation** of the output bound (o₁, o₂) or the multiplier bound in any pilot.
- **G1 selects the largest rate.** The preregistration fixes three candidates with no extension, so whether a still larger rate would do better is untested.

## 5. Main meta-training (1,500 steps; final checkpoint evaluated)

| variant | meta-lr | val_in residual, K = 8 | healthy | warnings at end |
|---|---|---|---|---|
| G1 | 1e-2 | 0.034 | yes | **persistent widespread output saturation** (56% of outputs at the bound at the end); FiLM gain saturation 100%; α × σ max 0.67 |
| metasgd | 3e-3 | 0.429 | yes (R2 n/a) | none |
| conv_blind | 1e-3 | 0.447 | yes | FiLM gain 22%; trust-region saturation in 72% of K = 8 test adaptations |
| G0 | 1e-3 | 1.000 | yes | none |

**What the training curves show:**
- **G1:** the full meta-objective (training-task means over 150-step windows) falls steadily, 0.54 → 0.27, with no sign of instability.
- **metasgd and conv_blind:** the full meta-objective first falls and then **rises**: metasgd 0.47 → 0.68, conv_blind 0.49 → 0.89 → 0.75. Both end worse than their own 300-step pilots (validation 0.199 → 0.429 and 0.149 → 0.447).
  - **Hypothesis (not established):** the 300-step pilot, whose cosine schedule decays within 300 steps, picked rates too high for the 1,500-step schedule.
  - **Effect on C4:** this weakens the C4 comparator, so it was checked post hoc (§10). C4 does not depend on it.
- **G1's output saturation:** G1 has the best results despite persistent output saturation. Whether the saturation is harmless or limits G1 further is unresolved.

## 6. Held-out evaluation (100 tasks per split; mean normalised residual)

| method | test_in K = 1 / 2 / 4 / 8 / 16 | test_out K = 8 | test_unstr K = 8 |
|---|---|---|---|
| frozen | 1.000 | 1.000 | 1.000 |
| **oracle_ls_rank_r (analytical)** | **≈ 0 (1e-30)** | ≈ 0 | ≈ 0 |
| **projected_gradient_step (analytical, 1 step)** | **0.362** | 0.310 | 0.339 |
| SGD_dense | 0.404 / 0.288 / 0.279 / 0.156 / 0.066 | 0.123 | 0.150 |
| Adam_dense | 0.788 / 0.509 / 0.390 / 0.217 / 0.105 | 0.222 | 0.235 |
| LoRA_SGD | 0.984 / 0.713 / 0.720 / 0.348 / 0.134 | 0.352 | 0.253 |
| LoRA_Adam | 0.986 / 0.801 / 0.473 / 0.269 / 0.089 | 0.261 | 0.277 |
| **G1** | 0.945 / 0.691 / 0.296 / **0.037** / 0.016 | **0.038** | **0.040** |
| metasgd | 0.984 / 0.924 / 0.738 / 0.411 / 0.140 | 0.392 | 0.373 |
| conv_blind | 0.974 / 2.155 / 1.894 / 0.445 / 2.121 | 0.566 | 0.513 |
| G0 | 1.000 at every K | 1.000 | 1.000 |
| **LoRA_Adam, equal wall-clock (K = 50)** | **0.003** | 0.004 | 0.004 |
| **Adam_dense, equal wall-clock (K = 60)** | **0.002** | 0.002 | 0.002 |

**Paired comparison of G1 with SGD_dense at K = 8 on the other splits:**
- **test_out:** 0.085 [0.066, 0.104];
- **test_unstr:** 0.110 [0.093, 0.127].

**test_out** is only partially unfamiliar at d = 8 (family-overlap caveat).

**Other observations:**
- **G1 extrapolates** to K = 16 (0.016) beyond its training horizon.
- **conv_blind is unstable away from K = 8:** residual above 2 at K = 2 and 16, worse than no edit.
- **G1's update direction:** its edits align with LoRA-Adam's same-K edit at cos 0.87, and with the true edit at 0.986.

## 7. Task-dependence diagnostics (reported evidence; interpretation rule fixed in advance)

| diagnostic (d = 8; test_in / test_out / test_unstr) | G1 | LoRA-Adam | metasgd |
|---|---|---|---|
| **A.** residual with support targets shuffled | 4.32 / 4.25 / 4.25 | 4.34 / 4.25 / 4.17 | – |
| **A.** cos(edit, shuffled-support edit) | −0.02 / −0.03 / −0.03 | −0.02 / −0.03 / −0.02 | – |
| **B.** cross-task, matched vs mismatched residual | 0.035 vs 2.05 / 0.057 vs 2.14 / 0.028 vs 2.12 | 0.27 vs 1.95 / 0.26 vs 1.86 / 0.25 vs 2.04 | 0.35 vs 1.89 / 0.37 vs 2.08 / 0.39 vs 2.10 |
| **B.** share of tasks whose best edit is their own | 0.97 / 0.93 / 1.00 | 0.97 / 0.90 / 1.00 | 0.93 / 0.90 / 1.00 |
| **C.** cos with own true edit vs mean \|cos\| with unrelated true edits | 0.986 vs 0.244 / 0.982 vs 0.245 / 0.982 vs 0.084 | 0.873 vs 0.225 / 0.870 vs 0.226 / 0.864 vs 0.084 | – |
| **C.** pairwise \|cos\|: true edits vs generated edits | 0.247 vs 0.242 / 0.248 vs 0.242 / 0.084 vs 0.084 | 0.247 vs 0.208 / … | – |

**G1's learned residual component** (last inner step):
- **constant-correction index:** 0.143 / 0.090 / 0.115;
- **magnitude coefficient of variation (CV) across tasks:** 0.29 / 0.31 / 0.29 (T1);
- **sign-pattern Hamming diversity:** 0.49 / 0.50 / 0.49;
- **pairwise \|cos\|:** 0.28.

The index is ‖mean‖ / mean ‖·‖, so 1 would mean positively aligned corrections (T1). At 0.09–0.14, the learned corrections point in task-dependent directions, with moderately varying magnitudes.

**D. Network ablations (forward only; test_in / test_out / test_unstr):**

| setting | G1 | conv_blind | G0 |
|---|---|---|---|
| full | 0.037 / 0.038 / 0.040 | 0.445 / 0.566 / 0.513 | 1.0 |
| o₂ = 0 (no learned residual) | 0.464 / 0.492 / 0.398 | 0.269 / 0.261 / 0.277 | 1.0 |
| o₁ = 0 (no step modulation) | 0.055 / 0.073 / 0.068 | = full | 1.0 |
| learned step sizes only | 0.197 / 0.197 / 0.211 | 0.269 / 0.261 / 0.277 | 1.0 |
| independently trained metasgd | 0.411 / 0.392 / 0.373 | | |

**Interpretation rule (§6 of the preregistration):** all four conditions hold for G1.
1. Matched residual is far below mismatched.
2. Alignment with the own true edit (0.98) is far above unrelated edits (0.24).
3. The constant-correction index (≤ 0.14) is well below 1.
4. The network contributes beyond step sizes: removing the learned residual raises the residual from 0.037 to 0.46, and C4 passes.

**What this does *not* establish:**
- **Gradient-driven task-specificity:** matched ≪ mismatched holds equally for LoRA-Adam and metasgd. That part of the task-specificity comes from the gradients themselves, not from anything learned. The evidence that the *learned* component is task-specific is the low constant-correction index, the ablation, and G1's higher own-edit alignment than LoRA-Adam (0.986 vs 0.873).
- **conv_blind:** its gradient-blind residual is **harmful** on held-out tasks. Removing it improves the residual from 0.445 to 0.269.

## 8. Gradient-free variant G0 (gradient-free is not feedback-free, T2)

G0 sees no explicit gradients. It does receive the support residuals, the regression statistics and its own update history. Across all pilots and the main run, **it learned to make essentially no edit.**
- **Edit size:** relative edit norm 2e-4, cosine to the true edit about 0, residual 1.000 at every K and on every split.
- **Factor updates (post hoc, §10):** its factor updates are not zero. A moves substantially (‖A − A₀‖ = 0.53, about the size of ‖A₀‖ = 0.54), while B stays near 0 (‖B‖ = 0.022), so ΔW = B·A ≈ 0.
- **Gradients:** its internal meta-gradient never collapsed, so it was meta-learning rather than stuck.

**Hypotheses, not established:**
- With only error feedback, the meta-optimum G0 found was to suppress the edit rather than guess a direction.
- One possible reason is architectural. Per-coordinate features carry no signed per-row error signal, and the residual context reaches coordinates only through per-slot FiLM. That is a hypothesis only. No diagnostic here tests whether a different design could use the error feedback.

So this result says only that this G0 did not learn from error feedback in this environment. It does not say that learning without gradients is impossible.

## 9. Rank-4 extension (secondary; d = 16, r = 4, n_S = 32; addendum R4)

- **Variants:** G1 and metasgd only. conv_blind and G0 were not run (budget; scope fixed before running).
- **Environment:** valid. Structured edits have rank ≤ 3 (m = 3, unchanged), and unstructured edits are rank 4.
- **Family overlap:** the train and test families overlap less than at d = 8. Output-subspace singular values are 0.51, 0.29 and 0.23; input-subspace values 0.77, 0.63 and 0.01. So test_out here is more unfamiliar than at d = 8.

| test, K = 8 | G1 | SGD_dense | LoRA_Adam | metasgd | equal wall-clock LoRA_Adam (K = 60) / Adam_dense (K = 64) | projected-gradient step |
|---|---|---|---|---|---|---|
| test_in | **0.057** | 0.081 | 0.189 | 0.257 | 0.002 / 0.001 | 0.362 |
| test_out | **0.050** | 0.071 | 0.178 | 0.234 | 0.002 / 0.001 | 0.342 |
| test_unstr | 0.165 | **0.074** | 0.264 | 0.345 | 0.003 / 0.001 | 0.352 |

- **C1–C5:** all pass on test_in (§1).
- **test_out:** G1 beats SGD_dense by 0.021 [0.013, 0.029], so the in-family result carries over to the less-overlapping test family.
- **test_unstr:** G1 is significantly **worse** than SGD_dense, by −0.091 [−0.105, −0.079], though still better than rank-matched LoRA-Adam by 0.099 [0.082, 0.117]. These tasks are the only ones whose edit rank (4) exceeds every meta-training edit (≤ 3).
  - **Hypothesis, not established:** G1 has adapted to the rank structure of the training distribution.
- **K = 16:** G1 and SGD_dense are tied on all three splits.

**Diagnostics at rank 4:**
- **constant-correction index:** 0.27 / 0.25 / 0.19; magnitude CV 0.15 / 0.15 / 0.10;
- **alignment with own vs unrelated true edits:** 0.97 vs 0.27 / 0.98 vs 0.27 / 0.91 vs 0.05;
- **ablations (test_in):** full 0.057; o₂ = 0 gives 0.484; step sizes only 0.193.

Every condition of the interpretation rule holds again.

**First vs second order at rank 4 (K = 2):**
- **equal tasks:** second minus first is −0.012 [−0.021, −0.004], about 3% relative; below the 10% threshold;
- **equal compute:** +0.008 [−0.003, 0.018].
- **Verdict:** not material.

## 10. First- vs exact second-order (d = 8, G1, K = 2, meta-lr 1e-2)

| | K = 2 | K = 8 |
|---|---|---|
| first order, 1,500 steps (20.8 s) | 0.303 | 0.074 |
| exact second order, 1,500 steps (35.8 s) | 0.319 | 0.176 |
| exact second order at equal compute (871 steps) | 0.351 | 0.185 |

- **Paired differences at K = 2 (second − first):**
  - equal tasks: +0.016 [−0.005, 0.037];
  - equal compute: +0.048 [0.029, 0.068].
- **Verdict:** **exact second-order meta-gradients did not materially help**. They were indistinguishable on equal tasks and worse at equal compute. Both runs were healthy.
- **Meta-gradient agreement:** at the end of the first-order run, the cosine between first- and second-order meta-gradients is 0.81. Per parameter group it ranges from 0.76 (FiLM) and 0.80 (coord1) up to 1.00 (step sizes), with relative error 0.23–0.71.
- **Context-network gradients collapsed in the second-order run:**
  - FiLM gain saturation reached 100%;
  - at its end, the second-order meta-gradient was 1e-11 to 1e-9 for the context-network groups (encoder summary, context layers, slot embedding, their LayerNorms) and 3e-8 for FiLM, while the coordinate-network groups kept gradients of 0.2–0.6.
  - R2 tests the whole network and passed, so this is a warning-level observation.
  - Whether saturation causes the worse K = 8 transfer is a **hypothesis**.

## 11. Post-hoc checks (after all preregistered stages; `scripts/task6ct_posthoc.py`, `runs6ct/posthoc.json`)

1. **Equal wall-clock sensitivity to the profile discrepancy (§12).**
   - LoRA-Adam at K = 44: 0.006 / 0.006 / 0.007 (test_in / test_out / test_unstr).
   - Adam_dense at K = 51: 0.004 / 0.004 / 0.005.
   - The conclusion is unchanged: conventional optimisers are about 6–9× more accurate than G1 at equal compute.
2. **G0 factor norms:** see §8.
3. **Does C4 depend on metasgd's late-training degradation?** The 300-step pilot checkpoints were scored on test_in at K = 8 (selection is not revisited):
   - metasgd: 0.229 / **0.200** / 0.246 at 1e-3 / 3e-3 / 1e-2;
   - conv_blind: 0.170 / 0.271 / 0.169.
   - G1 beats the best metasgd checkpoint by 0.163 [0.144, 0.184], and the best conv_blind by 0.132 [0.111, 0.154].
   - **C4 does not depend on the degradation.**

## 12. Deviations and discrepancies

- **Profile numbers.** The preregistration text (§4.4 and §8) quoted G1 = 3.41 ms from the first profile run. The profile was rerun after the `_sqrt0` fix, and the committed file in `2e34031` reads 3.97 ms. The evaluation read the committed file, so it used 50 and 60 equal-wall-clock updates instead of about 44 and 51. Sensitivity is in §11.1; the conclusion is unaffected. This was recorded in addendum R4 before rank-4 ran.
- **Rank-4 scope.** G1 and metasgd only, fixed in addendum R4 before running, because the full protocol was estimated at 645 CPU-s against the 400 reserve.
- **New run infrastructure, no protocol changes.**
  - `scripts/task6ct_power.py` and `scripts/task6ct_run.sh` handle power logging and pausing.
  - A `--rank4` switch selects the rank-4 config and output folder.
  - `trained_variants()` lets eval and diag run on the variants that exist.
  - The primary eval and diag ran before this change, with all four variants.
- **Architecture:** no change.

## 13. What this shows and does not show

**Shows** (single seed, linear identifiable environment):
- A gradient-informed coordinate-wise generator can be meta-trained to produce task-specific, transferable weight edits. At a fixed number of updates (K = 8), these beat tuned SGD, Adam and LoRA variants on held-out tasks from both the training family and a partially overlapping family, and on rank-1 unstructured tasks.
- The learned residual is essential to this: without it the residual rises from 0.037 to 0.46.
- Learned step sizes alone (metasgd) do not explain it.

**Does not show:**
- **Compute efficiency:** at matched compute, plain optimisers are about 10× more accurate. Inference-compute reduction is not demonstrated, and in this environment is contradicted.
- **Parity with analytical solvers.**
- **Robustness across horizons:** G1 is much worse at K ≤ 2, and conv_blind is unstable away from K = 8.
- **Robustness across edit ranks:** G1 fails on the rank-4 unstructured split.
- **Robustness across seeds.**
- **Learning from error feedback without gradients:** G0 learned to make no edit.
- **Any benefit from exact second-order meta-gradients.**

No reasoning-model experiment, speculative verification or recursive self-modification was launched.

## 14. Files

| path | contents |
|---|---|
| `runs6ct/B_tune.json` | baseline tuning results |
| `runs6ct/pilot_*.json`, `runs6ct/pilot_selection.json` | pilots with curves, monitors and health; selection |
| `runs6ct/main_*.json` | main-run logs, curves, monitors and health |
| `runs6ct/eval.json` | task-level rows for every method, split and K; criteria |
| `runs6ct/diag.json` | diagnostics A–D, task-level |
| `runs6ct/fo_so.json` | first vs second order: logs, gradient comparisons, rows |
| `runs6ct/posthoc.json` | post-hoc checks |
| `runs6ct/paired_G1_vs_conventional_all_splits.json` | paired CIs of G1 vs conventional optimisers on every split |
| `runs6ct/ckpt/` | every checkpoint (pilots, main runs, first vs second order) |
| `runs6ct/rank4/` | the same set for rank-4, plus `env_validity.json`, `profile.json` and `reserve.json` |
| `runs6c/cpu_ledger.json`, `runs6ct/cpu_ledger_checks.json` | compute ledgers |
| `runs6ct/power_log.jsonl` | power log |
