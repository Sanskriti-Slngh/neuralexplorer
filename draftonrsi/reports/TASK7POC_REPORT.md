# Task 7-PoC report: can the learned generator reduce reasoning computation through weight modifications?

**Setup:**
- **Protocol:** TASK7POC_PLAN.md and its frozen preregistration addendum (`4356816`), with base **S0** (frozen 5D-R model). S1 is a reference only.
- **Generator:** the stabilised G1, fresh initialisation, first order, rank-4 edits of the 8 block matrices, τ = 0.1, K = 4. One meta-training seed.
- **Runs:** both phases ran to completion under the preregistered rules on AC power. metasgd was skipped by the preregistered budget rule.
- **Freezing and unsealing:** all selections and deployment depths were frozen in `runs7poc/selection.json` before the single logged unseal of the sealed targets. No criterion was changed after results were seen.

## 1. Verdict

**Neither proof of concept is established.**

| claim | criteria | result |
|---|---|---|
| **Proof of concept A:** the generator reduces subsequent reasoning computation at matched accuracy | PC1 ∧ PC2 ∧ PC3 ∧ PC4 | **not met: PC1 fails** |
| **Proof of concept B:** …better than conventional adaptation with the same experience | A ∧ PC5 | **not met: PC1 and PC5 fail** |

**Criteria** (sealed test_in, 100 episodes × 64 fresh queries; α₀ = 0.8953):

| id | criterion | result |
|---|---|---|
| PC1 | T_dep(G1) ≤ T_dep(S0) − 2, accuracy at T_dep ≥ α₀ − 0.01, and W reduction ≥ 1.0 loop with CI > 0 | **FAIL.** T_dep(G1) = 7 vs T_dep(S0) = 8 (1 loop, not 2). W_S0 − W_G1 = 0.685 [0.629, 0.742], below 1.0. |
| PC2 | loop-8 accuracy, CI lower bound ≥ −0.02 vs S0 | pass: +0.030 [0.021, 0.040] |
| PC3 | retention loop-8 accuracy, CI lower bound ≥ −0.02 vs S0 | pass: +0.003 [0.001, 0.006] |
| PC4 | measured latency at T_dep(G1) < S0's at T_dep(S0) | pass, from a 1-loop saving: MPS batch 256, 0.258 vs 0.293 ms per example; CPU 1 thread, 1.78 vs 2.03 ms |
| PC5 | W_conv − W_G1 CI > 0 (conv = the validation-selected best, Adam_dense) | **FAIL:** −0.307 [−0.391, −0.220]. Dense Adam is better than G1. |

**Accuracy trade-off (approval item 1):** test accuracy of G1 at its deployment depth (7) is 0.924. S0's at its depth (8) is 0.912. The paired difference is **+0.012 [0.004, 0.021]**. The 1-loop saving therefore costs no accuracy.

**In plain terms:**
- **G1 does reduce computation, but only slightly:** its weight edits let the network reach S0's accuracy target one loop earlier, with higher accuracy and no retention loss. That is a real but small effect: about 12.5% of loops and 12% of measured latency.
- **It misses the preregistered 2-loop and 1.0-wrong-loop thresholds.**
- **It is no better than conventional adaptation:** it performs like LoRA-Adam (W 3.84 vs 3.85), and dense Adam is better (3.53).
- **The edit space allows much more:** a single constant rank-4 edit (C1), trained on exactly the same episodes, queries and retention data, reaches the target at **loop 4** (W 1.94). The edit space can express large depth reductions; the per-episode generator did not find them (§5).

## 2. Phase 1 gates (all passed)

| gate | result |
|---|---|
| Gate O, attainability | S0's W on the fixed episodes = 4.36 ≥ 1.0: attainable |
| **Gate O, overfit check on S0** | **pass.** W 4.36 → 3.30 on the outer query sets (−1.06 loops; criterion ≥ 1.0). acc(8) +0.023; healthy. On fresh queries from the same episodes: 4.49 → 3.52. |
| conventional tuning (S0, val_in, K = 4) | selected rates: SGD_dense 0.1, Adam_dense 1e-3, LoRA_SGD 1.0, LoRA_Adam 1e-2 (none at a grid edge). lr₀ = 1e-2. |
| meta-learning-rate pilot (150 steps) | all three candidates healthy. Val W: 4.036 (1e-3), 4.152 (3e-3), **4.033 (1e-2, selected)**. |
| correctness stop (validation) | not triggered. G1 val acc8 0.937 vs S0 0.905; val_ret under edits 0.972 vs 0.969. |

**Incident:** the first `overfit` attempt crashed at its first monitor check (2.5 GPU-s, recorded).
- **Cause:** the generator's saturation monitor converted device tensors to float64, which MPS does not support. The Task 7B GPU check had not exercised the monitor.
- **Fix:** compute those diagnostic means on CPU. This affects diagnostics only; CPU values are unchanged and updates are untouched. An MPS regression test was added.
- **Effect on the protocol:** the stage was rerun from scratch.

## 3. Results on fresh test examples

### 3.1 Accuracy at every loop and frontier summaries (test_in, 6,400 fresh queries)

| method | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 | 12 | 16 | W | T_dep (frozen on val) | acc at T_dep | oracle first-correct / sustained to 8 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| S0 | 0 | 0 | 0.018 | 0.268 | 0.600 | 0.794 | 0.882 | 0.912 | 0.906 | 0.863 | 4.53 | 8 | 0.912 | 5.20 / 5.30 |
| SGD_dense | 0 | 0.003 | 0.151 | 0.510 | 0.750 | 0.866 | 0.920 | 0.938 | 0.925 | 0.873 | 3.86 | 7 | 0.920 | 4.54 / 4.70 |
| **Adam_dense** (best conventional) | 0 | 0.020 | 0.316 | 0.623 | 0.807 | 0.881 | 0.906 | 0.914 | 0.876 | 0.790 | **3.53** | 7 | 0.906 | 4.12 / 4.23 |
| LoRA_SGD | 0 | 0.001 | 0.065 | 0.409 | 0.697 | 0.838 | 0.903 | 0.927 | 0.918 | 0.874 | 4.16 | 7 | 0.903 | 4.84 / 4.96 |
| LoRA_Adam | 0 | 0.004 | 0.174 | 0.507 | 0.752 | 0.869 | 0.915 | 0.927 | 0.916 | 0.866 | 3.85 | 7 | 0.915 | 4.52 / 4.64 |
| **G1** | 0 | 0.003 | 0.152 | 0.515 | 0.753 | 0.870 | 0.924 | **0.943** | 0.932 | 0.875 | **3.84** | **7** | 0.924 | 4.55 / 4.71 |
| C1 (constant edit, same experience) | 0.117 | 0.353 | 0.732 | 0.903 | 0.969 | 0.992 | 0.995 | 0.996 | 0.973 | 0.902 | 1.94 | 4 | 0.903 | 2.78 / 3.03 |
| C2 (C1 + LoRA-Adam) | 0.131 | 0.375 | 0.726 | 0.891 | 0.949 | 0.967 | 0.969 | 0.969 | 0.945 | 0.887 | 2.02 | 5 | 0.949 | 2.70 / 2.96 |
| S1 (reference, 4,800 full-parameter steps) | 0.424 | 0.910 | 0.994 | 0.999 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 0.998 | 0.67 | 2 | 0.910 | 1.67 / 1.68 |

- **Fraction of S1's achievable efficiency obtained by G1:** (W_S0 − W_G1) / (W_S0 − W_S1) = **0.18**.
- **Paired comparisons:** W_C1 − W_G1 = −1.90 [−1.96, −1.83]; W_Adam_dense − W_G1 = −0.31 [−0.39, −0.22].
- **Per family (W on test_in):**
  - S0: R 4.19, SH 5.30, RM 4.34, DN 4.28;
  - G1: R 3.73, SH 4.51, RM 3.58, DN 3.54;
  - LoRA_Adam: R 3.81, SH 4.36, RM 3.60, DN 3.63;
  - Adam_dense: R 3.51, SH 3.90, RM 3.50, DN 3.23;
  - C1: R 1.69, SH 2.51, RM 2.02, DN 1.54.
- **Deployable stability halting (k = 1; accuracy / mean executed loops):** S0 0.887 / 6.80; G1 0.919 / 6.45; Adam_dense 0.901 / 6.06; C1 0.989 / 5.18.

### 3.2 Unfamiliar and harder configurations (reported, not criteria)

| method | test_out (SV + SP): W / acc8 / acc at T_dep | test_hard (SH, d ≥ 14): W / acc8 / acc at T_dep |
|---|---|---|
| S0 | 5.65 / 0.809 / 0.809 | 7.29 / 0.584 / 0.584 |
| Adam_dense | 3.94 / 0.915 / 0.906 | 4.49 / 0.789 / 0.763 |
| LoRA_Adam | 4.70 / 0.899 / 0.840 | 5.56 / 0.643 / 0.597 |
| **G1** | 4.69 / 0.919 / 0.853 | 5.35 / 0.723 / 0.685 |
| C1 | 3.35 / 0.961 / **0.604** | 5.71 / 0.948 / **0.005** |
| C2 | 3.05 / 0.948 / 0.816 | 3.25 / 0.823 / 0.776 |
| S1 | 2.19 / 0.986 / 0.334 | 2.40 / 0.995 / 0.042 |

**The constant edit's depth saving does not transfer to long paths:** at its frozen depth (4), C1 is at 0.005 on test_hard. It does reach 0.948 by loop 8. G1, like the conventional optimisers, degrades gracefully but improves less.

### 3.3 Retention (test_ret, 512 base-distribution grids, under each test_in episode's edit; loop-8 accuracy)

| method | all | three-sided | sides ≥ 4 |
|---|---|---|---|
| S0 | 0.957 | 0.968 | 0.952 |
| G1 | **0.961** | 0.975 | 0.954 |
| LoRA_Adam | 0.944 | 0.949 | 0.941 |
| Adam_dense | 0.917 | 0.925 | 0.913 |
| C1 | 0.996 | 1.000 | 0.994 |
| S1 (reference) | 0.846 | **0.500** | 1.000 |

The three-sided-grid coverage fix (family B in meta-training, plus the retention hinge) worked: G1 and C1 retain or improve on S0 on three-sided grids. S1 (7B), which lacked that coverage, does not.

## 4. Support dependence (approval item 3)

| control | G1 | LoRA-Adam (reference) |
|---|---|---|
| W with own support | 3.84 | 3.85 |
| W with **shuffled-family** support (the support of the same position in the next family) | 4.06 | 4.12 |
| cross-family matrix: matched vs mismatched mean W (10 episodes per family) | 3.88 vs 4.04 | 3.89 vs 4.07 |
| families where matched beats the mismatched mean | 3 of 4 | 3 of 4 |
| constant edit C1 with the same experience | 1.94 (G1 − C1 = +1.90 W) | – |

**Interpretation:**
- **G1's gains depend on its support only a little,** about 0.2 loops, and in the same way and by the same amount as LoRA-Adam's.
- **G1 is far from what a support-independent edit trained on the same experience achieves.**
- **No task-conditioned learned adaptation is shown.**

## 5. Why G1 underperforms the constant edit (measured; causes are hypotheses)

From `runs7poc/train_G1.json` and `runs7poc/check_edit_norms.json` (an inference-only CPU check, 8 val_in episodes):

- **Meta-training made slow progress.** The outer objective (training episodes) went 0.384 → 0.305 over 1,000 steps, and the compute surrogate 0.316 → 0.268. Over the same episodes C1's objective went 0.889 → about 0.15–0.19. The probe episode's W went 3.56 → 3.34.
- **The learned residual is active.** By step 200 its component exceeds the conventional one (0.24 vs 0.08 mean norm) and stays there.
- **Edit size and direction.**
  - C1's edit sits **at the trust-region bound** (relative norm 0.10 on 7 of 8 matrices).
  - G1's per-episode edits are smaller (relative norms 0.01–0.10, mostly 0.03–0.06; similar to LoRA-Adam's 0.03–0.05).
  - They are **nearly orthogonal to C1's edit** (mean cosine 0.12; LoRA-Adam 0.17; Adam_dense 0.13).
- **Health:** healthy (R1 and R2 pass). Warnings: final output saturation share 0.47; FiLM gain-bound saturation 0.81–0.96 from step 200; α × σ max 2.56 (rising); trust-region saturation rising to 0.50 by the end.

**Hypotheses** (none established; per 6C-T amendment T3 none is asserted by elimination):

- **(i) Small step scale:** the per-step learned residual is bounded by lr₀ · α · σ · |bound(o₂)| ≤ 0.01 × 2.56 per coordinate, and the multipliers grew slowly. Four steps may not reach C1-sized edits.
- **(ii) Saturated conditioning:** FiLM and output saturation limits how the context can steer the edit.
- **(iii) Meta-training length** (1,000 steps, one seed) may be too short.
- **(iv) The first-order meta-gradient** may be inaccurate here.

**A direct test of (i):** meta-training with a larger lr₀, or with the trust-region-normalised learned residual. Neither is run here, as that would change the protocol.

## 6. Compute and cost

### 6.1 Inference acceleration (separate from learning cost)

| | S0 at T_dep = 8 | G1 at T_dep = 7 (merged edit) | C1 at T_dep = 4 (merged edit) |
|---|---|---|---|
| executed loops | 8 | 7 | 4 |
| inference FLOPs per query (6×6) | 0.50 GFLOPs | 0.44 GFLOPs | 0.25 GFLOPs |
| latency, MPS batch 256 (ms per example) | 0.293 | 0.258 | 0.150* |
| latency, CPU 1 thread batch 1 (ms) | 2.03 | 1.78 | 0.99* |

\*C1's latency is S0's merged-network latency at T = 4: a merged edit adds no cost (measured: G1-merged vs S0 at equal T agree within 1%).

### 6.2 Adaptation cost per episode

| method | MPS wall-clock | FLOPs |
|---|---|---|
| G1 | 0.209 s | about 88 GFLOPs + about 3% generator overhead |
| LoRA-Adam | 0.137 s | about 88 GFLOPs |
| Adam_dense | 0.185 s | about 88 GFLOPs |
| C1 / S0 / S1 | 0 | 0 |

### 6.3 Total learning plus inference cost and amortisation (G1 vs alternatives)

- **G1 vs S0, per episode:**
  - FLOPs: 88 GFLOPs ÷ 63 MFLOPs saved per query ≈ **1,400 queries** to break even;
  - MPS wall-clock: 0.209 s ÷ 0.035 ms ≈ **6,000 queries**;
  - CPU: about 0.69 s (7B profile) ÷ 0.245 ms ≈ **2,800 queries**.
- **G1 vs LoRA-Adam:** the same deployment depth (7) means no inference saving, and adaptation costs 1.5× more. **G1 never amortises against LoRA-Adam.**
- **One-off meta-training:** about 1,350 GPU-s (the selected pilot's 150 steps plus 850 main steps), about 0.68 PFLOPs. Recovering it against S0 needs about 1·10⁷ queries.
- **C1:** 542 GPU-s of training and no per-episode cost. It saves 4 loops per query in-family, but fails the target at its depth on long paths.

### 6.4 Ledgers

| ledger | cap | used |
|---|---|---|
| GPU `runs7poc/gpu_ledger.json` | 4,800 s | **3,517.5 s** (58.6 min). Phase 1: 1,007 s (16.8 min) of 1,500. Entries: tune 99.9, overfit (crashed) 2.5, overfit 262.2, pilot 642.6, train_g1 1,136.0, train_constant 542.4, select 236.1, final 595.8. |
| GPU checks `runs7poc/gpu_ledger_checks.json` | 120 s | 1.4 s (the MPS monitor regression test) |
| CPU `runs7poc/cpu_ledger.json` | 300 s | 59.1 s (cache) |
| CPU checks `runs7poc/cpu_ledger_checks.json` | 60 s | 19.0 s (edit-norm check) |
| uncharged development CPU (`runs7poc/uncharged_dev_compute.json`) | – | 231.5 s (development smoke run, test runs) |

**Skipped:** metasgd. At the decision point 2,114 GPU-s remained, against 950 + 1,260 s needed (`runs7poc/metasgd_skipped.json`). Learned step sizes alone are therefore unmeasured here.

## 7. What this shows

- **Shown** (one seed): gradient-informed learned weight modification, applied task-locally to S0, yields a **small, realised inference saving**:
  - one loop, about 12% of measured latency, at higher accuracy and with retention intact;
  - roughly the same as LoRA-Adam's, and below dense Adam's.
- **Not shown:**
  - the preregistered depth reduction (PC1);
  - superiority over conventional adaptation (PC5);
  - task-conditioned adaptation: support dependence is small and conventional-like, and a constant edit trained on the same experience is far better;
  - improvement of the learning mechanism itself;
  - multi-seed robustness;
  - learned step sizes alone (metasgd skipped).
- **What the failure says:** it is about this generator configuration and protocol on this environment. The C1 result shows the rank-4 edit space contains much more efficient networks (in-family), so the limit is in the generator's per-episode search, not in what edits can express.

## 8. Artefacts

| path | contents |
|---|---|
| `runs7poc/tune.json`, `overfit.json`, `pilot.json` | Phase 1 results, with curves, monitors and health |
| `runs7poc/train_G1.json`, `train_C1.json` | main-run curves and health |
| `runs7poc/selection.json` | frozen selections and checkpoint sha256 values |
| `runs7poc/final.json` | all per-method results, per-episode accuracies, retention, controls, latency, criteria |
| `runs7poc/eval_arrays/` | per-example exact and stability matrices, loops 1–16, for every method and split |
| `runs7poc/check_edit_norms.json` | edit-size and direction check (§5) |
| `runs7poc/ckpt/` | pilot, main G1 and C1 checkpoints |
| `runs7poc/cache/` | the meta-training stream (5 families; B = 20%; 31% of its instances three-sided) |
| `runs7poc/power_log.jsonl` | power log |
| `runs7poc/run_stdout.log`, `run_stdout_attempt1.log` | run logs |
| `runs7b/data/sealed_access_log.jsonl` | the single logged unseal of the 4 sealed splits |
