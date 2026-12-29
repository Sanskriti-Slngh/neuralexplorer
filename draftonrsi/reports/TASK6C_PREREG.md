# Task 6C preregistration: validating the learned update mechanism

**Frozen before any Task 6C training.** Written after the environment checks, smoke test and profiling only. No meta-training, baseline tuning or held-out evaluation has been run.

Implementation commit: the commit that adds this file. Changing anything below after training starts must be reported as a deviation, with its reason.

## 0. What Task 6C can and cannot show

**Three objectives:**
- **Learning capability:** acquiring skills through generated weight edits.
- **Computational self-improvement:** cheaper inference at matched accuracy.
- **Recursive self-improvement:** improving the edit-discovery mechanism itself.

**This task is about the first only,** in an identifiable linear environment. It cannot show inference-computation reductions; there is no inference-compute term here and none is claimed. It cannot show anything about recursive self-improvement either.

The grid backbone is reliable only at loop 2, so flexible-depth inference remains an unresolved prerequisite for the second objective.

## Amendments before training (reviewer approval of `15c0228`; pushed before any training)

- **A1. Bounded learning-rate grid extension:** if validation selects a boundary rate of the original grid for a method and K, the grid is extended in that direction by half-decade steps (× or ÷ √10), at most **two** extra points, still selected on val_in only. The original-grid scores, the original selection, the extension points and the final selection are all saved (`B_tune.json`). A rate still at the edge after two extensions is flagged.
- **A2. Phase D test set:** a conditional Phase D architecture is evaluated on a **fresh, separately seeded** final set (`testD_in`, `testD_out`, `testD_unstr`; their own task namespaces). The Phase B test set is not reused as independent evidence after architecture selection.
- **A3. Family overlap:** reported as singular values of U_aᵀU_b and V_aᵀV_b, with principal angles for both the input and output subspaces (§1).
- **A4. Analytical baselines prominent:** the projected-gradient closed-form step and the rank-r least-squares oracle are reported prominently, with paired differences to G1 (`analytical_*` entries in the criteria output). Beating conventional *iterative* optimisers (C2, C3) is kept distinct from matching or beating stronger *analytical* methods (reported, not a criterion).
- **A5. Comparator selected by validation:** the primary conventional comparator for C2 and C3 is the method with the lowest **validation** (val_in, K = 8) score at its selected rate. The test residuals of all conventional methods are reported for reference only. (The first implementation selected it by test residual; corrected before any training.)

## 1. Environment (Phase A; `srsi_meta/linear.py`, `EnvConfig` defaults)

**The frozen model:**
- **Model:** f(x) = (W₀ + ΔW) x, a single d × d `AdaptableLinear` with no bias.
- **W₀:** fixed, with entries N(0, 1/d), seed 0.
- **Primary setting:** d = 8, rank r = 1.

**Hidden edit:**
- ΔW* is rank r, with relative norm ρ = ‖ΔW*‖/‖W₀‖ ~ U(0.2, 0.4).
- **Trust region:** τ = 0.5. Every hidden edit therefore lies within both the permitted rank and the trust region.

**Data:**
- **Teacher:** W* = W₀ + ΔW*, with noise-free targets y = W* x.
- **Support:** n_S = 16 inputs ~ N(0, I).
- **Evaluation:** n_Q = 64 independent inputs.

**Two edit distributions:**
- **Unstructured:** u, v ~ N(0, I_d).
- **Structured:** u = U_f a, v = V_f b, with orthonormal U_f, V_f ∈ ℝ^{8×3} fixed per family f, and fresh a, b ~ N(0, I₃) per task.

**Splits** (task streams namespaced by split, so no task is shared between splits):

| split | distribution | role |
|---|---|---|
| train | structured, F_train | meta-training (fresh tasks every step) |
| val_in | structured, F_train, new coefficients | baseline learning-rate selection; generator monitoring |
| val_out / val_unstr | structured F_val / unstructured | validation only |
| **test_in** | structured, F_train, new coefficients | **primary held-out split** (new coefficients within a known family) |
| test_out | structured, F_test (unseen family) | secondary: unfamiliar family |
| test_unstr | unstructured | secondary: no shared structure |

**Family overlap caveat** (terminology corrected by amendment A3): the overlap between two families is described by the singular values of U_aᵀU_b (output subspaces) and V_aᵀV_b (input subspaces). These are the cosines of the principal angles between the subspaces (`runs6c/env_validity.json`).

| families | output (U): singular values / principal angles | input (V): singular values / principal angles |
|---|---|---|
| F_train vs F_val | 0.840, 0.647, 0.191 / 32.8°, 49.6°, 79.0° | 0.872, 0.655, 0.066 / 29.3°, 49.1°, 86.2° |
| F_train vs F_test | 0.854, 0.434, 0.152 / 31.3°, 64.3°, 81.3° | 0.971, 0.626, 0.437 / 13.9°, 51.2°, 64.1° |
| F_val vs F_test | 0.788, 0.658, 0.052 / 38.0°, 48.8°, 87.0° | 0.866, 0.672, 0.433 / 30.0°, 47.8°, 64.4° |

Random 3-dimensional subspaces of ℝ⁸ share substantial directions. F_test's input subspace is within 13.9° of F_train's along one direction. So "unfamiliar family" means **partially** novel structure, and test_out results must be read that way. (The earlier text quoted only the spectral norm ‖U_aᵀU_b‖₂ of the output side, which is the largest singular value.)

**Environment validity:** measured on 200 tasks per split (`runs6c/env_validity.json`); all criteria pass.
- The float64 least-squares oracle recovers ΔW* with relative error ≤ 3.3e-15 (criterion < 1e-5).
- Support rank is 8 in every task (median condition number about 4, maximum about 14).
- Edit rank is ≤ 1, and relative norms lie in [0.200, 0.400], below τ.
- Frozen relative MSE is ≥ 0.025 (median about 0.08), so it is nontrivial.
- Structured edits lie in their family span to about 1e-15.
- The cosine between the raw support gradient and ΔW* averages 0.81–0.85, so the support is informative.
- **Isolation (tested):** the analytical oracle and ΔW* are used only for verification and diagnostics; no adapted method receives them.

## 2. Methods (Phase B)

All methods share:
- the same W₀;
- the same support (X_S, Y_S) per task;
- the same editable matrix;
- τ = 0.5 projection after every update;
- gradient clipping at 1.0 (as in Task 6B);
- a fixed seeded A₀ and B = 0 for low-rank edits.

| id | method | edit scope |
|---|---|---|
| frozen | no edit | – |
| SGD_dense, Adam_dense | conventional, full-rank ΔW (not rank-matched; reported as such) | the same matrix |
| LoRA_SGD, LoRA_Adam | conventional on rank-r factors | rank r |
| metasgd | learned per-slot step sizes only | rank r |
| conv_blind | conventional LoRA-Adam at the fixed lr₀ + learned correction from a gradient-blind network | rank r |
| G0 | fully gradient-free generator | rank r |
| **G1** | **full gradient-informed generator (the existing Task 6B architecture)** | rank r |
| oracle_ls, oracle_ls_rank_r | analytical least squares, and its rank-r SVD truncation (diagnostic ceiling) | – |
| projected_gradient_step | rank-r SVD of the support gradient at ΔW = 0, with an exact line search on the support (closed form) | rank r |

**Generator changes for the linear model** (documented, minimal; the backbone is not involved):
1. **Slots:** the number of slots is 2 × the number of matrices (here 2).
2. **Slot descriptors:** neutral values (module type 0, block 0, network 0) for non-grid matrices.
3. **Context statistics:** the 8 grid statistics are replaced by regression statistics: support MSE, log MSE, mean |r|, max |r|, mean ‖y‖², mean ‖x‖², R² and the MSE change.
4. **Task representation:** the encoder rule vectors are replaced by the **support residual vectors** r = f(x) − y (an n_S × d matrix), so `rule_dim = d`.

Everything else is unchanged:
- the coordinate-wise network, FiLM conditioning and features (true factor gradients, dense-gradient sketches, EMAs, values, activation statistics, learning history);
- the conventional + learned update form;
- the bounds.

**Verified:**
- the Task 6B grid behaviour is bit-identical after the shared-loop refactor (`tests/test_task6c.py::test_grid_adaptation_unchanged_by_the_6c_refactor`);
- G1, metasgd and conv_blind at initialisation equal LoRA-Adam bit-for-bit on the linear model.

**Generator parameters on the linear model:** 22,054.

## 3. Protocol

1. **Overfit check (stop rule):** G1 is meta-trained on **one fixed task** (train/0) for 200 meta-steps (K = 8, lr₀ = 1e-2, meta-lr 1e-2). It passes if that task's normalised eval residual at K = 8 is **< 0.05**. **If it fails: stop, report, and do not meta-train.**
2. **Baseline tuning** (val_in, 32 tasks; validation only): for each conventional method and each K ∈ {1, 2, 4, 8, 16}, the learning rate minimising the mean normalised eval residual is chosen from:
   - SGD: {1e-2, 3e-2, 0.1, 0.3, 1, 3};
   - Adam: {1e-3, 3e-3, 1e-2, 3e-2, 0.1, 0.3}.

   A rate at the edge of its grid is flagged. **The generators' lr₀ = the LoRA-Adam rate selected at K = 8**, so G1 starts exactly at the tuned conventional baseline at the primary horizon.
3. **Meta-training** of G1, metasgd, conv_blind and G0:
   - **Initialisation:** each from `torch.manual_seed(0)` (identical).
   - **Inner loop:** first-order, K = 8.
   - **Meta-batch:** 8 fresh train tasks per step (stream index = step × 8 + j, identical for every variant).
   - **Steps:** 1,500.
   - **Optimiser:** AdamW at meta-lr 1e-3, 5% warm-up then cosine to 5%, clip 1.0.
   - **Outer objective:** eval MSE(K)/frozen + 0.25 · eval MSE(1)/frozen + 0.1 · update-magnitude + 0.01 · update-smoothness.
     - There is no retention and no inference-compute term.
     - **Penalty bias:** at ρ = 0.4 the objective's optimum along ΔW* is s* = 0.984, a residual of 2.5e-4, so the penalties cannot prevent C1 (`penalty_bias`, tested).
   - **Checkpointing:** a resumable checkpoint every 50 steps. **The final checkpoint is evaluated; there is no early stopping and no selection.**
4. **Held-out evaluation** (100 fresh tasks each in test_in, test_out and test_unstr; scored once):
   - **Horizons:** every method at K ∈ {0, 1, 2, 4, 8, 16} (the generators trained at K = 8 are run for K updates).
   - **Closed-form baselines:** oracle_ls, oracle_ls_rank_r and projected_gradient_step.
   - **Shuffle control:** G1 with support targets permuted across examples (test_in, K = 8).
   - **Equal wall-clock:** LoRA-Adam and Adam_dense get ⌊8 · t(G1)/t(method)⌋ updates. With the measured per-update CPU costs (G1 3.04 ms, LoRA-Adam 0.63 ms, Adam_dense 0.52 ms for K = 8), that is about 38 and 46 updates, capped at 64, using the learning rate tuned at the nearest K.
   - **Metrics** per task and K:
     - support and held-out MSE, and the normalised residual (held-out MSE / frozen held-out MSE);
     - relative weight-recovery error;
     - cos(ΔW, ΔW*), and cos(ΔW, same-K LoRA-Adam edit);
     - conventional and learned component norms, and their cosine;
     - edit norm and trust-region saturation rate;
     - forward and backward counts, and wall-clock time.

     Generator meta-gradient norms per parameter group are logged during training.
5. **Phase C: first-order vs exact second-order** (K = 2):
   - **Equal tasks:** two G1 runs from the identical initialisation and the identical task stream, 1,500 meta-steps each, with the same objective and lr₀.
   - **Equal compute:** a second-order run whose step count = the first-order run's wall time / the second-order run's time per step.
   - **Gradient comparisons:** at the end of each run, compare the first-order and second-order meta-gradients at the same parameters (16 val_in tasks): cosine, relative error, and per parameter group.
   - **Evaluation:** test_in (100 tasks) at K = 2 and 8.
   - **"Second order materially helps"** means: at equal tasks **and** at equal compute, the K = 2 test_in residual is lower than first-order's by ≥ 10% relative, with a paired task-level 95% CI excluding 0. It is a reported finding, not a progression gate.
6. **Phase D: conditional.** It runs only if G1 fails C1, C2 or C3 (§4).
   - **First:** the failure mechanism is documented from the Phase B diagnostics (recovery error, cosine to ΔW* and to the conventional edit, component norms and cosines, saturation).
   - **Then exactly one structured variant is built:** *rank-component pooling*. For every (matrix, factor) slot and rank component j, the coordinate network's hidden states of the coordinates of component j (row j of A, column j of B) are mean-pooled. A learned projection of the pooled vector and of the partner factor's pooled component-j vector is added back to those coordinates' hidden state before the output layer.
     - This lets the coordinates of one low-rank direction coordinate their values, and lets row j of A see column j of B. Neither is possible coordinate-wise.
     - **Cost:** 2 linear maps of 32 × 32 (+2,112 parameters).
     - **Comparison:** against the unchanged G1, with the identical Phase B protocol (validation monitoring; test once).
   - **Review:** Phase D code is written only after Phase B results exist, and is pushed for review before it runs.
7. **Rank-4 extension** (d = 16, r = 4, n_S = 32): run only if budget remains after Phases B and C (§6). It uses the same protocol, with results reported as secondary.

## 4. Preregistered success criteria

**Primary:** test_in, K = 8 (≤ 8 updates), 100 fresh tasks, one meta-training seed. The best conventional baseline is the method among SGD_dense, Adam_dense, LoRA_SGD and LoRA_Adam with the lowest **validation** score (val_in, K = 8) at its selected rate (amendment A5). Its test residual is then used.

| id | criterion |
|---|---|
| C1 | G1 mean normalised residual ≤ **0.20** (≥ 80% MSE reduction relative to frozen) |
| C2 | G1 mean residual ≤ **0.8 ×** the best conventional mean residual (≥ 20% lower) |
| C3 | paired task-level 95% bootstrap CI (10,000 resamples) of (best conventional − G1) residual **excludes 0** (lower bound > 0) |
| C4 | the learned correction contributes beyond learned step sizes: paired 95% CI of (metasgd − G1) residual has lower bound > 0 |
| C5 | shuffling support targets substantially reduces the improvement: (1 − residual of shuffled G1) ≤ **0.5 ×** (1 − residual of G1) |

**Rules:**
- **Ceiling rule:** if the best conventional mean residual at K = 8 is < 1e-6, C2 and C3 are reported as a ceiling effect (neither passed nor failed). The comparison is not repaired by weakening the baseline grid.
- **Generator validity** = C1–C5 all pass. This is a **single-seed pilot**: task-level CIs only, seed variance unmeasured, so it supports preliminary feasibility, not robust generalisation.
- **Reported without thresholds:**
  - test_out, test_unstr, the K curves and equal-wall-clock results;
  - weight recovery and directional alignment;
  - G1 vs G0 (gradient information) and G1 vs conv_blind (gradient-informed vs gradient-blind correction);
  - component norms (does the learned part add directions, or only rescale?) and saturation;
  - the closed-form baselines and Phase C.

## 5. Safeguards completed before freezing (CPU; `runs6c/cpu_ledger_checks.json`)

- **Analytical attainability:** checked (§1). Also checked for d = 16, r = 4 (test).
- **End-to-end smoke test:** every stage at tiny size, including the overfit check, tuning, all four variants' training with a resume, evaluation with every baseline, the shuffle control and the criteria, Phase C with equal-compute training and gradient comparisons, and checkpoint saving (`scripts/task6c.py smoke` → `runs6c/smoke/`; not findings).
- **Meta-gradients:** nonzero meta-gradients reach every generator parameter group. Finite differences agree with **both** modes at K = 1 (first-order is exact there). At K = 2 the exact second-order gradient agrees with finite differences to 1e-5 relative, and first-order does not.
- **Initialisation:** the initialised G1 (and metasgd and conv_blind) equals LoRA-Adam bit-for-bit over 6 updates.
- **Isolation:** corrupting evaluation targets and ΔW* leaves the generated edit bit-identical, and the adaptation refuses held data.
- **Resume:** exact.
- **Results saved first:** results are written before secondary diagnostics in every stage.
- **Global exclusion of earlier evaluation grids:** implemented (`srsi_meta/exclusion.py`, 7,558 hashes, tested) for the eventual return to grid meta-training.
- **Test suite:** 12 new Task 6C tests; the full suite passes.

## 6. Compute budget

- **GPU:** none planned. The 300 GPU-s cap is not used; everything runs on CPU in float64 with 1 thread.
- **CPU training cap:** **1,800 CPU-s** (`runs6c/cpu_ledger.json`, enforced by `CPUBudget`), for every B_* and C_* stage.
- **Check ledger:** validation, smoke testing and profiling have a separate 300 CPU-s cap (`runs6c/cpu_ledger_checks.json`); 8.4 s used at freezing, and 11.2 s after re-checking the amendments.

| stage (priority order) | estimate from the measured profile (CPU-s) |
|---|---|
| B_overfit (200 meta-steps, 1 task, K = 8) | about 1 |
| B_tune (4 methods × 5 K × 6 lrs × 32 tasks) | about 10 |
| B_train × 4 variants (1,500 meta-steps × 37 ms) | about 225 |
| B_eval (3 splits × 100 tasks, every method and K, equal-wall-clock, controls) | about 40 |
| C_compare (first-order 1,500 × 11 ms + second-order 1,500 × 19 ms + equal-compute second-order, comparisons, evaluation) | about 70 |
| Phase D (conditional) | reserve 300 |
| rank-4 extension (conditional) | reserve 300 |
| **planned total** | **about 350 unconditional; about 950 with both conditional phases** (≤ 1,800 cap) |

**Order and stopping:** B_overfit → B_tune → B_train → B_eval → C_compare → (Phase D if triggered) → (rank-4 if budget remains). If the cap would be exceeded, stop after the highest-priority completed phase and report what remains. **The budget is not extended.**

## 7. What will be reported (TASK6C_REPORT.md)

Whether:
- the environment is valid;
- the generator learns useful edits;
- it improves on conventional optimisation;
- gradients contribute useful information;
- second order materially helps;
- coordinate-wise processing appears to limit learning.

Plus what remains unverified about computational self-improvement and recursive self-improvement. Every failed configuration and implementation error is reported.
