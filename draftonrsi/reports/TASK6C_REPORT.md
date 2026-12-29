# Task 6C report: validating the learned update mechanism

Preregistration: `reports/TASK6C_PREREG.md`, frozen at `15c0228`, with amendments A1–A5 pushed before any training (`5cc66f7`).

## Outcome: stopped at the preregistered stop rule

- **Environment (Phase A):** valid on every criterion.
- **Fixed-task overfit check (the first training stage):** **failed**. The normalised residual on its single task went from 0.904 to **0.419**, against a threshold of 0.05.
- **Stop rule:** applied ("if it fails: stop, report, and do not meta-train"), as you also instructed. **Not run:** baseline tuning, meta-training of the four variants, held-out evaluation, the first- vs second-order comparison, Phase D and the rank-4 extension.
- **Diagnosis** (§3; from the saved checkpoint and log only, with no further training): the generator's network **saturated**. Its tanh-bounded outputs reached |o| ≈ 10³, so the network's own meta-gradients vanished.
  - **What remained:** learned per-slot step sizes plus a constant, sign-pattern perturbation that partly cancels the conventional step.
  - **6B checkpoints:** the same saturation appears in Task 6B's controlled-task generator (100% of outputs saturated), and partly in its overfit generator (40%). This plausibly accounts for Task 6B's negative results.

## 1. Answers to the questions the report must address

| question | answer |
|---|---|
| Is the environment valid? | **Yes** (§2). |
| Does the generator learn useful modifications? | **Not shown.** It failed to overfit a single task. The residual it reached (0.42) comes from learned step sizes; the learned residual network was saturated. |
| Does it improve beyond conventional optimisation? | **Not tested** (stop rule). |
| Do gradients contribute useful information? | **Not tested.** The saturated network cannot use its inputs, so the current checkpoint can't answer this. |
| Does second-order training materially help? | **Not tested** (stop rule). |
| Does coordinate-wise processing limit learning? | **Not determinable from this run.** The observed failure is an optimisation pathology (saturation and vanishing gradients) that occurs *before* any representational limit of coordinate-wise processing could be probed. Phase D's trigger concerns that representational question and was not reached. |
| Computational self-improvement and recursive self-improvement | **Untouched** (§6). |

## 2. Phase A: the environment is valid (`runs6c/env_validity.json`; 200 tasks per split)

| check (criterion) | result |
|---|---|
| float64 least-squares oracle relative error (< 1e-5) | ≤ 3.3e-15 in every split |
| support input rank (= d = 8) | 8 in every task; condition number median about 4, max about 14 |
| hidden-edit rank (≤ r = 1) and trust region (ρ ≤ τ = 0.5) | rank 1; ρ ∈ [0.200, 0.400] |
| frozen relative MSE (nontrivial) | ≥ 0.025 (median about 0.08) |
| structured edits inside their family span | residual ≤ 1.2e-15 |
| support informativeness | cos(support gradient at ΔW = 0, ΔW*) averages 0.81–0.85 |
| penalties cannot prevent recovery | at ρ = 0.4 the objective's optimum along ΔW* is s* = 0.984 (normalised residual 2.5e-4) |
| isolation | evaluation targets and ΔW* never reach adaptation (tested; corruption leaves edits bit-identical) |

**Family overlap** (amendment A3), as singular values / principal angles:

| families | output U | input V |
|---|---|---|
| F_train vs F_test | 0.854, 0.434, 0.152 / 31.3°, 64.3°, 81.3° | 0.971, 0.626, 0.437 / 13.9°, 51.2°, 64.1° |

The unfamiliar family is only partly novel; the full table is in the preregistration.

## 3. The fixed-task overfit check and its failure mechanism

**Configuration** (preregistered): G1 on the single task train/0, K = 8, lr₀ = 1e-2, meta-learning rate 1e-2, 200 meta-steps, from `torch.manual_seed(0)`. It took 0.97 s; outputs are in `runs6c/B_overfit.json` and `runs6c/ckpt/B_overfit.pt`.

| | before meta-training (= LoRA-Adam at 1e-2) | after 200 meta-steps |
|---|---|---|
| normalised eval residual (threshold 0.05) | 0.904 | **0.419** |
| support MSE / eval MSE / frozen eval MSE | – | 0.026 / 0.031 / 0.074 |
| recovery error / cos(ΔW, ΔW*) | – | 0.674 / 0.739 |
| trust-region saturation | – | 0% of steps |

**Learning curve** (`B_overfit.json`, every 25 meta-steps): the eval residual went 0.904 → 0.792 → 0.694 → 0.582 → 0.493 → 0.445 → 0.429 → 0.422 → 0.420, levelling off after about step 125.

**Generator gradient norms by parameter group** (`runs6c/overfit_diagnostic.json`):
- **Step 1:** only the output layer (0.185) and log α (0.079) received gradient. That is expected at a zero-initialised output layer.
- **From step 25 on:** every network group shows **0.000**: output layer, both coordinate layers, FiLM, the context MLP and the encoder-summary projection. Only log α and log σ still receive gradient.

**Output saturation** (forward pass of the final checkpoint on the task; `overfit_diagnostic.json`):

| output | median \|o\| | max \|o\| | share with \|o\| > 3 (tanh′ < 0.01) |
|---|---|---|---|
| o₁ (step modulation) | 3,024 | 7,667 | **100%** |
| o₂ (learned residual) | 4,254 | 10,880 | **100%** |

- **FiLM:** the gains (1 + γ) reach |γ| ≈ 105 (FiLM weight norm 5.95, from a zero start). They multiply the hidden layer at both coordinate layers.
- **What the update then does:**
  - The step-modulation factor (1 + tanh o₁) becomes 0 or 2 per coordinate.
  - The residual becomes a fixed ±lr₀·α·σ sign pattern: its norm is constant at 0.0423 and 0.0478 at every inner step.
  - That pattern points *against* the conventional component (cosine −0.37 to −0.75) and partly cancels it.
- **What the residual came from:** the learned step sizes (log α = 1.06 and 0.74, i.e. 2.9× and 2.1× lr₀). In effect the generator is Meta-SGD with a dead correction network.

**Mechanism (supported by the measurements above, not proven to be the only cause):**
- The context entering FiLM is not normalised: raw regression statistics such as mean ‖x‖² ≈ 8, mean ‖y‖², and the support-residual mean and standard deviation feed the context MLP.
- FiLM's multiplicative gains therefore grow quickly under Adam at the overfit meta-learning rate of 1e-2.
- Once the pre-tanh outputs exceed a few units, tanh′ ≈ 0 and every network parameter upstream of the output layer stops receiving gradient. This is a classic saturation and dead-gradient failure.
- The preregistered meta-learning rate (1e-2, ten times the main-training rate) probably accelerated it. Whether the main-training rate (1e-3) avoids it was **not** tested, because of the stop rule.

**Task 6B checkpoints** (forward-only diagnostic; `runs6c/saturation_6b_diagnostic.json`):

| checkpoint | median \|o₁\| / \|o₂\| | share saturated o₁ / o₂ |
|---|---|---|
| 6B controlled_v3 G1 (grid) | 67.7 / 55.2 | **100% / 99.6%** |
| 6B overfit G1 (grid) | 0.92 / 2.82 | 0.004% / 40% |

So the generator that "learned nothing" in the 6B controlled task was almost entirely saturated as well. **The 6B negative results should be reinterpreted in this light:** they are not evidence about the usefulness of learned gradient processing.

## 4. Recommendations (not implemented: this task excludes architectural changes)

These are candidate fixes for review, each a minimal and separately testable change.

1. **Normalise the generator's context inputs:** per-feature running standardisation, or a LayerNorm on the 107-d context before `ctx1`.
2. **Bound the FiLM gains,** for example γ = tanh(·) or a LayerNorm on the pre-activations, so multiplicative modulation cannot grow without bound.
3. **Normalise the pre-tanh outputs,** or replace the tanh bound with a gradient-preserving one, such as a soft clip whose derivative doesn't vanish.
4. **Re-run the fixed-task overfit check** after the fix, at both meta-learning rates (1e-2 and 1e-3). Add a **saturation monitor** (share of |o| > 3, FiLM gain range, network gradient norms) as a stop or alert during every meta-training run.

The preregistered Phase B, C and D protocol can then run unchanged.

## 5. Amendments A1–A5 (implemented and pushed before training)

**Status:** each is implemented and passed the end-to-end smoke test (which caught one leftover-variable bug in the A5 code, fixed before training). None was exercised by real training, because of the stop rule.

| amendment | implementation |
|---|---|
| A1: bounded learning-rate grid extension at a boundary | at most 2 half-decade points; selection on val_in only; the original grid results are kept |
| A2: fresh Phase D final set | `testD_in`, `testD_out` and `testD_unstr` splits with their own seeds |
| A3: family-overlap terminology | singular values and principal angles for both the input and output subspaces (§2) |
| A4: analytical baselines prominent | paired differences to G1 for the projected-gradient step and the rank-r oracle, kept separate from the conventional comparisons |
| A5: comparator chosen by validation | the first implementation chose it by test residual; corrected before any training |

## 6. What this does not show, and what remains for the long-term objectives

- **Learning capability:** not yet established in any environment. The current failure is in meta-optimisation, not in the environment.
- **Computational self-improvement:** not addressed, and no inference-compute objective exists here. It still needs a backbone with flexible depth; the grid backbone is reliable only at loop 2.
- **Recursive self-improvement:** not addressed.
- **Before either becomes testable:** the learned update mechanism must first demonstrably learn, which requires the saturation fix (§4) and a passed overfit check.

## 7. Compute (CPU only; GPU 0 of the 300-s cap)

| ledger | cap | used | items |
|---|---|---|---|
| training (`runs6c/cpu_ledger.json`) | 1,800 CPU-s | **1.31** | B_overfit (the only training stage run) |
| checks (`runs6c/cpu_ledger_checks.json`) | 300 CPU-s | 11.86 | environment validation (×3, including after the amendments), smoke tests (×3), profiling (×2), the two forward-only diagnostics |
| unit tests | – | about 57 s per full suite (run 3 times) | 137 tests pass |

**Profiling** (CPU, 1 thread, warm; `runs6c/profile.json`):
- **One K = 8 adaptation:** G1 3.04 ms, LoRA-Adam 0.63 ms (4.8×), Meta-SGD 1.07 ms.
- **First-order meta-step** (8 tasks): 11 ms at K = 2, 37 ms at K = 8.
- **Exact second-order meta-step, K = 2:** 19 ms.
- **Peak RSS:** 353 MB.

## 8. Errors and corrections in this task

1. **Profiling:** the first profile reported a K = 8 meta-step at 0.50 s. It was the first, cold call and ran under the memory tracer; warm and untraced it is 0.037 s. The profiler now warms up first and measures memory in a separate pass.
2. **Resume test:** my first version was itself broken (it never produced the intermediate checkpoint). I added an explicit `stop_at` and rewrote it; resume is exact.
3. **Comparator selection (A5):** the comparator was selected by test residual in the original code; fixed before training.
4. **Smoke test catch:** the smoke test caught a leftover `conv` variable from the A5 edit; fixed before training.

## 9. Artefacts

- **Environment:** `runs6c/env_validity.json`.
- **Profiling:** `runs6c/profile.json`.
- **Overfit check:** `runs6c/B_overfit.json` (result and learning curve) and `runs6c/ckpt/B_overfit.pt` (resumable).
- **Diagnostics:** `runs6c/overfit_diagnostic.json` and `runs6c/saturation_6b_diagnostic.json`.
- **Smoke test outputs** (not findings): `runs6c/smoke/`.
- **Compute ledgers:** `runs6c/cpu_ledger.json` and `runs6c/cpu_ledger_checks.json`.
- **Code:** `srsi_meta/linear.py`, `srsi_meta/exclusion.py`, `scripts/task6c.py`, `scripts/task6c_overfit_diagnostic.py`, `scripts/task6c_saturation_6b.py`, `tests/test_task6c.py`.
