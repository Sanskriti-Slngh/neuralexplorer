# Task 5D-R: repairing and evaluating recurrent computation

Continued from `edf137c`. The implementation and the preregistered decision rule were pushed before any training (`d819e3e`).

Task 5D's conditional-operation work was postponed, as instructed. Its uncommitted edits are kept in `git stash`, and nothing from it is used here.

## Summary

**Decision (rule preregistered in `configs/task5dr_prereg.json`): keep A, the original recurrence.** B and C control state accumulation, but neither meets the other two conditions:

- **Basic execution:** each falls more than 0.05 behind A on one isolated task.
- **Useful computation across loops:** on the hard flood-fill grids, A is at 0.97 exact at its trained loop, so +0.05 is out of reach. B and C also *lose* accuracy when run past the trained loop.

**What the experiment shows:**

1. **All three variants perform genuine multi-step computation.**
   - Every variant scores 0% exact on flood fill at loops 1–2, partial at loop 4, and 85–98% at loop 8.
   - On grids with empty cells the seed cannot reach, A is exact on 96% at loop 8, and on 92% of the hard ones. These are exactly the grids where filling every empty cell scores 0%.
   - So A's linear state growth did not prevent useful iteration *up to the supervised loop*.
2. **No variant gains from unsupervised extra loops.** From loop 8 to loop 16 on hard grids:
   - A is flat: 1.0% of grids go wrong→correct and 1.6% correct→wrong.
   - B loses: 0.5% wrong→correct, 8.3% correct→wrong.
   - C loses: 6.2% wrong→correct, 16.1% correct→wrong.

   Keeping the state dynamic (B, C) made the extra loops *harmful*, not useful.
3. **C's gate saturates at its upper bound.** The mean is 1.98 on the (0, 2) range, and 97% of tokens are above 1.9. The model uses the gate as "inject the input as strongly as possible", so it is not a state-dependent control.
4. **Training is noisy at a constant lr of 1e-3**, for all variants. For example, C's held-out exact at loop 8 fell from 0.97 to 0.85 in the last 8 steps. This is one seed per variant. Small differences are not interpretable; the decision rests on A's ceiling and the loss of accuracy past the trained loop, which are larger effects.

## 1. Variants (implementation `d819e3e`)

| variant | block input u_t | added parameters | total |
|---|---|---|---|
| A original | h + x | 0 | 409,030 |
| B norm | RMSNorm(h + x), learned scale starting at 1 | +128 | 409,158 |
| C gated | RMSNorm(h + g·x), with g = 2σ(w·[rms h; rms x] + b) ∈ (0, 2), one per token; w = b = 0, so g = 1 at the start | +385 | 409,415 |

**What stays the same:**
- **Shared components:** the positional encoding, the shared blocks, the output heads and the LoRA hooks. The gate and norm are not adaptation targets.
- **Initialisation:** new parameters are built last, in a forked RNG with their own seed. The shared weights and the global RNG stream are identical across variants (tested).
- **C vs B:** C starts as *exactly* B (tested).
- **Backward compatibility:** A reproduces the old recurrence exactly, and a Task 5B checkpoint loads strictly. A variant checkpoint loaded into the wrong configuration raises an error.

**Tests** (`tests/test_task5dr.py`, 11 tests; suite 83 passed):

- gradient reaches every loop's state, and the gate and norm parameters;
- B and C's block input has RMS 1 at every loop;
- the state is bounded: ‖h_16‖/‖h_2‖ < 2 at initialisation, against > 5 for A;
- checkpoint round-trip;
- outputs are identical across different targets, so targets don't leak into the input;
- the flood-fill dataset is correct and its held-out grids are excluded from training;
- each variant learns end to end.

## 2. Setup

- **Matched across variants:**
  - seed 0 with identical shared initial weights (asserted at every run);
  - the identical batch sequence;
  - AdamW (0.9, 0.95), lr 1e-3, 20 warm-up steps, no weight decay, clip 1.0;
  - the 5B per-example loss;
  - a 6×6 canvas, no demonstrations, batches of 32.
- **Hardware:** Apple M5 GPU.
- **Matched compute:** training wall time is logged at every evaluation (see §6).
- **Stage 1, basic execution:** the four isolated tasks from the Task 5B review (copy, FLIPH fixed 6×6, FLIPH variable, ROT90 variable), 600 steps each, supervised at loop 2. Held-out set: 128 grids per task.
- **Stage 2, multi-step computation: flood fill.** Grids are 3–6 on a side, with walls (colour 5) and one seed (colour 2).
  - **Output:** every empty cell 4-connected to the seed becomes colour 2.
  - **Difficulty:** the composition depth *d*, the largest path distance from the seed through empty cells.
  - **Training batches:** stratified over the bins d = 1–2, 3–4, 5–6, 7–8 and ≥ 9.
  - **Held-out set:** 64 per bin (320 grids), excluded from training.
  - **Training:** 5,000 steps supervised at **loop 8 only**. Loops 1, 2, 4 and 16 are **unsupervised**.
  - **No assumption** that one loop corresponds to one spreading step.
  - **Why not compose the D4 operations:** any composition of D4 operations collapses to one of 8 symmetries, and the program would have to be given as input, which is the postponed conditioning.

## 3. Stage 1: basic execution (held-out exact at the supervised loop 2)

| task | A final | B final | C final | A / B / C mean of last 3 evaluations |
|---|---|---|---|---|
| copy | 0.977 | 0.977 | 0.977 | 0.948 / 0.956 / 0.958 |
| FLIPH fixed | 1.000 | 1.000 | **0.938** | 1.000 / 0.990 / 0.964 |
| FLIPH variable | 0.906 | **0.750** | 0.961 | 0.854 / 0.643 / 0.862 |
| ROT90 variable | 0.719 | 0.852 | 0.898 | 0.880 / 0.708 / 0.812 |

- **Execution is retained:** every variant learns isolated execution.
- **The preregistered rule** (final ≥ A − 0.05 on every task) fails for B on variable FLIPH (−0.156) and for C on fixed FLIPH (−0.062). The last-3 means also put B clearly below A on variable FLIPH.
- **Unsupervised loops in stage 1:**
  - A degrades gradually. On copy it scores 0.76, 0.98, 0.94, 0.55 and 0.16 at loops 1, 2, 4, 8 and 16.
  - B and C collapse almost immediately, to 0–0.24 at loop 4.

## 4. Stage 2: flood fill

**Baselines** (exact on 320 held-out grids):

| baseline | all | hard (d ≥ 5, n = 192) | has unreachable empty cells (n = 176) | hard and unreachable (n = 76) | all reachable (n = 144) |
|---|---|---|---|---|---|
| copy input | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 |
| fill every empty cell | 0.450 | **0.604** | **0.000** | 0.000 | 1.000 |
| fill within Manhattan distance k of the seed (best k = 10, same as fill-all) | 0.450 | 0.604 | 0.000 | 0.000 | 1.000 |
| reference: correct spreading stopped after 4 steps | 0.400 | 0.000 | 0.568 | 0.000 | 0.194 |
| reference: correct spreading stopped after 8 steps | 0.800 | 0.667 | 0.864 | 0.684 | 0.722 |

**Indiscriminate filling solves 60% of the hard grids,** because hard grids tend to have sparse walls with everything reachable. **Connectivity reasoning is measured on the "has unreachable" subsets,** where fill-all scores 0. The "stopped after k steps" rows are correct computation cut short, not baselines; they show how many spreading steps each bin needs.

**Within-model exact by loop** (final checkpoints; **loop 8 supervised**, all other loops unsupervised):

| variant | subset | loop 1 | 2 | 4 | **8 (supervised)** | 16 |
|---|---|---|---|---|---|---|
| A | all | 0.000 | 0.000 | 0.444 | **0.978** | 0.966 |
| A | hard | 0.000 | 0.000 | 0.323 | **0.969** | 0.964 |
| A | has unreachable | 0.000 | 0.000 | 0.324 | **0.960** | 0.938 |
| A | hard and unreachable | 0.000 | 0.000 | 0.066 | **0.921** | 0.908 |
| B | all | 0.000 | 0.009 | 0.603 | **0.966** | 0.897 |
| B | hard | 0.000 | 0.010 | 0.469 | **0.964** | 0.885 |
| B | has unreachable | 0.000 | 0.000 | 0.562 | **0.943** | 0.824 |
| B | hard and unreachable | 0.000 | 0.000 | 0.303 | **0.921** | 0.724 |
| C | all | 0.006 | 0.022 | 0.481 | **0.850** | 0.738 |
| C | hard | 0.000 | 0.021 | 0.344 | **0.833** | 0.734 |
| C | has unreachable | 0.000 | 0.000 | 0.409 | **0.790** | 0.693 |
| C | hard and unreachable | 0.000 | 0.000 | 0.145 | **0.724** | 0.697 |

**Transitions between measured loops on the hard grids** (share wrong→correct / correct→wrong):

| variant | 2→4 | 4→8 | 8→16 (beyond the supervised loop) |
|---|---|---|---|
| A | 0.323 / 0 | 0.646 / 0 | 0.010 / 0.016 |
| B | 0.458 / 0 | 0.505 / 0.010 | 0.005 / 0.083 |
| C | 0.323 / 0 | 0.495 / 0.005 | 0.062 / 0.161 |

**Share of all predictions that change between loops:**

| variant | 4→8 | 8→16 |
|---|---|---|
| A | 0.55 | 0.03 |
| B | 0.40 | 0.09 |
| C | 0.52 | 0.26 |

**Exact at loop 8 by difficulty bin (d):**

| variant | 1–2 | 3–4 | 5–6 | 7–8 | ≥ 9 |
|---|---|---|---|---|---|
| A | 1.00 | 0.98 | 0.97 | 0.97 | 0.97 |
| B | 0.95 | 0.98 | 1.00 | 0.94 | 0.95 |
| C | 0.84 | 0.91 | 0.89 | 0.89 | 0.72 |

At loop 4 every variant falls steeply with difficulty: from 0.61–0.83 on the easiest bin to 0.14–0.17 on d ≥ 9.

**Hard-grid exact by loop at earlier checkpoints** (in order: loop 4, 8, 16):

| variant | step 1,250 | step 2,500 | step 3,750 |
|---|---|---|---|
| A | 0.10, 0.52, 0.63 | 0.12, 0.77, 0.89 | 0.11, 0.91, 0.94 |
| B | 0.52, 0.65, 0.39 | 0.26, 0.82, 0.62 | 0.36, 0.82, 0.82 |
| C | 0.40, 0.67, 0.70 | 0.38, 0.97, 0.96 | 0.36, 0.95, 0.98 |

Two things stand out. Early in training, A *does* gain from unsupervised loops past 8 (0.52 → 0.63; 0.77 → 0.89), and that gain disappears once loop 8 is solved. C at step 3,750 is also slightly better at loop 16 than at 8. With one seed and the visible training instability, these are observations, not conclusions.

## 5. Recurrent-state metrics (final flood models; 320 held-out grids)

| variant | loop | ‖h‖ | ‖Δh‖/‖h_{t−1}‖ | cos(h_t, h_{t−1}) | ‖g·x‖/‖h_{t−1}‖ | readout change |
|---|---|---|---|---|---|---|
| A | 1 / 2 / 4 / 8 / 16 | 58.7 / 66.2 / 109.4 / 221.3 / 460.1 | – / 0.46 / 0.41 / 0.18 / 0.07 | – / 0.91 / 0.95 / 0.995 / 1.000 | – / 0.35 / 0.24 / 0.11 / 0.05 | – / 0.42 / 0.27 / 0.07 / 0.02 |
| B | 1 / 2 / 4 / 8 / 16 | 23.5 / 20.8 / 23.7 / 24.6 / 24.7 | – / 0.59 / 0.49 / 0.19 / 0.14 | – / 0.81 / 0.88 / 0.975 / 0.984 | – / 0.84 / 0.86 / 0.81 / 0.81 | – / 0.63 / 0.48 / 0.19 / 0.14 |
| C | 1 / 2 / 4 / 8 / 16 | 34.2 / 30.0 / 32.3 / 33.5 / 33.6 | – / 0.68 / 0.37 / 0.11 / 0.02 | – / 0.75 / 0.92 / 0.990 / 0.999 | – / 1.14 / 1.19 / 1.16 / 1.16 | – / 0.72 / 0.37 / 0.10 / 0.01 |

**What these show:**

- **State growth:** ‖h_16‖/‖h_2‖ is 6.96 for A, 1.18 for B and 1.12 for C. B and C control accumulation.
- **Direction still stabilises:** C settles to a fixed point (cosine 0.999 by loop 16), just as A does. B keeps changing (relative change 0.14 at loop 16), and that change is what destroys correct answers after loop 8.
- **C's gate:** mean 1.978–1.994 at every loop, with 97–99% of tokens saturated (g > 1.9). The gate's gradient is almost 0 (0.002) by the end of training.

**Gradient flow through loops:** ‖dL/dh_t‖ with the loss read at loop 8, on 64 held-out grids.

| variant | loop 1 | loop 8 | attenuation (loop 1 ÷ loop 8) |
|---|---|---|---|
| A | 8.2e−6 | 9.2e−8 | 89× |
| B | 3.2e−5 | 1.2e−6 | 28× |
| C | 3.3e−5 | 2.7e−6 | 12× |

The values are small because the loss is near 0. Gradient is better conditioned across loops in B and C, but that did not translate into better accuracy.

**Training gradient norms** (last interval, pre-clip):

| variant | block-0 attention | cell head | height/width heads | rec_norm | gate |
|---|---|---|---|---|---|
| A | 0.021 | 0.012 | ≈0 | – | – |
| B | 0.064 | 0.022 | ≈0 | 0.013 | – |
| C | 0.33 | 0.12 | ≈0 | 0.11 | 0.002 |

C's larger norms reflect its loss spike in the last interval.

## 6. Compute and latency

| variant | flood training time, 5,000 steps (s) | inference ms per example at loop 1 / 8 / 16 (batch of 320, MPS) |
|---|---|---|
| A | 175.8 | 0.042 / 0.276 / 0.525 |
| B | 182.9 (+4%) | 0.043 / 0.272 / 0.532 |
| C | 200.3 (+14%) | 0.047 / 0.309 / 0.608 (+16% at loop 16) |

**Matched compute:**
- **At equal training time,** C is further behind A than at equal steps. At 175 s of training, C was near step 4,400.
- **Supervised-loop curves:** held-out exact at loop 8 first reached ≥ 0.95 at 73 s for A (step 2,080), 152 s for B (step 4,160) and 100 s for C (step 2,496). These single-seed curves cross repeatedly, so no variant is faster to train.

## 7. Applying the preregistered decision rule

| condition | B | C |
|---|---|---|
| 1. controls accumulation (‖h_16‖/‖h_2‖ ≤ 2) | pass (1.18) | pass (1.12) |
| 2. preserves execution (each task final ≥ A − 0.05) | **fail** (FLIPH variable 0.750 vs 0.906) | **fail** (FLIPH fixed 0.938 vs 1.000) |
| 3a. hard flood exact at loop 8 ≥ A + 0.05, at equal steps and equal time | **fail** (0.964 vs 0.969) | **fail** (0.833 vs 0.969) |
| 3b. loop 16 ≥ loop 8 − 0.02 | **fail** (0.897 vs 0.966) | **fail** (0.738 vs 0.850) |

**Outcome:** A is retained. Neither repair is preferable.

**Limits:**
- **The ceiling:** A reached 0.97 at its supervised loop, so this flood-fill set cannot show a +0.05 improvement at that loop. The test that remains informative is the loss of accuracy past the trained loop, and B and C clearly lose there.
- **Noise:** each comparison is a single seed with noisy training.

## 8. What this means for the objective

- **A's recurrence is not broken at the supervised depth.** It computes iteratively up to the loop it is trained at (0% → 44% → 98% across loops 2, 4, 8 on flood fill).
- **The open problem is reliable use of *more* loops than were supervised.** All three variants failed that: A by freezing, B and C by drifting or collapsing.
- **Why Task 5B looked different:** the frozen-state audit there came from a model whose training sampled loops 1–16 uniformly, which is a different setting.
- **This report does not recommend a direction.** Supervision schedules, a harder computation set without the ceiling, and multiple seeds are outside this task.

## 9. Budget

| ledger | cap | used |
|---|---|---|
| profile (`runs5dr/gpu_ledger_profile.json`) | 120 s | 3.1 s |
| training (`runs5dr/gpu_ledger_train.json`): 12 stage-1 runs (111.4 s) + 3 flood runs, including periodic evaluation and checkpointing | 900 s (15 GPU-min) | **687.5 s** |
| analysis (`runs5dr/gpu_ledger_analysis.json`) | 300 s | 29.2 s |

- **Not in the ledgers:** unit tests and setup checks on CPU, about 50 s per full suite, run 3 times, plus about 1 s for the difficulty-distribution and batch-generation checks.
- **Training ran on the GPU,** not the CPU option. The host CPU used for batch generation (about 5 ms per batch) falls inside the GPU-timed runs.

## 10. Artefacts

- **Results:** `runs5dr/competence.json`, `runs5dr/flood.json` (curves, gradient norms, by-loop reports) and `runs5dr/analysis.json` (baselines, depth gains, splits, traces, loop gradients, latency).
- **Run logs:** `*_stdout.log`.
- **Checkpoints:** all of them, in `runs5dr/ckpt/`, with model and optimizer state:
  - 12 stage-1 finals;
  - for each flood variant, steps 1,250, 2,500 and 3,750 plus the final.

## Corrections during the task

- **Order of reviewer checks:** the reviewer's requested baselines and splits (review of `d819e3e`) arrived after flood training had started. They are computed after the fact on the saved checkpoints, so no extra training was needed, and they are evaluation only.
- **Profiling:** done before any training, as requested.
- **Display rounding:** loop gradient norms first printed as 0.0 because they were rounded; the raw values are nonzero (above).
