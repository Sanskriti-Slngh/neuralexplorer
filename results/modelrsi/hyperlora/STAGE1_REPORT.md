# HyperLoRA Stage 1: one-shot differentiable weight generation (2026-12-31)

**Design:** docs/PERSISTENT_HYPERLORA_DESIGN.md, Stage 1 as instructed:
- the same learner (Qwen3-1.7B-Base + rank-8 LoRA, 84 matrices) and the same edit mechanism;
- no persistent state, no previous-edit input;
- trained through the post-edit lookahead loss.

**Code:** `mrsi/gen/hyperlora.py` (shared with Stage 2), `scripts/hyperlora_run.py`, `scripts/hyperlora_analyze.py`, `tests/test_hyperlora.py`.
**Data:** `stage1/` (with `analysis.json`), `stage1_crashed_c11/`, `stage1/const_crashed_c7/`, `mac_smoke_gen/`. One seed.

## Verdict

| question | answer (one seed, measured) |
|---|---|
| Does the generated edit change the effective weights? | **Yes.** The learner holds exactly θ + edit (max error 0), and its outputs change. |
| Does gradient reach the generator? | **Yes.** 288 finite meta-steps; every parameter group active after warm-up (tests). |
| Does it learn beneficial edits? | **Yes, against no edit.** Lookahead loss on unseen training examples 0.37 vs 1.01; end-of-concept accuracy 0.13 vs 0.00. |
| State-dependent vs constant edit | **State-dependent is far better.** The constant edit is *harmful*: lookahead loss 2.81, rising to 8, and accuracy 0 on every concept. |
| Do different inputs give different useful edits? | **Yes, on 5 checks only:** the learner's own edit gains 0.173 lookahead loss, an edit from another concept's inputs gains 0.001 (cosine 0.18). |
| Does lower loss mean higher accuracy? | **Yes, across arms and concepts:** Spearman −0.89 between mean lookahead loss and final accuracy (eval-phase arm × concept pairs). |
| Against AdamW, equal steps | **Much worse:** accuracy 0.13 vs 0.42 (difference −0.30, CI [−0.48, −0.15]); lookahead loss 0.37 vs 0.13. |
| Against AdamW, equal compute | **Much worse:** AdamW-2× (same 576 learner forward+backward passes) reaches 0.51 accuracy, 0.097 loss (difference −0.39, CI [−0.55, −0.24]). AdamW at *half* the compute also beats it. |
| Does the gap close as the generator meta-learns? | **No.** Generator/AdamW lookahead-loss ratio was 2.71 over concepts 0–5 and 3.95 over 6–11; the generator's absolute loss fell 0.43 → 0.30. |

**Reading:**
- **The mechanism works.** One-shot generated LoRA edits, trained end-to-end through future loss, are input-dependent and useful.
- **It doesn't come near AdamW** in this configuration (288 meta-steps online, one-step objective).
- **A competitive optimizer is not demonstrated** under the tested conditions.

## 1. Training phase: 12 concepts, every arm complete, identical batches

End-of-concept accuracy (iid+ood mean) / mean post-update lookahead loss:

| concept | gen | AdamW | AdamW-2× | constant | no edit |
|---|---|---|---|---|---|
| code/kit | 0.00 / 0.58 | 0.16 / 0.22 | 0.97 / 0.14 | 0.00 / 0.77 | 0.00 |
| algo/graph | 0.03 / 0.30 | 0.19 / 0.14 | 0.25 / 0.10 | 0.00 / 0.69 | 0.00 |
| math/ops | 0.12 / 0.54 | 0.34 / 0.15 | 0.50 / 0.11 | 0.00 / 1.68 | 0.00 |
| algo/dp | 0.00 / 0.42 | 0.09 / 0.23 | 0.28 / 0.15 | 0.00 / 1.29 | 0.00 |
| code/kit | 0.09 / 0.51 | 1.00 / 0.12 | 0.88 / 0.08 | 0.00 / 2.82 | 0.00 |
| math/seq | 0.22 / 0.25 | 0.31 / 0.14 | 0.34 / 0.12 | 0.00 / 1.92 | 0.00 |
| algo/pipe | 0.06 / 0.24 | 0.53 / 0.04 | 0.44 / 0.03 | 0.00 / 1.29 | 0.00 |
| code/kit | 0.06 / 0.30 | 1.00 / 0.09 | 0.75 / 0.06 | 0.00 / 2.02 | 0.00 |
| math/digits | 0.09 / 0.43 | 0.28 / 0.08 | 0.38 / 0.05 | 0.00 / 2.62 | 0.00 |
| code/kit | 0.62 / 0.29 | 0.91 / 0.08 | 1.00 / 0.05 | 0.00 / 3.90 | 0.00 |
| algo/dp | 0.00 / 0.35 | 0.00 / 0.20 | 0.06 / 0.15 | 0.00 / 6.60 | 0.00 |
| math/ops | 0.22 / 0.22 | 0.28 / 0.08 | 0.31 / 0.11 | 0.00 / 8.07 | 0.00 |
| **mean** | **0.13 / 0.37** | **0.42 / 0.13** | **0.51 / 0.10** | **0.00 / 2.81** | **0.00 / 1.01** |

**Paired differences over the 12 concepts** (mean [95% bootstrap CI]):

| comparison | accuracy | lookahead loss |
|---|---|---|
| gen − constant | +0.13 [+0.05, +0.24] | −2.44 [−3.80, −1.31] |
| gen − no edit | +0.13 [+0.05, +0.24] | −0.64 [−0.78, −0.50] |
| gen − AdamW | −0.30 [−0.48, −0.15] | +0.24 [+0.19, +0.30] |
| gen − AdamW-2× | −0.39 [−0.55, −0.24] | +0.27 [+0.21, +0.34] |

**The generator is meta-trained online.** It starts from an exactly zero edit, so this phase includes its own learning. The frozen-generator evaluation phase (§2) was meant to measure it after training; it is incomplete.

## 2. Evaluation phase: generator frozen, 6 concepts from `gen_select`; INCOMPLETE

| arm | concepts finished | mean final accuracy | mean lookahead loss |
|---|---|---|---|
| AdamW | 6 / 6 | 0.44 | 0.098 |
| AdamW-2× | 6 / 6 | 0.39 | 0.088 |
| no edit | 6 / 6 | 0.00 | 0.99 |
| constant | 4 / 6 | 0.00 | 15.1 |
| gen | **1 / 6** | 0.12 (AdamW 0.25 on the same concept) | 0.24 (AdamW 0.11) |

- **No retention numbers for gen or the constant edit:** they are measured at the end of the stream, which neither reached.
- **AdamW-2× against AdamW** on these concepts: −0.05 [−0.08, −0.01] accuracy. Doubling AdamW's updates did not help here.

## 3. Compute, runtime, memory (measured)

**Isolated per-pass timing on the RTX 4090** (`stage1/timing_gen`, alone on the GPU):

| quantity | value |
|---|---|
| learner forward+backward (batch 8, about 1,180 tokens) | **0.173 s** (estimated 0.52) |
| lookahead forward+backward | 0.156 s |
| generator forward | 0.028 s |
| meta-backward | 0.054 s |
| peak memory (generator arm) | **6.0 GB**; AdamW 6.5 GB |
| generator parameters | 6.67M (the LoRA itself: 3.44M) |
| Mac M5, same pass | learner 1.30 s, generator 0.011 s, meta 0.055 s, peak 6.2 GB |

**Training-phase compute per arm** (learner forward+backward passes; seconds from the isolated timing):

| arm | passes | compute |
|---|---|---|
| gen | 288 | 576 (123 s) |
| constant | 288 | 576 (123 s) |
| AdamW | 288 | 288 (50 s) |
| AdamW-2× | 576 | 576 (100 s) |

**Overhead and equal-compute comparisons:**
- A training pass of the generator costs about **2.5× an AdamW step**. That is two learner passes plus about 0.08 s of generator work.
- A frozen generator would cost about 1.16× an AdamW step.
- **Equal compute**, gen 123 s vs AdamW-2× 100 s: accuracy 0.13 vs 0.51, lookahead loss 0.37 vs 0.10.
- **Equal steps**, gen vs AdamW: accuracy 0.13 vs 0.42, at about 2.5× the compute.

**Numerical stability:**
- accumulated-edit drift against a float64 running sum: max 6.5e-7 for gen, 4.9e-6 for the constant edit;
- every adapter finite;
- the safety cap bound on 0% of gen's matrix-sides and 0.01% of the constant edit's.

## 4. Verification (tests, `tests/test_hyperlora.py`, 14 tests)

**Edits and gradients:**
- the first edit is exactly zero in every mode;
- gradient reaches the generator; after warm-up every parameter group is active. In const mode, only the parts it never uses are dead.

**The edit takes effect:**
- the learner holds exactly θ + edit, and its loss changes;
- const never reads the learner; `none`/`reset` ignore a carried state, `persist` uses it.

**Meta-gradient:**
- **one step:** first-order equals exact (relative difference 3e-11, cosine 1.000000);
- **two steps:** first-order vs exact cosine **0.996**, relative difference 8.9%. That is the bias of the stop-gradient approximation on the tiny model;
- the runner's cotangent method equals autodiff of the stop-gradient unroll to < 1e-4.

**Lookahead gradient is at the post-edit weights:** it matches the reference gradient at θ + edit to < 1e-3, and is 10× further from the pre-edit gradient.

**Evaluation examples never reach training:**
- lookahead examples are extra *training* examples, disjoint by prompt from the learner's stream and from every test, across all 6 stream units;
- the 64-example stream is unchanged;
- tests are only passed to generation.

**Other tests:**
- 500 accumulated edits stay within 1e-5 of a float64 sum;
- the generator learns beneficial edits on the tiny model.

**On CUDA, 13 of 14 pass.** "Learns beneficial edits on tiny" fails its second criterion:
- the loss falls a lot, 12.3 → 9.3, well beyond the required 0.05;
- but the mean one-step gain over the last 20 passes is −0.001 (oscillation near convergence);
- it passes on the Mac. The criterion was not changed.

## 5. Incidents and deviations (all recorded; nothing overwritten)

1. **Data guard crash.** The first launch stopped every arm at concept 11 (gen_zoo 303, math/ops):
   - my disjointness assertion found 1 of 32 lookahead examples repeating a training prompt;
   - cause: tasks2 de-duplicates by problem key, not prompt text. The evaluator's own 64-example stream for that concept has only 63 distinct prompts;
   - fix: such examples are dropped from the lookahead set, and the regression test now covers every stream unit;
   - the crashed run is kept in `stage1_crashed_c11/` (about 9 GPU-minutes);
   - the per-concept summary is now written after every concept.
2. **CUDA backend faults** ("an illegal memory access was encountered") in 2 of 5 concurrent MLX processes:
   - **constant edit:** in generation, after concept 6. It was rerun alone; the partial run is in `const_crashed_c7/`;
   - **gen:** in a learner gradient, during the evaluation phase after concept 12;
   - single-process runs never failed, and the solo constant-edit rerun ran cleanly. Running 4–5 MLX CUDA processes concurrently is the likely trigger (not established).
3. **My error.** I stopped the instance while the constant-edit rerun was about 80 s from finishing. It has 16 of 18 concepts.
4. **Not rerun.** The generator's evaluation phase was not rerun. A solo rerun (about 6 min) would have taken the experiment past the 30-minute GPU limit.
5. **AdamW learning rate:** the evaluator default (1e-3, warmup 4); no sweep in Stage 1.

**Rental and GPU time:**
- instance up 07:36–08:10 PST, about 34 min, about $0.26. Total rental so far about $3.21 of $5;
- experiment GPU wall time: 8.9 min (crashed launch) + 16.2 min (main run, with the solo constant-edit rerun overlapping) ≈ 25 min.

## 6. What this does and does not establish

**Established** (one seed):
- the shared HyperLoRA mechanism produces end-to-end-trained, input-dependent LoRA edits that reduce future loss and raise accuracy over no edit and over a constant edit;
- loss improvements track accuracy across arms;
- runtime overhead of the generator itself is small (0.08 s per pass); the meta-training lookahead doubles learner compute.

**Not established:**
- competitiveness with AdamW at equal steps or equal compute;
- performance of the frozen generator on held-out concepts (incomplete);
- robustness across seeds.

**Run-to-run variation is large.** In the crashed first launch, the same generator reached 0.88/0.88 and 1.00/0.94 on two code/kit concepts. In the rerun, on the same concepts and data, it reached 0.06 and 0.62. The cause is not established; GPU nondeterminism under concurrency is one candidate.

**Possible causes of the gap to AdamW** (hypotheses, not tested):
- the one-step objective (short-horizon bias);
- only 288 meta-steps;
- no coordinate-wise normalisation in the edit;
- no momentum in Stage 1 (no state and no previous-edit input).

The last two are what Stage 2's state and previous-edit inputs add.

---

## Addendum (2026-12-31, GPU session 2): completed Stage 1 evaluation, span probe, measured Stage 2 timing

**Runs:**
- **Stage 1 completion:** the generator and constant-edit arms were rerun **one process at a time**, using the exact Stage 1 code (commit 25ca447). The runs are `stage1/gen_seq` and `stage1/const_seq`.
  - Both finished all 18 concepts with no faults.
  - The AdamW, AdamW-2× and no-edit runs from session 1 were already complete; they are combined in `stage1_completed/` (symlinks; `analysis.json`).
  - The crashed partial runs stay as recorded.
- **Rental:** 11:42–12:15 PST, about 33 min, about $0.25. The span probe's CPU linear algebra took 11 min of it. Experiment total about $0.51; overall rental about $3.46.

### A. Frozen generator on the 6 held-out `gen_select` concepts (equal steps)

| arm | final accuracy (mean) | AULC | retention at stream end | mean lookahead loss |
|---|---|---|---|---|
| **gen (frozen)** | **0.00** (0 on all 6) | 0.015 | 0.00 | **1.24** (0.46 → 2.22 across concepts) |
| constant edit | 0.00 | 0.000 | 0.00 | 11.3 |
| AdamW | 0.44 | 0.180 | 0.19 | 0.098 |
| AdamW-2× | 0.39 | 0.175 | 0.18 | 0.088 |
| no edit | 0.00 | 0.000 | 0.00 | 1.00 |

**Paired over the 6 concepts:**

| comparison | result |
|---|---|
| gen − constant, lookahead loss | −10.1 [−12.6, −7.6] |
| gen − no edit, lookahead loss | +0.24 [−0.21, +0.63]: no better than no edit; on average worse |
| gen − AdamW, accuracy | −0.44 [−0.74, −0.15] |
| gen − AdamW, AULC | −0.16 [−0.33, −0.02] |

**Why the loss is no better than no edit** (measured; the cause is a hypothesis):
- **Each pass helps:** the frozen generator's per-pass gain on unseen training examples is positive in every concept, 0.01–0.14 per pass (AdamW about 0.05).
- **Each new concept starts badly:** first-chunk lookahead loss is 2.2–3.6, against about 1.0 for the untrained model.
- **The edits are small and fixed in size:** RMS about 1.5e-4 throughout, so 24 passes don't recover.
- **Hypothesis:** the adapter the generator carries forward harms new concepts (interference), and the generator's learned step scale is too small to overcome it. Not established.

**Input dependence** (24 checks, the first pass of every evaluation chunk):
- the learner's own edit gains +0.167 [+0.06, +0.31];
- an edit built from an earlier concept's inputs *loses* 0.143 [−0.21, −0.08];
- the two edits have cosine 0.92: mostly a shared direction, plus an input-specific part that decides whether the step helps or hurts.

**Loss vs accuracy:** Spearman −0.66 across (arm, concept) pairs. Lower loss goes with higher accuracy, but the generator's loss never got low enough for any held-out accuracy.

**Run-to-run variation:** the sequential gen training phase gave accuracy 0.112 and loss 0.52, against 0.128 and 0.37 in the concurrent session-1 run on the same stream.

**Equal compute:**
- **Training phase:** gen's training compute was 123 s at isolated per-pass costs, against AdamW-2×'s 100 s. AdamW-2× is far ahead: 0.51 vs 0.11 accuracy.
- **Evaluation phase:** frozen gen costs about AdamW's per pass (about 0.20 s), so the equal-steps comparison above is also equal-compute.

**Stage 1 conclusion:**
- **Implementation milestone met:** generation is beneficial and input-dependent at the one-step level.
- **A frozen one-shot generator does not transfer** to new concepts within a continuing learner. Its held-out performance is no better than no training, and far below AdamW.

### B. Mixing-span probe (RTX 4090; AdamW on gen_zoo 300 math/ops; 24 passes; same trajectory for every threshold)

This is the share of an AdamW update inside the row span the **mixing head** can combine. It excludes the free head and uses AdamW's *own* previous update or first moment, so it measures the mixing span, not full generator capacity.

| span | SVD, rel. threshold 1e-10 | SVD, 1e-6 | unpivoted QR | Mac (first run, QR) |
|---|---|---|---|---|
| Stage 1: parameter + gradient rows | **0.398** | 0.398 | 0.398 | 0.389 |
| + AdamW's own previous update | **0.881** | 0.881 | 0.880 | 0.869 |
| + AdamW's first moment m | **0.572** | 0.571 | 0.572 | 0.569 |

- **Not sensitive to the threshold.**
- **QR and SVD agree:** they differ by < 1e-3 on this data.
- **Mac vs CUDA:** the Mac figures (39%, 87%) differ from CUDA by about 0.01 (backend numerics).

### C. Measured Stage 2 cost (isolated, RTX 4090; `stage2_timing/`)

| per pass (s) | persist | reset | AdamW | normalised gradient |
|---|---|---|---|---|
| learner forward+backward | 0.171 | 0.158 | 0.159 | 0.160 |
| lookahead forward+backward (training only) | 0.163 | 0.147 | – | – |
| generator forward | 0.028 | 0.026 | – | – |
| meta-backward (0.55 s per 8-pass window) | 0.069 | 0.066 | – | – |
| optimizer / apply | 0.005 | 0.004 | 0.042 | 0.023 |
| **training compute per pass** | **0.435** | **0.401** | **0.201** | **0.183** |
| wall per training concept (24 passes, 1 score) | 17.4 s | 18.3 s | 11.4 s | 14.5 s |
| peak memory | 7.1 GB | 7.2 GB | 5.9 GB | 5.8 GB |

**Equal measured compute:**
- **Training phase:** the generator's training compute is about 2.2× AdamW's per pass, so the equal-compute AdamW arm takes **13 updates per chunk**. Its training-phase compute is 1,152 × 13/6 × 0.201 ≈ 502 s, against persist's 1,152 × 0.435 ≈ 501 s.
- **Evaluation phase:** a frozen generator pass (about 0.20 s) costs about the same as an AdamW pass, so plain AdamW is the equal-compute reference there.
- **Curves:** the per-pass cumulative measured training seconds (`t_train`) give loss and accuracy against compute.
