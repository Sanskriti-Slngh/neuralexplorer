# Task 5B review: fixes, diagnostics and the controlled execution comparison

This report responds to two independent reviews: one of commit `0dd8120` (Task 5B), and one of `7c21c4f` / `18bd009` (the diagnostics). Everything ran on CPU only, with no GPU and no dev or sealed-eval scoring.

Implementation commits, each pushed before its experiments ran: `7c21c4f` (round 1) and `18bd009` (round 2). Outputs are in `runs5b_review/`.

## Summary

1. **Isolated execution works, including D4.** With the original encoding, the unchanged backbone learns copy, FLIPH and ROT90 on held-out grids within 600 steps and with no demonstrations. Variable-size FLIPH reaches 85% exact and variable-size ROT90 reaches 88%. So the Task 5B report's leading hypothesis is **not supported**: the positional encoding does not prevent D4 execution.
2. **The dimension-aware encoding shows no consistent benefit.** It is ahead on variable-size FLIPH (final 0.95 vs 0.85; last-3-evaluation mean 0.81 vs 0.77), behind on copy (0.94 vs 0.98 last-3) and level on ROT90 (0.83 vs 0.87 last-3) and fixed-size FLIPH. This is one seed with SE ≈ 3 points per evaluation, so no difference here is established.
3. **The Task 5B model mostly predicts background for D4 and SHIFT.** For ROT90, FLIPH and FLIPV, cell accuracy is 0.73–0.79 against 0.70–0.73 for an all-background prediction. Foreground recall is only about 0.2, against the input and the target alike. The headline "cell 0.77" was mostly background.
4. **The recurrence freezes after a few loops.** The hidden state grows as about t·‖x‖, its direction is fixed by loops 4–5, and the readout barely changes after loop 8. This happens in every checkpoint, including the untrained model. The architecture was not changed.
5. **P1 was a real trainability failure, not only a budget one.** P1's cell accuracy was 0.73 against a 0.71 all-background baseline. Memorising 6 single episodes at a fixed depth does work (5 of 6 exact by step 150).
6. **Remaining gap:** what separates success here from the Task 5B failure is the pilot setting, not the encoding: demonstrations, a 1–16 loop range, a 10×10 canvas, grids up to 8×8, and mixed operations.

## 1. Indexing bug in `exact_on()` (fixed)

- **The bug:** `token_budget_batches` forms batches in length order. The old `exact_on()` appended results in that order, while `stage_p1` read `res[t][i]` as belonging to sample `i`.
- **The fix:** results are written back to each sample's own index.
- **Regression test:** `tests/test_task5b_review.py::test_exact_on_restores_sample_order` uses targets the model gets right exactly on even indices. On the old code it returns `[0,0,0,0,1,1,1,1]` instead of `[1,0,1,0,…]`.
- **Effect on reported numbers:** none.
  - The per-depth means were unaffected.
  - P1's group metrics were 0 both before and after the fix. With 1 of 256 episodes exact, any assignment gives 0.
- **Canvas size:** `exact_on()` also hardcoded `canvas_side=10`. It is now a parameter, and the controlled runner passes `CANVAS=6`. A test checks agreement with the primary evaluation. In the controlled run, the extra `final_exact_all_depths` field was computed before this fix at canvas 10, an input distribution the models never saw. It is renamed `…_INVALID_canvas10` and not interpreted. The models were not saved, so it was not recomputed. All results below come from the primary evaluation at canvas 6.
- **Other callers** of the length-sorted batcher already mapped results back by index or `argsort`.

## 2. Execution metrics: is the model learning background?

**New metrics:** `srsi_data/metrics.py` gains `execution_metrics`, which the evaluator reports. All are computed on the true-dimension region, with colour 0 as background:

- `bg_frac`: the share of background cells, which is the cell accuracy of an all-background prediction.
- `bg_acc`: accuracy on background cells.
- `fg_precision` and `fg_recall`: colour-correct precision and recall on foreground cells.
- `fg_detect_prec` and `fg_detect_rec`: the same, ignoring colour.

The default metric set is unchanged.

**The probe:** 32 fresh single-operation episodes per operation, drawn from the training distribution (`runs5b_review/exec_probe.json`). Scores are at loop 16 for the selected Task 5B checkpoint (step 9460):

| op | exact | exact, true dims | cell | all-bg baseline | fg recall | fg precision | fg recall against the query |
|---|---|---|---|---|---|---|---|
| ROT90 | 0.00 | 0.00 | 0.789 | 0.729 | 0.21 | 0.46 | 0.19 |
| FLIPH | 0.00 | 0.00 | 0.752 | 0.695 | 0.24 | 0.53 | 0.29 |
| FLIPV | 0.00 | 0.00 | 0.729 | 0.705 | 0.22 | 0.42 | 0.25 |
| SHIFT | 0.09 | 0.09 | 0.800 | 0.802 | 0.31 | 0.38 | 0.27 |
| CROP | 0.31 | 0.31 | 0.711 | 0.241 | 0.86 | 0.69 | 0.80 |
| RECOL | 0.62 | 0.62 | 0.959 | 0.740 | 0.85 | 0.90 | 0.04 |

**Answer: yes, for D4 and SHIFT.** Their cell accuracy is within −0.2 to +6 points of predicting all background. Foreground recall is about 0.2 whether scored against the target or the input. The model neither transforms nor copies; it outputs mostly background with scattered foreground. RECOL and CROP genuinely learn foreground.

**Dimensions are not the bottleneck for this model:** exact with true dimensions equals exact.

**The P1 model** (`runs5b_review/p1_corrected.json`, its own 256 training episodes):

- cell accuracy 0.732 against 0.710 all-background;
- foreground recall 0.107;
- exact with true dimensions 0.027;
- dims 0.59.

It learned little beyond background and partial size prediction.

## 3. Recurrent input accumulation (audit only; no change)

`srsi_model/diagnostics.loop_trace` is an instrumented copy of the recurrence. A test checks that it reproduces the model's hidden states exactly. Results are on 48 probe episodes (`runs5b_review/loop_audit.json`).

**Step-9460 checkpoint:**

| loop t | ‖x‖ | ‖h_t‖ | ‖h_t‖/(t‖x‖) | ‖x‖/‖h_{t−1}‖ | ‖Δh‖/‖h_{t−1}‖ | cos(h_t, h_{t−1}) | readout change |
|---|---|---|---|---|---|---|---|
| 1 | 17.3 | 21.1 | 1.22 | – | – | – | – |
| 2 | | 39.1 | 1.13 | 0.92 | 0.97 | 0.957 | 0.287 |
| 4 | | 75.3 | 1.08 | 0.33 | 0.33 | 0.997 | 0.073 |
| 8 | | 148.1 | 1.07 | 0.14 | 0.14 | 1.000 | 0.021 |
| 16 | | 293.9 | 1.06 | 0.07 | 0.07 | 1.000 | 0.007 |

**What the audit shows:**

- **Linear growth:** ‖h_t‖ ≈ t·‖x‖. The relative change per loop is ≈ 1/(t−1), which pure accumulation of x predicts.
- **Small block updates:** the residual updates inside the blocks have norm about 6–10, nearly constant across loops, against ‖h‖ reaching about 300.
- **Fixed input to the blocks:** the pre-norm blocks therefore see an almost fixed normalised input after about loop 4.
- **All checkpoints:** the same pattern holds for the untrained, P1 and step-2378 models.

**Reading (evidence, not a change):** the recurrence gives at most a few effective iterations. This is consistent with Task 5B's depth gains levelling off at loop 8. It is not why D4 fails: the controlled runs learn D4 at loop 2.

## 4. Dimension-aware encoding: information preserved, target dimensions not exposed

- **What it adds:** with the opt-in `dim_aware=True`, every visible grid token also carries (H−1−r, W−1−c). Canvas and size tokens carry `UNKNOWN`.
- **Information preserved:** tests show that (r + rrow + 1, c + rcol + 1) recovers each visible grid's (H, W) at every token.
- **Target dimensions not exposed:** every model input, and the embedding itself, is bit-identical whether the target is 3×7 or 9×2. Changing the query's size does change the embedding.
- **Default path unchanged:** 409,030 parameters, identical tensors and identical initialisation. Earlier checkpoints load unchanged.
- **Batch plumbing:** every `collate()` call in `srsi_model/` and the Task 5B scripts passes `dim_aware=model.cfg.dim_aware`. A dimension-aware model given a plain batch raises a clear error.
- **End-to-end test:** a dimension-aware model trains through `collate`, the forward pass, the 5B loss and AdamW, and its loss falls with gradient reaching the extent projection. It is then evaluated through `exact_on` and `per_sample_metrics`.

## 5. Controlled execution comparison: original vs dimension-aware

**Setup** (`scripts/task5b_controlled.py`):

- **Datasets:** four isolated-execution datasets, each applying one fixed `srsi_env.ops` operation, with **no demonstrations**:
  - copy (sides 2–6);
  - FLIPH at fixed 6×6;
  - FLIPH with variable sides 2–6;
  - ROT90 with variable sides 2–6 (output W×H).
- **Grids:** background 0 and 1–3 colours. Grids that an operation leaves unchanged are rejected, so copying the input is never correct on the flip and rotation tasks.
- **Data:** fresh batches of 32 each step, and a fixed held-out set of 128 excluded from training.
- **Training:** canvas 6, supervision at loop 2, 600 steps, AdamW at lr 1e-3 with 20 warm-up steps, no weight decay, clip 1.0.
- **Pairing:**
  - Both models are built from seed 0. The extent projection is built last, in a forked RNG with its own seed.
  - **All shared weights start identical** (asserted), and the global RNG stream is untouched.
  - Both models see the identical batch sequence.
  - **Parameters:** 409,030 vs 425,414, a difference of **+16,384** (one 128×128 projection).

**Held-out exact match** (evaluations every 50 steps; true-dimension exact is within 0.03 of these):

| task | model | final (step 600) | mean of last 3 evals | best | first step ≥ 0.5 | final cell | final fg recall |
|---|---|---|---|---|---|---|---|
| copy | original | 0.984 | 0.982 | 0.984 | 400 | 0.999 | 0.999 |
| copy | dim-aware | 0.945 | 0.935 | 0.984 | 450 | 0.997 | 0.999 |
| FLIPH fixed 6×6 | original | 1.000 | 1.000 | 1.000 | 300 | 1.000 | 1.000 |
| FLIPH fixed 6×6 | dim-aware | 1.000 | 1.000 | 1.000 | 250 | 1.000 | 1.000 |
| FLIPH variable | original | 0.852 | 0.766 | 0.852 | 450 | 0.994 | 0.996 |
| FLIPH variable | dim-aware | 0.945 | 0.807 | 0.945 | 450 | 0.998 | 1.000 |
| ROT90 variable | original | 0.883 | 0.870 | 0.938 | 400 | 0.992 | 0.994 |
| ROT90 variable | dim-aware | 0.891 | 0.826 | 0.891 | 400 | 0.995 | 0.997 |

**Learning curves:** every curve sits at 0 exact for 250–350 steps, then rises sharply. The curves are noisy, for example dim-aware FLIPH variable goes 0.87 → 0.55 → 0.92. The variable-size tasks had not converged at 600 steps.

**Gradient flow:** pre-clip L2 norms, averaged over the 50 steps before each evaluation (`grad_norm_mean` in the JSON):

- **Attention:** block-0 attention carries the largest gradient once learning starts (for example 3.0–4.0 at steps 300–600 on the variable-size tasks). Block-1 attention carries about 1.0.
- **Extent projection:** it receives substantial gradient in every dimension-aware run (0.9–2.1 on the variable-size tasks at steps 300–600; 0.11–0.14 early on), comparable to block-1 attention. It is used, not ignored.
- **Output heads:** they dominate early (cell head about 1.8 at step 50) and fall to 0.04–0.11 as the fit improves. The height and width heads fall fastest: sizes are learned first.
- **Fixed-size FLIPH:** all gradients fall to about 0 once the task is solved (loss 0).

**Interpretation: capacity vs positional information.**

- **Two confounded changes:** the dimension-aware model differs in two ways at once. It has extra extent information (H−1−r, W−1−c), and it has 16,384 extra learned parameters (+4.0%). The parameters enter only through the extent input. They are zero on canvas and size tokens.
- **No ablation separates them:** for example, a model that keeps the projection but feeds it constant or shuffled extents. That was out of budget, as instructed.
- **So any difference would be inconclusive about mechanism**, and none is consistent in any case:
  - Dim-aware is ahead on variable-size FLIPH, the only task where knowing W helps. But the gap shrinks to 4 points in the last-3 mean, within single-seed noise.
  - It is level on fixed-size FLIPH, where extents carry no information.
  - It is behind on copy and slightly behind on ROT90 in the last-3 means.
- **What the results do establish:** positional information about extents is **not necessary** for D4 execution in this backbone.

## 6. Trainability (overfit) diagnosis

- **P1 failed its target:** 0.4% exact on 256 mixed episodes after 687 steps, about 40 passes. It ended at cell 0.73 against a 0.71 background baseline.
- **Inputs to the diagnosis:**
  - P1's log: every logged step clipped, with median pre-clip gradient norm 2.9. Its last five logged losses ranged 1.1–2.4 and cell CE stayed around 0.8–0.95.
  - The stopped ladder: 6 single episodes, fixed depth 8, lr 1e-3. Loss fell to 0.046 and 5 of 6 were exact by step 150, including ROT90 and FLIPH.
  - The controlled runs: they generalise D4 within 600 steps.
- **Conclusion:**
  - The model and loss can fit and generalise single operations.
  - P1's failure comes from its setting: a high lr (3e-3), uniform depth 1–16 with about 43 updates per depth, 256 mixed episodes with demonstrations, and a fixed budget.
  - The recurrence freeze limits the benefit of depth but does not prevent learning at shallow depth.
  - The ladder runs that would have separated lr from depth sampling (B, C, D) were stopped unrun when the controlled comparison superseded them.

## 7. What this leaves for the next step (not started)

Isolated execution succeeds, so the precondition for revisiting mixed-operation rule inference is partly met. Variable-size execution is at 0.85–0.95, not 1.0, after 600 steps, and was still improving.

The settings that differ between this success and Task 5B's D4 failure are:

- demonstrations and inferring the rule;
- a loop range of 1–16 rather than a fixed 2;
- a 10×10 canvas and grids up to 8×8;
- mixed operations.

Varying them one at a time is the natural next diagnosis. Separating capacity from information for the extent encoding needs the constant or shuffled extent control described above.

No mixed-operation or larger training was started.

## 8. Budget and data use

| stage | CPU-s |
|---|---|
| P1 re-score (`p1fix`) | 28.2 |
| execution probe (run twice; the second added query-foreground recall) | 139.9 |
| loop audit | 11.5 |
| ladder: first attempt, killed by a broken output pipe | 35.4 |
| ladder: second attempt, stopped when superseded (charged conservatively: last logged 136.5 + 60) | 196.5 |
| controlled timing | 1.7 |
| controlled comparison (8 runs × about 41) | 330.3 |
| **total** (`runs5b_review/cpu_ledger.json`, cap 900) | **743.5** |

- **Not in the ledger:** unit tests, about 50 s per full suite, run a few times.
- **GPU:** 0.
- **Data:** training-distribution episodes only, plus synthetic grids for the controlled tasks.
- **Dev:** not scored.
- **Sealed eval pool:** never touched.
