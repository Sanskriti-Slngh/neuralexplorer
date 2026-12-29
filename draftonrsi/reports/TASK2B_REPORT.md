# Task 2B report: a valid looped-reasoning baseline on ARC-Mini

Date: 2026-12-28.
- **Unchanged:** the backbone (409,030 parameters, 2 shared blocks, 16 loops), depth-weighted supervision, AdamW, the dataset (v2, frozen) and the earlier RSI project.
- **Not implemented:** halting, generator, verifier and self-modification.
- **Never accessed:** metatrain, RSI, intermediate-transfer and final-transfer data.

## Answer

The looped Transformer **learns ARC-Mini transformations for familiar families**, and **more loops help substantially**.
- **Accuracy:** on 2,400 held-out instances of the 24 trained families, exact episode accuracy is 8.4% at 1 loop and 26.5% at 16 loops.
- **Loop gain:** +18.1 pp, with a paired-bootstrap 95% CI of [16.4, 19.8].
- **Baselines:** the best trivial baseline reaches 4.2%.
- **Criteria:** all six preregistered pilot targets pass.

It does **not** generalise to the 4 unfamiliar development families: 1 of 300 episodes exact (0.3%). On those families it is below the trivial baselines in both exact accuracy (copying the last demo output gets 3.7%) and cell accuracy (copying the input gets 75.4%, the model 71.8%).

Most of the loop gain is reached by loop 8 (16 − 8 = +0.5 pp, CI [−0.5, 1.3]). The gain is concentrated in 8 of the 24 families, and 10 families are never solved at any depth. These results establish a working recurrent baseline. They are not evidence of general reasoning or computational abstraction.

## 1. Hardware, run history and budget

| item | value |
|---|---|
| Hardware | Apple M5 GPU via PyTorch 2.16 MPS; 16 GB unified memory (TITAN RTX and ORCD unavailable) |
| Configuration | lean: 8,192-token batches, per-loop gradient checkpointing, about 2.1 GB peak MPS driver memory |
| Throughput (profiled) | 0.668 s per step (mean), 18.9 samples/s, 11.8k tokens/s; instval pass 12.9 s |
| Throughput (training) | median 0.70 s per step, 17.3 samples/s |
| Planned schedule | 4,243 steps (from measured throughput); warm-up 212 steps (5%), cosine 1e-3 → 1e-4 |
| Training exposure | **3,749 steps (88% of plan), 49,705 examples, 2.20 epochs, 29.4M tokens**; final lr 1.33e-4 |
| Memory | pressure level 1–2 (never critical) over 102 checks; no memory stop |
| GPU budget (one aggregate watchdog, `runs2b/gpu_ledger.json`) | **3,402 of 3,600 s**: profile 41.8 + training 2,273.3 (interrupted) + 998.0 (resumed) + final evaluation 89.0 |
| CPU preparation | about 2 CPU-min of 15 (the largest item was the CPU train-and-resume test, 41 CPU-s) |

**Power loss.** The laptop's battery died at about 37 minutes of training. Before the cut, step time rose to 2.1–2.2 s, which looks like low-battery throttling; the stall rule logged 2 slow windows but did not trigger.
- **Recovery:** the last resumable checkpoint (`last.pt`, step 2,567, saved at the 37.3-minute validation) was intact. After the reboot, the machine was left to settle (load below 4) on AC power. Training then resumed with the identical optimiser state, learning-rate schedule and data order (the epoch RNG was restored), and ran to its budget-derived deadline.
- **Accounting:** the interrupted run is charged at its last heartbeat plus 30 s, a conservative upper bound.

The automatic 30-minute learning check passed on all four signals: exact episode accuracy, exact accuracy with true dimensions, dimension gain and the drop in loss@16.

## 2. Selected checkpoint (frozen before held-out evaluation)

| | |
|---|---|
| Path | `runs2b/frozen/selected.pt` (read-only copy of `runs2b/train/best.pt`) |
| SHA-256 | `0e75f47ed2a9c01992a8ab806d4ad51beaffce72deb981182d97e5011f7c211a` |
| Step | 3,749 (the final validation; best on the rule below) |
| Selection rule | max instval loop-16 exact episode accuracy (960 episodes); ties go to min loop-16 validation loss |
| instval at selection | exact episode @16 25.2%, @1 9.7%; dims 98.5%; cell (predicted dims) 81.8%; loss@16 0.497 |

Intermediate and resumable checkpoints are also saved: `runs2b/train/ckpt_15min.pt`, `ckpt_30min.pt` and `last.pt`.

## 3. Metric definitions

One module, `srsi_data/metrics.py`, defines every metric, and both training-side validation and the evaluator process use it; `tests/test_metrics_2b.py` checks that the two agree. True dimensions are used only at scoring time, and for held-out data only inside the evaluator process.
- **exact (episode):** every query of the episode is exact.
- **exact (query):** the query's prediction is exact.
- **dims:** predicted dimensions equal the true dimensions.
- **cell_pred:** cell accuracy using the *predicted* dimensions. Target cells outside the predicted grid count as wrong.
- **cell_true_region:** cell accuracy on the true output region of the *uncropped* canvas.
- **exact_true_dims:** the canvas cropped to the true dimensions is exact, which isolates transformation accuracy from dimension prediction.

Episodes are dimension-preserving if every query's output has the input's shape.

## 4. Results by reasoning depth

**Held-out instances (familiar families; 2,400 episodes, 2,700 queries):**

| loops | exact episode | exact query | dims | cell_pred | cell_true_region | exact_true_dims |
|---|---|---|---|---|---|---|
| 1 | 0.084 | 0.081 | 0.965 | 0.727 | 0.730 | 0.081 |
| 2 | 0.176 | 0.184 | 0.979 | 0.780 | 0.782 | 0.186 |
| 4 | 0.230 | 0.255 | 0.985 | 0.809 | 0.811 | 0.261 |
| 8 | 0.260 | 0.287 | 0.986 | 0.822 | 0.824 | 0.296 |
| 16 | **0.265** | 0.291 | 0.983 | 0.824 | 0.827 | 0.301 |

The peak is 0.269 at loop 12.

**Dev families (unfamiliar; 300 episodes, all dimension-preserving):**

| loops | exact episode | dims | cell_pred | exact_true_dims |
|---|---|---|---|---|
| 1 | 0.000 | 0.997 | 0.699 | 0.000 |
| 4 | 0.000 | 1.000 | 0.724 | 0.000 |
| 16 | 0.003 | 0.997 | 0.718 | 0.003 |

The instval selection set (960 episodes) tracks the held-out set closely: 0.097 at 1 loop, 0.260 at 8 and 0.252 at 16.

**Trivial baselines** (exact episode / cell_pred / dims):

| baseline | held-out | dev families |
|---|---|---|
| copy query input | 0.000 / 0.544 / 0.862 | 0.000 / 0.754 / 1.000 |
| last demo output | 0.001 / 0.442 / 0.926 | 0.037 / 0.622 / 1.000 |
| modal demo output | 0.000 / 0.433 / 0.926 | 0.023 / 0.619 / 1.000 |
| constant fill (mode colour; size = query if demos preserve size, else last demo output) | 0.000 / 0.465 / **1.000** | 0.000 / 0.638 / 1.000 |
| colour map from demos | 0.042 / 0.080 / 0.074 | 0.000 / 0.012 / 0.000 |

**Primary comparison** (held-out, all 2,400 episodes; paired episode bootstrap, 5,000 resamples):

| contrast | gain (exact episode) | 95% CI |
|---|---|---|
| loop 16 − loop 1 | +0.181 | [0.164, 0.198] |
| loop 16 − loop 2 | +0.089 | [0.074, 0.105] |
| loop 16 − loop 4 | +0.035 | [0.023, 0.048] |
| loop 16 − loop 8 | +0.005 | [−0.005, 0.013] |

**Breakdowns** (held-out; loop-16 exact episode; gain 16 − 1 with CI):
- **Excluding `QBfDBScs`** (2,300 episodes): 0.276; gain +0.188 [0.170, 0.207].
- **Dimension-preserving** (2,028): 0.236; gain +0.161 [0.144, 0.178]; 16 − 8 is −0.001.
- **Dimension-changing** (372): **0.422**; gain **+0.288** [0.223, 0.349]; 16 − 8 is +0.038 [0.005, 0.067]. These problems benefit most from extra loops.
- **Dev families:** gain +0.003 [0.000, 0.010]. No dev-family episode is dimension-changing, so that breakdown is empty.

**Loop dynamics** (held-out, episode level):
- 636 episodes are solved at loop 16, and 1,609 are never correct at any loop.
- Of those solved at 16, 145 are already stable from loop 1, 180 from loop 2 and 87 from loop 3. 8.6% were unsolved at every one of loops 1, 2, 4 and 8.
- There are 609 incorrect→correct and 175 correct→incorrect transitions, and 646 episodes flip at least once. Recurrence is not monotone: some correct answers are later lost.

**Inference cost** (separately timed fixed-depth passes, 160 held-out inputs, M5 MPS): 0.51 ms per episode at 1 loop, 1.77 ms at 4, 3.46 ms at 8 and 6.82 ms at 16. That is about 0.42 ms per extra loop, linear in depth. Accuracy per millisecond flattens after about 4 ms, or about 9 loops (figure 7).

## 5. Per-generator results (exploratory; held-out, 100 episodes each)

These findings are secondary to the overall comparison above, with no multiplicity correction.
- **Large loop gains (exact @1 → @16):** `gVmQ7zac` 0.00 → 0.96; `QfFKb3t2` 0.23 → 0.97; `cLpAqHMF` 0.00 → 0.63; `BmszN4Ff_1` 0.00 → 0.62; `WXFqRz6U` 0.00 → 0.59; `cenVXPA4` 0.00 → 0.52; `daCbhyzc` 0.00 → 0.28; `46doKrgA` 0.06 → 0.25. All 8 have a CI lower bound above 0.
- **Solved without loops:** `9NqP9sGU` is 0.98 at loop 1.
- **Degrades with depth:** `BmszN4Ff` falls from 0.50 to 0.27 (gain −0.23 [−0.35, −0.10]): later loops undo correct row-majority answers.
- **Never exact at any depth (10 families)**, despite often high cell accuracy: `efuWq63Q` (cell 0.93), `4odGuajv` (0.90), `EtNkMm8Q` (0.85), `NAcaAjFv` (0.85), `bNToUif2` (0.76), `QyGcGH5Y` (0.73), `dTdkTfHe` (0.70), `NhQ2VK7K` (0.69), `A9KQWNur` (0.60), `fGQvY4EC` (0.57). Three more score almost nothing: `TKboHv7E` (cell 0.29, dims 0.87), `e5vP8V72` (cell 0.24) and `QBfDBScs`.
- **`QBfDBScs` is the clearest negative.** The colour-map heuristic solves it 100%, but the model solves only 1%, although it gets 32% with true dimensions and 96% cell accuracy. The model has not learned to read a colour mapping off the demonstrations.
- **Dev families:** `X6HCwSYD` 0.013 at 16; the other three are 0.

## 6. Preregistered pilot targets (held-out instances, loop 16)

| target | value | result |
|---|---|---|
| Exact episode accuracy ≥ 10% | 26.5% | **pass** |
| Dimension accuracy ≥ 85% | 98.3% | **pass** (but the trivial size rule in the constant-fill baseline gets 100%, so this is not above baseline) |
| Cell accuracy ≥ 65% (cell_pred) | 82.4% (cell_true_region 82.7%) | **pass** (copy-input baseline 54.4%) |
| Exact excluding QBfDBScs ≥ 5% | 27.6% | **pass** |
| Loop 16 − 1 gain ≥ 2 pp, CI lower bound > 0 | +18.1 pp [16.4, 19.8] | **pass** |
| ≥ 3 generators with positive loop gain | 11 positive (8 with CI lower bound > 0) | **pass** |

All targets were defined on held-out instances of familiar families. On unfamiliar families, which no target covered, the model fails.

## 7. Diagnosis

1. **Optimisation is not the bottleneck.** Loss fell steadily (validation loss@16 from 6.07 to 0.50) with no instability. At the deadline, validation accuracy was still rising (exact @16: 15.4% → 16.9% → 20.3% → 24.1% → 25.2% over the last five validations). Training was cut by the budget, not by convergence: 2.2 epochs and 88% of the planned schedule. **Insufficient training is a likely limiter on familiar-family accuracy.**
2. **Dimension prediction is largely solved.** Dims are 98–99%, but no better than a trivial size rule. Exact accuracy with true dimensions (30.1%) is barely above exact accuracy (29.1% per query), so dimensions are not what limits exactness.
3. **Transformation learning is the main bottleneck.** About 82% cell accuracy coexists with 26.5% exact accuracy. In 10 families most cells are right but no grid is ever exactly right, and a rule as simple as a colour map (`QBfDBScs`) is not learned.
4. **Generalisation to unfamiliar families is absent.** Dev-family accuracy is 0.3% exact and 71.8% cell, below copy-input. Combined with the `QBfDBScs` result, this suggests the model learns family-specific mappings rather than inferring rules from the demonstrations in context. No architecture change or extra experiment was made to test this (as instructed).
5. **Recurrence is effective but saturates and is not monotone.** Gains concentrate in loops 1→4, are not significant after loop 8 overall, and are largest for dimension-changing problems. There are 175 correct→incorrect transitions, and `BmszN4Ff` loses accuracy with depth.

## 8. Artifacts

| artifact | path |
|---|---|
| Code | `srsi_data/metrics.py`; `srsi_data/evaluator.py` (structured predictions); `srsi_model/budget.py`; `srsi_model/train2b.py`; `scripts/profile2b.py`; `scripts/eval2b.py`; `scripts/plot2b.py` |
| Tests | `tests/test_metrics_2b.py`, `test_train2b.py`, `test_eval2b_analysis.py`, plus the existing model, separation and dataset tests |
| Configuration | `configs/task2b.json` |
| Metrics | `runs2b/profile.json`; `runs2b/train/log.json`; `runs2b/eval/final_eval.json` |
| Logs | `runs2b/train_stdout_part1.log`, `train_stdout_part2.log`, `eval_stdout.log` |
| Figures (`runs2b/figures/`) | `1_convergence`, `2_exact_vs_loops`, `3_dims_vs_loops`, `4_truedims_vs_loops`, `5_first_stable_loop`, `6_per_generator_loop_gain`, `7_accuracy_vs_time` |
