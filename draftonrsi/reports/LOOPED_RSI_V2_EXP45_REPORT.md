# Experiments 4 / 5 / 5b: structured demonstration memory. Results (2027-01-02)

**Protocol:** `reports/LOOPED_RSI_V2_EXP45_PREREG.md`.
- The plan was frozen before any target was read: commit 20aa22e, with the checkpoint sha256s rechecked at evaluation.
- The **single-use** evaluation on `base_fresh2` (1,380 familiar-rule tasks) and `metatrain_fresh` (300 unfamiliar-rule tasks) ran once; the marker `runs_lrsi/v2/exp45/EVALUATED` exists.
- A dry run of the identical code on 30 training tasks caught and fixed one bug (the mismatched-partner search) before any target was read.

**Compute:**
- **RTX 4090:** 2,400 s of training per arm. Rental ran from 21:31:13 to 23:33:44 PST, **about 2.04 h, about $0.91** of the $1.30 cap, and the instance was stopped automatically.
- **Mac:** about 2,655 of the 4,200 approved s (on battery, user-approved).
- The gate cross-validation is reported separately (`reports/LOOPED_RSI_V2_GATE_AND_EXP45_PLAN.md`).
- The original 5-pass checkpoint is unchanged.

## Training (equal GPU wall time, 2,400 s each)

| arm | steps | s per step | examples drawn | cumulative passes | added parameters |
|---|---|---|---|---|---|
| 4: demonstration memory | 8,992 | 0.267 | 309,257 | 8.36 | 330,752 |
| 5: control | 12,114 | 0.198 | 424,197 | 9.61 | 0 |
| 5b: query-only memory | 11,200 | 0.214 | 392,325 | 9.26 | 330,752 |
| 5, equal-exposure snapshot (A5eq) | at step 29,263 | — | 769,299 total (arm 4: 769,276) | 8.36 | 0 |

**Inference cost** (Mac, 2 loops, measured): A4 0.323 s per task at 24 views; A5 0.295 at 24 and 0.421 at 35. So **A5's matched view count is 27** (11 for A4's 8 views).

## Verdict
**The primary comparison is not met, and the effect runs the other way.** A4 at 24 views: **0.696**. A5 at the matched 27 views: **0.717**.
- **−2.1 points; 20 gains against 49 regressions; p = 0.0006.**
- Worst family: panel_mirror −8, beyond the −3 guard.
- **Structured memory did not improve performance at matched training and inference compute.** It was worse.

## Separately reported quantities (`base_fresh2` unless stated; loop 2)

| model | single view | q-weighted vote | oracle (generation ceiling) | selection gap |
|---|---|---|---|---|
| A4 at 24 | 0.588 | 0.696 | 0.794 | 0.097 |
| A4 at 8 | 0.588 | 0.674 | 0.756 | 0.082 |
| A5 at 27 (matched) | 0.586 | **0.717** | **0.812** | 0.094 |
| A5 at 24 | 0.586 | 0.715 | 0.809 | 0.094 |
| A5 at 35 | 0.586 | 0.720 | 0.820 | 0.101 |
| A5b at 24 | 0.589 | 0.720 | 0.812 | 0.092 |
| A5eq at 24 (equal exposure to A4) | 0.569 | 0.690 | 0.786 | 0.096 |
| **unfamiliar rules (`metatrain_fresh`):** A4 at 24 | 0.013 | 0.033 | 0.103 | 0.070 |
| unfamiliar: A5 at 27 | 0.017 | 0.063 | 0.170 | 0.107 |
| unfamiliar: A5b at 24 | 0.023 | 0.057 | 0.147 | 0.090 |

## Comparisons (McNemar; Holm over the 9 secondaries)

| comparison | A | B | Δ points | gains / regressions | p | p (Holm) |
|---|---|---|---|---|---|---|
| **primary: A4 at 24 vs A5 matched (vote)** | 0.696 | 0.717 | **−2.10** | 20 / 49 | 0.0006 | — |
| A4 vs A5b at 24 (demonstration content vs capacity) | 0.696 | 0.720 | −2.32 | 18 / 50 | 0.0001 | **0.001** |
| oracle, A4 vs A5 matched | 0.794 | 0.812 | −1.81 | 24 / 49 | 0.005 | **0.032** |
| single view, A4 vs A5 | 0.588 | 0.586 | +0.14 | 68 / 66 | 0.93 | 1.0 |
| previously missing families, A4 vs A5 matched | 0.300 | 0.350 | −5.0 | 7 / 25 | 0.002 | **0.017** |
| unfamiliar rules, A4 vs A5 matched | 0.033 | 0.063 | −3.0 | 3 / 12 | 0.035 | 0.21 |
| **equal exposure, A4 vs A5eq at 24** | 0.696 | 0.690 | **+0.65** | 27 / 18 | 0.23 | 1.0 |
| memory use: A4 at 8 vs shuffled-output memory | 0.674 | 0.675 | −0.14 | 1 / 3 | 0.63 | 1.0 |
| memory use: A4 at 8 vs mismatched-task memory | 0.674 | 0.673 | +0.14 | 4 / 2 | 0.69 | 1.0 |
| A5b vs A5 matched (capacity alone) | 0.720 | 0.717 | +0.22 | 31 / 28 | 0.79 | 1.0 |

## Answers
- **Does structured memory help at equal compute?** No. At equal training wall time and matched inference time it is **2.1 points worse** (p < 0.001), with a lower generation ceiling (−1.8) and worse results on the previously missing families (−5.0).
- **At equal exposure?** About the same as the control: +0.65, not significant. The equal-compute deficit is mostly that the memory arm is **slower:** it saw 1.25 fewer passes in the same time and pays 9% more per inference.
- **Does the cross-attention use the demonstrations?** **No evidence that it does.** Replacing the memory with shuffled input–output pairs or another task's demonstrations (prefix unchanged) changes accuracy by ±0.14 points (1–4 tasks out of 1,380). The read did learn non-zero weights (output-projection norm 2.1, from 0). But its contribution does not depend on demonstration content, and a query-only memory of the same size (5b) performs as well as or better than it. *Caveat: its queries have no position or context; see "Limitation of the memory design" below.*
- **Previously missing capabilities:**
  - still missing in both arms: cond_recolor (vote 0.00 / 0.02, though its oracle is 0.42 / 0.55), repeat_k (0.00 / 0.05), legend (0.32 / 0.32) and seq2 (0.32 / 0.28);
  - improved in both arms relative to the 5-pass model on `base_val`: panel_mirror (0.87 for A5), geom (0.42) and select_crop (0.47), which points to **exposure** rather than memory;
  - the memory arm is *worse* on panel_mirror (−8) and select_crop (−7).
- **Familiar against unfamiliar rules:** familiar about 0.70–0.72 with voting; **unfamiliar 0.03–0.06** (dilate_k 0 in every arm, odd_one_out oracle 0.25–0.37). No arm generalises to the unfamiliar rule families.
- **Selection gap:** about 9–10 points in every arm, unchanged by the memory.

## Notes (descriptive, not preregistered)
*Corrected 2027-01-02. The first version said single-view accuracy "barely changed (about 0.59)". That was wrong: the 5-pass model's single-view accuracy on `base_fresh` is **0.4935** (`runs_lrsi/v2/selector/results.json`, `qvote_by_views/1`). The corrected comparison follows.*

**5-pass model on `base_fresh` against the 9.6-pass control (arm 5) on `base_fresh2`.** Both sets are 1,380 fresh draws of the same 23 families; the views and 2 loops are the same. The sets themselves differ, so this is descriptive, not a paired test.

| quantity | 5 passes (`base_fresh`) | 9.6 passes (`base_fresh2`) | Δ points |
|---|---|---|---|
| single view | 0.4935 | 0.5862 | **+9.3** |
| q-weighted vote at 24 views | 0.5862 | 0.7152 | **+12.9** |
| oracle at 24 views | 0.7051 | 0.8087 | +10.4 |
| selection gap at 24 views | 0.119 | 0.094 | −2.5 |

- About 4.6 more passes of ordinary training raised single-view accuracy, the vote and the generation ceiling together. This is the largest effect measured in the V2 line, and it comes from exposure, not from an architectural change.
- The extra training did not only make views agree: individual predictions improved by about 9 points.
- The selection gap shrank a little.

## Limitation of the memory design (affects how far the negative result reaches)
The read's **queries carry neither position nor context.**
- In `srsi_lrsi/v2.py:161`, the query is `model.embed(x_tokens) * sqrt(d)`: only the colour embedding of each query-grid cell. `nn.MultiheadAttention` adds no positional encoding, and no rotary position is applied.
- The query is not conditioned on the trunk's recurrent state. The read happens once, before the loop, and is added to the injection (`v2.py:411`). It is not recomputed per loop from the current prediction.
- So **every cell of the same colour issues an identical query and receives an identical memory vector.** Whatever the demonstrations contain, the read can only learn a per-task map from colour to an additive vector.
- The keys are position-aware (the encoder's RoPE blocks), but a position-free query cannot select a *location* in them.

The mechanism could not, in principle, retrieve the spatial or relational content that the missing families (repeat_k, seq2, legend, cond_recolor, select_crop) need. The null result of the shuffled and mismatched controls therefore shows that *this* read did not use the demonstrations. **It does not show that structured demonstration memory in general cannot help.** A read with positional, state-conditioned queries, recomputed per loop, was not tested. Per the decision of 2027-01-02, no further architecture experiments are planned.

## Status (2027-01-02)
The V2 backbone investigation is **closed**. The working backbone is the plain 9.6-pass checkpoint, `runs_lrsi/v2/exp45/arm_5/final.pt` (arm 5, 12,114 extra steps; no memory module). The original 5-pass checkpoint stays preserved, read-only.
