# Environment v2 difficulty check: not validated

2026-12-30. 28 concepts, H1's learner, 2,260 GPU-seconds. Criteria as written beforehand in `PREREG.md`; numbers in `report.json`. Environment unchanged.

| | Criterion | Result | |
|---|---|---|---|
| D0 | Not known beforehand: at most .05 | .000 | Pass |
| D1 | Familiar valid at least .20 in 6 of 7 kinds | 6 of 7 (dynamic programming .02) | Pass |
| D2 | Room to improve: at most .85 | .39 familiar, .17 unseen | Pass |
| **D3** | **Unseen valid at least .05 in 4 of 7 kinds** | **2 of 7 (pipelines, code)** | **Fail** |
| **D4** | **At most 15% of right answers lucky** | **67 of 445 = 15.06%** | **Fail, by one answer** |

Written consequence: D4 requires a revision first. D3 alone would too, because only two kinds would remain and none from math.

## By kind (valid; mean of 4 concepts, so rough)
| | Familiar | Familiar, calculator on | Unseen | Unseen, calculator on | v1 familiar, unseen |
|---|---|---|---|---|---|
| Code | .81 | .81 | .75 | .75 | .92, .86 |
| Pipelines | .60 | .60 | .36 | .36 | .60, .24 |
| Digit functions | .51 | .99 | .00 | .00 | .44, .00 |
| Math operations | .32 | .84 | .02 | .22 | .53, .04 |
| Sequences | .28 | .94 | .04 | .46 | .32, .01 |
| Graph traversal | .21 | .21 | .00 | .00 | .39, .00 |
| Dynamic programming | .02 | .02 | .00 | .00 | .49, .00 |
| **Mean** | .39 | .63 | .17 | .26 | .53, .16 |

v1 had 3 concepts per kind. Familiar scores differ from v1 by more than .15 for dynamic programming, graph traversal and math operations.

## What it shows (after seeing the results, so exploratory)
- **It learns.** Familiar valid rises from 0 to .39 [.29, .50] and was still rising at update 24.
- **It learns rules better than it executes them.** With a calculator and the same adapters, the three math kinds reach .84 to .99.
- **It rarely generalises to longer problems.** Digit functions stop after the first of two steps in 90 of 96 cases. Training never shows two steps, so nothing teaches the model to repeat one. Sequences and
  math operations usually have the right number of steps and fail on arithmetic.
- **Dynamic programming in v2 is too hard for this budget.** It gained a constant and wider ranges. 27 of its 29 right answers are lucky, and it supplies 40% of all lucky answers.
- **v1 had the same gap.** Its unseen valid score was near zero in the same five kinds. Scoring only final answers hid it.
