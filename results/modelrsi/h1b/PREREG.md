# H1b preregistration: weight and harness learning, and how they interact

Written 2026-12-30, before any model result in `modelrsi`. **Not started.** Two inputs are still missing and are filled in from H1 without
looking at any H1b result: the learning rate and the time per run. The user reviews the final version before the first run.

H1b is a hand-built comparison on development data. Its findings are exploratory. **No H1b system is a certified improvement.**

## Systems
Three switches: **W** weight learning (H1's learner), **M** memory (retrieved worked examples in the prompt), **P** process (arithmetic
checked at each step). M and P are harness changes; only M can supply the hidden rule.

| Cell | Concepts | Needs training |
|---|---|---|
| Base, W, M, WM | 28 (4 per kind) | W, WM |
| P, WP, MP, WMP | The first 14 of those (2 per kind) | No: reuse the W and WM adapters saved at each point of the curve |
| M placebo: examples from another concept of the same kind | 14 | No |
| W placebo: trained on solutions shuffled between problems | 14 | Yes |
| Voting: Base with several samples, at the compute of the dearest cell | 14 | No |
| Streams of 7 concepts, 2 seeds: W, M, WM | 14 per system | W, WM |

## Data
- Environment v1, `train` split, seeds from 1000. `selection` and `evaluation` are not touched.
- Tuning (7 concepts), main and stream concepts must differ in **behaviour** from each other and from those used in H1, checked by
  `scripts/audit_equivalence.py`'s method. Placebo and process cells reuse the main concepts on purpose, for pairing.
- Budget per concept, order of examples and 24 iid + 24 ood tests are as in H1 and identical across cells.
- Only examples that have already arrived may be retrieved. No tool may run the hidden rule or invented library.

## Tuning: 6 configurations on 7 concepts
Retrieval by similarity with k = 4, 8, 16; random retrieval with k = 8; WM trained with and without retrieved examples in its training
prompts, at the chosen k. Best mean AULC wins. W is not retuned, because H1 already tuned it.

## Measures
Primary: AULC, averaged over iid and ood. Secondary: accuracy before experience, gain from experience, final accuracy, forgetting.
Every contrast is paired by concept, with a bootstrap interval over concepts stratified by kind.

## Questions about single changes
| | Claim | Requirement |
|---|---|---|
| B1 | Weight learning works | W > Base and W > W placebo |
| B2 | Memory works | M > Base and M > M placebo |
| B3 | Process checking works | P > Base |
| B4 | Combining helps | WM > W **and** WM > M |

**Three possible outcomes for each claim, never merged:**
- *Supported*: every required interval lies above 0.
- *Contradicted*: some required interval lies entirely below 0 (the change harms), or entirely below 0.05 (no useful gain).
- *Inconclusive*: anything else. This is missing evidence, and is never described as "does not work".

Summary tables and headlines give the three counts separately. (Wording added 2026-12-30 at the user's request, before any run.)

## Interactions
For changes X and Y: `I = (XY - X) - (Y - Base)`. Computed for W with M (28 concepts), and for W with P and M with P (14 each). The
three-way term is reported without a conclusion.

Margin for "practically the same": d = 0.05. Labels are checked in this order, and the first that is satisfied applies:

| Label | Requirement (intervals, not point estimates) |
|---|---|
| **Interfere** | XY is worse than X, or worse than Y |
| **Unlock** | X and Y each gain less than d over Base, and XY beats Base, X and Y |
| **Complement** | XY beats both X and Y. Sub-label from I: more than additive, additive (I within ±d), or less than additive |
| **Substitute** | X and Y each beat Base, and XY is within ±d of the better one |
| **Inconclusive** | None of the above |

If only one change helps and XY merely matches it, the result is reported as "one change is sufficient", not as substitution.

Two checks against misreading:
- **Ceilings.** Accuracy cannot exceed 1, which makes additive gains look like substitution. I is also reported on the log-odds scale
  and on concepts where neither single change exceeds 0.85. A label that changes is reported as scale-dependent.
- **Problem-level unlocking.** Share of test problems solved by XY but by neither X nor Y, beside the reverse share. The strong form is XY
  beating the union of problems solved by X or Y, which even perfect choice between them could not do.

Labels are given overall. Per-kind results (4 concepts each) are descriptive only.

## Cost of each change
Reported for every cell:
- adaptation seconds per concept, inference seconds and tokens per answer, peak memory;
- accuracy against total compute at 10, 100 and 1,000 answers per concept;
- **verification cost:** pairs and GPU time needed to screen the change, and to certify its gain and retention at the H3 settings, projected
  by resampling the recorded paired differences;
- gain per GPU-hour of verification.

Projected verification cost is a planning figure, not a certification.

## Precision and extension
If paired differences have SD 0.15, 28 concepts detect a gain of 0.07 (80% power, one-sided 5%). An interaction combines four cells, so its SD can
be about 1.4 times larger: roughly 0.10 is detectable for W with M, and 0.14 for the 14-concept interactions. "Substitute" and "additive" need
narrow intervals and may well come out inconclusive in the lean version.

**One extension is allowed,** and only for a contrast whose interval contains both 0 and an effect of at least 0.05 in size.
- It adds 28 new concepts to that contrast's cells: at most 112 runs for the four main cells and 112 for the four process cells.
- To allow for two looks, every interval uses 97.5% coverage from the start.
- A contrast that is already conclusive is not extended. No second extension.

## Size
| Part | Runs | Of which train |
|---|---|---|
| Tuning | 42 | 14 |
| Main four cells | 112 | 56 |
| Placebos | 28 | 14 |
| Process cells | 56 | 0 |
| Voting | 14 | 0 |
| Streams | 42 | 28 |
| **Total** | **294** | **112** |

Compared with the approved plan, 14 tuning runs and 14 voting runs moved to the process cells, to measure all pairwise interactions.

## Stops
- GPU cap: 1.25 times the final estimate. If it is reached, finish the current concept, stop and report.
- If H1 fails C1 or C2, H1b does not start.
