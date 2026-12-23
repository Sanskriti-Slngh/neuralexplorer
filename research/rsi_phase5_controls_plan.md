# Phase 5 continuation: matched controls, drift intervention, conditional replication

Fixed 2026-12-23 **before any of these runs started.** Approved by the user, who changed the experimental priority. The original
results and `research/rsi_phase5_findings.md` stay as they are.

**Stated up front (approval item 5).** The pilot did **not** support either original hypothesis:

- that short training horizons discourage self-modification. Longer lifetimes alone (Lc) gave no gain over S;
- that better long-horizon adaptation would come with larger writes. L wrote about 3× *less* than S.

## Runs (seed 0, 5,000 steps, 28.8 M training examples each; CPU time logged per run)

| Arm | Model | Streams | Objective | Learning rate (Phase 4 tuned) | Status |
|---|---|---|---|---|---|
| S, L | bankAI | 60 / 480 | full | 0.003 | exist |
| omS | omAI, conventional online mixture | 60 | full | 0.0003 | exists (`diag5k`) |
| **omL** | omAI | 480, same hazard as L | full | 0.0003 | new |
| fixS | bankfixAI, fixed-feature bank | 60 | full | 0.003 (the bank's) | new |
| **fixL** | bankfixAI | 480, same hazard as L | full | 0.003 | new |
| **Ltrunc** | bankAI | 480, gradient stopped every 60 examples, state carried forward | full | 0.003 | new |

All arms see the same examples per step and the same number of steps. Compute differs only by architecture and is reported.

## Metric

- **Primary:** paired absolute early error (mean error after 1–3 probe examples, divided by D). It is computed on identical streams (500 per kind, seeded by name) for relu, sine, relu-wide and sine-two at n = 25, 50 and 100 tasks of 5 examples. The arm difference is averaged over the 4 kinds and 3 points, with a 95% interval from 1,000 bootstrap resamples over streams.
- **Secondary**, reported separately:
  - relative gain (% of own fresh error);
  - the same difference at n = 4, 8, 12;
  - tree;
  - settled error;
  - negative transfer.

## Decision rules

1. **The learned bank has a meaningful advantage over a matched control X** (X = omL or fixL) when all three hold:
   - L − X ≤ −0.02 on the primary metric. That is half the L − S effect.
   - The interval's upper bound is < 0.
   - L is lower on at least 3 of the 4 kinds individually.
2. **Replication (approval item 4).** If rule 1 holds for at least one control, train seeds 1 and 2 of L, of each control it beat, and of S, which the drift and lifetime claims rest on. Then evaluate them and report every seed. A claim counts as replicated only if seeds 1 and 2 each have the same sign and a point estimate ≤ −0.01. If rule 1 holds for neither control, there is no replication.
3. **Credit assignment (L against Ltrunc):**
   - L − Ltrunc ≤ −0.02, with the interval excluding 0, means long-range credit assignment contributes.
   - |L − Ltrunc| < 0.01 means the data and state distribution of long runs explains the effect.
   - Anything else is inconclusive.
4. **Is drift responsible? (approval item 3).** Evaluation-time interventions on the trained S and L: every end-of-task adapter write is multiplied by c (exactly, by scaling exp(feat_lr) for that call). Resets, priors and allocation are unchanged. The reference gap is G = e(S) − e(L) on the primary metric, measured at 0.040.
   - **(a) Less drift helps S:** S with c = 1/3 (the L/S drift ratio is 0.33) recovers at least 50% of G.
   - **(b) More drift hurts L:** L with c = 3 loses at least 50% of G.
   - **Verdict:**
     - both (a) and (b): drift causally explains a substantial part of the gap;
     - exactly one: partial;
     - neither: correlated, not causal at evaluation time.

   Supporting conditions, which inform the verdict but do not decide it: c = 0.5 and c = 0 for S; c = 0 and c = 1/3 for L; c applied only from task 25 on (S at 1/3, L at 3). Achieved drift is reported to confirm the intended match.

   **Limitation:** this tests whether the trained editor's own write size causes its error. It cannot test whether *training* on long runs worked by shrinking drift; only a training-time intervention could, and none is planned.

## Not done

- No architecture change.
- No confirmation or final families.
- No full grid.
- After these runs (and replication, if it triggers), I report and stop.
