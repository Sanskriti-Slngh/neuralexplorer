# Task 10: parallel hypothesis generation (E1–E4, E6), results

**Preregistration:** Amendment 7 (`5cd1b88`, `6f3fbff`); the runs came after it.

**CPU:**

| Ledger | Used |
|---|---|
| PG (`runs10/pg_ledger.json`, cap 1,700) | **729.6** |
| Experiment total | **5,516.6 of 8,600** |
| Implementation | 95.3 / 100 |

Every planned lifetime ran:
- PG and PG-cm, 5 seeds each;
- PG-fe, PG-rand, PG-fixed and PG-multi, 3 seeds each;
- 12 generations each.

**E5 (recursion) and certification were not run** (not authorised).

**Units:** in-family AULC gains on the fresh sealed final set `t10_final2` (36 tasks; retention 16), as mean [one-sided 95% lower bound]. Views:
- **Q:** equal generator steps;
- **C:** compute-matched, reserved;
- **Ca:** compute-matched, actual.

## 1. Primary criteria (Amendment 6, unchanged; Holm over five)

| Exp | Comparison (view) | Result | Holm |
|---|---|---|---|
| E1 | PG − E, selector-first (Q) | −0.006 [−0.020] | **fail** |
| E2 | PG − PG-rand (Q) | −0.009 [−0.022] | **fail** |
| E2 | PG − PG-fixed, always tools (Q) | +0.010 [−0.011] | **fail** |
| E4 | PG − PG-fe, frozen editors (Q) | −0.007 [−0.020] | **fail** |
| **E6** | PG-cm − G1 (**Ca**) | **+0.0089 [+0.0071]**; K16 and retention non-inferior | **pass** |

## 2. Secondary comparisons (Amendment 7)

**E6 decomposition (view Ca):**

| Comparison | Result | Reading |
|---|---|---|
| PG-cm vs G1 | +0.0089 [0.0071] | Basic improvement at equal compute |
| PG-cm vs **B** (weights only) | −0.005 [−0.011] | **No value beyond weight modification** |
| PG-cm vs **E-cm** | +0.004 [+0.0006] | Parallel generation slightly beats selector-first under compute-matched acceptance |
| PG-cm vs G1 + LS | +0.193 [0.188] | Line search is a bad deal at equal compute |
| Head vs its **weights-only** projection (non-weight contribution) | −0.000 [−0.003] | **None** |
| Head vs its configuration-only projection (weight contribution) | +0.009 [0.007] | **The entire gain** |

**Claim rule:** compute-efficient non-weight discovery is **not demonstrated**. The compute-efficient improvement is weight editing; the only non-weight setting committed was a small example-weighting change, which contributes nothing.

**The other views:**
- E1 in C / Ca: +0.030 [−0.016] / +0.026 [−0.001].
- E2 vs random in C / Ca: +0.042 [−0.002] / +0.024 [−0.002]. These are suggestive, but no lower bound clears 0.
- E2 vs always-tools in Ca: −0.162.
- E4 in Ca: −0.018 [−0.087].
- **E3** (one-at-a-time vs multiple simultaneous changes, two-sided): Q −0.010 [−0.023], Ca −0.020 [−0.089]. **No detectable difference.**

**Actual vs reserved accounting (reviewer Issue C).** Backtracking-heavy heads improve from C to Ca, for example PG-rand from 0.805 to 0.736 residual. They remain far worse than G1 (0.427) at equal compute. The compute penalty of the discovered configurations is mostly line search's fixed cost (3 extra passes per step), not reservation.

## 3. Candidate quality: finding vs choosing (from the logs)

| Arm | Improving candidates of 5 (mean) | Best editor (counts) | Best − mean | Leader verified | Trend of best gain per generation |
|---|---|---|---|---|---|
| PG | 0.83 | weights 20, workspace 12, tools 11, execution 9, learning 8 | 0.066 | 0.59 | −0.0005 |
| PG-fe | 0.89 | weights 14, workspace 9, tools 5, learning 4, execution 4 | 0.084 | 0.58 | −0.0015 |
| PG-rand | 0.67 | | 0.096 | 0.67 | −0.0014 |
| PG-fixed | 1.25 | | 0.067 | 0.40 | −0.0009 |
| PG-multi | 0.67 | | 0.086 | 0.71 | −0.0019 |
| PG-cm | 0.68 | weights 28, tools 15, learning 9 | 0.119 | 0.75 | +0.0002 |

- **Finding.**
  - Most candidates do not improve the system: under one of five per generation does.
  - The learning and execution editors' candidates are, on average, strongly harmful (selection gain −0.12 to −0.27).
  - Per editor, learned policies are somewhat less harmful than frozen ones for learning (−0.118 vs −0.173) and tools (−0.031 vs −0.065), but not for execution (−0.150 vs −0.136).
  - **Candidate quality does not improve over generations** in any arm: best-gain slopes are about 0 or negative, and the number of improving candidates falls. That is consistent with shrinking headroom, but there is no sign of better discovery.
- **Choosing.**
  - The measured leader passes independent acceptance 40–75% of the time.
  - In E2 the measured choice does not beat a random positive candidate.
- **Predictions** (recorded, never used): ±1 sd coverage 0.55–0.68, roughly calibrated in PG (0.68) and over-confident elsewhere; mean absolute error 0.07–0.11.

## 4. Discovery cost and payback (reviewer 2)

**Mean discovery cost per 12-generation lifetime:**

| Category | PG FE | PG CPU-s | PG-cm FE | PG-cm CPU-s |
|---|---|---|---|---|
| Diagnosis | 33,566 | 4.8 | 19,594 | 4.5 |
| Proposal | 4,608 (analytic) | 0.7 | 4,608 (analytic) | 0.8 |
| Candidate evaluation (incl. rejected) | 94,897 | 13.8 | 64,997 | 15.9 |
| Verification | 72,735 | 10.3 | 32,525 | 7.9 |
| **Total** | **205,806** | **29.6** | **121,724** | **29.1** |

For PG-cm, 13,919 + 4,301 of those FE were compute calibration.

**Payback** (FE saved per task to reach G1's own B = 48 quality, view Ca):

| | PG | PG-cm |
|---|---|---|
| Tasks never reaching G1's quality | **96%** | **56%** |
| Mean FE saved, over reaching tasks only | 2.5 | 5.0 |
| Break-even | ≥ 81,573 tasks | ≥ 24,291 tasks |

**Self-improvement does not pay for itself at any plausible lifetime here.** The break-even figures are optimistic, because they average savings over the reaching tasks only.

## 5. Recursion decision table (preregistered)

| Condition | Result |
|---|---|
| PG beats E | no |
| PG beats PG-fe | no |
| PG beats random | no |
| PG beats always-tools | no |
| PG-cm beats weights-only (Ca) | no |

**Branch:** "all arms perform similarly → investigate the search space and task environment." Recursion (E5) is **not** indicated. By the reviewer's stated rule, a negative E4 does not show that recursion is impossible; it shows that editor learning is not helping and that this should be understood first.

## 6. Answer to the central question

**Is the system becoming a better discoverer, or a more exhaustive configuration search?**

In this environment, **neither is demonstrated beyond search.** Against simpler alternatives:
- parallel generation does not beat selector-first;
- measured choice does not beat random choice among improving candidates;
- learned editors do not beat frozen ones;
- candidates do not get better over generations;
- under equal compute, every gain comes from weight edits, which the weight-only system already achieves.

**Scope.** Everything found is configuration discovery in a predefined space (enabling line search, backtracking, small settings) plus small weight edits. It is not the invention of a new learning algorithm.

**Positive results that stand:**
- **Selection:** B1′ passed.
- **Discovery, step-matched:** line search was found autonomously (+0.048), with small gains beyond it.
- **E6 primary:** +0.009 over G1 at equal actual compute, via weights.
- **Secondary:** PG-cm slightly beats E-cm under compute-matched acceptance.

## 7. Limitations

- Controls had 3 seeds and the final set had 36 tasks; some secondary differences (E1 / E2 in view Ca, about +0.025) may be real but are unresolved at this size.
- The generalisation sets (held-out subspaces, R3, R1) were not evaluated on `t10_final2`.
- The proposal cost of the weight editor is an analytic estimate.
- **Testing gap:** after the cost-meter change, only `tests/test_gsm_pg.py` (7 tests) was rerun; the other 46 last passed at `1304691`.
- Payback uses one target (G1's B = 48 quality) and averages over reaching tasks only.

## 8. Implied next directions (nothing started)

1. **Search space.** Most proposals are harmful, and the only non-weight lever that helps (line search) is compute-costly. The typed space may simply contain few compute-efficient improvements for this linear task. An audit is cheap and needs no training: exhaustive one-setting sweeps of the compute-matched value of each setting.
2. **Task environment.** The linear environment may be too easy or too narrow for non-weight levers to matter at equal compute. ARC-Mini (stopped at Gate 1) or the separate `modelrsi` track are the candidates.
3. **Editor learning.** Understand why feedback does not improve editors: too few observations per editor (about 12 per lifetime), uninformative features, or a reward signal dominated by noise. Do this before any meta-learning (E5).
