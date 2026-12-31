# Task 10, preregistration Amendment 7: E1–E4 + E6 (authorised) with the reviewer's added requirements

**Authorisation:** E1–E4 and E6, **at most 1,700 CPU-s**, on a kernel-enforced ledger `runs10/pg_ledger.json`.
- **Not authorised:** E5 (recursion), its implementation, and formal certification. The driver refuses them.

**Precedence.** Amendment 6 is preserved, and its five **primary criteria are unchanged**. This amendment adds secondary, preregistered comparisons and diagnostics, and fixes the views and data. Everything was committed before the runs.

## 1. Primary criteria (Amendment 6, unchanged; Holm over the five)

All in-family AULC on the fresh sealed final set `t10_final2`, with K16 (0.005) and retention (0.01) non-inferior. The view is Q (equal generator steps) unless stated.

| Exp | Primary comparison |
|---|---|
| E1 | PG − E (selector-first) |
| E2 | PG − PG-rand; PG − PG-fixed (always the tools candidate) |
| E4 | PG − PG-fe (frozen editors) |
| E6 | PG-cm − G1, **view Ca** (actual compute) |

## 2. Added comparisons (reviewer 1; secondary, each reported separately)

**E6, all in view Ca:**

| Comparison | What it establishes |
|---|---|
| PG-cm vs G1 | Basic improvement (primary) |
| PG-cm vs **B** (weights-only) | Value beyond weight modification |
| PG-cm vs **E-cm** | Value of parallel generation |
| PG-cm vs **G1 + LS** | Improvement beyond the previously discovered tool |

**Non-weight contribution.** Each PG-cm head is compared with its **weights-only projection** (G1 configuration + the head's θ). The reverse projection (the head's configuration + G1's θ) is also reported.

**Claim rule:** "compute-efficient non-weight discovery" is claimed **only if** the primary E6 passes **and** the head beats its weights-only projection in view Ca (lower bound > 0). Otherwise any compute-efficient gain is attributed to weight changes.

**Other views.** Every primary comparison is also reported in views C (reserved) and Ca (actual). E3 (PG vs PG-multi) is two-sided, in Q and Ca.

## 3. Discovery cost (reviewer 2)

Two compute costs are tracked separately:
- **Adaptation cost:** what the improved system spends to learn a task. These are views C and Ca, plus the actual FE per step of every head.
- **Discovery cost:** what the system spends finding, testing and learning modifications. It is logged per generation, by category, in CPU-s and in FE (`srsi_gsm/system.py`, `COST`):

  | Category | Includes |
  |---|---|
  | **diagnosis** | All probes |
  | **proposal** | Editors; the weight editor's meta-gradients as an analytic FE estimate |
  | **candidate_evaluation** | All five candidates, **including rejected ones**, the composite, and workspace memory builds |
  | **verification** | Acceptance and retention of the leader |
  | Compute calibration | Recorded inside its category as `calibration_fe` |

**Payback:**
- FE saved per task = 48 minus the FE the head needs to reach **G1's own B = 48 residual** (log-linear interpolation; "never" if not reached).
- Break-even tasks = lifetime discovery FE (measured + analytic) / mean FE saved per task.

Reported for PG and PG-cm. This is a first estimate of whether self-improvement pays for itself.

## 4. Candidate quality (reviewer 3; from the logs, no extra training)

Per generation:
- the number of the five candidates that improve on selection;
- which editor produced the best candidate;
- the best minus the mean candidate gain;
- whether the measured leader passed independent acceptance;
- per-generation trends (best, mean, number improving; per editor);
- learned (PG) against frozen (PG-fe) editors;
- prediction error and ±1 sd coverage of the recorded editor predictions.

**Finding vs choosing.**
- *Finding:* the candidate-gain distribution and per-editor trends.
- *Choosing:* the leader's acceptance rate, and E2.

**Caveat (pre-stated):** gains are relative to the current head, which improves. A falling trend can mean less remaining headroom, not worse editors, so arms are compared at matched generations.

## 5. Scope of conclusions (reviewer 4)

The editors search a predefined, typed configuration space plus generator weights. Enabling an existing operator (line search) is **autonomous configuration discovery, not the invention of a new learning algorithm**. Every conclusion states this distinction.

## 6. Recursion decision rule (reviewer 5; recorded now, applied after the results)

| Result | Next direction |
|---|---|
| PG beats E and PG-fe | Recursively improve the editors |
| PG beats E but not PG-fe | Improve the editor learning mechanism first |
| PG beats random but not always-tools | Investigate insufficient diversity of useful modifications |
| PG-cm beats weights-only (view Ca) | Strong reason to pursue compute-efficient RSI |
| All arms similar | Investigate the search space and task environment |

A negative E4 is not evidence that recursion is impossible.

## 7. Runs and budget (cap 1,700)

| Block | Content | Sub-cap |
|---|---|---|
| PG_lifetimes | **In order:** PG (5 seeds), PG-cm (5), PG-fe (3), PG-rand (3), PG-fixed (3), PG-multi (3); 12 generations. A lifetime starts only if its estimate fits; otherwise it is reported as not run | 1,190 |
| final2 | `t10_final2` (fresh: 36 in-family + 16 retention), views Q / C / Ca. Heads: G1, G1 + LS, the earlier E / E-cm / B heads (re-evaluated), every PG head, PG-cm projections | 480 |
| analyze_pg | | 30 |
| **Total** | | **1,700** |

**Not re-evaluated:** the old E-rand and D-best heads, which E1–E6 do not need. **Not evaluated** on `t10_final2`: the held-out-subspace, R3 and R1 sets, to fit the cap.

**Ledgers:**
- experiment ledger: 2,421.4;
- discovery ledger: 2,365.6;
- implementation ledger: 95.3 of 100 (Amendment 6–7 implementation, tests and smoke);
- after this block the total stays ≤ 4,787.0 + 1,700 = 6,487 of 8,600.

**Tests:** `tests/test_gsm_pg.py` now has 7 tests (cost meter by category, payback interpolation), and they **pass after the Amendment-7 changes**.
- **The other 46 tests were not rerun** after the cost-meter change. They last passed at commit `1304691`. The implementation ledger has 4.7 CPU-s left, less than one full run (about 8 CPU-s).
- **Why the risk is low, but not tested:** the meter only acts inside an explicit `SY.cost(...)` context, which no earlier code path enters.
