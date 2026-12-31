# Task 10, preregistration Amendment 4: B1′, a re-designed selection test (committed before it runs)

**Precedence.**
- `TASK10_PREREG.md` and Amendments 1–3 are preserved.
- **B1's failure stands** (`TASK10_GATE2_REPORT.md`). B1′ is a *different* test, built from the reviewer's changes A–E. It is not a re-run, and it does not replace B1's result.

**Parameters:** `reports/task10_b1prime_params.json`.

**Budget:** sub-cap **1,300 CPU-s** within the approved 8,600 experiment cap (estimate 1,255). The ledger goes from 1,103 to at most 2,403. After B1′ the pre-B1 plan for the rest of the experiment (7,300 CPU-s) no longer fits under 8,600 (about 6,200 would remain), so any continuation needs a separate decision.

## 1. What changes (reviewer A–E)

**A. Training distribution.** There are 10 training families with **equal counts (18 episodes each: 3 severities × 6 instances)**. Each family is designed so that a different lever is the natural repair, and every editor has at least one:

| Family | Intended lever | Source |
|---|---|---|
| learning-rate too low | learning | Gate 2 training pool (reused) |
| learning-rate too high | learning | new |
| minibatch too small (with heavy example weighting) | learning | new |
| workspace over-compressed | workspace | new |
| early stopping too aggressive | execution | Gate 2 training pool (reused) |
| backtracking too aggressive | execution | new |
| line search misconfigured | tools | Gate 2 training pool (reused) |
| weights pushed uphill (0.6–1.0 trust radius) | weights | Gate 2 training pool (reused) |
| **weights pushed uphill, small (0.1–0.3)**: within one weight-editor step, so the throttled weight editor has a real chance to be best | weights | new |
| nothing broken | none | Gate 2 training pool (reused) |

- **Reuse.** Reused episodes come **only from Gate 2's training pool**. They are rebuilt deterministically, their stored outcomes are reused, and their diagnosis is recomputed with v2. **None of Gate 2's 72 evaluation episodes is used** (no reuse of evaluation outcomes for training).
- **Balance.** Balance is by family. The realised oracle distribution over strategies in training is reported. Compensation can still make one lever dominate (Stage 4), and that would be shown, not hidden.

**B. Diagnosis v2.** Diagnosis v1 is unchanged, so Stage 4 and Gate 2 remain reproducible. The selector input is the `full` vector, 55 features:

| Part | Content | Count |
|---|---|---|
| Behaviour | Trajectory, increases, stops, edit norm, saturation, line-search scale | 10 |
| One-change probes | The original 7, plus **minibatch-size** (q ↔ 1 or 0.5) and **example-weighting** (p ↔ 0 or 1) | 9 |
| **Current configuration** | All 18 settings, normalised | 18 |
| **Interactions** | Each probe × the severity score | 9 |
| **Which single probe repaired most** | One-hot; all zero if none did | 9 |

**C. What is held out.** The main test holds out **one severity level per family** (never trained on; 3 instances each, 30 episodes) and **individual instances** at training severities (new seeds, 1 per cell, 30 episodes). That is 60 episodes, reported jointly and by kind.

**D. The original harder test, kept as exploratory.** Four **entirely unseen fault types**, 3 severities × 2 instances (24 episodes), with **no pass criterion**:
- learning-rate decay too strong;
- harmful workspace gradient projection;
- extreme example weighting;
- a weight perturbation in a random direction.

**E. Comparisons (pass criterion).** The learned selector (ridge per strategy on `full`; λ by leave-one-out on training only, from {0.1, 1, 10, 100, 1000}) must beat **each** of these on the 60-episode test, with a one-sided paired 95% bootstrap lower bound > 0 on mean realised AULC gain:

| Control | Definition |
|---|---|
| Random selection | Exact expectation over the 5 strategies |
| Best fixed strategy | The strategy with the highest mean realised gain on training |
| Scores-only selection | Same learner on the single severity score; λ cross-validated |
| Shuffled diagnosis | The same learned selector fed the `full` vector of a test episode from a **different family** |
| Round-robin | Strategies cycled over the test episodes in a fixed (id) order |

**Reported, not criteria:**
- "always install line search";
- an ablation: the learned selector on behaviour-v2 features only (no configuration or interactions);
- accuracy against the realised-outcome oracle (exact binomial against 1/6);
- per-family choices against the oracle;
- training-set oracle balance;
- the exploratory unseen-type results.

**Ground truth (unchanged):** the realised outcome. Each strategy's best proposal from its uninformed editor is chosen on the episode's selection tasks and scored once on the sealed evaluation tasks.

## 2. Tests (all pass)

`tests/test_gsm_b1p.py` (5 tests):
- v1 diagnosis is unchanged and v2 adds the two probes, which act when their settings are faulted;
- `full` vector layout, configuration encoding, interactions and best-probe one-hot;
- held-out severities are never training severities; unseen types are disjoint from the families; reuse is limited to Gate-2 training families;
- the B1′ pools are disjoint from each other, from Gate 2's evaluation pool and from its training pool;
- reused episodes are rebuilt exactly;
- the pass rule requires every control and fails when there is nothing to select.

**Totals:** 47 tests pass overall. The B1′ smoke ran end to end. Implementation CPU: 74.7 / 100.

## 3. After B1′

Whatever the result, I stop and report:
- the main verdict;
- the per-kind breakdown;
- the reported comparisons;
- the exploratory unseen-type results.

Continuing to regime O, F0/F1 or certification needs your decision. That includes whether B1′ serves as the gate, and the budget, since the rest no longer fits under 8,600.
