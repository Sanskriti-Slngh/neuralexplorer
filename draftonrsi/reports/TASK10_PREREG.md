# Task 10, Stage 5: preregistration of the full experiment (for review; nothing here has run)

**Environment.**
- The linear 9C/9G environment, distribution R2 for development and lifetimes.
- R1 and R3 (n_S = 12) for changed difficulty.
- Held-out families H9G0–3, and the original distribution for retention.
- CPU only.

**Requested budget:** **4,500 CPU-s** (§7), on a new ledger `runs10/full_ledger.json`. No GPU.

**Research question:** can the system find which part of its own learning and execution process to change, change it, and become better at finding further improvements?

## 1. What Stage 4 changes in the design

| Stage-4 finding | Consequence |
|---|---|
| Components compensate for one another; the "intended" lever was not the best repair for 4 of 7 fault types | Selection is scored against the **realised-outcome oracle**. Intended labels are reported but never used as ground truth |
| The preregistered selector (λ = 1, 24 episodes, 17 features) failed. Exploratory cross-validated λ reached 0.50 accuracy | **Fixed rule:** λ chosen by leave-one-episode-out cross-validation on training data only, from {0.1, 1, 10, 100}. **Training episodes:** 120, not 24 |
| Uninformed editors miss when they pick the wrong setting; editor learning is untested | Editor-policy learning is an arm factor (frozen-uninformed vs learned) |
| Line search improves the unbroken G1 (+0.049 AULC fresh, K16 not worse) | Non-weight headroom exists. An external configuration search measures its ceiling (§3, arm X) |
| The weight editor's scales of at most 0.1 throttle it (Stage 4 and 9G) | Arm A' adds the 9G cumulative route (40 unverified steps, checkpoint acceptance) as the strongest existing self-modification baseline |
| Proposal sets were correlated across episodes | Every random generator is seeded by (arm, lifetime, generation, editor) |

## 2. Regimes

**O: open-ended improvement.**
- Start from the **unbroken G1**; 12 generations per lifetime; 5 lifetime seeds per arm.
- Each generation gets fresh roles: construct 4, diagnosis 4 (support only), experience 8, selection 8, acceptance 24 (sealed), retention 12 (sealed).
- Acceptance is the existing provisional rule: AULC gain > 0, K8 not worse, K16 ≥ −0.005, retention ≥ −0.01.
- Each lifetime's final head vs G1 gets **one PSV certification** on 96 fresh units at α = 0.05. Provisional and certified results are reported separately.

**P: planted faults** (selection and recursion).
- **Training pool:** fault types learning-low, execution, tools, weights and none, at 3 severities, with fresh episodes.
- **Held out from all development:**
  - workspace faults;
  - learning-rate-too-high;
  - two new types: minibatch too small (0.25 with power 2), and backtracking shrink too aggressive (0.1 with 3 retries, plus a high learning rate).
- **Episode:** start from a faulted system, run one generation, and record the realised outcome.

## 3. Arms

Every arm gets the same number of proposals per generation (6), the same selection-set and verifier evaluations, and the same 12 generations.

| Arm | Configuration | Question |
|---|---|---|
| **A** | Existing self-modification, 9D/9F rule: weights only, recursive updater (`selfmod.run_generation`, arm D) | Baseline |
| **A'** | 9G cumulative route (B2), I1: 40 unverified steps, checkpoints accepted only by the verifier | Strongest existing weight-only route |
| **B** | Weight editor only, through the new loop | Is the new loop equivalent to A? |
| **C** | Learning-mechanism editor only | |
| **D-rr** | All editors, fixed round-robin selector | Multiple editors, no selection |
| **D-best** | All editors offered, but always the strategy that was best on training (fixed) | Is choosing needed at all? |
| **E** | All editors, learned selector (online Thompson ridge), editor policies learned from their own outcomes | Main arm |
| **E-rand** | As E, with a random selector | Selection value |
| **E-score** | As E, with a scores-only selector | Does diagnosis content matter? |
| **E-shuf** | As E, with a shuffled report | Same |
| **E-fe** | As E, with editor policies frozen (uninformed) | Editor learning vs selector learning |
| **F0** | Selector trained on the training pool (P), then its weights keep learning online but its **learning mechanism** (λ, ν, feature mask, learning rate of the editor policies) is **frozen** | Recursion control |
| **F1** | As F0, but the system may also propose `meta.selector` / `meta.editor` modifications to that mechanism. They are accepted only by the verifier's **imp@k test** (below) | Recursive improvement |
| **E+comp** | As E, also allowed composite proposals (two editors, best singles composed). Runs **only if** E beats D-rr and B on criterion A1 | Combinations |
| **X** (reference, not an arm) | External configuration search: 600 random configurations plus 100 local refinements, judged on verifier data at large budget. Also 9G's external I1 training (+0.054) | Ceiling: what fraction of the available headroom each arm recovers |

**imp@k test for a meta modification.** Freeze the current and the candidate selector/editor mechanism. Each runs k = 3 generations from the same 8 fresh planted-fault starts (training-pool types, new namespace), with identical budgets. The candidate is accepted if its mean realised gain beats the current mechanism's (provisional point estimate), with no loss in mean final AULC. This is level 3 of the `modelrsi` claim table, applied inside the loop.

## 4. Measures

| Measure | Definition |
|---|---|
| Early learning speed | AULC over K = 1..16 (the existing verifier definition) |
| Final performance | K16 |
| Retention | K8 on the original distribution |
| Transfer | AULC gain on H9G0–3 (held-out subspaces), on R3 (n_S = 12) and on R1 |
| Compute efficiency | Generator steps plus extra support forwards per task. Gain per unit of compute, and AULC against forward-equivalents |
| Quality of subsequent modification proposals | imp@3 of the arm's final selector and editors from fresh planted-fault starts (held-out types), frozen |
| Selection quality | Accuracy against the realised-outcome oracle; regret; realised gain per generation |

## 5. Primary comparisons and success criteria (fixed now)

**Statistics.**
- Paired by lifetime seed and task.
- Hierarchical bootstrap over seeds, then tasks (`srsi_meta/stats.py`), 10,000 resamples.
- A comparison passes if the one-sided 95% interval's lower bound is > 0. Holm correction is applied across the primary family {A1, B1, C1, C2}.
- Effect sizes are reported for every comparison, including failures.

**A. Strategy value** (regime O; final head vs G1 on fresh final sets).
- **A1 (primary):** gain(E) − gain(B) > 0 in AULC, with K16 and retention non-inferior: lower bound > −0.005 and > −0.01.
- **A2:** leave-one-editor-out ablations of E (5 arms, 3 seeds each; included in the budget). An editor "contributes meaningfully" if removing it reduces E's gain by ≥ 25%, with an interval excluding 0.
- **A3:** E+comp − E > 0 (only if it runs).

**B. Strategy selection** (regime P, held-out fault types; regime O realised gains).
- **B1 (primary):** E's selector beats E-rand, D-best, E-score and E-shuf in realised gain per generation, on held-out fault types (at least 24 episodes).
- **B2:** its accuracy against the oracle beats chance (exact binomial, p < 0.05) and beats D-best.

**C. Recursive improvement** (the criterion for any recursion claim).
- **C1 (primary):** imp@3 of F1's mechanism at generation 8 > imp@3 of F0's at generation 8 (same training data and budget; held-out fault types; 5 seeds).
- **C2 (primary, accumulation):** for F1, imp@3 at generation 8 > generation 4 > generation 0 (the initial mechanism), with each step's lower bound > 0. The same sequence for F0 must **not** show it, or must show it less: (F1₈ − F1₄) − (F0₈ − F0₄) > 0.
- **C3 (weights, the 9D question inside the new system):** recursive vs frozen-root weight editor at matched cumulative distance (Test-C style). Reported, not primary.
- **Interpretation rule:** learning of selector weights or editor policies from data is **learning improvement**, not recursion. Recursion is claimed only if C1 **and** C2 pass. A, B or X results alone are never reported as recursive improvement.

**D. Generalisation** (reported for every arm).
- Gains on H9G0–3, R3 and R1 for the final heads.
- Transfer of the final selector and editors trained on R2 faults to R3-started fault episodes (imp@3).
- A "generally useful strategy" claim needs D-transfer > 0 for E's mechanism vs the uninformed mechanism.

**Ceiling interpretation.** Each arm's gain is also reported as a fraction of X's configuration ceiling plus 9G's external weight headroom. Small absolute gains are judged against these ceilings, not read as mechanism failure.

## 6. Integrity

- Fresh namespaces per generation, arm and seed.
- Final sets are generated once and sealed, and are scored only after every arm is frozen.
- The verifier, data roles, trust region τ, budgets and acceptance thresholds are outside every editable scope (tested).
- Construction, selection, acceptance and retention data are separate, and no evaluation outcome is used for training.
- Provisional and certified results are reported separately.
- Every lifetime's versions, experience log and ledger entries are saved, with exact rollback.
- No criterion in §5 changes after results are seen. Additions are labelled exploratory.

## 7. Budget (CPU-s; measured Stage-4 unit costs)

Unit costs:
- candidate evaluation on 8 selection tasks: 0.15 s;
- diagnosis: 0.5 s;
- verifier decision: 0.5 s;
- one generation (6 proposals): about 2.5 s.

| Block | Count | CPU-s |
|---|---|---|
| Regime O: 12 arms × 5 seeds × 12 generations | 720 generations | 1,800 |
| A2 ablations: 5 × 3 seeds × 12 generations | 180 generations | 450 |
| Regime P selector pre-training (F0/F1 start, E-variants' initial pool) | 120 episodes × full information (5 strategies) | 600 |
| F1 meta-modification decisions (imp@3 on 8 starts, 2 mechanisms) | 5 seeds × 4 decisions | 700 |
| C1/C2 and B1 evaluations (imp@3 at generations 0, 4, 8; held-out episodes) | | 450 |
| X configuration search | 700 configurations × 2 seeds | 250 |
| Final evaluations and PSV certification (about 85 heads) | | 250 |
| **Total** | | **4,500** |

Stop rules:
- If B1 fails on the first 2 seeds of regime P (selection no better than D-best), F1 is not run, and its 700 CPU-s are not spent without review.
- If A1 is clearly negative after 3 seeds, the remaining O seeds still run for honest effect sizes.

## 8. Still to implement before launch (implementation only; no substantive runs)

The core system, tests and Stage 4 work. These pieces do not exist yet:
1. Round-robin and D-best selectors; scores-only and shuffled-report online variants.
2. `meta.selector` / `meta.editor` modification pathway: schema, editor, and an imp@k verifier, with tests that it cannot touch the verifier or data roles.
3. A' and A wrappers inside the lifetime driver, reusing `scripts/task9g.py` `Cum` and `selfmod.run_generation`.
4. Composite proposals (E+comp).
5. Arm X search.
6. The lifetime driver with per-generation seeding, checkpointing and resume.
7. Hierarchical-bootstrap analysis.

Expected implementation CPU (tests and smoke runs) is about 60 CPU-s, on a separate implementation ledger.

## 9. Decisions needed

1. **Budget:** approve 4,500 CPU-s for the full experiment, plus about 60 CPU-s for the remaining implementation and smoke tests?
2. **Compute matching:** the primary measure is the verifier's step-indexed AULC, as in every earlier task. Line search and backtracking add support forward passes. Is compute efficiency a secondary measure, as proposed, or should arms be compute-matched (adding a forward-equivalent AULC as a co-primary)?
3. **Ground truth for selection:** use the realised-outcome oracle, as proposed, given Stage 4's compensation finding?
4. **Line search on G1:** keep G1 unchanged as the starting system, as proposed, and treat "+line search" as a discovery that the arms may or may not make? Or include G1+line search as an additional baseline arm?
