# Task 10, preregistration Amendment 2 (final review decisions; nothing substantive has run)

**Precedence.** `TASK10_PREREG.md` and `TASK10_PREREG_AMENDMENT1.md` are preserved unchanged. Amendment 2 supersedes both wherever they differ; where it is silent, Amendment 1, then the original, applies.

**Commit.** All criteria below are fixed by this document's commit and are not changed after results are seen. Additions are labelled exploratory.

## 0. Corrections to Amendment 1 (found while verifying it)

1. **The certification feasibility was incomplete.** Amendment 1 simulated only the superiority component. The window is an intersection-union of three components, and the K16 and retention non-inferiority components at ε = 0.02 over the range [−1.5, 1.5] need at least **306** units by themselves (`min_units_noninferiority`). Its "≈ 180 units at +0.05" was therefore optimistic. Corrected figures are in §5.
2. **Two blocks were under-counted.**
   - C1/C2 measurement needs 400 imp@3 episodes (600 CPU-s), not about 240 (360).
   - Replication checks are paired, so 16 imp@3 runs per decision (480 CPU-s), not 240.

   B1 is now a separate block that, with the regime-P pool, forms the gated 1,140 CPU-s selector evaluation (§7). The corrected budget is in §6.
3. **Amendment 1's allocation rule (§2.2) could exceed a budget**, by up to 5% before correcting. It is replaced by §2.

## 1. Baselines and the three claims (retained)

**Baselines** (Amendment 1 §1.1), all evaluated in both views:
- G1;
- G1 + line search;
- G1 + X_Q (external search optimised for learning quality);
- G1 + X_C (external search optimised for compute efficiency).

**Three capabilities, kept separate and reported independently:**

| Capability | Criterion | Defined in |
|---|---|---|
| (i) Autonomous discovery of useful modifications | A-disc | Amendment 1 §1.2 |
| (ii) Context-dependent selection: learning when a modification helps | B1 | §7 |
| (iii) Recursive improvement of the mechanism that discovers future improvements | C1 / C2 (+ C-cert) | §4–§5 |

**Reporting rule.**
- Each capability gets its own verdict: demonstrated, not demonstrated under the tested conditions, or not run.
- A negative result at a higher level never removes, qualifies away or overrides a positive result at a lower level, and the reverse holds too.
- Results of regime O-LS (subsequent discovery without recursion) and of editor-policy learning are reported as **learning**, never as recursion.

## 2. Compute matching (co-primary views retained; allocation fixed)

**Accounting.** One FE is one solver forward pass over the full support set. Per-operation charges are as in Amendment 1 §2.1.

**Worst-case cost per step**, c_max(config), is computed from the configuration alone (`srsi_gsm/compute.py`, `step_cost_max`):
- 1 (forward) + 2q (backward);
- line search: |grid| × (ls_subset / n_S, or 1);
- backtracking or early stopping: 1 (post-step loss) + R (all retries) + 1 (pre-step loss, only if the step's own forward cannot supply it).

**Allocation (replaces Amendment 1 §2.2).** For each per-task budget B ∈ {3, 6, 12, 24, 48} FE:

  K_B = max{ K ∈ {0, 1, …, 32} : K · c_max ≤ B }

| Case | Rule |
|---|---|
| **K_B = 0** | Allowed, when even one step exceeds B. The solver edit is then 0 (the unadapted model), the residual is the clipped normalised frozen residual, and FE spent is 0 |
| Realised cost | ≤ K_B · c_max ≤ B by construction |
| Overspend | After every compute-matched adaptation, `check_budget(realised, B)` **raises** `BudgetExceeded` if realised FE exceeds B. An overspend is never silent; it is a bug that stops the run |
| Charging | Worst case, so variable-cost operations are charged as if every retry ran. This is conservative and disclosed; realised FE is reported separately |

Plain G1 has c_max = 3, giving K_B = 1, 2, 4, 8, 16. So for G1, view C coincides with view Q.

**Correctness tests** (`tests/test_gsm_compute.py`, **7 tests, pass**):
1. G1 costs 3 FE per step and maps to K = 1, 2, 4, 8, 16;
2. zero steps when one step exceeds B (B = 3 with line search at 6 FE per step gives K = 0; B = 6 gives 1);
3. worst-case cost of each operation (minibatch, line search with a subset, backtracking, early stopping with a weighted loss);
4. largest feasible and never exceeds, a property test over 3,000 random (cost, budget) pairs: K · c ≤ B and (K + 1) · c > B unless K = 32;
5. the step cap binds for cheap systems;
6. overspend raises, and negative budgets are refused;
7. realised cost charges only active (non-stopped) steps and is ≤ K · c_max.

**Integration tests, required before launch (§8):**
- `system_adapt`'s operation counts produce `realised_fe` equal to an independent per-operation count;
- every compute-matched evaluation passes `check_budget`;
- for G1, AULC_FE equals AULC exactly.

The co-primary views Q and C, the interpretation rule, A1-Q / A1-C and arm E-cm are as in Amendment 1 §2.3.

## 3. Selection ground truth (retained)

Realised-outcome oracle, primary. Intended fault labels are for diagnostic tables only.

## 4. Recursive verification (retained, Amendment 1 §4.1–§4.4 and §4.6)

Unchanged:
- one-shot imp@3 (gains clipped to [−0.5, 1.0]);
- four disjoint pools: meta-construction, meta-selection, meta-acceptance (sealed), meta-evaluation (never used in decisions);
- paired comparisons with common random numbers;
- the provisional rule: d̄ ≥ δ_min = max(0.01, 0.05 × the incumbent's gain), ≥ 10/16 positive, K16 ≥ −0.005, retention ≥ −0.01, a prior win on the meta-selection pool;
- independent replication on 8 paired meta-evaluation episodes per accepted decision (never rolled back; counted and reported);
- the labels provisional, replicated and certified.

## 5. Certification (changed)

### 5.1 Error allocation

- **Experiment-wide α = 0.05** across **at most three** F1 certification windows.
- **Bonferroni:** α = 0.05 / 3 = **0.016667** per window, so FWER ≤ 3 × 0.016667 = 0.05.
- **Which seeds:** the first three F1 seeds, in preregistered seed order 0, 1, 2, 3, 4, that pass the provisional C1/C2 criteria.
- **Unused α** (if fewer than three windows open) is **not** reallocated.
- `LifetimeAlpha` per seed (Amendment 1 §4.5) is superseded.

### 5.2 The window

- **Test:** the cumulative recursive change (generation-8 mechanism vs the initial mechanism), on fresh paired meta-evaluation-type episodes (new namespaces).
- **Components:** intersection-union of three `BettingEProcess` tests, each at α = 0.016667. A component that crosses 1/α stays rejected (Ville); the window certifies when all three have crossed.

| Component | Null | Range |
|---|---|---|
| imp@3 AULC superiority | E d ≤ **0.01** | d ∈ [−1.5, 1.5] |
| K16 non-inferiority | E d ≤ **−0.02** | |
| Retention non-inferiority | E d ≤ **−0.02** | |

- **Certification estimand for K16 and retention:** the residuals are **clipped at 0.5** before differencing, so d ∈ [−0.5, 0.5]. This is the estimand certified. Any catastrophic regression (residual > 0.5 against a good incumbent) still scores about −0.45, far beyond ε. The provisional rule keeps the unclipped values (clip 1.5).

### 5.3 Margins: never conflated

| | K16 | Retention | Data |
|---|---|---|---|
| **Provisional margins** | **0.005** | **0.01** | Unclipped |
| **Formal certification margins** | **0.02** | **0.02** | Residuals clipped at 0.5 |

A certified result is reported **only** as "certified at ε = 0.02 (K16, retention; clipped at 0.5) with superiority over δ = 0.01, α = 0.05/3". It is **never** described as certified at the 0.005 / 0.01 margins, which were never tested formally.

### 5.4 Feasibility at the corrected α (`scripts/task10_cert_feasibility.py` → `runs10/cert_feasibility.json`)

Simulated with the existing `BettingEProcess`, all three components jointly, 200 runs per scenario. Hard lower bounds for the non-inferiority components: **306 units** over range [−1.5, 1.5]; **101 units** over [−0.5, 0.5].

| True paired imp@3 gain | SD | NI SD | Median units | P(certify ≤ 143) | P(≤ 200) | P(≤ 300) |
|---|---|---|---|---|---|---|
| 0.03 | 0.10–0.15 | 0.02–0.05 | > 400 | 0.00 | ≤ 0.01 | 0.06–0.10 |
| 0.05 | 0.10 | 0.02–0.05 | 206–209 | 0.00–0.04 | 0.37–0.41 | **0.97–0.99** |
| 0.05 | 0.15 | 0.02–0.05 | 227–228 | 0.02–0.03 | 0.33–0.34 | **0.83** |
| 0.10 | 0.10–0.15 | 0.02 | 132–133 | 0.86 | 1.00 | 1.00 |
| 0.10 | 0.10–0.15 | 0.05 | 157–158 | 0.28–0.29 | 0.87–0.89 | 1.00 |

These rows use the NI range [−0.5, 0.5]. **Over the unclipped range [−1.5, 1.5], P(certify ≤ 300) = 0 in every scenario**, which is why the clip in §5.2 is necessary.

**Preregistered run rule:**
- N_max = **300 paired units** per window;
- futility stop at 150 units if the superiority component's log-wealth is < 0;
- 3 CPU-s per paired unit, so at most 900 CPU-s per window and **2,700 for three**.

**Consequence:** certification is realistic only for a cumulative recursive effect of about +0.05 or more. An effect of +0.03 will almost surely not certify (≤ 0.10), and that would be reported as "not certified (underpowered for effects < 0.05)", not as evidence against recursion.

## 6. Budget (reconciled)

Unit costs (measured in Stage 4):

| Unit | CPU-s |
|---|---|
| Open-regime generation | 2.5 |
| imp@3 episode | 1.5 |
| Full-information planted-fault episode | 5 |
| Paired certification unit | 3 |

| Block | Count | CPU-s |
|---|---|---|
| Regime O, primary arms (A, A', B, E, D-rr, D-best, E-cm) | 7 × 5 seeds × 12 generations | 1,050 |
| Regime O, controls (C, E-rand, E-score, E-shuf, E-fe) | 5 × 3 × 12 | 450 |
| Regime O-LS (E, E-fe, D-rr, E-cm from G1 + LS) | 4 × 3 × 12 | 360 |
| A2 ablations | 5 × 3 × 12 | 450 |
| Baselines X_Q / X_C search | 700 configurations × 2 views × 2 seeds | 500 |
| **Gate 2:** regime P pool | 120 full-information episodes | 600 |
| **Gate 2:** B1 held-out evaluation | 96 full-information episodes + fixed-policy baselines | 540 |
| F0 / F1 lifetimes | 8 × 6 episodes × 2 arms × 5 seeds | 720 |
| F1 meta-decisions | 20 × (18 selection + 32 acceptance) episodes | 1,500 |
| C1 / C2 imp@3 measurement | 80 shared generation-0 + 320 episodes | 600 |
| Replication checks | ≤ 20 decisions × 8 paired episodes | 480 |
| Final evaluations, views Q and C | about 110 heads | 700 |
| Provisional PSV of final heads vs G1 | | 200 |
| **Subtotal** (everything except formal certification) | | **8,150** |
| Reserve (overruns of the blocks above; usage reported) | | 450 |
| **Experiment cap** (`runs10/full_ledger.json`, kernel-enforced) | | **8,600** |
| **Implementation and testing** (`runs10/impl_ledger.json`, separate) | | **100** (10.3 used for this amendment's simulation and tests) |

The arithmetic was checked by script: the subtotal is 8,150 and Gate 2 is 1,140.

### Budget update needed for certification (requires your decision)

Within the 8,600 cap, after the 8,150 subtotal, at most 450 CPU-s remain. That is about 50 paired units per window, which has **essentially zero power** (§5.4). Certification is therefore **not** funded inside the cap.

It is preregistered here in full (α, margins, clip, N_max, futility rule) as a **separate block of 2,700 CPU-s** (3 windows × 300 units). That block runs only if both:
1. at least one F1 seed passes the provisional C1/C2 criteria;
2. you approve that block at that point.

Funding it later does not change any criterion. The full budget including certification would be **10,850 CPU-s**.

## 7. Execution gates

1. **Implementation, tests and smoke checks** (`runs10/impl_ledger.json`, cap 100): complete §8, with all tests passing and smoke runs of every arm at 1 generation. No substantive results are produced or inspected.
2. **Selector evaluation** (sub-cap **1,140 CPU-s**, inside the 8,600): the regime-P pool (120 episodes), then B1 on 96 held-out-type episodes.

   **B1 (preregistered, primary):** the learned selector's mean realised gain on held-out fault types beats **each** of:
   - E-rand;
   - D-best;
   - E-score;
   - E-shuf;
   - "always install line search";
   - the best single fixed modification on training episodes.

   "Beats" means a one-sided paired 95% bootstrap lower bound > 0, over held-out episodes, for every comparison.

   Also reported, but not gating: oracle accuracy above chance (exact binomial, p < 0.05).
3. **If B1 fails:** stop before F0/F1, the meta-decisions and certification, and return the results for review. Regime O, O-LS, A2, the baselines and final evaluations do **not** start automatically either; they also wait for review.
4. **If B1 passes:** run the remaining experiment within the 8,600 cap. Certification follows §6.
5. **No criterion changes after results are seen.** Exploratory analyses are labelled as such.

## 8. Remaining implementation (code and tests only)

| # | Item | Required tests |
|---|---|---|
| 1 | FE operation counts inside `system_adapt` (line-search FE, comparison and pre-step forwards, retries, active steps); compute-matched evaluation using `allocate_steps` / `check_budget`, including K_B = 0 | `realised_fe` equals an independent count; G1 AULC_FE = AULC exactly; K_B = 0 evaluated as the unadapted model; no evaluation exceeds its budget |
| 2 | G1 + LS baseline; X_Q / X_C external search on namespace `t10_X` | Search data disjoint from all other roles |
| 3 | Fixed-modification policy baselines; D-best; round-robin; online scores-only and shuffled-report selectors | |
| 4 | One-shot imp@3 with common random numbers | Identical draws for the incumbent and candidate on the same start |
| 5 | `meta.selector` / `meta.editor` modification pathway | Cannot touch the verifier, data roles, thresholds, τ or budgets; exact rollback |
| 6 | Four disjoint meta pools; the paired provisional rule; replication checks | Namespace disjointness |
| 7 | Certification window (three components, α = 0.05/3, clip 0.5, N_max 300, futility) | IUT logic, futility stop, **refusal to label a result certified at the provisional margins** |
| 8 | Lifetime driver for A, A', B, C, D-rr, D-best, E (+ controls), E-cm, O-LS, F0, F1, E+comp: per-generation seeding by (arm, lifetime, generation, editor); checkpoint and resume; experience logs | |
| 9 | Hierarchical bootstrap analysis with Holm over {A1-Q, A1-C, B1, C1, C2}; independent reports for the three capabilities | |

## 9. Decisions needed before Gate 1

1. Approve the **8,600 CPU-s** experiment cap and the **100 CPU-s** implementation ledger as specified, with certification as a separately approved **2,700 CPU-s** block (§6)? Or raise the cap to 10,850 now?
2. Accept the certification estimand: K16 and retention residuals clipped at 0.5, ε = 0.02, δ = 0.01, α = 0.05/3?
