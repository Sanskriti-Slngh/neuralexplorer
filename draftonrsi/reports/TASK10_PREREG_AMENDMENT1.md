# Task 10, preregistration Amendment 1 (reviewer changes A–D; for review; nothing has run)

`TASK10_PREREG.md` is kept. This amendment overrides it wherever they differ.

| Reviewer change | Status |
|---|---|
| **A.** G1 + line search and G1 + external search as explicit baselines; discovery, "when" and subsequent discovery measured separately | §1 |
| **B.** Compute matching as a co-primary view | §2 |
| **C.** Realised improvement as ground truth for selection | Approved; §3 |
| **D.** A stronger recursive acceptance test | §4 |

The revised budget is in §6. It roughly doubles the original estimate, partly because that estimate under-counted the imp@k measurements.

## 1. Baselines and the three things measured separately

### 1.1 Fixed baselines

Each baseline is evaluated on the same sealed final sets, in both views of §2.

| Baseline | Definition |
|---|---|
| **G1** | Original system, default configuration |
| **G1 + LS** | `tools.linesearch = on`, grid (0.5, 1, 2), all support examples. The fixed configuration found in Stage 4 |
| **G1 + X_Q** | Best configuration from **external** search for step-matched AULC (view Q), subject to K16 ≥ −0.005 and retention ≥ −0.01 against G1. 600 random configurations plus 100 local refinements, 2 search seeds, on dedicated search data (namespace `t10_X`, never used elsewhere) |
| **G1 + X_C** | The same search for compute-matched AULC (view C). The two views each get a fair external baseline |
| *(reference)* G1 + 9G external I1 weights | +0.054 (9G). Reported as the weight-side ceiling |

The RSI arms (E, F1, and the rest) start from **G1**, except regime O-LS (§1.3), which starts from **G1 + LS**.

### 1.2 What each claim requires

| Claim | Question | Measure | Comparison that establishes it |
|---|---|---|---|
| **(i) Discovering a useful modification** | Does the system find changes that help? | Regime O: the final head's gain over G1 on fresh final sets. Discovery rate: the fraction of lifetimes whose committed modifications replicate on fresh data. Generations until line search (or an equivalent) is first committed | Head > G1. Separately, **head ≥ G1 + LS** (non-inferiority, margin 0.005) and **head > G1 + LS** (superiority). Discovering line search and stopping there gives ≈ G1 + LS, which is (i) but not more |
| **(ii) Learning *when* a modification is useful** | Does the choice depend on the situation, and beat installing the best change permanently? | Regime P, held-out fault types: realised gain of the learned selector-and-editors | Beats **every fixed policy:** (a) always install line search; (b) the best single fixed modification on the training episodes (chosen from every proposal seen in training); (c) D-best (a fixed strategy with a learned editor) |
| **(iii) Learning to discover *subsequent* modifications** | Does the system get better at finding the next improvement? | (a) C1/C2: imp@3 progression of F1's self-modified mechanism vs F0 (§4). (b) **Regime O-LS:** started from G1 + LS, does the system find improvements *beyond* line search (head > G1 + LS)? | (a) is the recursion criterion. (b) is subsequent discovery without recursion. Editor-policy learning within E counts as learning, not recursion |

### 1.3 New regime O-LS

- Arms E, E-fe, D-rr and E-cm, 3 seeds, 12 generations, starting from G1 + LS.
- Line search is already installed, so any gain must come from something else.

## 2. Compute matching: two primary views

### 2.1 Accounting (per task adaptation)

The unit is the **forward-equivalent (FE): one forward pass of the solver over the full support set.**

| Operation | Charge |
|---|---|
| Step forward | 1 |
| Step backward | 2 × minibatch fraction q |
| Line-search grid point | (ls_subset / n_S, or 1) each |
| Backtracking and early-stop comparisons | 1 for the post-step loss, plus 1 per retry. The pre-step loss is charged 1 only when the step's own forward cannot supply it (weighted or minibatch loss) |
| Generator step | **Not** in FE: counted as generator FLOPs (analytic per-coordinate MLP plus context cost) and reported in a secondary **total-FLOP** view |
| Workspace memory build (experience adaptations) | **Lifetime overhead** per generation, reported separately (in FE). Retrieval SVD FLOPs are reported too |

Plain G1 spends exactly 3 FE per step.

### 2.2 Compute-matched curve

- **Budgets:** B ∈ {3, 6, 12, 24, 48} FE per task, which is what G1 spends at K = 1, 2, 4, 8, 16.
- **Horizon per system:**
  1. Measure κ̂ = mean FE per step on the generation's **selection** tasks at K = 16 (generator side).
  2. Set K_B = clamp(⌊B / κ̂⌋, 1, 32).
  3. If the realised mean FE on the evaluated tasks exceeds B by more than 5%, use K_B − 1 (once).
- **AULC_FE:** the verifier's AULC formula over log₂ B.
- **Also reported:** K16_FE (residual at B = 48) and retention_FE (at B = 24, the counterpart of K8).
- **Identity:** for G1, AULC_FE = AULC (a test).

### 2.3 The two primary views

| View | Metrics | Used for |
|---|---|---|
| **Q: learning quality** (equal generator steps; the existing comparison, kept) | AULC, K16, retention | Every comparison |
| **C: compute efficiency** | AULC_FE, K16_FE, retention_FE; also gain per extra FE = ΔAULC / (extra FE fraction) | Every comparison |

**Interpretation rule:**

| Result | Reading |
|---|---|
| Passes Q and C | A better learning mechanism |
| Passes Q only | Better given more compute |
| Passes C only | More efficient, not better per step |

**Primary criteria revised:** A1 becomes **A1-Q** and **A1-C**, both primary. The Holm family is {A1-Q, A1-C, B1, C1, C2}.

**New arm E-cm.** As E, but the in-loop verifier accepts on view C: AULC_FE gain > 0, K16_FE ≥ −0.005, retention_FE ≥ −0.01. It tests whether the system finds compute-efficient changes when acceptance charges for compute. Regime O: 5 seeds; regime O-LS: 3 seeds.

## 3. Ground truth for selection (approved as proposed)

- **Primary ground truth:** the realised-outcome oracle, i.e. the strategy whose proposals give the best measured gain on that episode's evaluation data (or "none" if no gain is positive).
- **Intended fault labels:** kept for diagnostic analysis only, as confusion tables of "fault type → chosen strategy". They are never used as ground truth or in any primary criterion.

## 4. A stronger recursive acceptance test

### 4.1 imp@3 (redefined)

The quality of a mechanism's subsequent proposals, from a **fixed** start, in one shot:
1. The mechanism (selector plus editors) diagnoses the start, then makes 3 proposals, each with its own selector draw.
2. The best proposal on the episode's selection tasks is scored once on the episode's **sealed** evaluation tasks: AULC gain, K16 gain and retention gain against the start.
3. Gains are clipped to [−0.5, 1.0].

No commit is involved, so imp@3 cannot accumulate luck across steps. It costs about 1.5 CPU-s per episode, which makes the measurements below affordable.

### 4.2 Four disjoint episode pools

Every pool uses fresh namespaces.

| Pool | Used for | Who sees outcomes |
|---|---|---|
| Meta-construction | Generating candidate meta-modifications (§4.3) | Generator side |
| Meta-selection (6 starts per decision) | Choosing among candidates: paired against the incumbent on the same starts | Generator side |
| **Meta-acceptance** (16 starts per decision, fresh for every decision) | The acceptance decision | **Verifier only** (Sealed) |
| **Meta-evaluation** (held-out fault types; never used in any decision) | C1/C2 measurement, and replication of accepted decisions | Experimenter only |

### 4.3 What can be modified

A `meta.selector` / `meta.editor` modification changes the **learning mechanism** of the selector and editors:
- the selector's ridge λ;
- the Thompson scale ν;
- the feature mask;
- the editors' policy learning rate, step size σ and move mix.

It cannot change the verifier, data roles, thresholds, τ or budgets. A test will enforce this.

Candidates come from the learning-mechanism editor applied at the meta level, using the meta-construction pool.

### 4.4 Provisional acceptance rule (all conditions required)

The rule uses **paired** evaluation against the incumbent mechanism:
- the same 16 meta-acceptance starts;
- identical data roles and tasks;
- common random numbers for every editor and selector draw.

| Condition | Requirement |
|---|---|
| Improvement | Mean paired imp@3 AULC gain d̄ ≥ **δ_min = max(0.01, 0.05 × the incumbent's mean imp@3 gain)** |
| Consistency | At least 10 of 16 paired differences are positive |
| K16 | The paired mean K16 difference of the chosen modifications is ≥ −0.005 |
| Retention | The paired mean retention difference is ≥ −0.01 |
| Selection-stage effect | The candidate already beat the incumbent on the meta-selection starts (separate pool), so a lucky acceptance sample alone cannot accept |

**Replication check.** After every acceptance, the accepted and the previous mechanism are compared on 8 **meta-evaluation** episodes. The fraction of accepted meta-modifications that replicate there (d̄ > 0) is reported, so the rule's false-acceptance rate is visible. A decision that fails replication is **not** rolled back, because that would reuse evaluation outcomes for training. It is counted and reported.

### 4.5 Formal certification (lifetime error budget)

- **Error budget:** each F1 lifetime (seed) has α_total = 0.05, spent with `LifetimeAlpha` (α_i = α_total · 6/(π² i²)) over every certification window it opens.
- **What is certified:** one window per lifetime, opened once, after generation 8. It tests the **cumulative** recursive change (final mechanism vs initial mechanism) on fresh paired meta-evaluation-type episodes, with α = 0.0304.
- **Components** (intersection-union, `PSVWindow`):
  - imp@3 AULC superiority over δ_min = 0.01;
  - K16 non-inferiority;
  - retention non-inferiority.
- **Certification margins:**
  - Superiority is certified at δ_min = 0.01.
  - **The provisional margins (0.005, 0.01) cannot be certified at any affordable size.** The existing bound `min_units_noninferiority` gives ≥ 1,047 paired units at ε = 0.005, even if every difference were exactly 0.
  - The certification window therefore uses **ε = 0.02** for K16 and retention. This is wider than provisional; it is disclosed, and the provisional rule still applies.
- **Feasibility** (simulated with the existing `BettingEProcess`; d clipped to [−1.5, 1.5]):

  | True paired gain | SD | Median units to certify at α = 0.0304 | P(certify within 400 units) |
  |---|---|---|---|
  | 0.05 | 0.10 | 180 | 1.00 |
  | 0.10 | 0.15 | 80 | 1.00 |
  | 0.03 | 0.10 | 389 | 0.53 |

  At the fourth window (α = 0.0019), +0.03 is essentially uncertifiable (0.01). Certification is therefore **affordable only for the cumulative change, and only if the effect is large (about ≥ 0.05).**
- **Run rule:**
  - At most 240 paired units per lifetime.
  - Futility stop at 120 units if the log-wealth is negative. A futility stop cannot inflate type-I error.
  - Run only for F1 seeds that pass the provisional C1/C2 criteria; at most 3 seeds.
- **Per-decision certification:** not attempted. It would need about 140–400 units per decision under the split α. That is stated as a limitation, not hidden.

### 4.6 Reporting

Every recursive result is labelled with one of:

| Label | Meaning |
|---|---|
| Provisional | Accepted by the §4.4 rule |
| Replicated | Also positive on meta-evaluation episodes |
| Certified | Accepted by the §4.5 window |

"Certified recursive improvement" is claimed only for the last of these.

## 5. Revised criteria list

| Criterion | Definition |
|---|---|
| **A1-Q / A1-C** (primary) | E vs B, final heads |
| **A-disc** | Head > G1; head ≥ / > G1 + LS; head vs G1 + X_Q and X_C (fraction of the external configuration ceiling recovered) |
| **B1** (primary) | Regime P held-out types: the learned selector's realised gain beats E-rand, D-best, E-score, E-shuf **and** the two fixed-modification policies of §1.2 (ii) |
| **C1 / C2** (primary) | Measured on meta-evaluation episodes (imp@3, §4.1) |
| **C-cert** | §4.5, reported separately |
| **O-LS** | Head > G1 + LS (subsequent discovery without recursion) |

Unchanged from `TASK10_PREREG.md`: A2, A3, C3, D, and the integrity section.

## 6. Revised budget

The original estimate was 4,500 CPU-s. Measured unit costs:

| Unit | CPU-s |
|---|---|
| Open-regime generation | 2.5 |
| imp@3 episode | 1.5 |
| Full-information planted-fault episode | 5 |

| Block | Count | CPU-s |
|---|---|---|
| Regime O, primary arms (A, A', B, E, D-rr, D-best, E-cm) | 7 × 5 seeds × 12 generations | 1,050 |
| Regime O, controls (C, E-rand, E-score, E-shuf, E-fe) | 5 × 3 seeds × 12 | 450 |
| Regime O-LS (E, E-fe, D-rr, E-cm from G1 + LS) | 4 × 3 × 12 | 360 |
| A2 ablations | 5 × 3 × 12 | 450 |
| Baselines: X_Q and X_C search (700 configurations × 2 views × 2 seeds) | | 500 |
| Regime P selector pre-training pool | 120 episodes × 5 strategies | 600 |
| F0 / F1 lifetimes (8 meta-generations × 6 training episodes) | 480 episodes | 720 |
| F1 meta-decisions: 6 selection + 16 acceptance starts, paired | 4 per seed × 5 seeds | 1,500 |
| C1 / C2 and B1 fresh measurement (imp@3) | about 360 episodes | 540 |
| Replication checks of accepted meta-modifications | ≤ 20 × 8 episodes | 240 |
| Final evaluations in views Q and C (about 110 heads) | | 700 |
| Provisional PSV certification of final heads vs G1 (96 units) | | 200 |
| Formal certification of the cumulative recursive change (≤ 3 seeds, futility stop) | | 1,200 |
| **Total** | | **8,510** |

**Request: 8,500 CPU-s**, ledger `runs10/full_ledger.json`, plus **about 100 CPU-s** for the remaining implementation, tests and smoke runs (separate ledger).

**Gating to avoid spending without signal:**
1. **Order of work.** Regime P pre-training and B1 run first (about 1,140 CPU-s).
2. **If B1 fails** (the learned selector does not beat the fixed-modification policies and D-best on held-out types): F0/F1, the meta-decisions and certification (about 3,660 CPU-s) are **not run** without your review. Regime O and the baselines still run.
3. **Certification** runs only for F1 seeds that pass the provisional C1/C2 criteria.

## 7. Still to implement (code only; no substantive runs until approval)

1. FE accounting and compute-matched evaluation, with a test that G1's AULC_FE equals its AULC.
2. G1 + LS and the G1 + X_Q / X_C search.
3. Fixed-modification policy baselines.
4. One-shot imp@3.
5. The meta-modification pathway, with scope tests (it cannot touch the verifier or data roles).
6. The four meta pools and the paired common-random-numbers acceptance rule.
7. Replication checks.
8. The certification window with `LifetimeAlpha`.
9. Regime O-LS and arm E-cm.
10. The pieces listed in `TASK10_PREREG.md` §8.

## 8. Decisions needed

1. **Budget:** approve 8,500 CPU-s for the full experiment, plus about 100 CPU-s for implementation, tests and smoke runs? Or should I reduce scope, for example by dropping the A2 ablations and O-LS controls (about −800) or using 3 seeds for the primary O arms (about −420)?
2. **Certification margins:** accept ε = 0.02 for K16 and retention in the formal window (provisional stays at 0.005 / 0.01), given that the original margins are uncertifiable at any affordable size?
3. **Gating:** confirm that F0/F1 and certification wait for your review if B1 fails?
