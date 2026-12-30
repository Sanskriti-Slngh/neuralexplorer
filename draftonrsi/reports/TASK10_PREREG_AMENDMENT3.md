# Task 10, preregistration Amendment 3: final (committed before any substantive run)

**Precedence.** `TASK10_PREREG.md`, Amendment 1 and Amendment 2 are preserved unchanged. Amendment 3 supersedes them where they differ. The machine-readable parameters are in `reports/task10_final_params.json`; the driver `scripts/task10_run.py` refuses to run any substantive stage without that file.

**Commit rule.** Every number below was fixed before any substantive data existed. The only inputs were measured unit costs from smoke runs at full unit size (`runs10/smoke_costs.json`) and the tests. No criterion changes after results are seen; additions are labelled exploratory.

## 1. Budget (approved: implementation 100, experiment 8,600; certification separately)

### 1.1 Reconciliation

| Item | CPU-s |
|---|---|
| Experiment cap, kernel-enforced (`runs10/full_ledger.json`), including its reserve | **8,600** |
| Implementation, tests and smoke, separate (`runs10/impl_ledger.json`) | **100** (64.7 used) |
| Formal certification, separately approved after provisional results (`runs10/certification_ledger.json`); refused unless `runs10/CERTIFICATION_APPROVED` exists | 2,700 |
| **Total if certification is later approved and the reserve is retained** | **8,600 + 2,700 = 11,300** |

The figure 10,850 in Amendment 2 omitted the reserve.

### 1.2 Measured unit costs

The smoke run measured one unit of each kind at full size:

| Unit | Measured | Amendment 2 assumed |
|---|---|---|
| Full-information planted-fault episode | 6.47 s | 5 s |
| imp@3 episode (first mechanism on an episode) | 2.10 s | 1.5 s |
| imp@3, further mechanisms on a cached episode | about 1.1 s | — |
| Open-regime generation | 2.87 s | 2.5 s |

At Amendment 2's counts the experiment would cost about 11,000 CPU-s. To keep **five seeds, A2 and O-LS** inside 8,600, the following counts are set **before any run**:

| Item | Amendment 1/2 | Final |
|---|---|---|
| Regime-P pool (selector pre-training) | 120 episodes | **90** (6 per cell × 15 cells) |
| B1 held-out evaluation | 96 episodes | **72** (6 per cell × 12 cells; Amendment 1 required ≥ 24) |
| F training episodes per meta-generation | 6 | **4** |
| External search per seed | 700 configurations | **300 random + 20 local per view** |
| Final sets: in-family / held-out subspaces / R3 / R1 / retention | 48 / 24 / 24 / 24 / 24 | **36 / 16 / 16 / 16 / 16** |
| Reserve | 450 | **160** |

**Unchanged:**
- seeds: 5 for primary and F arms, 3 for controls, O-LS and A2;
- 12 generations, 6 proposals;
- the meta-decision structure: 4 decisions per F1 seed, 2 candidates, 6 meta-selection starts, **16 meta-acceptance starts**, 8 replication episodes;
- 16 C1/C2 episodes per seed;
- every criterion.

### 1.3 Block sub-caps

The driver checks each block's sub-cap between units, and the reserve covers overruns. The F block's sub-cap is an upper bound: acceptance runs only after a meta-selection win, and replication only after an acceptance.

| Block | Estimate | Sub-cap |
|---|---|---|
| Gate 2: pool 90 + B1 72 + fixed policies | 1,149 | **1,140** |
| Regime O primary (A, A', B, E, D-rr, D-best, E-cm; 5 seeds) | 1,169 | 1,170 |
| Regime O controls (C, E-rand, E-score, E-shuf, E-fe; 3 seeds) | 522 | 520 |
| O-LS (E, E-fe, D-rr, E-cm from G1 + LS; 3 seeds) | 504 | 500 |
| A2 ablations (5 × 3 seeds) | 522 | 520 |
| External search X_Q / X_C (2 seeds) | 448 | 450 |
| F0 / F1: lifetimes, meta-decisions, replication | ≤ 2,724 | 2,720 |
| C1 / C2 measurement | 520 | 520 |
| Final evaluations (views Q and C) and per-lifetime PSV of primary heads | 840 | 840 |
| Analysis | 60 | 60 |
| **Sub-caps total** | | **8,440** |
| Reserve | | 160 |
| **Experiment cap** | | **8,600** |

**E+comp** is not budgeted. It runs only if its condition holds (E beats D-rr and B on A1) **and** at least 300 CPU-s of reserve remain after every other block. Otherwise it is reported as "not run (budget)".

## 2. Certification clipping: what is certified, and what is not

**Two outcome definitions:**
- **"Unclipped"** means the verifier's native outcomes: normalised residuals clipped to [0, 1.5] by `FrozenVerifier`, as in every Task 9–10 result. This is the scientific outcome used by the provisional rules, the bootstrap analyses and every reported number.
- **"Clipped"** means the certification estimand defined below.

**The certified estimand** (`srsi_gsm/certify.py`). Clipping is **symmetric for paired differences** and **identical for both members of a pair**:

| Component | Definition | Range |
|---|---|---|
| Superiority | E[ clipS(g_cand) − clipS(g_inc) ] > 0.01, where clipS(g) = min(max(g, −0.75), 0.75) | d ∈ [−1.5, 1.5] |
| K16 non-inferiority | E[ c(r_inc) − c(r_cand) ] > −0.02, where c(r) = min(r, 0.5) is applied per task to the native residual (r ≥ 0) and then averaged | d ∈ [−0.5, 0.5] |
| Retention non-inferiority | As K16, on retention residuals | d ∈ [−0.5, 0.5] |

Each component runs at α = 0.05/3, and the window is their intersection-union.

**Why there is no valid unclipped (native) certification here.** For a bounded betting test of H0: E d ≤ −ε, the only valid input is a guaranteed lower bound on d, and its power is limited by how far d can fall below the null. For native K16 and retention residuals, d can be as low as −1.5. Two consequences:
1. **Clipping only the incumbent** (a one-sided clip) would keep the test conservative for the native outcome, because it can only make the candidate look worse. But it leaves the lower bound at −1.5, so it gains nothing.
2. **The hard lower bound for native non-inferiority at ε = 0.02, α = 0.0167, is 306 paired units** (`min_units_noninferiority`), reached only if every difference were exactly 0. That exceeds the window's N_max of 300, and the simulation gives P(certify ≤ 400) ≤ 0.79 (Amendment 2 §5.4).

No other bounded-outcome argument for the native outcome is available without assumptions we cannot verify (for example, a known small tail probability of large regressions).

**Therefore:**
- (i) Formal certification refers **only** to the clipped estimand.
- (ii) Native-outcome non-inferiority is assessed by the provisional rules (0.005 / 0.01) and by bootstrap intervals. **It is never certified.**
- (iii) Every certification report carries the unclipped means and 95% bootstrap intervals beside the clipped result (`Window.summary()`: `unclipped_reported_not_certified`).
- (iv) `certify.label()` refuses any claim at the provisional margins, or about unclipped non-inferiority (`CertificationClaimError`), and a test enforces this.

**What clipping does not imply.**
- Clipped superiority does **not** imply native superiority: capping wins and losses at ±0.75 changes the mean.
- Clipped non-inferiority at 0.5 does **not** imply native non-inferiority: harm above a residual of 0.5 is understated.

**Futility rule (corrected).** Amendment 2 said "superiority log-wealth < 0". When the observed mean is below the null, the plug-in bettor abstains (λ = 0), the log-wealth stays at exactly 0, and that rule would never fire. The rule is therefore **log-wealth ≤ 0 at 150 units** (no net evidence). Futility stopping cannot inflate type-I error. This was found by a unit test before any run.

## 3. The three capabilities: fixed evidence requirements

These distinctions are fixed for the whole experiment, and each capability is reported independently.

| Capability | Evidence required | What it is **not** |
|---|---|---|
| **Autonomous discovery** | The system's own lifetime commits modifications whose final head improves learning over G1 on sealed final sets (E vs G1, view Q; view C reported). Relation to G1 + LS and G1 + X is always reported | A system that discovers line search, installs it and stops has demonstrated **discovery only**: E ≈ G1 + LS is discovery, not recursion and not context-dependence |
| **Context-dependent adaptation** | **B1:** on held-out fault types, the learned selector's realised gain beats E-rand, D-best, E-score, E-shuf, "always line search" and the best fixed single modification | Installing one good modification everywhere, however large its gain |
| **Recursive self-improvement** | **C1 and C2:** the mechanism produced by self-modification (F1) becomes better at producing *subsequent* improvements (imp@3 on unseen fault types) than the frozen-mechanism control (F0), with the gain growing across generations. Labelled provisional / replicated / certified | Modifying the selector or editors (accepted meta-modifications) **without** better subsequent discovery; editor-policy or selector-weight learning from data (that is learning, as in F0); any result from regimes O / O-LS alone |

**Reporting rule.** A negative or not-run result at one level never removes or qualifies a positive result at another. The final report has one section per capability, each with its own verdict: demonstrated / not demonstrated under the tested conditions / not run.

## 4. B1 (gate) and two pre-run corrections to the controls

**B1** is as in Amendment 2 §7. Every comparison needs a one-sided paired 95% bootstrap lower bound > 0, over the 72 held-out episodes. Ground truth is the realised outcome: each strategy's best proposal, chosen on the episode's **selection** tasks, scored on the episode's **sealed** evaluation tasks.

**Corrections found by unit tests before any run:**
1. **Shuffled-report control.** "The next episode's report" would usually be the *same* fault type, because episodes are ordered by type. That would make the control nearly as informed as the real report. It now uses a report from a **different fault type** (seeded): "another situation's report".
2. **Fixed policies.** "Always line search" is installed with no selection step. The best fixed single modification is the top configuration change from the pool, ranked by mean selection gain on 12 pool episodes; weight deltas are excluded as start-specific.

## 5. Implementation requirements: complete

| # | Requirement | Where | Tests (`tests/test_gsm_full.py` unless noted) |
|---|---|---|---|
| 1 | FE accounting in the loop; compute-matched evaluation with K_B = 0 and `check_budget` | `system.py`, `verify.py`, `compute.py` | Charged FE matches an **independent count of executed forward rows** for 6 configurations; G1 AULC_FE = AULC exactly; K_B = 0 is the unadapted model; overspend raises inside the evaluation; plus `tests/test_gsm_compute.py` (7) |
| 2 | G1 + LS; X_Q / X_C search on `t10_X` | `baselines.py` | Isolation of search data; schema-valid configurations |
| 3 | Fixed policies, D-best, round-robin, scores-only, shuffled report | `selector.py`, `baselines.py`, `regime_p.py` | Round-robin order; the shuffled selector ignores its input; no-op fixed modifications; weight deltas excluded |
| 4 | One-shot imp@3 with common random numbers | `mechanism.py` | Deterministic; identical for a cloned mechanism; full outcome fields |
| 5 | `meta.selector` / `meta.editor` pathway | `mechanism.py`, `modification.py` | Scope (no verifier, τ, system or cross-namespace paths); commit needs the decision; exact rollback (hash); exact λ change |
| 6 | Disjoint meta pools; paired provisional rule; replication | `faults.py`, `mechanism.py`, driver | Pool namespaces disjoint; training and held-out types disjoint; every branch of the provisional rule |
| 7 | Certification window | `certify.py` | IUT (all three components must cross); futility; N_max; symmetric identical clipping; claim refusal; α = 0.05/3 |
| 8 | Lifetime driver (all arms, O-LS, A2, F0/F1, E+comp, final, certification gated) | `scripts/task10_run.py`, `loop.py` | Stable seeding (no Python `hash`); composite path forms and chooses the composite; **smoke run of every stage** (`runs10/log_smoke.txt`) |
| 9 | Hierarchical bootstrap, Holm, independent capability verdicts | `analysis.py` | Holm step-down; bootstrap; B1 passes only if **every** control is beaten |

**Totals.** 42 tests pass (12 original + 7 compute + 23 final). The smoke run of every stage completed. Implementation CPU: 64.7 of 100.

## 6. Execution

1. Gate 1 is satisfied: implementation, tests, smoke, compute validation, and resolution of the clipping and budget questions. This amendment is committed.
2. **Gate 2:** `task10_run.py gate2` (sub-cap 1,140).
   - If B1 fails, `runs10/STOP_B1_FAILED` is written and every further stage refuses to run. Results come back for review.
3. **If B1 passes**, run in order:
   1. regime O primary;
   2. controls;
   3. O-LS;
   4. A2;
   5. external search;
   6. F0 / F1;
   7. C1 / C2;
   8. final;
   9. analysis;
   10. E+comp, if its condition and the reserve allow.
4. Then report the provisional recursive results. **Certification only after your separate approval.**
