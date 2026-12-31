# Task 10, preregistration Amendment 5: the discovery experiments (committed before they run)

**Authorisation.** The reviewer authorised the discovery experiments, about 3,700 CPU-s, **conditional on B1′ passing**. B1′ passed (`runs10/gate2b.json`). **Recursion (F0/F1, C1/C2) and formal certification are not authorised.** The driver refuses them: `require_b1` requires `runs10/RECURSION_APPROVED` and `CERTIFICATION_APPROVED`, which do not exist.

**Precedence.** Amendments 1–4 are preserved; this amendment supersedes them for the discovery stages only.

## 1. Three separate claims (reviewer's framing, fixed)

| Claim | Question | Evidence | Status |
|---|---|---|---|
| **Selection** | Can the system identify which part needs changing? | B1 (unseen intervention families): **failed**. B1′ (held-out severities and instances of known families): **passed** | Done; both results stand |
| **Discovery** | Can it find useful modifications, rather than only select among existing ones? | This amendment: regime O / O-LS lifetimes (§3) | To run |
| **Recursion** | Can it improve the mechanism that discovers and applies modifications? | C1 / C2 | **Not authorised; not run** |

No claim is collapsed into another. A positive discovery result is not evidence of recursion. A system that finds line search and stops has shown discovery only (Amendment 3 §3).

## 2. What changes for the discovery stages

1. **The E-family selector is the one that passed B1′.** That is ridge per strategy on diagnosis v2's `full` vector (55 features), fitted on the 180 B1′ training records with B1′'s cross-validated λ = 10. In the lifetimes it learns online (Thompson sampling), as preregistered for E.
   - **E-score** uses B1′'s scores-only selector (λ = 0.1).
   - **E-shuf** draws reports from the B1′ training records.
   - **E-fe** uses the same selector with frozen editors.
   - **E-rand** is random.
   - **D-best** is B1′'s best fixed strategy, **tools**.

   The Gate-2 (B1) pool selector is not used.
2. **Ledger:** a separate, kernel-enforced discovery ledger, `runs10/discovery_ledger.json`, **cap 3,700**. The experiment ledger stands at 2,421.4. That is 1,103.3 for B1, 1,303.7 for B1′, and 13.5 for the B1′ analysis on stored records, run after the episode stage reached its sub-cap. The total therefore stays ≤ 2,421.4 + 3,700 = 6,121.4, leaving about 2,478.6 of the approved 8,600.
3. **Sub-caps and run order** (`reports/task10_discovery_params.json`; sum = 3,700, no reserve):

   | # | Block | Content | Sub-cap |
   |---|---|---|---|
   | 1 | O_primary | **E, B first (A1)**, then A, A′, D-rr, D-best, E-cm; 5 seeds × 12 generations | 1,170 |
   | 2 | xsearch | External search X_Q / X_C, 2 seeds (300 random + 20 local per view) | 450 |
   | 3 | ols | From G1 + LS: E, E-fe, D-rr, E-cm; 3 seeds | 500 |
   | 4 | ablations | A2: E without each editor; 3 seeds | 520 |
   | 5 | O_controls | C, E-fe, E-rand, E-score, E-shuf; 3 seeds, **in this order** | 335 |
   | 6 | final | Sealed final sets, views Q and C, every head | 665 |
   | 7 | analyze | | 60 |

   - **Not started if it doesn't fit.** A lifetime starts only if its whole estimated cost fits in its block's sub-cap; otherwise it is recorded as `not_run.json`. Partial lifetimes are therefore not mixed in.
   - **Expected shortfall:** O_controls (estimate 522 against 335) will run only part of its list. Whatever does not run is reported as not run (budget).
4. **The per-lifetime PSV of heads is dropped.** It was at the provisional margins and uninformative by construction (≥ 1,047 units needed). This saves about 175 CPU-s. **E+comp** is not run (no reserve).

## 3. Discovery criteria (unchanged definitions; Holm over the discovery family)

| Criterion | Comparison | Status |
|---|---|---|
| **A1-Q / A1-C** (primary; Holm over the two) | E vs B (weights only) on in-family AULC in view Q / view C. K16 non-inferiority 0.005 and retention non-inferiority 0.01 required | Primary |
| **A-disc** | Final head > G1; head vs **G1 + LS** (≥ at 0.005, and >); head as a fraction of the **G1 + X_Q / X_C** external configuration ceiling; both views | Reported, with intervals |
| **O-LS** | Head > G1 + LS: discovery beyond the known modification | Reported, with intervals |
| **A2** | An editor contributes meaningfully if removing it reduces E's gain by ≥ 25%, with an interval excluding 0 | |
| **Generalisation** | Gains on held-out subspaces, R3 (n_S = 12) and R1 | Reported for every head |
| **Compute** | Realised FE per step, and view C throughout | Reported for every head |

**Verdict for discovery:** E's head improves over G1 on sealed final sets (one-sided 95% lower bound > 0, view Q, with view C reported). Whether it goes **beyond line search** (vs G1 + LS) is a separate, explicitly reported verdict.

## 4. After the discovery stages

Stop and report the three claims separately. Recursion and certification remain unrun unless you authorise them.
