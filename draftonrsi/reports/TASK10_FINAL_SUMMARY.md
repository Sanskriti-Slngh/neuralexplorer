# Task 10: archived (completed investigation)

**Status:** closed after the Amendment-8 audit.
- **Location:** branch `impl/task10-gsm` (worktree `draftonrsi_t10`), tag `task10-complete`.
- **Preserved:** every result, positive and negative, together with its data (`runs10/`) and reports. Nothing was deleted or rewritten.
- **Not run, by decision:** E5 (recursion), formal certification, further editor training, and ARC-Mini redesign.

**CPU:**

| Ledger | Used |
|---|---|
| Experiment | 5,698.4 of 8,600 |
| B1 / B1′ | 2,421.4 |
| Discovery | 2,365.6 |
| PG | 729.6 |
| Audit | 174.9 |
| Regression tests | 6.9 |
| Implementation (separate) | 95.3 / 100 |

**Question:** can a learning system discover which part of its own learning and execution process needs to change, change it, and become better at discovering further changes?

## Results, by claim

| Claim | Result | Report |
|---|---|---|
| **Selection** (which part needs changing) | B1, unseen intervention families: **failed**. B1′, held-out severities and instances: **passed** (0.223 against an oracle of 0.242, beating random, best-fixed, scores-only, shuffled and round-robin) | `TASK10_GATE2_REPORT.md`, `TASK10_DISCOVERY_REPORT.md` |
| **Discovery, equal steps** | **Yes.** All 5 lifetimes found and installed line search autonomously (+0.048 over G1), and went slightly beyond it (+0.005) | `TASK10_DISCOVERY_REPORT.md` |
| **Discovery, equal compute** | Only weight edits help (E6 +0.009; weights-only +0.016). **No non-weight modification that passes the protected criteria exists in the space** (audit). The only candidate, workspace initialisation, is unconfirmed and costs retention | `TASK10_PG_REPORT.md`, `TASK10_AUDIT.md` |
| **Better discoverer** (E1 / E2 / E4) | **Not demonstrated.** Parallel generation did not beat selector-first, the measured choice did not beat random choice, and learned editors did not beat frozen ones. Candidate quality did not improve over generations | `TASK10_PG_REPORT.md` |
| **Self-improvement pays for itself** | **No.** Discovery cost was 1.2–2.1 × 10⁵ FE per lifetime; break-even would take ≥ 24,000 tasks, an optimistic estimate | `TASK10_PG_REPORT.md` |
| **Recursion** | **Not run** (not authorised). Neither demonstrated nor refuted | — |

**Scope of every positive result:** autonomous configuration discovery within a predefined space, plus weight edits. **Not** the invention of a new learning algorithm.

**Where the limits are** (`TASK10_AUDIT.md` §3):
- **The environment** leaves little that non-weight changes can do better than extra steps at equal compute.
- **The modification space** cannot express the *conditional* procedure that the one promising lever (workspace initialisation) would need.
- **Editor learning** is weak, but it was not the binding constraint: the editors did propose every useful lever that exists.

## Infrastructure that carries forward

- The typed-modification system (`srsi_gsm/`): modification records, authorised scopes, exact rollback, sealed data roles, the independent verifier.
- Compute accounting with views Q, C and Ca, an in-loop hard budget, and the discovery-cost meter.
- Parallel generation with recorded predictions.
- The B1′ selection test.
- Preregistration discipline: Amendments 1–8.

**Tests:** 53 automated tests, all passing at archive time (`TASK10_AUDIT.md` §4, with the list of what has no automated test).

## Direction after Task 10 (recorded; nothing implemented)

1. **Main effort moves to the ModelRSI track** (`modelrsi/`, separate branch). It has already shown distinct execution, learning, retention and generalisation failures. Its existing structured generator and improvement loop have been built (commit `aef63fe` on `impl/modelrsi`).
   - **First question:** can that generator autonomously discover useful modifications?
   - **Lessons from Task 10 to apply there:**
     - judge it against random, fixed and frozen-editor controls at equal compute;
     - count discovery cost;
     - separate selection, discovery and recursion.
2. **Future architecture, not to be implemented until (1) is answered:** use the five modification capabilities for **compositional discovery** rather than selecting predefined settings.
   - **First step:** construct *conditional learning procedures* from existing operations. Task 10's audit gives a concrete case: retrieve and initialise from workspace memory only when the task resembles stored experience, which could keep the R3 gain without the retention cost.
   - **Later step:** invent new operators.
