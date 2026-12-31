# Task 10: selection, discovery and recursion, reported separately

**Preregistration:** `TASK10_PREREG_AMENDMENT5.md` (commit `4a6e810`); the discovery experiments ran after it.

**CPU:**

| Ledger | Used | Content |
|---|---|---|
| Discovery (`runs10/discovery_ledger.json`, cap 3,700) | **2,365.6** | |
| Experiment (`runs10/full_ledger.json`) | 2,421.4 | B1, B1′ and the B1′ analysis |
| Implementation | 76.2 of 100 | |
| **Total experiment** | **4,787.0 of 8,600** | 3,813 unused |

Recursion and certification were not authorised and did not run.

**Units:** gains are reductions of the clipped normalised residual (AULC unless stated), on sealed final sets. They are given as mean [one-sided 95% lower bound], with a hierarchical bootstrap over seeds and then tasks.
- 5 seeds for primary arms;
- 3 seeds for controls, O-LS and A2.

| Claim | Verdict |
|---|---|
| **1. Selection** (can it identify which part needs changing?) | **Mixed.** B1, choosing levers for intervention families never seen in training: **failed**. B1′, held-out severities and instances of known families: **passed** |
| **2. Discovery** (can it find useful modifications?) | **Demonstrated in the step-matched view:** +0.048 over G1, and slightly beyond line search (+0.005). **Not demonstrated in the compute-matched view**: the main discovery spends 2.4× the compute per step and loses under equal compute |
| **3. Recursion** (can it improve the mechanism that discovers modifications?) | **Not run (not authorised).** Neither demonstrated nor refuted |

## 1. Selection

**B1: failed (`TASK10_GATE2_REPORT.md`).** Held-out fault *families* needed levers that were rarely or never the best in training. The selector collapsed to "always the tool editor" and did not beat always-tools, scores-only or a shuffled report.

**B1′: passed.** This was the redesigned test (Amendment 4): 60 held-out episodes at new severities and new instances of 10 balanced training families.
- **Realised gain:** the learned selector reached **0.223**, against an oracle of 0.242.
- **Margins over the controls**, all with lower bound > 0:

  | Control | Margin | Lower bound |
  |---|---|---|
  | Random | +0.141 | 0.108 |
  | Best fixed strategy (tools) | +0.090 | 0.052 |
  | Scores-only | +0.057 | 0.038 |
  | Shuffled diagnosis | +0.113 | 0.073 |
  | Round-robin | +0.122 | 0.090 |

- **Accuracy:** 0.68 against the oracle (p ≈ 10⁻¹⁸ against 1/6).
- **Per family:** it picks the workspace editor for workspace faults (6/6) and the weight editor for small weight faults (6/6).

**Caveats:**
- On the held-out-*instance* subset alone, it does not beat always-tools (lower bound −0.004).
- Most of the gain comes from the two new probes. Without configuration and interaction features it reaches 0.217.
- Training outcomes were still tools-heavy (85 of 180) despite balancing by family.
- The exploratory unseen-type test is incomplete (6/24) and uninformative.

**Reading:** the system can recognise *which known lever fits a new situation of a known kind*. Choosing a lever for a genuinely new kind of failure is **not demonstrated**.

## 2. Discovery

### 2.1 What the lifetimes found (regime O, from G1, 12 generations)

All 5 full-system (E) lifetimes **discovered and committed line search by themselves**, alongside backtracking (7 commits), generator-weight edits (6) and one learning change. Baselines on the same sealed sets:

| | Step-matched view (Q) | Compute-matched view (C) | FE per step |
|---|---|---|---|
| G1 + line search (fixed) | +0.043 | **−0.178** | 6.0 |
| G1 + external search, X_Q seed 0 (found line search + minor changes) | +0.031 | −0.190 | 5.8 |
| G1 + external search, X_Q seed 1, and X_C seeds 0 and 1 | 0 (no better feasible configuration found) | 0 | 3.0 |

**The external search is a weak baseline, not a ceiling.** Only 17 of 320 random configurations were feasible under the K16 and retention constraints. The preregistered "fraction of external ceiling" therefore exceeds 1 and is not used.

| Arm (Q unless stated) | Gain over G1 | vs G1 + LS | View C | FE per step |
|---|---|---|---|---|
| **E** (learned B1′ selector, all editors) | **+0.048** [0.043] | **+0.005** [0.002] | −0.349 | 7.3 |
| E-fe (editors frozen, uninformed) | +0.055 [0.043] | +0.012 [0.001] | −0.229 | 6.4 |
| E-rand (random strategy) | +0.047 [0.041] | +0.004 [0.001] | −0.361 | 7.1 |
| D-best (always tools) | +0.043 [0.039] | 0.000 | −0.178 | 6.0 |
| D-rr (round-robin) | +0.040 [0.028] | −0.003 | −0.340 | 6.8 |
| E-score (scores-only selector) | +0.033 [0.015] | −0.011 | −0.115 | 5.0 |
| **B** (weight editor only) | +0.014 [0.009] | −0.029 | +0.014 | 3.0 |
| A (existing 9D/9F rule) | +0.014 [0.009] | −0.030 | +0.014 | 3.0 |
| A′ (9G cumulative route) | +0.010 [0.000] | −0.034 | +0.010 | 3.0 |
| C (learning editor only) | +0.000 | −0.043 | 0.000 | 3.0 |
| **E-cm** (accepts on the compute-matched view) | +0.004 [0.001] | −0.040 | **+0.004** [0.001] | 3.0 |
| E-shuf | not run (budget) | | | |

### 2.2 Preregistered criteria

**A1-Q: passes (Holm over {A1-Q, A1-C}).** E beats B by +0.034 [0.027]. K16 is non-inferior (+0.009 [0.007] > −0.005) and so is retention (+0.002 [−0.002] > −0.01).

**A1-C: fails.** E vs B is −0.363 [−0.383] under equal compute, and K16 and retention are also worse there.

Interpretation, by the preregistered rule: E is better **given more compute** (2.4× forward-equivalents per step), **not** a better learning mechanism per unit of compute.
- Under equal compute, line search is a bad deal here: it is charged at worst case, 3 extra support passes per step.
- E-cm, which accepts changes only if they win under equal compute, found **only small weight edits** (+0.004).
- The external compute-matched search found nothing either.

**No compute-efficient non-weight modification was discovered.**

**A-disc and O-LS: discovery beyond the known modification.**
- E beats G1 + LS by **+0.005** [0.002], E-fe by +0.012 [0.001]: backtracking and weight edits on top of line search.
- Started from G1 + LS (regime O-LS), further gains are small:

  | Arm | Gain | Lower bound |
  |---|---|---|
  | D-rr | +0.008 | 0.005 |
  | E-fe | +0.003 | 0.000 |
  | E | +0.002 | 0.000 |
  | E-cm | **−0.035** | |

  For E-cm, the compute-matched acceptance dropped step-view quality.

So the system does find modifications beyond line search, but they are an order of magnitude smaller than line search itself.

**A2 ablations** (removing one editor from E; 3 seeds):

| Editor removed | E's gain over the ablation | Lower bound | Meaningful? |
|---|---|---|---|
| tools | +0.044 | 0.038 | **yes**: without it no lifetime finds line search |
| workspace | +0.034 | 0.016 | formally yes, **but the workspace editor never committed a change in any E lifetime**. The effect is one ablated lifetime that never tried the tool editor and so never found line search. Selection dynamics, not workspace value |
| weights | +0.005 | 0.001 | no |
| execution | +0.005 | 0.002 | no |
| learning | +0.005 | −0.016 | no |

**Generalisation of E's head:**

| Set | Gain | Lower bound |
|---|---|---|
| Held-out subspaces | +0.054 | 0.048 |
| R1 | +0.045 | 0.040 |
| **R3 (n_S = 12, under-determined)** | +0.002 | −0.011 (does not transfer) |
| Retention | +0.009 | 0.006 |

### 2.3 What the discovery result does and does not show

- **Shows:**
  - The system, from G1, autonomously finds and installs the modification that the Stage-4 diagnostic identified (line search), in 5 of 5 lifetimes.
  - It adds small further gains, and does better than the weight-only route (B, A, A′) in the step-matched view.
- **Does not show:**
  1. that the learned selector matters for discovery here: random selection (+0.047) and always-tools (+0.043) do about as well;
  2. that editor-policy learning helps: frozen editors do as well or better;
  3. a compute-efficient improvement;
  4. discovery of anything large beyond line search;
  5. any recursion.

## 3. Recursion

**Not run (not authorised).** F0/F1 and C1/C2 were refused by the driver, and certification never ran.

The B1′ and discovery results above are **not** evidence of recursion. Line search was found by editors whose proposal policies were uninformed, and frozen editors did as well. No mechanism modified itself in these experiments.

## 4. Limitations and disclosures

- **B1′ overran** its 1,300 CPU-s sub-cap by 3.7 s (estimate 1,255). The episode stage stopped after all 180 training and 60 test episodes. The preregistered analysis ran afterwards on stored records (13.5 s, experiment ledger).
- **E-shuf** was not run, because the controls block reached its sub-cap.
- **The external configuration search was weak** (random search in 18 dimensions with 300 samples). It cannot bound the available headroom.
- **Compute-matched charging is worst-case.** Line search costs exactly 3 extra forward passes per step. Backtracking is charged all retries even when unused, which disadvantages it in view C.
- **Seeds:** 3 seeds for controls, O-LS and A2, so those intervals are wider.

## 5. Options (nothing started)

1. **Stop Task 10 here** with these three separate results.
2. **Recursion** (F0/F1, C1/C2) on the B1′ mechanism, about 3,200 CPU-s by the Amendment 3 estimates. That fits in the remaining 3,813 under 8,600. It tests whether a self-modified selection mechanism improves later discovery. Given §2.3 (selection barely mattered for discovery here), the most informative recursion test is on regime-P repair episodes, where selection does matter (B1′), rather than regime O.
3. **A compute-efficient discovery test.** The only discovered modification costs compute. A test whose acceptance and search are compute-matched from the start, with more proposals per generation, would ask whether the system can find improvements that are *efficient*, not just stronger.
