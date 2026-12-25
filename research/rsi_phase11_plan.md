# Phase 11 pre-registration: experience-dependent regulation of recursive representation updates (2026-12-25)

**Status.** PRE-REGISTERED. Committed and pushed before any Phase 11 experimental result is computed.
- Only two things were computed before this commit: the evaluation-only audit reproduction requested by the user (section 0) and scratch-data code tests.
- Edits after this commit are dated addenda. Implementation deviations go to `research/rsi_phase11_log.md` before the affected output exists.
- **Phase 10's registered verdict stands unchanged.** Nothing here re-adjudicates it. Every Phase 10-derived contrast is a hypothesis tested on fresh worlds.

**Approval (user, 2026-12-25), summarised:**
- **Approved now:** every evaluation-only experiment; the 15 core D = 4 trainings; changing-subspace training with matched controls; the native readout as the primary level for learned-versus-fixed comparisons, with every other readout retained.
- **Required additions:**
  1. a count-only learned control;
  2. natural update behaviour;
  3. causal interventions on the experience signal;
  4. stationary, gradual, abrupt and recurring environments, unannounced;
  5. fair conventional competitors;
  6. ε and η separated;
  7. recovery curves and the cost of unnecessary updating.
- **One pre-registered primary changing-environment comparison.** Simultaneous inference or independent confirmation for secondary findings.
- **Conditional:** D = 8 replication if the primary succeeds; D = 16 deferred.
- **Limits:** at most 100 CPU-hours in total; at most 3 concurrent trainings; laptop only; no redesign beyond the approved controls; no pausing between authorised stages.

## 0. Audit reproduction (done before this plan; evaluation only; `results/rsi/p11/audit.txt`)

| Readout, same GP, e(1–10), Phase 10 test worlds | Trained Q7 | Untrained Q7 |
|---|---|---|
| native | 0.337 | 0.474 |
| shared square-root (s = ½, ε = 1/64) | 0.331 | 0.373 |
| shared linear (s = 1, ε = 1/64) | 0.335 | 0.337 |
| Phase 10 tuned (registered) | 0.331 | 0.337 |

- A1 − A5:IIT improvements: 0.0223 / 0.0252 / 0.0236.
- Phase 10's random-backbone control kept the pretrained `Lj`. Fully randomised, it is equivalent to A2.

**Checkpoint fact, from the user's independent inspection; to be re-measured in section 5.3.** The learned rate η = sigmoid(logit(1/(N+1)) + q_net(ctx)) increases with the fresh-path responsibility r. At task 48, moving r from 0 to 1 changes η by:
- seed 0: 0.068 → 0.194;
- seed 1: 0.063 → 0.094;
- seed 2: 0.059 → 0.076.

The rate network's context is [nfeat(N + 1), r, nfeat(N), 1], where nfeat(n) = (1/(n + 1), log1p(n)/3) and N is the task count.

## 1. Primary question and primary comparison

**Question.** Does conditioning representation updates on actual lifetime experience outperform both a learned count-only schedule and strong conventional adaptive estimators?

**Primary environment.** The changing-environment evaluation of section 3: gradual, abrupt and recurring subspace changes, pooled with equal weight, unannounced, with stable periods of varying length.

**Primary metric.** e(1–10) of the downstream GP with each model's **native** readout, averaged over:
- the 18 probe positions;
- the 4 held-out probe classes;
- the 3 changing environments.

**Primary contrasts** (each seed separately):

| | Contrast |
|---|---|
| **P1** | Q7-drift (experience-dependent η) − Count-drift (learned count-only η) |
| **P2** | Q7-drift − C\*, the best conventional competitor (section 4) under its native readout, **chosen on development worlds before the test** |

**Success** requires P1 superior **and** P2 superior on all three seeds. "Superior" means a point estimate ≤ −0.02 with the 95% cluster-bootstrap interval below 0.
- This is an intersection–union test, so no multiplicity correction is needed for the primary.
- Categories as in Phase 10: superior, inferior, practically equivalent (interval inside ±0.02), inconclusive.

**Everything else is secondary** (section 7). No success is declared from a secondary setting.

## 2. Models and trainings

### Training recipe and variants

**Recipe:** the Phase 7 recipe (`p7_train.py`): 5,000 steps, lr 0.003, 12 streams × 480 examples per step, seeds 0–2, the same backbone.

| Variant | Definition |
|---|---|
| **full** | Phase 7 Q7: learned rate network with context incl. r; learned ε |
| **count** | identical architecture and parameters, but the rate network's r input is replaced by 0 (it still receives nfeat(N + 1), nfeat(N) and the constant); learned ε |
| **rate** | η = 1/(N + 1) exactly (no rate network); learned ε |
| **eps=v** | log ε frozen at log v; learned rate network |
| **frozenpred** | every parameter except the rate network and log ε frozen at Phase 7's initialisation; only those two trained |

**Training streams:**
- **stationary:** `p7_tasks.batch_world7`, as Phase 7.
- **drift:** `p11_tasks.batch_drift`, which is `batch_world7` with a per-stream world schedule. The type is drawn uniformly from {stationary, gradual, abrupt, recurring}:
  - **gradual:** U_t = exp(t θ A) U₀, with A a random skew-symmetric generator (unit Frobenius norm / √2) and θ ~ U(1°, 4°) per task;
  - **abrupt:** at each task after the 4th, with hazard h ∈ {1/30, 1/15, 1/8} per stream, a fresh U of the same rank;
  - **recurring:** the same change process, alternating between two worlds.

  World changes are never marked. Everything else (families, kinds, tail, marks, weights) is unchanged.

### Trainings, in priority order

The budget rule is in section 9.

| Priority | Trainings | Count |
|---|---|---|
| 1 | Q7-drift (full on drift), Count-drift (count on drift) × 3 | 6 |
| 2 | Rate-drift (rate on drift) × 3 | 3 |
| 3 | *(conditional, section 8)* D = 8: Q7-drift-D8, Count-drift-D8 × 3 | 6 |
| 4 | core stationary: T-ε-dev (eps = 0.1), T-frozen-pred, T-rate × 3 | 9 |
| 5 | Count-stat (count on stationary) × 3 | 3 |
| 6 | core stationary: T-ε-weak (eps = e²), T-ε-strong (eps = 0.03) × 3 | 6 |

Existing checkpoints are also used: Phase 7 Q7 (full on stationary) and its initialisations.

## 3. Changing-environment evaluation (`p11_tasks.drift_streams`)

**History.** 72 tasks of 5 examples. Families of 4 tasks of training kinds, with kind sequences drawn per schedule. No marks (use = 0).

**Environments:**

| Environment | World schedule |
|---|---|
| stationary | one world |
| gradual | rotation 3° per task in a random plane per stream |
| abrupt | stable periods drawn uniformly from 6–24 tasks; a fresh world at each change |
| recurring | the same change process; alternating between two worlds A and B |

Change positions are unpredictable: random per stream, independent of family boundaries.

**Probes.** At positions p = 4, 8, …, 72, a probe task of a held-out class (quad, bump, abs, sine-two) in the world in force at position p:
- 10 examples and 16 queries;
- the probe never enters the history;
- the geometry used is the state after task p − 1.

**Worlds and sizes:**
- Each class × environment has N = 300 streams (10 schedules × 30), seeded by `p10_worlds.seed10`.

| Tag | Role | N |
|---|---|---|
| `p11-drift-dev` | development | 150 |
| `p11-drift-test` | test | 300 |
| `p11-drift-tw` | conventional configurations; training-kind probes | 150 |
| `p11-drift-conf` | confirmation of secondary findings | 300 |

**Downstream.** The Phase 10 GP (`p6_refs.probe_err`, noise 0.1).

**Readouts:**

| Level | Readout |
|---|---|
| II(a), primary | native: each model's own Q at its own ε |
| III | shared square-root and shared linear, ε = 1/64 |
| I | tuned per arm on `p11-drift-dev`: the Phase 10 grid of 10 ε × 2 s |

**Network's own learner (level II(b)).** At probe positions 24, 48 and 72 only.

## 4. Conventional competitors (no meta-learning)

All are online and one-pass on the same history. The per-task operator is the Phase 10 B3: the GP posterior-mean input-gradient outer product taken through the current map, normalised per task.

| Competitor | Accumulation rate η_t | Parameters |
|---|---|---|
| **R-mean** | 1/(t + 1) (Phase 10 B3) | ε_h, s_h |
| **R-forget** | constant η (exponential forgetting) | η, ε_h, s_h |
| **R-sched** | max(1/(t + 1), η_min): an optimised deterministic schedule | η_min, ε_h, s_h |
| **R-adapt** | η_min + (η_max − η_min)·(1 − cos(G_t, Macc_{t−1})): a conventional experience-dependent rule driven by disagreement with the current geometry | η_min, η_max, ε_h |
| **R-evid** | η_min + (η_max − η_min)·sigmoid(κ(ℓ_I − ℓ_Q)): ℓ_I and ℓ_Q are the task's GP log evidence under the identity and the current metric, so the rule updates faster when the current geometry fits worse | η_min, η_max, κ, ε_h |
| **R-track** | R-forget followed by a rank-r̂ projection (top eigenvectors, r̂ by largest eigengap): an adaptive subspace tracker of PAST / GROUSE type with forgetting | η, ε_h |

**Equal tuning budget.** Each competitor's parameters are chosen from **30 configurations** (a fixed random draw from its grid, logged) on `p11-drift-tw`, by the native-readout primary metric. The network arms' training uses the drift training streams.

**C\*.** The competitor with the lowest native-readout primary metric on `p11-drift-dev`.

## 5. Measures

### 5.1 Primary and per environment

Section 1, and the same metric per environment, including stationary.

### 5.2 Recovery and the cost of updating

**Bins.** For abrupt and recurring environments, probes are binned by k, the tasks since the last change:
- "before": the next change is 1–4 tasks ahead;
- k = 0–3 ("immediately after");
- k = 4–7;
- k = 8–15;
- k ≥ 16.

**Cost of unnecessary updating.** The error in the stationary environment and in bin k ≥ 16, for Q7-drift against Count-drift and Rate-drift.

### 5.3 Natural update behaviour

η and r are recorded at every task close for:
- Q7-drift on every test environment;
- Phase 7 Q7 on stationary and drift environments.

Reported:
- the distribution of r and η per task count (5th, 50th and 95th percentiles);
- the realised η range at task 48;
- event-locked mean η and r in the 4 tasks after a change against the 4 before.

**Rule for "sensitivity exercised in practice":** the 5–95% range of η at task count 48 is at least half the checkpoint range measured from r = 0 to 1.

### 5.4 Causal interventions on Q7-drift (evaluation)

| Intervention | Definition |
|---|---|
| **intact** | no change |
| **r-mean** | r replaced by its development-estimated mean conditional on task count: E[r ∣ N] on `p11-drift-dev`, intact network, all environments pooled |
| **r-shuffle** | at each task close, r permuted among the streams of the batch (all at the same task count) |

### 5.5 ε and η separately

| Contribution | Contrast |
|---|---|
| experience dependence of η | intact − r-mean |
| the learned η schedule as a whole | intact − rate-transplant (Q7-drift with η = 1/(N + 1), other parameters kept) |
| the learned ε | intact − ε-transplant to (i) the development-optimal fixed value (from {0.03, 0.1, 0.3, 1, 3, e²}, on `p11-drift-dev`, native) and (ii) e² |

## 6. Stationary block (secondary)

Phase 10 primary cell, fresh worlds `p11-dev`, `p11-test` and `p11-conf`, all 4 readouts.

**Transplant cross** (existing checkpoints): prediction mechanism {T, I} × rate {learned, fixed} × history ε {e², 0.03, development-optimal per prediction setting (native), learned}.

**Trained controls:** T-ε-dev, T-frozen-pred, T-rate, Count-stat, T-ε-weak, T-ε-strong, against Phase 7 Q7.

| | Contrast | Level |
|---|---|---|
| **K1** | Q7 − T-ε-dev | II(a) |
| **K3** | Q7 − T-frozen-pred | I and II |
| **K4** | Q7 − Q7init | I |
| **K5** | native − tuned per arm | – |
| **K6** | Q7 − T-ε-dev and Q7 − Q7init | own learner |
| **K7** (new) | Q7 − Count-stat | II(a) |

## 7. Inference for secondary results

- **Secondary contrasts** are every contrast other than P1 and P2: per environment, recovery bins, interventions, the ε/η separation, K1–K7, the readout levels.
- They are reported with 95% cluster-bootstrap intervals **and** Bonferroni-adjusted intervals, at level 0.05/m with m the number of secondary contrasts in that table.
- **Confirmation.** A secondary contrast that is superior or inferior at the adjusted level on all three seeds is re-tested once on the confirmation worlds (`p11-drift-conf` or `p11-conf`, evaluation only). It is called **confirmed** only if it is in the same category there on all three seeds. Otherwise it is "exploratory, not confirmed".

## 8. Conditional stage: D = 8 replication

**Trigger.** The primary succeeds.

**Engineering.** D is made configurable (environment variable `RSI_D`; dependent constants such as the feature width derived from it). `test_p7`, `test_p8b`, `test_p9` and `test_p10` must pass unchanged at D = 4 before anything at D = 8 runs; if that cannot be done in about 2 hours, D = 8 is reported as not done.

**Runs.**
- Backbones are pretrained with the existing recipe.
- Q7-drift-D8 and Count-drift-D8 are trained × 3 seeds.
- The conventional competitors are recomputed.
- The primary comparison is repeated at D = 8 with r ∈ {1, 2, 3}.

D = 16 is deferred.

## 9. Budget (100 CPU-hours in total)

**Profiling.** 20 training steps are timed before the first training launch, and each evaluation block is timed on one class first.

**Planned costs** (about 2.5–3 CPU-h per training at D = 4, about 3.5 at D = 8):

| Block | CPU-h |
|---|---|
| priority 1–2 trainings | 23–27 |
| evaluations | about 10 |
| D = 8 (conditional) | about 23 |
| priority 4–6 trainings | 45–54 |

**If the projection exceeds the cap,** the lowest priorities are cut in reverse order (6, then 5, then 4) and the cut is reported. Matched changing-subspace comparisons and three-seed replication come first.

## 10. Predictions recorded now

| Prediction | Value |
|---|---|
| P1 superior on all seeds | probability about 0.2; most likely equivalent (\|Δ\| < 0.01) |
| P2 superior on all seeds | about 0.25 |
| Primary success (P1 and P2) | about 0.1 |
| Q7-drift − Rate-drift on abrupt and recurring | superior (the learned rate forgets; Rate-drift cannot) |
| Q7-drift − Rate-drift on stationary | equivalent |
| Interventions | intact − r-mean equivalent; r-shuffle equivalent or slightly worse |
| Natural behaviour | the r-sensitivity is exercised only weakly: realised η range at N = 48 under half the checkpoint range for seeds 1–2 |
| Conventional | R-forget or R-adapt is C\*. R-mean (no forgetting) is clearly worst in abrupt and recurring environments |
| Stationary block | K1 equivalent; K4 equivalent at level I and superior at level II(a), as in the audit; K7 equivalent |
