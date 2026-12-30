# Task 8: persistent self-improvement — implementation, correctness, lifetime pilot, overnight experiment

Branch `impl/persistent-psv`, 2026-12-30. The run started at 01:27 PST and ended at about 02:55 (about 1.5 h of the 6 h allowance).

Budget used:
- GPU: 4,138 s of 14,400 s (1.15 of 4 GPU-hours).
- CPU: 102 s of 3,600 s.
- The Mac M5 was on AC power for every monitor sample, and free memory never fell below 49 %.

The experiment finished well inside the budget, so it stopped early. No budget was extended.

Flood fill was used **only as an integration environment**:
- no generator training;
- no verifier training;
- no change to the trust-region cap, which stayed at 0.1;
- no ARC data accessed;
- recursion was not activated.

## 0. Summary

1. **The infrastructure works as specified** (26 of 26 tests pass). It covers:
   - persistent accumulation, exactly rebuilt in float64;
   - hash-guarded versions;
   - exact rollback;
   - gradients and proposals computed at the **current** weights;
   - a trust region measured against current norms;
   - anytime-valid paired acceptance;
   - fresh-data isolation, with no evidence reused across changed candidates;
   - checkpoint recovery.

   Across 6 overnight lifetimes (3 seeds × {blocked, interleaved}, 800 experiences each), every certified commit was rebuilt and restored by hash. No evidence-registry violation was raised.
2. **PSV certified commits.** There were 8 windows and 8 acceptances over the 6 lifetimes (1, 1, 2, 1, 1, 2 per lifetime):
   - Each window closed within 18–39 experiences, using 103–234 decision units and 204–456 units each of retention and anchor.
   - All probations that ran to completion passed. The realised loop gain divided by the window estimate was ρ = 0.87–1.16, so no winner's curse is visible.
   - There were 0 futility rejections, 0 deferrals and 0 rollbacks.
   - Lifetime α spent was 0.030 (4 lifetimes) or 0.038 (2 lifetimes), out of 0.05.
3. **Successive modifications plateaued after at most two commits**, all by experience 86 of 800. After that, no further candidate was ever proposed. The cause is in the proposal side, not the verifier (§6):
   - The frozen generator's task-local edits pass their gate on **100 %** of experiences when proposed at S0.
   - They pass on **75 %** at a head with drift 0.025, **0.5 %** at drift 0.05 and **0 %** at drift 0.075.
   - The ungated persistent generator (GENU) edited once, at t = 0 (drift 0.1), and never again.
   - Successive committed entries are nearly parallel (cosine 0.993).

   The generator behaves mostly as a proposer of one direction that does not depend on how much of that direction the current weights already hold. Once that direction is committed, further proposals overshoot.
4. **Persistence did not outperform episodic resetting or fixed C1 under the tested conditions.** Prequential results (each experience measured before learning), means over 6 lifetimes with seed-clustered 95 % bootstrap CIs:
   - **PSV − EPI:** correct −0.018 [−0.028, −0.004]; loops +0.54 [+0.33, +0.65]; retention +0.039 [+0.016, +0.055].
   - **PSV − C1:** correct −0.026 [−0.035, −0.013]; loops +0.59 [+0.38, +0.72]; retention −0.005 [−0.016, +0.008].
   - **PSV − S0:** correct +0.070 [+0.061, +0.086]; loops −1.09 [−1.30, −0.97]; retention +0.039.

   The certified head **alone**, with no per-task adaptation, is better than S0 on the fresh evaluation set:

   | | correct | loops | depth T_dep |
   |---|---|---|---|
   | head alone | 0.951 | 5.79 | 6 |
   | S0 | 0.899 | 6.91 | 8 |

   It is still worse than fixed C1 (0.991, 5.06 loops, T_dep 4).
5. **Ungated persistent conventional gradient adaptation (CONV) failed badly**:
   - Retention fell from 0.935 to 0.591 (to 0.16 at its worst in the blocked order).
   - Drift reached 0.85.
   - Prequential correctness was 0.850, below S0's 0.893.

   PSV's gates are what prevent this failure mode. No PSV-certified state lost retention.
6. **Compute.** Per-task adaptation (T1: generator plus support pass) dominates every generator arm at about 75.6 GFLOPs per experience. That is about 13 times the inference cost of the experience's 16 queries.
   - PSV kept paying it on every experience even after the gate stopped passing.
   - PSV verification cost 4.37 TFLOPs per lifetime. The head-alone saving of 1.12 loops per query repays that after about 62,000 queries, against 12,800 queries per lifetime. It is **not repaid within a lifetime**.
   - Fixed C1 costs 4.13 TFLOPs per lifetime in total, against 69.5 TFLOPs for PSV.
7. **The ARC-AGI-1 plan (§9) must DEFER certification under the current v2 protocol.** Each `rsi` lifetime supplies 20 retention and 20 anchor units, against a minimum of 173 per stream at α₁. The plan also carries forward three lessons from this run:
   - proposals must be conditioned on the current head;
   - task-local adaptation must be skipped when it stops passing its gate;
   - a base ARC reasoner is a blocking prerequisite.

## 1. Stage 1: implementation (`srsi_persist/`, `scripts/task8.py`)

| component | file | what it does |
|---|---|---|
| PSV | `psv.py` | Paired betting e-processes (predictable λ, clipped; Ville). Intersection–union test over {net compute, correctness, retention, anchor}. Bonferroni over the window's candidates. Anytime futility test. Lifetime α_i = 0.05·6/(π²i²), spent when a window opens. Probation harm monitor. `Selection` labelled "UNVERIFIED task-local selection (semi-safe heuristic)". |
| versioning | `versioning.py` | States: committed / provisional / rejected (with reason) / rolled_back. W_v = W0 + Σ BA over the chain, rebuilt in float64 and cast once. SHA-256 hash checked on every materialisation. `session(vid)` asserts the hash before and after. Atomic index file. Commit is refused unless the decision names this candidate and the current head as incumbent. Stale provisionals are rejected with reason `incumbent_changed`. Drift cap D_max = 0.3. |
| evidence | `evidence.py` | Append-only provenance (window, incumbent, candidates, mechanism, stream, unit, step). Raises if a unit is reused (globally), a construction unit is used, a unit predates the freeze, or the incumbent, candidates or mechanism differ. Evidence is therefore never pooled across changed candidates or versions. |
| trust region | `trust.py` | Per-group (attn, mlp) cap: D ← s·D·min(1, τ_g‖W_current‖/‖D‖). τ ∈ [0.01, 0.1]. Shrinks on rollback, futility or deferral; grows when probation ρ > 0.75. |
| compute ledger | `compute.py` | Inference / adaptation / verification / learning / consolidation / rollback FLOPs; net improvement. |
| protected core | `core.py` | Frozen constants (α 0.05; margins 0.02; τ cap 0.1; D_max 0.3; fresh data only; recursion off). `validate()` refuses any loosening. `MechanismRegistry.propose` raises `RecursionNotActivated` (interface present, inactive). |
| flood adapter | `flood.py` | Outcomes under the deployment exit policy. The generator is refreshed to current norms. **Proposals are computed from support features at the live weights**, so modifications are relative to the current model, not S0. Consolidation; conventional edit. |
| ARC allocation | `arc_plan.py` | Rules only, reads no data (§9). |

**Deployment metric.** The stability exit: stop at the first loop t ≥ 2 whose prediction equals the previous loop's, else loop 8. Cost is the number of loops; correctness is measured at the exit loop. Wrong-loop area W is a diagnostic only.

**PSV loop** (arm PSV):
1. Deploy = committed head + an UNVERIFIED task-local edit (T1: the 7SF generator's 6 candidates plus no-update, chosen on 4 measured check instances).
2. Edits T1 accepts are buffered. They are all relative to the same head.
3. When 16 are buffered, they are consolidated: mean dense edit → rank 8 → trust-region scale s ∈ {1.0, 0.5}. This gives 2 provisional versions.
4. A window opens:
   - incumbent and candidates frozen;
   - α_i drawn from the lifetime budget;
   - construction experiences barred from use as evidence.
5. Each subsequent experience adds V = 6 fresh decision units, R = 12 fresh retention units and A = 12 fresh anchor units. These are independent single instances, never the incoming experience's own queries. Incoming queries are used only for prequential measurement.
6. Window outcome:
   - accept → commit + 60-experience probation (an anytime harm test against the parent; rollback on evidence of harm);
   - futile → reject;
   - n_max reached → reject (deferred).

## 2. Stage 2: correctness (`tests/test_persist.py`, 13 new tests + 13 from 7S/7SF; all 26 pass)

| test | checks |
|---|---|
| accumulation_exact | Chained commits equal W0 + ΣBA rebuilt in float64; hash stable. |
| rollback_exact_and_reload | Rollback restores the parent's weights bit-exactly; save/load round-trip. |
| states_and_commit_rules | Commit needs a matching decision; stale provisionals → `incumbent_changed`; drift cap → rejected; tampered weights detected. |
| gradients_at_current_weights | Support gradients after a commit equal an independent autograd at the committed weights and differ from S0's. |
| trust_region_scaling | Cap uses current norms; preserves direction; never inflates small edits. |
| betting_type1_and_power | Under the null, rejection rate ≤ α + 0.02 (Monte Carlo); power under a clear effect. |
| window_accepts_and_iut | Accepts a clear improvement; never accepts a candidate that harms retention (IUT). |
| lifetime_alpha | Σα_i ≤ 0.05. |
| fresh_data_isolation | Unit reuse, construction units, pre-freeze units and a changed incumbent or candidate all raise. |
| protected_core | Loosening refused; recursion raises. |
| arc_allocation | Sealed split refused; eval and heldout excluded; prefix split disjoint. |
| t1_label | Task-local selection is labelled UNVERIFIED. |
| checkpoint_recovery | Interrupting at step 4 and resuming reproduces the uninterrupted lifetime exactly. |

## 3. Stage 3: lifetime pilot (L = 100, interleaved, seed 0; 103 GPU-s)

**Integration found and fixed one defect.** MPS cannot convert directly to float64; the fix is `.cpu().double()`. The failed attempt cost 0.66 GPU-s.

**Pilot outcome:**
- One window opened at t = 15. After 504 decision units, net compute, correctness and retention had passed.
- The **anchor component** was the bottleneck: mean +0.015 against the 0.02 margin, log-wealth 1.7 against the threshold of 4.2.
- **Pre-specified allocation change before the overnight runs:** R and A raised from 4 to 12, n_max from 600 to 900.

This changes only how many fresh units each experience contributes. Margins, α and the test are unchanged, so the guarantee is unchanged. It is disclosed because it was decided after seeing pilot data. The pilot is excluded from all overnight aggregates.

**The pilot already showed the overnight pattern:** CONV degraded retention (0.914 → 0.789), GENU edited once, and C1 was best.

## 4. Stage 4: overnight design

**Lifetimes:**
- 3 seeds × {interleaved, blocked}, L = 800 experiences, families R / SH / RM / DN.
- Blocked = 200-experience family blocks. Both orders of a seed contain **the same experience multiset**.
- Each experience has 16 support and 16 query instances, from fresh procedural streams at new offsets (600,000+).
- Fixed report sets: a fresh evaluation set (24 episodes × 8 queries) and a 128-instance base-distribution retention suite.
- PSV decision, retention and anchor units come from separate key spaces.
- All arms see identical experiences.

**Arms:**

| arm | persistent state | per-experience adaptation | learns |
|---|---|---|---|
| S0 | S0 | none | no |
| C1 | S0 + C1 | none | no |
| EPI | S0 (reset) | T1 at S0 | no |
| CONV | live weights | dense Adam, lr 1e-3, K = 4, τ 0.1 at current weights | adds every edit, ungated |
| GENU (diagnostic ablation) | live weights | T1 at live weights | adds every T1 edit, ungated |
| PSV | committed head | T1 at head (UNVERIFIED) | provisional → PSV → commit / reject, probation, rollback |

**Statistics.** Lifetimes of the same seed share experiences, so differences are bootstrapped with **seed as the cluster** (3 clusters, order within cluster). With 3 clusters the CIs are coarse.

**Checkpoints and monitoring:** a checkpoint pickle every 100 experiences, a power/memory/elapsed record in `monitor.jsonl`, and automatic budget guards.

## 5. Results

### 5.1 Per-arm summary (means over 6 lifetimes)

"Eval" measures the persistent state alone on the fixed fresh set.

| arm | prequential correct | prequential loops | T_dep (preq.) | eval correct | eval loops | retention final | drift | total TFLOPs / lifetime |
|---|---|---|---|---|---|---|---|---|
| S0 | 0.893 | 6.80 | 8 | 0.899 | 6.91 | 0.935 | 0 | 5.5 |
| C1 | **0.990** | 5.12 | **4** | **0.991** | 5.06 | **0.979** | 0.099 | **4.1** |
| EPI | 0.982 | 5.17 | 5 | 0.899 (= S0) | 6.91 | 0.935 (= S0) | 0 | 64.7 |
| CONV | 0.850 | **4.65** | never | 0.806 | 4.53 | 0.591 | 0.845 | 202.8 |
| GENU | 0.971 | 5.22 | 5 | 0.974 | 5.32 | 0.958 | 0.100 | 64.7 |
| PSV | 0.963 | 5.71 | 5 | 0.951 | 5.79 | 0.974 | 0.058 | 69.5 |

Notes on the table:
- T_dep is the first loop at which mean accuracy-by-loop reaches α₀ = 0.895.
- CONV's low loop count comes with lower correctness and is not an efficiency gain at matched correctness.

### 5.2 Learning curves (`runs8/fig_learning_correct.png`)

Prequential correct at exit, rolling 50, means over 3 seeds per order.

- **PSV at the start:** it matches EPI until the first commit, because the head is S0 plus the same T1.
- **PSV after commits:** it settles at about 0.965–0.975, between S0 and EPI.
- **PSV dip near experience 50–100:** consistent with seed 2's period at a 0.025-drift head. T1 still fired there (75 %) but lost 0.10 correctness against the head (§6).
- **Blocked order:** family blocks (for example experiences 200–600) move every arm. The head-only PSV state tracks S0's family dependence more than EPI or C1 do.
- **CONV** is below S0 throughout.

### 5.3 Inference compute, depth and latency (`runs8/fig_inference_loops.png`, `runs8/latency.json`)

**Loops per query:** S0 6.8; PSV about 5.7–5.9 after its commit; EPI, GENU and C1 about 5.1–5.3; CONV 4.4–4.9, at lower correctness.

**Depth and latency at matched correctness**, using T_dep at α₀. Latency is per query on the M5, MPS at batch size 1:

| arm | T_dep | ms at T_dep |
|---|---|---|
| S0 | 8 | 2.81 |
| C1 | 4 | 1.76 |
| EPI / GENU / PSV | 5 | 2.03 |

On CPU at batch size 1, a loop costs about 0.33 ms, close to linear in T. On MPS at batch size 1, the T = 1 figure (1.57 ms) is a warm-up artefact.

**Adaptation latency.** The T1 adaptation adds about **175 ms per experience**: EPI's 150 s against S0's 10.5 s of wall time over 800 experiences. That is about 11 ms per query amortised over 16 queries, against the 0.5–1 ms of inference saved. Matched-correctness depth gains are therefore real for **persistent** states (C1, the PSV head, GENU's state). For the episodic arm they are cancelled by adaptation cost at this query volume.

### 5.4 Retention over time (`runs8/fig_retention.png`)

The retention suite is 128 fixed base-distribution instances, measured on the persistent state. S0 and EPI coincide (EPI's persistent state is S0), so S0's line is hidden under EPI's dashed line.

| arm | retention trajectory |
|---|---|
| PSV | 0.935 → 0.974, reached by its first commit, then flat |
| GENU | 0.958 |
| C1 | 0.979 |
| CONV | 0.935 → 0.16–0.67 |

CONV is not monotonic in the blocked order: it partly recovers when a family block returns.

### 5.5 Parameter drift (`runs8/fig_drift.png`)

Drift is the mean relative Frobenius distance from S0 over the 8 matrices.

| arm | drift |
|---|---|
| CONV | grows about as √t, to 0.85 |
| GENU | 0.100 after its single edit |
| PSV | 0.05 (4 lifetimes) or 0.075 (2) |
| C1 | 0.099 |

PSV's trust region started at τ = 0.05 and grew to 0.075 after the first passed probation, but no later candidate came to use it.

### 5.6 Cumulative compute (`runs8/fig_compute.png`)

Per lifetime, in TFLOPs:

| arm | inference | adaptation | verification | total |
|---|---|---|---|---|
| S0 | 5.48 | — | — | 5.48 |
| C1 | 4.13 | — | — | 4.13 |
| EPI | 4.17 | 60.5 | — | 64.7 |
| GENU | 4.21 | 60.5 | — | 64.7 |
| PSV | 4.61 | 60.5 | 4.37 | 69.5 |
| CONV | 3.75 | 199 | — | 202.8 |

**Net compute:**
- **Against S0:** PSV saves 0.87 TFLOPs of inference and spends 64.9 TFLOPs of overhead, so it is negative within the lifetime.
- **Verification break-even** for the certified head deployed alone, using the 1.12 loops/query eval gain: about 62,000 queries. Including the T1 adaptation actually spent, about 919,000 queries.
- **Horizon assumption:** the PSV net-compute null assumed a horizon of 10⁶ queries.

### 5.7 PSV modification counts

Totals over 6 lifetimes:

| proposed | provisional | windows | accepted (committed) | rejected: incumbent_changed | rejected: futility | rejected: deferred | rejected: constraint | rolled back |
|---|---|---|---|---|---|---|---|---|
| 16 | 16 | 8 | 8 | 8 | 0 | 0 | 0 | 0 |

T1 unverified task-local edits applied per lifetime: 38–77, almost all before experience 100.

**Window details:**

| lifetime | window | incumbent | α | closed at t | decision n | retention / anchor n | accepted candidate (scale) | means: Δloops / Δcorrect / Δretention / Δanchor | probation ρ |
|---|---|---|---|---|---|---|---|---|---|
| int s0 | w1 | S0 | 0.0304 | 34 | 111 | 216 / 216 | 1.0 (drift 0.05) | +1.03 / +0.072 / +0.051 / +0.037 | 0.90 |
| int s1 | w1 | S0 | 0.0304 | 35 | 120 | 240 / 229 | 1.0 | +0.87 / +0.125 / +0.033 / +0.031 | 1.11 |
| int s2 | w1 | S0 | 0.0304 | 43 | 168 | 336 / 331 | 0.5 (drift 0.025) | +0.38 / +0.060 / +0.024 / +0.018 | cut short † |
| int s2 | w2 | w1 head | 0.0076 | 86 | 126 | 252 / 240 | 1.0 (drift 0.075) | +0.72 / +0.063 / +0.024 / +0.050 | 1.12 |
| blk s0 | w1 | S0 | 0.0304 | 54 | 234 | 456 / 456 | 1.0 | +1.00 / +0.060 / +0.050 / +0.044 | 0.87 |
| blk s1 | w1 | S0 | 0.0304 | 34 | 114 | 228 / 226 | 1.0 | +0.84 / +0.123 / +0.035 / +0.031 | 1.16 |
| blk s2 | w1 | S0 | 0.0304 | 43 | 168 | 336 / 331 | 0.5 | +0.39 / +0.060 / +0.018 / +0.018 | cut short † |
| blk s2 | w2 | w1 head | 0.0076 | 81 | 103 | 204 / 204 | 1.0 | +0.76 / +0.078 / +0.034 / +0.059 | 1.06 |

Reading the table:
- **Why fewer than 173 decision units sufficed:** observed differences were well above the margins. The 173-unit figure is the minimum at zero observed difference.
- **Why seed 2 accepted the 0.5-scale candidate:** in w1 it was the first to pass all four components. The 1.0-scale candidate's correctness e-value was still below threshold (mean +0.042).

† **Disclosure.** In seed 2, w2 committed on top of w1's version at t = 81 or 86, during w1's probation (which started at t = 43). The implementation then ends the parent's probation without a verdict: about 40 of 60 experiences had been observed with no harm detected.
- w1's version stayed covered by w2's anchor component (absolute, against S0) and by w2's probation (w2 against w1).
- It never received its own completed probation. A future revision should finish the parent's probation, or block new windows during probation.
- Probation measurements reuse the same per-experience fresh units as any concurrent window. Probation is a harm monitor, not part of the acceptance registry.

## 6. Diagnosis: why successive modifications plateaued (existing measurements only)

**1. The proposal stream stopped, not the verifier.** There were no futility rejections, no deferrals and no rejected windows. Every window that opened was accepted. After the last commit, the 16-edit buffer never refilled.

**2. Task-local gate pass rate against the drift of the weights the generator proposes at.** Pass rate is the fraction of experiences whose best generator candidate cuts W by ≥ 0.25 on 4 check instances without losing exact-at-8 (`runs8/fig_generator_function.png`, `analysis.json:diagnostics`):

| head drift | 0 (S0) | 0.025 | 0.05 | 0.075 | 0.10 (GENU live weights) |
|---|---|---|---|---|---|
| T1 pass rate | 1.00 (n = 249) | 0.75 (n = 81) | 0.005 (n = 3,039) | 0.00 (n = 1,431) | 0.00 after its first edit |

EPI, which always proposes at S0, passed on 100 % of experiences for all 800 experiences. The proposal mechanism is therefore functional at S0 and stops being useful within about 0.05 relative drift.

**3. When T1 does fire at a drifted head, it hurts correctness.** On the incoming queries during w2 (head drift 0.025, 39 experiences), head + T1 against head alone gave −0.52 loops and **−0.10 correct**. At S0 (153 experiences) it gave −1.55 loops and +0.07 correct.

**4. Committed edits re-use one direction.**
- Each w2 entry has cosine **0.993** with its parent's (w1) entry.
- Every committed version has cosine about 0.49 with C1.
- GENU's single edit, built from experience 0 alone, generalises to the whole evaluation set (0.974 correct, 5.32 loops). That fits a largely task-independent edit.

This is consistent with the 7S finding that C1 alone beats per-task candidate selection.

**Interpretation, as a hypothesis consistent with points 1–4.** The frozen generator was trained only at S0. Its proposals amount to "move along direction u by about τ", whatever the current weights already hold along u. Once a commit absorbs u, further steps overshoot: faster but less correct, or failing the no-c8-loss rule. So the gate rejects them and nothing reaches PSV.

This is a property of the frozen generator's training distribution, not of persistence, versioning or PSV. Persistence plateaus here because the proposer was trained only at S0. Whether a proposer trained over drifted weights would keep improving is **not demonstrated under the tested conditions**. It would need generator retraining, which was not approved, so it was not attempted.

**Why PSV still trails C1 and EPI on prequential correctness.** PSV's certified states are conservative, low-rank (rank 8), trust-capped means of the generator's edits: drift 0.05–0.075 against C1's 0.099. After the plateau PSV deploys the head almost alone, while EPI applies a full τ = 0.1 per-task edit to every experience. GENU, an ungated single 0.1 edit, beats the PSV head on correctness (0.974 vs 0.951) but loses on retention (0.958 vs 0.974). This difference was not certified.

## 7. Answers to the Stage 3/4 questions

| question | answer under the tested conditions |
|---|---|
| Do provisional improvements accumulate? | **Provisional versions:** they survived across 18–39 experiences, accumulated evidence, and resolved to commit or reject. None was described as verified while provisional. **Committed versions:** they accumulated twice in 2 of 6 lifetimes (S0 → 0.025 → 0.075). After that there was nothing to accumulate (§6). |
| Can PSV certify commits? | Yes: 8 of 8 windows, within 103–234 decision units. Lifetime FWER is controlled at 0.05 by construction; spent 0.030–0.038. |
| Does the generator remain functional as weights drift? | **No.** Gate pass rate falls from 1.00 at S0 to 0.75 at drift 0.025 and to ≤ 0.005 at drift ≥ 0.05. When it fires at a drifted head, it loses 0.10 correctness. |
| Does rollback work? | **Mechanically yes:** tested bit-exact and hash-verified, including the checkpoint resume test. **In the lifetimes:** not exercised. No probation detected harm, so there were 0 rollbacks and 0 false rollbacks. A live rollback was not demonstrated. |
| Successive modifications improving or plateauing? | Plateau after at most 2 commits, all by experience 86. The second commits added +0.72–0.76 loops over their parent, with ρ ≈ 1.1. |
| Persistence vs episodic resetting | PSV − EPI: correct −0.018, loops +0.54, retention +0.039. Persistence was cheaper only if T1 were turned off. That is a counterfactual, not run. |
| Persistence vs fixed C1 | PSV is worse on correctness (−0.026) and loops (+0.59), similar on retention, and 17 times more expensive. C1 remains the strongest arm. |
| Persistent conventional gradient adaptation | Ungated: catastrophic forgetting (retention −0.34) and drift 0.85. This is the failure PSV's gates are designed to prevent. |
| Blocked vs interleaved order | PSV commit counts and timing were nearly identical across orders (windows open at t = 15 in both). Blocked order produced larger family-block swings for every arm and worse CONV forgetting (worst retention 0.16 against 0.48). |

## 8. Guarantees and heuristics, and deviations

**Mathematical guarantees.** These rest on fresh, i.i.d. decision units conditional on the frozen window:
- Each accepted window controls, at its α_i, the probability that the accepted candidate violates any of: net compute ≤ δ_C, correctness non-inferiority at 0.02, retention non-inferiority at 0.02, anchor non-inferiority at 0.02 against S0.
- Σα_i ≤ 0.05 over the lifetime.

**Heuristics, not guarantees:**
- T1 task-local selection (labelled UNVERIFIED);
- consolidation into candidates;
- trust-region updates;
- probation (an anytime harm test, but it shares units with any concurrent window);
- the ρ statistic.

**Deviations and disclosures:**
1. The pilot-driven allocation change (R, A from 4 to 12; n_max from 600 to 900).
2. The seed-2 parent probation was cut short (§5.7).
3. GENU was added as a diagnostic ablation arm, beyond the 5 arms the user listed.
4. The evaluation and retention suites are fixed sets, re-measured every 50 experiences. They are reporting only and are never used for any decision.
5. 6 lifetimes means 3 independent seeds. Orders share the experience multiset. CIs are clustered by seed and coarse.
6. "Compute" is analytic FLOPs from the measured loop counts and pass counts. Wall time includes the measurement of all 8 loops, needed to evaluate the exit policy and acc-by-loop.

## 9. ARC-AGI-1 integration plan (no ARC data accessed tonight)

**Protocol facts** (from `srsi_data/selection_v2.py`):
- The `rsi` split has 8 ARC-AGI-1 generators and 10 lifetimes.
- Each lifetime has 40 `lifetime_prefix` episodes (targets), 25 `adapt` episodes per generator (target after each prediction), 10 `update_val` per generator (correctness only) and 15 `eval` per generator (no feedback).
- `final_transfer` (ARC-AGI-2) is sealed.

**9.1 Unit allocation** (`srsi_persist/arc_plan.py`, enforced and tested):
- Unit = one episode uid, with its queries aggregated into one bounded outcome. Cells and queries are never units.
- Decision units: `update_val` uids (80 per lifetime) plus `adapt` uids used prequentially (200 per lifetime). The paired incumbent and candidate predictions go in one submission as named variants, before the target is revealed. An adapt uid is eligible only for windows frozen before it arrived, and never if it helped construct the candidate.
- Retention and anchor: a deterministic hash split of the 40 prefix uids, about 20 each.
- Never used: `eval`, `heldout_instances`, `final_transfer`.

**9.2 Feasibility.** The minimum per stream at zero observed difference is 173 at α₁ = 0.0304 and 242 at α₂ = 0.0076.
- **Decision stream** (≤ 280 per lifetime): feasible for about one window.
- **Retention and anchor** (about 20 each): **infeasible**. `feasibility()` returns **DEFER certification**.
- **Consequence:** PSV commits cannot be certified within a single v2 `rsi` lifetime without weakening the guarantee. It will not be weakened.

Options, each a decision for the user:
- (a) Run one persistent learner across the 10 `rsi` lifetimes in sequence. That gives about 200 retention and 200 anchor units in total: enough for about one window at α₁ and none after it.
- (b) Draw retention and anchor units from fresh instances of the *trainable* `base` / `metatrain` generators at new seeds outside the frozen split. This is new familiar-distribution data, not fabricated observations, but it is a dataset decision.
- (c) Accept that certification is deferred, and report provisional states as unverified.

Margins and α are fixed by the protected core and are not an option.

**9.3 Blocking prerequisite** (unchanged from `TASK8_DESIGN.md` §10). There is no base ARC reasoner with non-trivial accuracy on v2 `base` / `metatrain`. The flood-fill backbone cannot be used. Exact correctness on ARC is likely near 0 for any current model, so net-compute and correctness components would have no signal.

**9.4 Lessons carried over from these results:**
1. **The proposer must be conditioned on the current head.**
   - A frozen generator trained at S0 stops producing useful proposals at 0.05 relative drift.
   - Before ARC lifetimes, the generator must be trained at a distribution of drifted, committed-like weights (for example along trajectories of its own consolidated edits), on `base` / `metatrain` only. A held-out drift diagnostic, the T1 pass rate against head drift, must stay above a preregistered floor.
   - This is generator training, which needs approval. It is not recursion: the generator does not modify itself.
2. **Gate T1 deployment by its recent pass rate.** On flood fill, T1 cost 13 times the queries' inference and was wasted after the plateau. Skip it when the rolling pass rate is below a floor.
3. **Expect few commits.** With about 280 decision units per lifetime and Bonferroni across candidates, propose at most 2 candidates per window and consolidate more experiences per candidate.
4. **Finish the parent's probation before opening a window on top of it** (the fix for §5.7).
5. **Fixed controls.** Run C1-like fixed edits and EPI as fixed controls in every ARC lifetime. Run CONV only with PSV gating, since ungated it forgets.
6. **Order.** Keep blocked and interleaved orders (v2 provides both with identical episodes) and the out-of-process evaluator.
7. **Recursion stays off** (L0 only) until L0 shows more than two certified commits.

**9.5 Not done tonight:** no ARC training, no ARC data access, no sealed ARC-AGI-2 access, no recursion.

## 10. Budget

| resource | cap | used |
|---|---|---|
| elapsed | 6 h | about 1.5 h (stopped when finished) |
| GPU (MPS wall, ledger) | 14,400 s | 4,138 s (pilot 103.5; 6 lifetimes 4,032; latency 1.6; failed pilot 0.7) |
| CPU (ledger) | 3,600 s | 102 s (tests 91.7; analysis 10.7) |
| power | AC required | AC for all samples |
| memory | monitored | minimum 49 % free |

## 11. Files

- `srsi_persist/` (implementation)
- `tests/test_persist.py`
- `scripts/task8.py` (stages: tests, lifetime, latency)
- `scripts/task8_analyze.py`
- `runs8/lifetimes/{order}_s{seed}_L800/`: `result.json`, `monitor.jsonl`, `psv_store/` (index, evidence log, entries). Checkpoint pickles are not committed.
- `runs8/analysis.json` (per-lifetime metrics, seed-clustered comparisons, diagnostics including T1 pass rate against drift, T1 gain over head, depth and latency, break-even, alignment)
- `runs8/latency.json`
- `runs8/fig_learning_correct.png`, `fig_inference_loops.png`, `fig_retention.png`, `fig_drift.png`, `fig_eval_correct.png`, `fig_compute.png`, `fig_generator_function.png`
- `runs8/overnight.log`
- `runs8/{gpu,cpu}_ledger.json`
- `runs8/power_log.jsonl`
