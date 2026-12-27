# Phase 12: learned geometry writer (LW). Pre-registration

Date: 2026-12-26. Approved by the user as "a learned geometry writer experiment within the remaining 14.5 CPU-hours, subject to the
following design". This is a separate experiment from the retrieval Stage 1, which was not approved. Stop after the results, without
further redesign.

- Code: `experiments/rsi/p12_lw.py` (writer, training, evaluation), `test_p12lw.py` (all pass), analysis `p12_lw_analyse.py`
  (committed before any split-b result is read).
- Results: `results/rsi/p12/lw/`.
- Earlier verdicts are unchanged. No RSI claim is made beyond what the primary measures.

## 0. The user's eight requirements and where each is met

| # | Requirement | Where |
|---|---|---|
| 1 | Small learned residual writer that can change the directions of geometry updates; inputs = 5 labelled examples, existing geometry, network gradients | §1.1 |
| 2 | Freeze Q7 predictor, rate network, recursion strength; isolate the writer; verify future-task gradients reach it | §1.2, §1.4, §4.4 |
| 3 | Train through future-task prediction error only; no true gradients, subspaces or environment identities | §1.3 |
| 4 | Original Q7-drift, untrained writer, reweight-only control; identical downstream readouts | §2 |
| 5 | wqp:0.5 stationary-versus-changing tradeoff as a secondary hypothesis | §5 |
| 6 | Correct the 90% decomposition reading; identity and random controls, fixed readouts, rank 1 and rank 2 separately | §6 |
| 7 | Primary ≥ 0.010 over the original network on all three seeds, paired CIs excluding 0; early adaptation and per-environment separately | §4 |
| 8 | Confirmation worlds locked until design and checkpoints are frozen; profile first; stop if the essential comparisons do not fit | §3, §7 |

## 1. Design

### 1.1 Writer (requirement 1)

**The network write being replaced.** The Q7-drift network writes G_task = unitF(Σ_i g_i g_iᵀ). Here g_i is the gradient of its
prediction with respect to the input at stored example i.

**`dir` (the experiment).** The learned writer replaces each g_i with a corrected vector:

g_i' = ĝ_i + Σ_b c_ib v_ib,   with ĝ_i = g_i / rms_i |g_i|

The 7 vectors v_ib are built from the writer's inputs, with M̂ = unitF(Macc):

- x_i;
- ĝ_i;
- M̂ x_i;
- M̂ ĝ_i;
- b = mean_j yc_j x_j (yc = standardised y);
- M̂ b;
- the mean of ĝ.

The coefficients c_ib come from a 2-layer MLP (hidden 64). Its input is the example's rotation invariants (the 28 Gram entries of
the 7 vectors, yc_i and sd(y)) together with their mean over the 5 examples.

The write is G' = unitF(Σ_i g_i' g_i'ᵀ). The vectors span ℝ⁴ in general, so **the write can change direction**. With zero
coefficients the write equals the network's write exactly (tested).

- **Inputs:** exactly the task's 5 labelled examples, the existing geometry Macc and the network's per-example gradients. There is
  no task count and no stream information: the writer runs with a Poison object in place of the stream information (tested).
- **Symmetry:** O(4)-equivariant (tested). A rotated task gives the rotated write, so the writer cannot memorise world coordinates.
- **Initialisation:** the last layer is scaled by 0.1, giving a small random residual.

### 1.2 What is frozen (requirement 2)

- **Frozen:** every parameter of the Q7-drift network (seeds 0–2, Phase 11 checkpoints). That covers:
  - the predictor (backbone, bank, editors);
  - the rate network `q_net` (η);
  - the recursion strength ε (`log_eps`, Q = (Macc + εI)/(‖Macc‖ + ε)).

  They have `requires_grad = False`, and the training script asserts at the end that the network's state is bit-identical.
- **The only change:** G_task → G'. The accumulation Macc ← (1 − η)Macc + η G' and the readouts are unchanged.
- **Isolation of the schedule.** The rate network is frozen, but η still responds to the state, which the writer changes. The arm
  `dir-ns` therefore replays the η recorded on the original network's own trajectory, so that only the write content differs (§4.3).

### 1.3 Objective (requirement 3)

**Future-task prediction error of the downstream GP**, the same learner and readout every evaluation uses.

- **Scoring.** After history task t is written, the geometry M_t is scored on task t+1: GP error on 16 query points after 1…10
  examples, averaged. The examples are the task's 5 stored ones plus 5 more drawn from the same function. Task t+1 is a task the
  writer has not yet seen, from a training family (`W.TRAIN`).
- **Readout:** the fixed Stage 0-E R* = d0.125:0.5, implemented differentiably. Its forward pass matches `p10_down.down_G` to
  7e-5, and the GP matches `p6_refs.probe_err` to 2e-6 (tested).
- **Supervision:** only the labels of future tasks. The training streams carry no world, subspace, change, return or environment
  fields (tested), and no true gradients are computed.
- **Gradient path.** Through the accumulation M_t, with η detached. The network's own learning on later tasks runs in the
  writer-modified geometry, so the recursion is realised in the forward pass, but it is not differentiated through (truncated
  gradient). This is stated as a limitation.

### 1.4 Gradient verification (requirement 2)

The tests (`test_p12lw.py`, all pass) check:

- the future-task loss produces a finite, non-zero gradient on the writer;
- the geometry after task k depends on writes ≤ k only (causal);
- an optimiser step leaves the network unchanged;
- the zero-residual writer reproduces the network.

## 2. Arms (requirement 4)

All arms use **identical downstream readouts**: R* = d0.125:0.5 (primary) and the native readout (Q²/λmax at the network's ε;
secondary).

| Arm | What it is |
|---|---|
| `net` | original Q7-drift (bit-identical to Stage 0-E's trajectory; tested) |
| `dir@0` | **untrained writer** (the initialisation, step 0) |
| `dir@sel` | trained direction writer, at the checkpoint selected on split a |
| `rw@sel` | **reweight-only control**, trained identically (same objective, steps, batches, lr and selection rule). It can only rescale the eigenvalues of the network's own write: G' = unitF(U diag(λ e^h) Uᵀ), with h_k from an MLP on per-direction invariants. Its write commutes with the network's write (tested), so the directions cannot change |
| `rw@0` | untrained reweight control (reported) |
| `dir-ns@sel` | trained writer with the original network's recorded η schedule (isolation) |
| `wqp:0.5` | Stage 0-E rule, for §5 |

**Training.** One writer and one reweight control per network seed (6 trainings):

- 2,000 Adam steps, lr 2e-3, gradient-norm clip 1.0;
- 42 streams per step (6 per environment × 7 environments), all fresh: tag `p12-lw-train/{seed}/{step}`;
- 72 history tasks per stream with the full unroll;
- checkpoints every 250 steps.

**Checkpoint selection (split a only).** The step in {0, 250, …, 2000} that minimises the split-a probe error: R*, e(1–10), mean
over the 7 environments and 4 held-out classes, all probes. Step 0 is eligible, so selection can return the untrained writer.

## 3. Worlds (requirements 7 and 8)

| Split | Tag | Role |
|---|---|---|
| train | p12-lw-train/{seed}/{step} | writer training (fresh worlds every step; history tasks only, no probes, training families) |
| a | p12-dev-a | checkpoint selection |
| b | p12-dev-b | estimation; secondary-hypothesis estimation (§5); §6 diagnostics |
| c0 | p12-conf-s0 | §6 diagnostic replication only (no writer evaluation) |
| **c1** | **p12-conf-s1** | **confirmation: the primary.** Reserved and never generated so far. `register_conf()` refuses to register it until `results/rsi/p12/lw/frozen.json` exists (tested) |

`frozen.json` will record:

- the selected steps;
- the SHA-256 of every selected checkpoint;
- the commit of the analysis code.

It is committed and pushed before c1 is generated.

The probes on every split use the held-out classes (quad, bump, abs, sine-two). Neither the writer nor its training ever sees these
classes, so the evaluation measures learning of **previously unseen problems in unseen worlds**.

## 4. Primary and secondaries (requirement 7)

### 4.1 Primary (c1)

**Δ = e(dir@sel) − e(net):**

- readout R* for both arms;
- e(1–10) on all probes, averaged over the 7 environments and 4 classes;
- the paired cluster bootstrap over schedules within (environment, class) strata (`p12_s0_report.boot`, 2,000 resamples), as in
  Stage 0-E.

**Met if Δ ≤ −0.010 and the 95% CI upper bound is < 0 on all three seeds.**

### 4.2 Secondaries (c1; Bonferroni over 4, adjusted 98.75% CIs)

- **S1:** dir@sel − rw@sel. Direction changes beyond reweighting.
- **S2:** dir@sel − dir@0. The training effect.
- **S3:** rw@sel − net. What reweighting alone achieves.
- **S4:** dir@sel − net, native readout for both.

### 4.3 Reported separately (descriptive, 95% CIs, on b and c1)

- **Per environment:** all 7 (stationary, gradual, abrupt, recurring, svs, svs-rec, rec3).
- **Early adaptation:**
  - in the six changing environments, probes binned by k_eff (tasks already written in the current world) ∈ {0}, {1–2}, {3–7}, ≥ 8;
  - in stationary, lifetime-early probes (p ≤ 12) against later ones.
- **Rank:** rank-1 and rank-2 worlds separately.
- **Isolation:** dir-ns@sel − net against dir@sel − net.

### 4.4 Pre-registered interpretation

- **Primary met:** a learned writer, trained only on future-task error, improves the downstream learning of unseen problem classes
  in unseen worlds by at least 0.01 over the original network. S1 says whether that needs direction changes.
- **Not met, but dir@sel < net with the CI below 0 on all seeds:** a learnable write improvement exists, but it is below the
  pre-registered size.
- **Not met and no reliable improvement:** with this writer, objective and budget, the privileged opportunity found in Stage 0-E
  (0.044) is not reachable from the 5 examples by learning.

### 4.5 Predictions

- Primary not met: the Stage 0-E conventional rules all failed, and the gap needs better gradient directions than the network's own
  estimate.
- S1 favours dir (CI below 0) on at most one seed.

## 5. Secondary hypothesis: the wqp:0.5 tradeoff (requirement 5)

On e0 in Stage 0-E, wqp:0.5 was better than the network in stationary (−0.004 to −0.005) and worse in abrupt (+0.006 to +0.008) and
gradual (+0.010). wqp:0.5 projects each new write onto the current geometry's dominant subspace and keeps half of the rest.

**Hypothesis.** The projection denoises writes while the world is fixed, but it suppresses the new world's directions after a
change. All comparisons are wqp:0.5 − net with the R* readout on both:

- **H5a:** in stationary, wqp:0.5 − net < 0 (95% CI below 0) on all three seeds.
- **H5b:** in the six changing environments, wqp:0.5 − net > 0 at k_eff ∈ {0, 1, 2} (CI above 0), and the k_eff ≥ 8 bin minus the
  k_eff ≤ 2 bin is < 0 (CI below 0) on all three seeds.

**Data.** Estimation on b uses the stored Stage 0-E b geometries, re-scored with R*. Confirmation on c1 uses new trajectories.

**Interpretation.** If H5a and H5b hold on both splits, the tradeoff is "denoising versus inertia after a change". This is reported
together with whether the trained writer shows the same k_eff pattern (dir@sel − net by bin).

## 6. Corrected reading of the Stage 0-E decomposition (requirement 6)

Stage 0-E reported that the O correction (P·X·P) accounts for 85–90% of the network geometry's X → P error reduction. It read this
as "off-subspace mass from biased gradients". **That reading is incomplete.** O injects the true subspace, which is privileged
information. For any geometry without subspace information, O alone already gives most of P: for the identity, O(I) = P exactly. A
large O share is therefore expected for an uninformative geometry. It does not by itself locate a defect of the network.

**Corrected analysis** (evaluation only; b, replicated on c0; k_eff ≥ 1; τ = 0.05):

- **Geometries X:**
  - the network's own geometry N5-NS, seeds 0–2;
  - the identity I;
  - a random full-rank PSD geometry (Wishart, 4 degrees of freedom, unit-F, fixed seed);
  - a random rank-2 PSD geometry.
- **Fixed readouts:** the same readout for every cell and every geometry, R* (primary) and d1:1 (second fixed readout). There is
  no per-cell tuning.
- **Ranks:** everything is reported separately for rank-1 and rank-2 worlds.
- **Quantities:**
  - the error of X and of all 8 cells;
  - the Shapley shares of O, M and W;
  - the error of X relative to the identity and the random geometry (how much of the identity → P gap X closes);
  - the off-subspace mass 1 − tr(P X)/tr(X), against its isotropic value 1 − r/4.

**Pre-registered readings:**

- If the network's O share is within 10 points of the identity's and random's, the 90% figure does not distinguish the network
  from no geometry. The informative numbers are then the share of the identity → P gap that the network closes, and its
  off-subspace mass compared with the isotropic value.
- **Prediction:** identity and random have O shares ≥ 90%. The network's off-subspace mass lies between the isotropic value and 0.

## 7. Compute (requirement 8)

**Profile** (`p12_lw.py profile`, measured before this plan):

- one training step (42 streams × 72 tasks: trajectory, loss, backward) costs 2.0 CPU-s for either writer;
- one arm on one split (7 environments × 4 classes × 40 streams) costs about 40 CPU-s.

| Work | CPU-h |
|---|---|
| 6 trainings × 2,000 steps | ≈ 6.7 |
| checkpoint selection (9 checkpoints × 6 trainings on a) | ≈ 0.6 |
| b and c1 evaluations (7 arms × 3 seeds × 2 splits) | ≈ 0.5 |
| §6 | ≈ 0.1 |
| **Total** | **≈ 8** |

This is within the remaining 14.5 CPU-h (Phase 12 at about 85.5 of 100).

**Stop rule.** If this experiment's recorded compute reaches 13 CPU-h, I stop and report what exists. The cut order is: rw@0, then
dir-ns, then §6 on c0. The essential comparisons (net, dir@0, dir@sel, rw@sel on c1) are protected.

## 8. Procedure

1. Commit this plan, the code and the tests, then train the 6 writers.
2. Run checkpoint selection on a and commit it.
3. Evaluate on b: report the descriptive results and the §5 estimation, then run §6.
4. Write `frozen.json` with the hashes, then commit and push.
5. Generate c1 and evaluate all arms on it.
6. Report and stop.

Definitions do not change after any result is seen. Bug fixes are allowed and documented.

## Addendum 2026-12-26 (review, before any split-b or confirmation result)

The six trainings continue unchanged. **The registered primary, its secondaries and the registered k_eff analysis are unchanged.**
Everything below is either a safeguard or an additional analysis, reported separately from the registered verdict. There is no
additional training and no architecture change.

1. **Checkpoint hashes.** Before every confirmation (c1) evaluation of a writer arm, the checkpoint must be a frozen selection (step
   0 or the selected step). Its SHA-256 must equal the one in `frozen.json`. A mismatch raises `HashMismatch` and nothing is
   evaluated (`p12_lw.verify_ckpt`; tested on accept, non-frozen step and modified file).
2. **Step-0 selections.** If split a selects step 0, `dir@sel` and `dir@0` (or `rw@sel` and `rw@0`) are one arm. Arms are
   deduplicated, the job is run once, and the report notes it. S2 is then zero by construction.
3. **Recovery since the latest change** (additional; the registered k_eff bins are kept). This covers probes after at least one
   change in abrupt, recurring, svs, svs-rec and rec3. They are binned by tasks since the latest change (0, 1–2, 3–7, ≥ 8) and
   reported separately for **new** worlds (never visited before the current segment) and **returning** worlds. The comparisons are
   dir@sel − net and rw@sel − net, for e(1–10) and e(1–3).
4. **Bootstrap weighting for masked comparisons.** With a mask, streams and schedules carry different numbers of scored probes. The
   estimand is now explicitly the probe-weighted mean within each (environment, class) stratum, averaged equally over strata. Every
   bootstrap resample computes the same ratio, so the point estimate and the bootstrap target the same quantity.
   - Without a mask (the primary and S1–S4), every stream has 18 probes and every schedule has 4 streams. The new estimator then
     equals the registered one exactly: same point, same resamples (tested).
   - The masked analyses (k_eff bins, stationary early/late, rank, §5, recovery) use the ratio form.
5. **The writer and the control differ in size and information.**

   | | `dir` | `rw` |
   |---|---|---|
   | Parameters | **8,519** | **4,929** |
   | Sees | all 5 examples jointly: the 7 vectors per example (x_i, g_i, M̂x_i, M̂g_i, b, M̂b, mean g) and all their Gram entries, plus yc_i and sd(y) | only the eigenbasis of the network's write. Five summaries per eigen-direction: λ_k, u_kᵀM̂u_k, mean (u_kᵀx_i)², (mean yc_i u_kᵀx_i)², mean (u_kᵀĝ_i)², and their mean over directions |
   | Can | change directions | rescale existing directions only |

   So S1 (dir − rw) compares two writers that differ in capacity and input information as well as in whether they can change
   directions. It is not a clean test of direction changes alone. Item 6 adds that test.
6. **Directional ablation** (additional, evaluation only, split b).
   - The trained `dir` writer at its selected step runs at every task as usual. Its write is then expressed in the eigenbasis of the
     original network write, its off-diagonal components are removed, and it is renormalised. The trajectory is rerun with this
     write (arm `dirdiag@sel`, `p12_lw.DiagAblate`; tested).
   - **dir − dirdiag** is the benefit of direction changes within the same trained architecture. **dirdiag − net** is what the
     same writer achieves by reweighting only.
7. **Early examples.** The error after examples 1–3, e(1–3), is reported alongside the registered e(1–10) average. This covers the
   primary contrast, S1–S3, every environment and the recovery bins.
8. **What "unseen" means.**
   - Training tasks come in families of 4 related tasks. **54 of the 71 training transitions** (task t written, task t+1 scored)
     stay within a family; 17 cross to a new family. The training objective therefore mostly rewards geometry that helps the next
     related task.
   - Checkpoint selection uses the held-out function classes (quad, bump, abs, sine-two) on the development worlds of split a. These
     classes are therefore **held out from gradient training**, not unseen by the whole procedure. Selection saw them on split a,
     through one scalar per checkpoint. The confirmation worlds (c1) are unseen, and so are the b worlds before estimation.
