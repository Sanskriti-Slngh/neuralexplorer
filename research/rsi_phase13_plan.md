# Phase 13 plan: the definitive experiment for Paper 1 (learned representation updates) — PREREGISTRATION DRAFT

Date: 2026-12-27. **Status: plan and preparation only. Nothing below has been trained or run at scale. Approval is needed before
any training, GPU use or full evaluation.**

**Paper 1 question:** can neural networks learn to update their own input representations from experience in a way that improves
sample-efficient adaptation to unfamiliar problems?

**RSI** is Paper 2: anything that emerges is documented, but it is not a success criterion.

Companion documents:
- `research/rsi_phase13_literature.md`: novelty review and required baselines.
- `research/rsi_phase12_*_findings.md`: the D = 4 evidence.

## 0. What was done in this preparation phase (capped at 2 CPU-h; ledger `results/rsi/p13/cpu_ledger.json`)

| item | status |
|---|---|
| Hard CPU cap (`cpu_cap.py`: serialised runs, RLIMIT_CPU = remaining budget, ledger; self-tested kill and refusal) | done |
| D selectable (`RSI_D`, default 4); backbone FEAT = D + 28 (keeps the 28 hidden features; unchanged at D = 4) | done, verified |
| **Error normalisation fixed**: errors and losses / ERR_NORM = 4 = the calibrated E[y²] (was / D; identical at D = 4, bit-exact on stored curves) | done, verified |
| Rank > 2 worlds (`V10.setting(rmax, ranks)`); default streams unchanged (stored geometries reproduced exactly); rank-4 worlds at D = 16 generate and evaluate | done, verified |
| **Identity selective-presence artefact corrected** (exact ties decided by float noise: 10.8–12.8% → 0.0%; other geometries change ≤ 0.0001) | done |
| Profiles at D = 4 / 16 / 32 (all components, random init) | done |
| Mechanism interventions (`p13_mech.py`: 7 writer wrappers, property-tested) | **M0 run at D = 4** (`research/rsi_phase13_m0_findings.md`): matched_u1 retains 83–113% of the gain; labels essential; history restricts discovery right after a change |
| Critical literature review | done |
| I1 (2026-12-27): misleading environments stale / decoy (decoy variance verified 0.20 = 5% of E[y²]); learned writers dirng, dirny, fwp, fixm, **lam** (scalar strength along u1, M0-motivated); conventional metagrad (Denevi-style) and FACT-RFM (adapted to our Gaussian kernel; verify against the paper's Appendix E before use); CondSupp2 + CMA-ES; ICL Transformer (leak-free tokens, identical probe protocol). `test_p13_arms.py`: 21 of 21 pass | **implemented and smoke-tested, nothing trained** |
| Still open: D = 16 backbone pretraining (part of T16a) | planned |

## 1. Measurement: comparable across dimensions

- **Primary metric: NMSE** = MSE / E[y²], with E[y²] calibrated to 4 at every D and rank (`scale6`).
  - The zero predictor scores about 1 at every D.
  - Phase 12's "/ D" was NMSE only because D = 4 = E[y²]. At D = 16 it would have shrunk every number and threshold 4×. It is now
    fixed in the code, bit-identical at D = 4.
  - The training losses of the network and the writer use the same normalisation, so gradient clipping (1.0) acts on the same scale
    at every D.
  - Reported as e(1-10) (mean over 1–10 probe examples) and e(1-3).
- **Dimension-free gain: the headroom fraction** HF = (e_A − e_B) / (e_I − e_P).
  - e_I is the identity geometry; e_P is the oracle subspace geometry; both use the same readout and streams.
  - HF is used for every cross-D comparison ("does the advantage grow with D?"). NMSE differences are used for within-D thresholds.
- **Sample efficiency:**
  - n_equiv(k): examples the comparator needs to match the writer's error at k examples, interpolated on the probe curve; reported
    for k = 3, 5, 10.
  - Examples saved = n_equiv − k.
  - The probe extends to 20 examples so that n_equiv(10) is defined (at D = 4 it was "> 10").
- **Learners:** GP R* (fixed readout, primary because it isolates the geometry) and the network's own learner with fresh states
  (co-reported; required for "the network itself benefits").
- **Statistics:**
  - Cluster bootstrap over schedules within strata, 2000 resamples.
  - "Consistent" means the 95% CI excludes 0 in the same direction on every seed.
  - 3 seeds at D = 16 and D = 32; 5 seeds for the primary contrast if the CI is within 20% of the threshold.

## 2. Worlds (Phase 12 families preserved, so dimension is the only change at first)

- **Training worlds** are identical in kind to Phase 12 at every D: the same classes, r ∈ {1, 2}, the same seven schedules, 5
  examples per task, 72-task lifetimes, noise 0.1, and the same drift and train recipe.
- **Evaluation sets**, each generated from new seed namespaces and registered before generation:
  - **E-main:** held-out classes (quad, bump, abs, sine-two), r ∈ {1, 2}, seven schedules. Splits: a (selection), b (estimation),
    **conf** (reserved; generated only after freezing), **ind** (independent worlds).
  - **E-rank:** r ∈ {1, 2, 4} at D = 16; r ∈ {1, 2, 4, 8} at D = 32 (r > 2 never seen in training).
  - **E-mislead (new environments):**
    - *stale-dominant*: at a change, the old dominant direction leaves the subspace and the old second direction becomes dominant;
    - *decoy*: the old dominant direction stays in the target as a · sin(ω u_oldᵀx), with about 30% of gradient energy and under 5%
      of variance, calibrated on training worlds before evaluation.
  - **E-unfamiliar:** never-used classes (prod, cubic, saw, gpsample) plus two links chosen to stress the AGOP signal: an even link
    (E[∇f] = 0) and a higher-leap link. Defined before any evaluation.
  - **E-sample:** 2, 3, 5, 10 and 20 examples per history task (training used 5).
  - **E-noise:** noise 0.03 and 0.3.

## 3. Arms (identical downstream evaluation for all)

**Learned (trained on the same streams with the same future-task objective and step budget):**
- **dir**: the residual direction writer (8,519 parameters; same architecture at every D, because its inputs are rotation-invariant
  Gram features).
- **rw**: reweight-only control.
- **dir−g**: dir without gradient inputs (x, y, M only).
- **dir−y**: dir without label inputs.
- **fwp**: a generic gated fast-weight writer (Gated-DeltaNet style). It emits k kᵀ writes from (x, y, M) with no gradient
  structure, at a matched parameter count.
- **fixM**: one static PSD metric, meta-learned offline (no in-lifetime update).
- **lam** (added after M0): the writer's inputs, one scalar output per task, the strength along the dominant direction. If lam ≈ dir
  at D = 16, the contribution is a learned scalar gate on self-reinforcement (the general-principle claim); if dir > lam, the off-u1
  component grows with D.
- **ICL-TF**: a causal Transformer over the whole lifetime token stream (72 × 5 examples + probe), sizes about 0.24M and 1.3M
  parameters (6.5M if the GPU allows), trained on the same task distribution with matched lifetimes seen. It uses the identical
  probe protocol (0–20 probe examples, the same queries).
  - Also **ICL-TF-task**: the Transformer given only the probe task (no history), to separate lifetime use from per-task ICL.

**Conventional (tuned on split a only, with their own pipelines; the network is never substituted for them on the grounds of
earlier equivalence):**
- the network's AGOP write (net); online RFM; AGOP^{1/2}; FACT-RFM; R-evid (Phase 11 C*);
- an **online meta-gradient metric** (Denevi-style SGD on M against the next task's prequential error);
- fixed suppression (λ grid);
- **continuously optimised conditional suppression**: λ = −0.5 + 1.5 σ(θᵀφ), where φ = [1, standardised log λ2/λ1, standardised
  logit(u1ᵀĜu1), tasks since the last detected change, prequential error ratio]. θ is optimised on split a by CMA-ES (≤ 150
  evaluations on half the streams) rather than by a grid.

**References:** I and the oracle P.

**Dimension transfer (secondary, cheap):** the D = 4-trained writer applied unchanged at D = 16. Its inputs are D-agnostic.

## 4. Mechanism (direct interventions; evaluation only, on the frozen writer; `p13_mech.py`)

For each intervention: **gain retained** = (e_net − e_interv) / (e_net − e_dir), on GP and own e(1-10), with CIs. Interventions are
applied per write during the lifetime.

| intervention | isolates | reading |
|---|---|---|
| matched_u1 | the writer's **exact per-task** strength along the dominant direction, with the network's remaining directional distribution preserved | ≥ 0.5 means the dominant-direction change is the mechanism; ≈ 0 means it is not (expected from Gate 0) |
| complement | the writer's changes **among the remaining directions**, with the network's strength along u1 | complements matched_u1 |
| eig_net / eig_writer | **eigenvalue distribution** versus eigenvectors of the write | which carries the gain |
| perm_y | contribution of **labelled examples** beyond gradients | retained ≪ 1 means labels matter |
| perm_g | contribution of the example↔**gradient pairing** | |
| no_history | whether **previous experience** helps or restricts discovery | analysed by tasks since change, new versus returning world, and E-mislead |

Plus write-level diagnostics (from follow-up D): principal angles to U over time, and selective presence with the corrected
tolerance. present2 is not used alone. Results at D = 4 (existing checkpoints) first, then at D = 16.

## 5. Preregistered endpoints (thresholds fixed; NMSE units; frozen before any confirmation-world generation)

**Primary (D = 16, conf worlds, GP R*, e(1-10)):** (unchanged by M0; lam enters S6 below)
- **P1 (beats conventional):** dir − C\* ≤ −0.010, with the CI below 0 on all 3 seeds. C\* is the best conventional arm on split a
  (min over online RFM, AGOP^{1/2}, FACT-RFM, R-evid, meta-gradient metric, fixed and conditional suppression).
- **P2 (the AGOP structure matters):** dir − min(fwp, dir−g) < 0, with the CI below 0 on all 3 seeds.

**Key secondary (each with its own frozen rule):**
- **S1 (advantage grows with D):** HF(dir vs C\*) at D = 16 > at D = 4, with the CI of the difference above 0, pooled over seeds.
  The D = 4 value is recomputed with the same arms.
- **S2 (sample efficiency):** examples saved at k = 5 and k = 10 relative to C\* and to net, on E-unfamiliar. Claim if ≥ 10% on all
  seeds.
- **S3 (out of distribution):** dir − C\* < 0 (CI) on all seeds for E-unfamiliar, E-rank (r = 4) and E-mislead separately.
- **S4 (Transformer comparison):** dir versus ICL-TF (each size) on E-main, E-unfamiliar, E-rank and E-mislead, plus cost.
  - No threshold; the result decides the framing. If ICL-TF wins everywhere at matched data, Paper 1 becomes an
    interpretability / mechanism paper about learned feature-learning rules.
- **S5 (own learner):** P1's contrast on Q7's own learner (consistent sign required for the "network itself benefits" claim).
- **Mechanism:** the readings in section 4 (descriptive, with CIs), repeated at D = 16 (do they hold at scale?).
- **S6 (scalar-gate principle; added after M0):** lam − dir on E-main and E-unfamiliar. Equivalence if |lam − dir| < 0.002 with CIs
  inside ±0.004 on all seeds; dir superior if dir − lam < 0 (CI) on all seeds.

**D = 32 is run only if P1 holds at D = 16**, with the same endpoints (P1 sign only; threshold not required).

## 6. Compute estimates (from measured profiles, single-thread CPU-s)

Overhead factors come from measured D = 4 training (actual / profiled): network 1.23 and writer 1.07.

| per step or per item | D = 4 | D = 16 | D = 32 |
|---|---|---|---|
| network training step (12 streams × 480 examples) | 1.64 s (actual 2.02) | 2.06 s | 2.53 s |
| writer training step (42 lifetimes, backprop through the lifetime) | 1.89 s (actual 2.03) | 3.99 s | 8.09 s |
| one evaluation stratum: trajectory / GP / own (40 lifetimes) | 1.27 / 0.04 / 0.72 s | 1.83 / 0.07 / 0.97 s | 2.30 / 0.12 / 1.25 s |
| peak memory per process | 1.5 GB | 2.3 GB | 3.4 GB |
| ICL-TF step, batch 12 lifetimes (0.24M / 1.3M / 6.5M params), CPU | 0.09 / 0.19 / 0.50 s | same | same |

| budget item (3 seeds) | D = 16 CPU-h | D = 32 CPU-h |
|---|---|---|
| backbone pretraining | 0.3 | 0.4 |
| network training (5,000 steps) | 10.5 | 13.0 |
| learned writers: dir, rw, dir−g, fwp, lam (2,000 steps each) | 35.6 | 57.7 (dir and fwp only: 28.9) |
| dir−y, fixM | 7.5 | (skip unless needed) |
| checkpoint selection on split a | 1.6 | 2.1 |
| conventional tuning, including CMA-ES conditional suppression | 5 | 7 |
| evaluation (about 21 geometries × 6 evaluation sets) | 8.4 | 10.8 |
| mechanism interventions at D (7 × b + conf) | 1.7 | — |
| **subtotal (CPU)** | **≈ 70** | **≈ 63 (reduced arms) to 91 (all)** |
| with 30% contingency | **≈ 91** | **≈ 82–118** |
| ICL-TF: 2 sizes × 3 seeds × about 100k steps | about 23 CPU-h, or about 1 GPU-h | same (D-independent) |
| mechanism interventions at D = 4 (existing checkpoints) | ≈ 1 | — |

Notes:
- Writer training steps may need to scale with D. The plan fixes 2,000 steps (Phase 12) and adds a pre-declared check: if the
  split-a selection curve is still improving at 2,000 steps, extend once to 4,000. This is budgeted in the contingency.
- The writer has the same 8,519 parameters at every D. The network grows from 28k to 41k to 60k parameters.

**Hardware feasibility:**
- **Laptop (Apple M5, 10 cores, 16 GB):** memory-bound at about 5 parallel jobs at D = 16 (2.3 GB each) and about 3 at D = 32.
  - D = 16 is about 91 CPU-h (with the lam arm), so about 18–22 h of wall time.
  - D = 32 is about 30–40 h of wall time.
  - Feasible for everything except the Transformer at scale. The recursive lifetime computation (tiny D×D operations, sequential
    over 73 tasks) does not benefit from a GPU at these batch sizes.
- **TITAN RTX (24 GB):** the right place for the ICL-TF baselines: about 1 GPU-h for all sizes and seeds, and the 6.5M model.
  Optional for network training. GPU throughput for the recursion is untested and would need a 10-minute profile before committing.
- **MIT ORCD:** for wall time only. Running the D = 32 writer jobs and the Transformer seeds in parallel would cut D = 32 from about
  35 h to under 10 h. Jobs have a 6-hour limit; all training already checkpoints and resumes from `last.pt`.
- **No paid services.** All of the above needs separate approval.

## 7. Recommended execution order (each stage stops for approval or at its frozen decision)

| stage | what | compute | why first |
|---|---|---|---|
| **M0** | Mechanism interventions at D = 4 — **DONE** (0.73 CPU-h) | — | matched_u1 carries the gain; labels essential; motivates the lam arm |
| **I1** | Implement the remaining arms and environments — **DONE** (smoke tests 21/21); freeze the D = 16 preregistration (this document) before T16a | — | — |
| **T16a** | D = 16: backbone, network (3 seeds), dir and rw (3 seeds), conventional tuning, E-main b | ≈ 25 CPU-h laptop | Is there any gain at D = 16? Early exit if dir ≈ net on split a |
| **T16b** | D = 16: dir−g, fwp, ICL-TF (GPU), the remaining evaluation sets, conf worlds, mechanism at D = 16 | ≈ 55 CPU-h + 1 GPU-h | Primary endpoints P1 and P2 and the novelty comparisons |
| **T32** | D = 32 (only if P1 holds), reduced arm set | ≈ 80 CPU-h (ORCD recommended) + GPU | Scaling claim S1 |

**Stop rules:**
- After T16a, if dir − net on split a is > −0.003 NMSE (no learnable gain), stop and report.
- After T16b, if P1 fails, no D = 32 and no redesign without approval.

**Not spending compute on:** further u1-axis rule variants (settled by Gate 0), α adaptation (settled by follow-up E), or extra
diagnostic variants of B3 classes. None of these can change the direction.

## 8. Risks

- **ICL-TF may match or beat the writer at matched data** (Oko et al. 2024 suggests strong in-context subspace learning at d = 16 /
  32). Mitigations: report cost and interpretability; test lifetimes longer than the Transformer's context and misleading prior
  representations; frame honestly per S4.
- **The writer's gain could shrink at higher D.** The D = 4 gain is 2% of error, about 18% of the privileged headroom. S1 tests
  this directly.
- **New theory (arXiv 2605.15082) says AGOP already recovers U when low-degree components span it.** The held-out classes may fall
  in that regime, which would cap the writer's possible gain. The even-link and higher-leap classes in E-unfamiliar address this.
- **Compute overrun** (as in follow-up E). Stage budgets carry a 30% contingency, profiling was done under load, and each stage
  stops at its budget.

## 9. Competing-explanations register (addendum 2026-12-27, written while T16a ran, before any T16a result was seen; changes no endpoint, threshold or arm in sections 1–7)

Each row is an alternative explanation for "dir beats net / C\*". Its distinguishing prediction is a test, not an assumption.
Tests marked *proposed* need approval with T16b. All are evaluation-only unless stated.

| # | competing explanation | distinguishing prediction | test | status |
|---|---|---|---|---|
| CE1 | **The network is undertrained**, so any extra meta-training would help; the writer's structure is irrelevant | net@2,500 vs net@5,000 on split a still improving by ≥ the dir gain; a network continued for 2,000 more steps closes the gap | evaluate the stored `step_002500.pt` vs `last.pt` (eval only, ≈ 0.1 CPU-h); if still improving, a compute-matched continuation `net+2000` (training, ≈ 3.5 CPU-h) | *proposed* (T16b) |
| CE2 | **Extra parameters / meta-training of any writer** help, not the AGOP structure | fwp (matched parameters, no gradient structure) ≈ dir | P2 | preregistered |
| CE3 | **A static learned metric** suffices; nothing is learned *from experience* within a lifetime | fixM ≈ dir; no_history ≈ dir after the first few tasks | fixM arm; no_history at D = 16 | preregistered (fixM, mechanism) |
| CE4 | **A learned scalar strength schedule** is the whole effect | lam ≈ dir | S6 | preregistered |
| CE5 | **Readout artefact**: the gain exists only for the GP R* readout chosen in earlier phases | own-learner contrast has the opposite sign or ≈ 0 | S5 | preregistered |
| CE6 | **Rescue of rare failures**: dir only avoids net's divergent / pathological streams, with no typical-case improvement | the median per-stream gain ≈ 0 while the mean is negative | report median and trimmed-mean per-stream gains alongside the mean (analysis of stored outputs, no compute) | to be reported in every findings doc from T16a on |
| CE7 | **Distribution memorisation**: the writer exploits the four training families' structure, not general feature learning | the gain vanishes on E-unfamiliar (incl. even-link, higher-leap classes) and on decoy/stale worlds | S3 | preregistered |
| CE8 | **ICL subsumes it**: a sequence model given the same data learns the same or better | ICL-TF ≥ dir at matched data | S4 | preregistered (framing, no threshold) |
| CE9 | **Selection on noise**: the checkpoint/λ chosen on a merely fits split-a noise | the split-b gain is ≪ the split-a gain, or flips sign | a → b → conf structure; report the a-to-b shrinkage | built in |

Reading rule: a positive P1 is reported as "a learned correction of the AGOP write" only if CE1, CE2 and CE6 are each ruled out.
Otherwise the result is reported with the surviving explanation named. CE1 is new here; it was not in the preregistration and
is recorded as an added check, not an endpoint.
