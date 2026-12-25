# Phase 10 plan (DRAFT for approval, 2026-12-25): does the Q7-written geometry's advantage come from learning?

Status: **proposal only.**
- Nothing in it has been run, and no training starts before approval.
- The proposed gate retraining is paused at the user's request.
- The plan will be committed and pushed as the pre-registration *before* any Phase 10 output is computed. Any edit after approval becomes a dated addendum.

Literature and competitor rationale: `research/rsi_phase10_literature.md`.

## 0. Starting point

**Phase 9 section X** (`research/rsi_phase9_findings.md`; fresh worlds `cross-rep10`; one GP learner):
- At the first task of an unseen family after 48 same-world tasks, the geometry the trained Q7 network wrote gives 0.490 on examples 1–3 and 0.310 on 1–10.
- AGOP gives 0.531 / 0.376, identity 0.616 / 0.470 and the oracle subspace 0.483 / 0.293.
- Q7's geometry is within 0.005–0.018 of the oracle.

**What section X did not separate.** The AGOP reference differs from Q7's write in several ways that have nothing to do with learning:

| | Q7's write | AGOP reference in section X |
|---|---|---|
| Normalisation | each task's gradient outer product normalised to unit Frobenius norm | tasks summed unnormalised |
| Accumulation | running mean, with a learned rate | plain sum |
| Recursion | gradients taken *through the current Q*, as in a recursive feature machine (RFM) | each task's GP fitted on raw inputs |
| Predictor whose gradient is taken | a mixture posterior on a frozen, pretrained backbone, with a slot bank that pools across tasks | a per-task GP with a fixed lengthscale |

The conventional family also contains much stronger estimators than AGOP-sum, for example Stein moments and a shared metric fitted by marginal likelihood (literature review section 6). Phase 10 asks whether the advantage survives all of this.

## 1. Questions

**Q1, learning.** Is the trained Q7 geometry better than the geometry the same architecture writes with its meta-parameters at initialisation, using the same pretrained backbone?

**Q2, implementation.** Does the trained Q7 geometry still beat the best conventional estimator once that estimator shares Q7's normalisation, accumulation, recursion and output map?

**Q3, decomposition.** How much of the advantage comes from each part:
- (a) the pretrained backbone;
- (b) the learned prediction mechanism (bank, head and editors);
- (c) the learned accumulation rate;
- (d) the learned transformation strength ε?

**Q4, generalisation.** Does the answer to Q1 and Q2 hold off the training distribution? This is split into zero-shot tests (same networks) and settings that require retraining.

## 2. Fixed parts (identical for every arm)

**Downstream learner.** The section X GP:
- RBF kernel, signal variance 4, noise variance NOISE²;
- an evidence-weighted mixture over the lengthscale grid {0.5, 0.8, 1.2, 2.0, 3.0};
- input map x → Q_ε(M̂) x, where M̂ = M/‖M‖_F and Q_ε(M) = (M + εI)/(‖M‖_F + ε).

**Matched normalisation and regularisation.**
- Every geometry M is put through the same map.
- ε is tuned **per arm** on development worlds only, from one wide grid: ε ∈ {1/64, 1/32, …, 8}, 10 values.
- Scale-equivalence: Q_ε(cM) at εc equals Q_ε(M) at ε, so normalising M first loses nothing.
- Secondary analyses: (i) each method's native convention, untuned; (ii) a hard rank-r projection onto the top eigenvectors, with r either known or chosen by the largest eigengap.

**Matched information budget.**
- Every geometry is built from the same 48 history tasks × 5 examples, in the same order, with the same task boundaries. Nothing has access to family identity, kind or the subspace U.
- Online methods make a single pass.
- Multi-pass methods (the batch shared-metric GP) are labelled as upper references "on the same data, unlimited passes".
- The probe learner sees the same 0–10 probe examples.

**Primary cell** (unchanged from section X):
- original fixed-length streams (`p6_tasks.cross_streams`), announced;
- the first task (n_t = 0) of a held-out family (quad, bump, abs, sine-two) after a 48-task same-world history;
- **e(1–3)** and **e(1–10)**.
- Secondary: a different-world history (does the method wrongly import geometry?) and no history.

**Worlds.**
- Development: `cross-rep8`, already seen; it is used for every tuning choice.
- Test: fresh tags never used before: `p10-test` for the main comparison, and `p10-gen-*` for the generalisation axes.
- N = 300 streams per class.
- Confirmation kinds (relu-tanh, tree-oblique, sine-relu, axis-lines, three-lines) and their data stay untouched.

**Networks.**
- Phase 7 Q7 seeds 0, 1, 2 and their saved initialisations (`Q7init`: the same frozen pretrained backbone, all other parameters at initialisation).
- New trainings only where listed in section 6.

**Statistics.**
- Each seed is judged separately; a criterion holds only if it holds on all three seeds.
- Paired across streams; 1,000 bootstrap resamples; 95% intervals.
- "Lower" means a difference of at least 0.02 with the interval excluding 0.

## 3. Arms (all go through the same GP)

### A. Geometries written by the network (evaluation only unless marked)

| Arm | What it is | Isolates |
|---|---|---|
| **A1** | trained Q7 (as in section X) | – |
| **A2** | Q7init: same pretrained backbone, every meta-parameter at initialisation (rate = 1/(N+1) running mean, ε = e², prediction mechanism untrained) | all learning (A1 − A2) |
| **A3a** | trained Q7, rate network output forced to 0, so the rate is the running mean 1/(N+1) (knock-out) | learned accumulation, given the rest trained |
| **A3b** | **retrained** Q7-fixrate: no rate network, everything else trained, same budget (3 seeds) | learned accumulation, with co-adaptation allowed |
| **A4a** | trained Q7 with ε reset to e² during the history (knock-out) | learned strength, given the rest trained |
| **A4b** | **retrained** Q7-fixeps: ε fixed at e², everything else trained (3 seeds) | learned strength, with co-adaptation allowed |
| **A5** | 2 × 2 × 2 parameter transplant, with the pretrained backbone: prediction mechanism {trained, init} × accumulation rate {trained, fixed} × strength {trained, init}. The corners include A1, A2, A3a and A4a. | main effects and interactions of (b), (c), (d) |
| **A6** | Q7init with a **random** (not pretrained) backbone of the same architecture | (a) the pretrained backbone, without meta-learning |
| **A7** | trained Q7 with the bank reset at every task during the history (so the predictor does not pool across tasks) | whether the bank's pooling feeds the geometry |

Note on (d): the downstream GP re-tunes ε for every arm. So a learned ε can matter only through the *recursive writes during the history*, because Q shapes the predictions whose gradients are written. A4a, A4b and A5 test exactly that.

### B. Conventional estimators (no meta-learning; same data; same output map)

| Arm | Estimator | Why |
|---|---|---|
| **B1** | AGOP-sum: the section X / `p6_refs` reference (per-task GP, fixed lengthscale 1.2, summed outer products) | continuity |
| **B2** | AGOP-matched: per-task GP with evidence-weighted lengthscale (the same hyperprior as the downstream GP); per-task unit-Frobenius normalisation; running mean 1/(N+1) | removes the normalisation and accumulation differences |
| **B3** | **Recursive AGOP (online RFM)**: at task t, fit the GP in the current geometry z = Q_t x, take its posterior-mean gradient with respect to x *through Q_t*, normalise, update the running mean, Q_{t+1} = Q_ε(M). Power s ∈ {1, ½}; the recursion's ε is tuned on development worlds separately from the output ε. | **the same recursive input transformation and per-task normalisation as Q7**: removes every implementation difference except the learned predictor |
| **B3m** | B3 with its handful of hyperparameters (recursion ε, s, rate schedule, lengthscale grid) fitted on **training-world streams** by grid search (never on development or test) | a conventional method with a few *learned* scalars |
| **B4** | Stein moments: Σ_t (β_t β_tᵀ + c S_t S_tᵀ), with β_t = mean(y x) and S_t = mean(y (x xᵀ − I)); c tuned on development worlds; per-task normalised and raw variants | exact for Gaussian inputs; the closest statistical competitor (Gulluk et al. 2021) |
| **B5o** | Shared-metric GP, online: a Mahalanobis metric (full D × D, and rank k = 2) maximising Σ_t log p(y_t ∣ X_t, metric), with a fixed number of warm-started Adam steps after each task | strongest practical conventional method (LIBO-style); it uses gradient steps, which is stated |
| **B5b** | Shared-metric GP, batch: all 48 tasks, 5 restarts | multi-pass upper reference on the same data |

### C. References

Identity (the fresh GP) and the oracle U Uᵀ.

### D. Optional, Tier 3 (needs training)

**T1**: a small transformer meta-trained on the same streams to predict in context, with its geometry read out as the AGOP of its in-context predictions over the history examples. It tests whether any meta-trained in-context learner writes as good a geometry.

## 4. Hypotheses (recorded before any result)

| | Hypothesis | Prediction recorded now |
|---|---|---|
| **H1** learning | A1 − A2 lower on e(1–10), and e(1–3) upper bound < 0 | holds (section X and Phase 8 suggest trained Q is near-oracle; Q7init's is not) |
| **H2** survives matched implementation | A1 − best-conventional lower on e(1–10), with e(1–3) upper bound < 0. "Best-conventional" is the single B arm (B2, B3, B3m, B4 or B5o) with the lowest e(1–10) **on development worlds**, chosen before the test. | uncertain. B3 and B4 may close most of the gap; B5o may match or beat Q7 |
| **H2b** against the batch upper reference | A1 − B5b reported, no rule | B5b ≤ A1 |
| **H3** decomposition | A factor (b), (c) or (d) "contributes" if its A5 main effect is lower on e(1–10). Interactions are reported. | (b), the prediction mechanism, carries most of it; (c) and (d) are small |
| **H4** backbone | A2 − A6 lower on e(1–10) | small |
| **H5** zero-shot generalisation | For each off-training level of each axis in section 5, H1 and H2 are re-tested. "Generalises" means they hold at ≥ 75% of off-training levels on all seeds. | weakens with noise, r = 3 and new classes |
| **H6** new input dimensions (retrained) | H1 and H2 at D = 8 and D = 16 | uncertain |

## 5. Generalisation axes

### Zero-shot (same networks, D = 4; evaluation only)

| Axis | Levels (bold = training or primary) | Notes |
|---|---|---|
| hidden-subspace rank r | 1, **2**, 3 | r = 3 never seen in training; r is also reported per level |
| observation noise σ | 0.03, **0.1**, 0.3, 0.5 | |
| history length (tasks) | 4, 12, 24, **48**, 96, 192 | 96 and 192 are longer than any training lifetime |
| examples per history task | 3, **5**, 10 | matched-budget curves: error against total history examples |
| task complexity | units per family 1, **3**, 6 (relu, abs, quad); frequency × 1, 2 (sine) | |
| history composition | training kinds (**primary**) / new classes only / mixed | the history itself off-distribution |
| genuinely new function classes | defined now, never used: `prod` (u₁ᵀx)(u₂ᵀx); `cubic` He₃(wᵀx); `saw` (triangle wave of wᵀx); `gpsample` (random Fourier features of an RBF GP on the subspace) | none of the confirmation kinds; each class gets a dated definition and a test that its values do not appear in any earlier phase |

### Requiring retraining

- **Input dimension D ∈ {8, 16}**, with r ∈ {1, 2, 3} (and 4 at D = 16).
  - A new backbone per seed is pretrained by the existing recipe (about 250 CPU-s each).
  - Q7 is meta-trained at that D with the Phase 7 recipe and budget, 3 seeds; Q7init is saved.
  - All conventional arms are recomputed at that D.
  - Zero-shot transfer across D is impossible for this architecture (the input layer size is fixed) and is not attempted.
- **Optional, Tier 2:** retrain Q7 at one off-distribution level (noise 0.3, or r = 3 mixed into training), to compare zero-shot against retrained on the same axis.

## 6. Training needed (only after approval)

| Training | Count | CPU-h each | CPU-h total |
|---|---|---|---|
| Q7-fixrate (A3b) | 3 seeds | about 2.5 | 7.5 |
| Q7-fixeps (A4b) | 3 | about 2.5 | 7.5 |
| Q7 at D = 8 (plus backbones) | 3 | about 3 | 9 |
| Q7 at D = 16 (plus backbones) | 3 | about 4 | 12 |
| **Core total** | **12** | | **about 36** |
| Optional: Q7 on a random backbone | 3 | 2.5 | 7.5 |
| Optional: Q7 retrained off-distribution (one axis) | 3 | 2.5 | 7.5 |
| Optional Tier 3: in-context transformer (T1) | 3 | about 4–6 | 12–18 |

**Assumptions:**
- About 2.5 CPU-h is the Phase 7 measurement (8,900 CPU-s for 5,000 steps) when the machine is not memory-bound.
- Tonight showed that 6 concurrent trainings thrash memory when other applications are open. **At most 3 concurrent trainings** are planned.
- So the core is about 12–14 h wall, best split over two nights. The D = 8 and D = 16 costs are estimates and will be re-timed on 20 steps before launch.

## 7. Evaluation compute (no training)

- **Network geometries:** about 80 CPU-s per variant × seed × world set (from the Phase 8b timing). Arms A1–A7, about 14 variant cells × 3 seeds on the test worlds, plus development tuning: about **2 CPU-h**.
- **Conventional geometries:**
  - B1, B2 and B4 take seconds;
  - B3 takes about 1–2 CPU-min per seed;
  - B5o takes about 10 CPU-min per seed and B5b about 15 CPU-min per seed;
  - with development tuning: about **2 CPU-h**.
- **Zero-shot axes:** about 25 levels. Each needs A1, A2, A3a, A4a and the best conventional arm (about 6 geometries) × 3 seeds. The longest histories cost up to 4×. About **5–7 CPU-h**.
- **D = 8 and 16 evaluation:** about **2 CPU-h**.
- **Total evaluation:** about **11–13 CPU-h**, or about 4–5 h wall at 3 concurrent.

**Grand total (core):** about 47–49 CPU-h, about 17–19 h wall, over two or three sessions.

## 8. Engineering and risk

1. **Making D configurable.** D = 4 is a module constant imported by 25 files. Plan: read it from an environment variable in `p2_tasks`. Test: every stored Phase 7–9 result must reproduce exactly at D = 4 before anything at another D is run. This is the largest risk; if it cannot be done cleanly in about 2 hours, the D axis is reported as not done.
2. **Parameter transplant (A5).** It mixes parameters that were trained together, so cells away from the corners are counterfactual. They are reported as such. A3b and A4b (retrained) are the clean answers for (c) and (d).
3. **New function classes** are defined in a new file with a dated definition before any evaluation, plus a test that confirmation kinds are not touched.
4. **Tests before any test-world evaluation:**
   - B3 with s = 1 and ε matched reproduces B2 when Q_t is frozen at I;
   - the knock-outs reproduce A1 when switched off;
   - A2 reproduces the stored Q7init results;
   - the world independence of every new tag.

## 9. Decision rules (applied mechanically after the run)

| Outcome | Verdict |
|---|---|
| H1 and H2 hold at the primary cell (all seeds) | **The advantage comes from learning and survives matched implementation.** Then H3 says which learned part carries it, and H5/H6 how far it generalises. |
| H1 holds, H2 fails, and the best conventional arm is within ±0.02 of A1 | **Learning helps the network, but a conventional estimator with the same implementation does as well.** The section X advantage was implementation. |
| H1 holds, H2 fails, and the best conventional arm is better than A1 | **Conventional methods are stronger.** The network's geometry is not competitive. |
| H1 fails | **The trained geometry is not better than the untrained architecture's.** The advantage in section X came from the architecture, recursion and normalisation, not from learning. |

Every outcome is reported with absolute errors for every arm, the B1 → B2 → B3 → A2 → A1 ladder (each step a paired contrast), and per-seed values.

## 10. What would need the user's decision

1. Approve the evaluation-only part (sections 3A except A3b and A4b, 3B, 3C, 5 zero-shot): about 11–13 CPU-h, no training.
2. Approve the core trainings (A3b, A4b, D = 8, D = 16): about 36 CPU-h.
3. Whether to include the optional trainings (random backbone, off-distribution retrain, Tier 3 transformer).
4. Whether to keep the primary cell identical to section X (announced, fixed-length streams), as proposed, or move to the unannounced variable-length streams of Phase 9.
