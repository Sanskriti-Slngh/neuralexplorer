# Phase 10 pre-registration: does the Q7-written geometry's advantage come from learning? (2026-12-25)

**Status: pre-registered.** This file, with its conditional decision tree, is committed and pushed before any Phase 10 output is computed, including development tuning.
- Edits after this commit are dated addenda at the end. Implementation deviations are logged in `research/rsi_phase10_log.md` before the affected output exists.
- The gate retraining stays paused. Earlier verdicts (Phases 7–9) stand.
- Literature and competitor rationale: `research/rsi_phase10_literature.md`.

**Approval (user, 2026-12-25), summarised:**
- **Stage 1:** the complete evaluation-only study.
- **Stage 2:** conditional core training.
- **Stage 3:** a conditional in-context transformer benchmark.
- **Limits:** at most 70 CPU-hours in total including evaluation; at most 3 concurrent trainings, with memory and thermal monitoring; laptop CPU only.
- **Data and code:** confirmation families untouched; commit and push everything.
- **Conduct:** do not pause between authorised stages to ask; stop before any further architecture redesign.
- **Deferred:** the optional random-backbone and off-distribution retrainings. The evaluation-only random-backbone control stays.

## 0. Background

**Phase 9 section X** (fresh worlds `cross-rep10`, one GP learner). At the first task of an unseen family after 48 same-world tasks, examples 1–3 / 1–10:

| Geometry | Error |
|---|---|
| trained Q7's written geometry | 0.490 / 0.310 |
| AGOP | 0.531 / 0.376 |
| identity | 0.616 / 0.470 |
| oracle | 0.483 / 0.293 |

The AGOP reference differed from Q7's write in normalisation, accumulation, recursion and predictor. It is also the weakest member of the conventional family.

**Facts checked before writing this plan** (code and parameter values, not results):
- **Learned ε:** the trained Q7 learned ε = 0.135 / 0.137 / 0.131 (seeds 0 / 1 / 2) against e² = 7.389 at initialisation. With ε = e², Q stays close to I during the history.
- **Untrained networks:** the untrained Q7 (`Q7init`) has the same pretrained frozen backbone and a zero-output rate network (rate exactly 1/(N+1)).
- **Shared schedules:** in `p6_tasks.cross_streams` the sequence of 12 history family kinds is drawn once per call. So all streams of one class in one world set share one history schedule. Section X had 4 schedules per world set, and its intervals treated streams as independent. Phase 10 corrects this (section 2).

## 1. Questions

**Q1, learning.** Is the trained geometry better than the geometry the same architecture writes untrained?

**Q2, implementation.** Does it beat the best conventional estimator that shares Q7's normalisation, accumulation, recursion and output map?

**Q3, decomposition.** Which part contributes:
- (a) the pretrained backbone;
- (b) the learned prediction mechanism;
- (c) the learned accumulation rate;
- (d) the learned history ε (transformation strength)?

**Q4, generalisation.** Zero-shot generalisation (same networks), and retrained input dimensions.

## 2. Fixed parts

### Downstream learner (every arm)

`p6_refs.probe_err`:
- RBF kernel, amplitude 4, noise variance σ² of the evaluation worlds;
- evidence-weighted mixture over lengthscales {0.5, 0.8, 1.2, 2.0, 3.0};
- metric G = Q²/λ_max(Q²), with Q = Q_ε((M̂)^s), M̂ = M/‖M‖_F, and Q_ε(X) = (X + εI)/(‖X‖_F + ε).

**Downstream tuning** (per arm, and per seed for network arms):
- ε ∈ {1/64, 1/32, 1/16, 1/8, 1/4, 1/2, 1, 2, 4, 8} × s ∈ {½, 1};
- chosen on development worlds only, minimising e(1–10) averaged over held-out classes.
- This downstream ε is **distinct from the history ε** inside Q7's recursion (section 3).
- **Native conventions** (secondary): each method's own map, untuned. For the shared-metric GP, the fitted metric itself.

### Bridge to section X

1. On the section X test worlds (`cross-rep10`), recompute A1 and B1 with section X's own convention:
   - geometry scaled per stream to ‖Macc‖_F;
   - ε = the learned ε × the section X tuned factor;
   - s = 1.
   The stored section X tensors must be **reproduced exactly**.
2. Compute the new convention (unit-norm geometry, one ε, s tuned) on the same worlds and report the difference.

Under section X's convention, the effective ε per unit-norm geometry varies per stream: ε/‖Macc‖_F. That is the expected source of any difference.

### Worlds and schedules

Each evaluation set is drawn as **10 independent history schedules per class**, each its own sub-tag `<tag>/s<j>`, with N/10 streams per schedule.

| Role | Streams |
|---|---|
| Primary | announced, original fixed-length streams (`p6_tasks.cross_streams`) |
| Secondary | unannounced, variable-length streams (`p8b_tasks.cross_streams_var`, use = 0) |

| Tag | Role | N per class |
|---|---|---|
| `p10-dev` | development, primary type | 150 (10 × 15) |
| `p10-test` | primary test | 300 (10 × 30) |
| `p10-var-test` | secondary test | 300 |
| `p10-gen/<axis>=<level>` | zero-shot axes | 300 (10 × 30) per level |
| `p10-trainworld` | B3m's hyperparameter fit; targets are the training kinds relu, tree, sine, line and plane | 150 per kind |

- Hyperparameters are tuned once on `p10-dev` and **used unchanged** for the secondary test and every axis, for every arm alike.
- Tests check that the schedules differ across groups, and that the new tags are independent of every earlier tag.

**Uncertainty: cluster bootstrap.**
- Within each class, resample the 10 schedule clusters with replacement; 2,000 resamples. The statistic is the mean over classes of the class means.
- Intervals are 95% percentile intervals.
- The naive stream-level interval is reported beside it for the primary contrasts.

### Primary cell

- The first task (n_t = 0) of a held-out family (quad, bump, abs, sine-two) after a 48-task same-world history.
- **e(1–3)** and **e(1–10)**.
- Secondary cells: a different-world history, and no history.

### Information budget

- Every geometry uses only the 48 × 5 history examples, in stream order, and task boundaries.
- Announcement marks exist only in the primary streams, where they are visible to the network as in section X.
- No method sees U, kinds or family identity.
- Each method's access is tabulated as one of:
  - **one-pass online:** each example used once, when it arrives;
  - **online refit:** revisits stored past data;
  - **batch multi-pass.**

### Verdict categories

For a contrast d = e(arm) − e(comparator), per seed, with point estimate p and interval [lo, hi]:

| Category | Condition |
|---|---|
| **superior** | p ≤ −0.02 and hi < 0 |
| **inferior** | p ≥ +0.02 and lo > 0 |
| **practically equivalent** | −0.02 < lo and hi < +0.02 |
| **inconclusive** | anything else |

The categories are mutually exclusive. A claim needs the same category on **all three seeds**; otherwise the result is "mixed" and reported per seed. **A failure to show superiority is never read as equivalence or as absence of learning.**

### Headroom

For every arm, e(arm) − e(oracle) at the primary cell.
- If the best conventional arm is within 0.02 of the oracle on a metric, superiority over it by 0.02 is nearly impossible. That case is flagged as **ceiling**, not read as equivalence.
- The 0.02 threshold is kept.

### Cost

For every method:
- CPU-seconds per stream for building the geometry;
- state memory (floats kept between tasks);
- peak RSS of its job;
- information access, as above.

## 3. Arms

### A. Network-written geometries (evaluation only, except A3b and A4b)

Seeds 0, 1, 2. Phase 7 checkpoints; initialisations `p7/init/Q7init.pt` and `p7/rep/init/Q7init_{1,2}.pt`.

| Arm | Definition |
|---|---|
| A1 | trained Q7 |
| A2 | Q7init: same pretrained backbone, all meta-parameters at initialisation |
| A3a | trained Q7, rate network's last layer set to 0, so the rate = 1/(N+1) running mean (knock-out) |
| A4a | trained Q7 with the **history ε** set to e² (the initialisation value) |
| A4a\* | trained Q7 with the history ε set to ε_h\*, chosen on `p10-dev` from {0.03, 0.1, 0.3, 1, 3, e²} ∪ {learned} by e(1–10) after downstream tuning (nested) |
| A5 | parameter transplant, 2 × 2 × 2: prediction mechanism {trained, init} × rate network {trained, init (zero output = fixed running mean)} × log ε {trained, init}. "Prediction mechanism" = every parameter except `q_net.*` and `log_eps` (the backbone is frozen and identical). Corners: (T,T,T) = A1, (I,I,I) = A2, (T,I,T) = A3a, (T,T,I) = A4a. Off-corner cells are counterfactual. |
| A6 | A2 with a random backbone: `bb.*`, `L0` and `log_lam` replaced by those of a seedless build under `torch.manual_seed(7000 + s)` |
| A7 | trained Q7 with the bank reset before every history task |
| A3b | *(Stage 2)* retrained Q7-fixrate: no rate network, rate 1/(N+1); everything else as Phase 7 (recipe, budget, streams, seeds) |
| A4b | *(Stage 2)* retrained Q7-fixeps: log ε frozen at log ε_h\* (the development-selected fixed history ε, the strongest fixed-strength control) |

Because the downstream GP re-tunes its own ε, the history ε acts only through the recursive writes during the history.

### B. Conventional estimators (no meta-learning; deterministic, so the same for every seed)

**B1, AGOP-sum.** `p6_refs.task_agop` (per-task GP with lengthscale 1.2), summed. One-pass online.

**B2, AGOP-matched.**
- Per-task GP, posterior mean as the evidence-weighted mixture over the lengthscale grid (configuration "ev"), or lengthscale 1.2 ("fix").
- The per-task AGOP is normalised to unit Frobenius norm and averaged with rate 1/(N+1).
- One-pass online.

**B3, recursive AGOP (online RFM).**
- Q = I to start. At task t:
  1. inputs z = x Q_t / λ_max(Q_t);
  2. fit the per-task GP as in B2 "ev";
  3. g = ∇_x of the mixture posterior mean at the task's inputs, taken through the map;
  4. normalise the task's gradient outer product, update the running mean 1/(N+1);
  5. Q_{t+1} = Q_{ε_h}(Macc^{s_h}).
- Configurations: ε_h ∈ {0.03, 0.1, 0.3, 1, 3, e²} × s_h ∈ {½, 1}, chosen on `p10-dev`.
- One-pass online, the same per-task information as Q7.

**B3m.** B3 with its configuration chosen on `p10-trainworld` (training kinds as targets) instead of on development worlds: a conventional method whose few scalars are fitted on training worlds.

**B4, Stein moments** (Gaussian inputs). Per task, β = mean(y x) and S = mean(y (x xᵀ − I)). Two configurations:
- **plain:** M = A₁/‖A₁‖_F + c A₂/‖A₂‖_F, with A₁ = Σ_t β_t β_tᵀ and A₂ = Σ_t S_t²;
- **split:** the products use two halves of each task's examples (β^a β^bᵀ, S^a S^b), symmetrised, with negative eigenvalues clamped.

c ∈ {0, ¼, 1, 4, ∞}, chosen on `p10-dev`. One-pass online.

**B5, shared-metric GP.** Metric L (D × D, initialised I/1.2; or rank 2), kernel 4·exp(−½‖L(x − x′)‖²) + σ²I, Adam with lr 0.05. Output M = (LᵀL)^{1/2}.

| Variant | Procedure | Access |
|---|---|---|
| B5s | 20 steps on the current task's marginal likelihood after each task | one-pass online (gradient steps) |
| B5o | 20 steps after each task on the summed marginal likelihood of all tasks so far | online refit, multi-pass |
| B5b | 300 steps on all 48 tasks, 3 initial lengthscales {0.8, 1.2, 2.0}, keep the best objective | batch multi-pass reference |

**Best one-pass conventional arm (B\*).** The B1–B4 or B5s configuration with the lowest development e(1–10), fixed before the test.

**Best multi-pass reference (B\*\*).** The better of B5o and B5b on development worlds.

### C. References

Identity (fresh GP), and the oracle U Uᵀ.

### D. Stage 3: in-context transformer (if triggered)

- **Architecture:** the Phases 1–2 transformer learner (`fwp.Learner("tf")`, 4 layers, width 64), taking the same tokens.
- **Training:** the Phase 7 streams (`p7_tasks.batch_world7`), 5,000 steps, the Phase 7 budget, seeds 0–2.
- **Geometry:** the matched readout of Q7's write. For each history task, the normalised gradient outer product of the transformer's in-context prediction for that task, at the task's inputs, after reading the task; averaged over tasks. Then into the same GP and the same tuning.
- **Native performance:** its own probe errors at the primary cell, against Q7's own learner, A1-GP and B\*-GP.
- Any further detail is fixed in a dated addendum before its training.

## 4. Hypotheses and outcomes (each seed separately; claims need all three seeds)

**H1 (learning), A1 − A2:**
- *holds*: e(1–10) superior **and** e(1–3) hi < 0;
- *fails conclusively*: e(1–10) equivalent or inferior;
- *inconclusive*: otherwise.

**H2 (survives conventional), A1 − B\*:**
- *holds*: e(1–10) superior **and** e(1–3) hi < 0;
- *conventional matches*: e(1–10) equivalent;
- *conventional better*: e(1–10) inferior;
- *inconclusive*: otherwise.

**H2b.** A1 − B\*\* (multi-pass): category reported.

**H3 (decomposition).**
- A5 main effects, each the average of the 4 contrasts that differ only in that factor; categories on e(1–10).
- A3a, A4a and A4a\* against A1.
- In Stage 2, A3b and A4b against A1. Equivalent means "learning this component during training is not needed".

**H4 (backbone).** A2 − A6, category.

**H5 (zero-shot).** H1 and H2 categories at every axis level (section 5). "Advantage survives meaningful shift" means H2 holds at ≥ 75% of the off-training levels: 10 of the 13 marked †.

**H6 (input dimension, Stage 2b).** H1 and H2 at D = 8 and at D = 16.

**Reported throughout:**
- absolute errors for every arm;
- the ladder B1 → B2 → B3 → A2 → A1, each step as a paired contrast;
- headroom against the oracle;
- the secondary unannounced test: H1 and H2 categories, enters no trigger;
- the cost table.

**Predictions recorded now:**
- H1 holds.
- H2 uncertain. B3 or B4 may close much of the gap, and B5o or B5b may beat A1.
- H3: (b) carries most of the effect.
- H4: small.
- H5: weakens with noise, r = 3 and new classes.

## 5. Zero-shot axes (D = 4, the same networks, evaluation only)

Every level uses the primary stream type, 10 schedules × 30 streams per class, held-out targets (unless stated) and primary-tuned hyperparameters. Levels marked † are off-training.

| Axis | Levels | Implementation |
|---|---|---|
| subspace rank r | 1, 2, 3† | r fixed per level; r = 3 with RMAX = 3 |
| noise σ | 0.03†, 0.3†, 0.5† (0.1 is the primary) | observation noise; every GP component uses the true σ; the network keeps its learned noise |
| history length (tasks) | 4, 12, 24, 96†, 192† | PMAX |
| examples per history task | 3†, 10 | the short-task length for history and target tasks; the probe is unchanged (10) |
| target complexity (units) | 1†, 6† (3 is the primary) | for quad, bump and abs; sine-two unchanged |
| history composition | new classes only†, mixed training + new† | the kinds drawn for history families |
| new target classes | prod, cubic, saw, gpsample as targets† | defined below |

**New classes** (defined now; none is a confirmation kind; each has 3 features, gpsample has 8; scaled to E[y²] = 4 like every class). With P the subspace projection and u, v, w random unit directions:
- **prod:** (u·Px)(v·Px) − u·Pv.
- **cubic:** with z = w·Px and σ² = |Pw|², the Hermite polynomial z³ − 3σ²z.
- **saw:** a triangle wave of period 2 of w·Px + b, with a random phase b.
- **gpsample:** cos(ω·Px + b), with ω ~ N(0, I) and b ~ U(0, 2π): random Fourier features of an RBF GP on the subspace.

Each zero-shot level evaluates A1, A2, A3a, A4a, A4a\*, every B arm except B5b, identity and the oracle. B5b runs at the primary cell, the secondary test and the r, noise and new-class levels only.

## 6. Conditional decision tree (applied mechanically to the Stage 1 primary results)

```
Stage 1 (always): all of sections 2-5 except A3b, A4b, D != 4 and the transformer.
  ├─ STOP-TRAINING if  H1 fails conclusively
  │                 or (H2 = "conventional matches" and A1 - A2 practically equivalent on e(1-10), all seeds)
  │      -> no Stage 2 or 3 training; report which mathematical mechanism explains the gain, as far as established
  ├─ Stage 2a if H1 holds: train A3b and A4b x 3 seeds (at most 3 concurrent); evaluate at the primary cell,
  │      the secondary test and the r, noise and new-class levels
  ├─ Stage 2b if H1 holds and H2 holds: make D configurable (engineering checks, section 8);
  │      pretrain backbones and train Q7 at D = 8 and D = 16 x 3 seeds; evaluate A1, A2 and every B arm at those D
  │      (r in {1, 2} mixed as primary; plus r = 3 at D = 8 and r = 3, 4 at D = 16 as extra levels)
  ├─ if H1 or H2 is inconclusive: complete Stage 1, report the uncertainty, no Stage 2b (Stage 2a only if H1 holds)
  └─ Stage 3 if H1 holds, H2 holds and H5 "advantage survives meaningful shift": the transformer (section 3D), 3 seeds
```

Each stage runs as soon as its condition is met, without asking.

## 7. Compute budget (cap 70 CPU-hours for everything)

| Stage | Planned CPU-h | Profiled before launch |
|---|---|---|
| Stage 1 | ≤ 15 | timing of one class per arm group |
| Stage 2a | ≤ 16 (6 trainings, about 2.5 each, plus evaluation) | 20-step timing |
| Stage 2b | ≤ 24 | 20-step timing at D = 8 and 16 |
| Stage 3 | ≤ 15 | 20-step timing |

If a profile projects past the remaining cap, the stage runs in this priority order and the cut is reported:
- Stage 2a: A4b, then A3b.
- Stage 2b: D = 8, then D = 16.
- Stage 3: seeds 0, 1, 2 in order.

CPU time is logged per job; the running total is kept in the log.

## 8. Engineering checks

1. **Tests before any test-world output (`test_p10.py`):**
   - the knock-outs with their edit undone reproduce A1;
   - A2 reproduces Q7init;
   - B3 with Q frozen at I equals B2 "ev";
   - B1 equals `p6_refs`;
   - the schedules differ across groups, and the tags are independent of earlier ones;
   - the new classes are finite and scaled, and no confirmation kind is used;
   - the section X bridge reproduces exactly.
2. **D configurable (Stage 2b only).**
   - D read from the environment variable `RSI_D` (default 4); every module constant that depends on D (for example the feature width) derived from it.
   - The stored Phase 7–9 tests (`test_p7`, `test_p8b`, `test_p9`) must pass unchanged at D = 4 before any other D is run.
   - If this cannot be done cleanly in about 2 hours, Stage 2b is reported as not done.
3. **Machine guards.** At most 3 concurrent trainings. The runner's thermal, battery and memory guard stays on. Memory pressure is checked before each launch.

## 9. Final report answers

1. Whether learning contributes (H1).
2. Which component contributes (H3, H4).
3. Whether strong conventional methods reproduce the advantage (H2, H2b, the ladder).
4. Whether the approach generalises (H5, H6, the secondary test).
5. Precisely what claim is defensible.

---

## Addendum 1 (2026-12-25 13:10, before any Phase 10 output): off-training level count

Section 4 (H5) said "10 of the 13 marked †". The section 5 table marks **12** levels: r = 3; noise 0.03, 0.3 and 0.5; P = 96 and 192; 3 examples per task; units 1 and 6; history of new classes only; mixed history; new target classes, counted as one level. "13" was a counting error. The rule is unchanged, ≥ 75% of the off-training levels, so it means **≥ 9 of 12**.
