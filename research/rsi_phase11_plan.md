# Phase 11 plan (DRAFT for approval, 2026-12-25): meta-learning, recursive feedback strength and downstream calibration

**Status.** Proposal.
- No new training has started.
- On approval, this file is committed as the pre-registration before any Phase 11 output, with no edits except dated addenda.
- The only Phase 11 computations so far are the user-authorised evaluation-only reproduction of the audit (`experiments/rsi/p11_audit.py` → `results/rsi/p11/audit.txt`).
- **Phase 10's registered verdict stands unchanged:** H1 failed conclusively and conventional methods matched, under the pre-registered independently tuned readout. Every contrast below is an exploratory hypothesis, to be confirmed on fresh worlds.

## 0. Audit reproduction (existing checkpoints, Phase 10 test worlds, evaluation only)

e(1–10) at Phase 10's primary cell; values are identical across seeds 0 / 1 / 2 unless shown.

| Readout of the same written geometry, same downstream GP | Trained Q7 (A1) | Untrained Q7 (A2) |
|---|---|---|
| native: each model's own Q = Q_ε(Macc) at its own history ε (0.13 trained, e² untrained) | 0.337 | **0.474** |
| shared square-root (s = ½, ε = 1/64) | 0.331 | 0.373 |
| shared linear (s = 1, ε = 1/64) | 0.334–0.335 | 0.337 |
| independently development-tuned (Phase 10, registered) | 0.331 | 0.337 |

**A1 − A5:IIT** (the trained strong ε placed in an otherwise untrained network): improvement **0.0223 / 0.0252 / 0.0236**, all intervals excluding 0.

**Random-backbone control.** Phase 10's A6 kept the slot prior factors `Lj`, which the pretrained file initialises. The fully randomised control (A6full: `bb.*`, `L0`, `log_lam` and `Lj` random) gives 0.336 / 0.337 / 0.340, against 0.337 for A2. A2 − A6full is practically equivalent on every seed, so Phase 10's H4 conclusion is unchanged.

**Interpretation, recorded as a hypothesis.**
- Phase 10's equivalence holds at the level of *representation information under an externally optimised readout*.
- Under the models' *own* readouts the learned recursion strength makes a large difference: 0.137.
- Phase 10 already showed that a development-chosen *fixed* history ε (0.1) recovers the trained network's result (A4a\* = A1). So the native-readout gap may reflect only "the initial ε is bad", not "meta-learning regulates recursion better than a tuned constant".
- Phase 11 is designed to separate these.

## 1. Principal question and levels of evidence

**Question.** Does meta-learning let the network regulate its recursive representation updates in circumstances where fixed procedures or externally tuned constants cannot achieve equivalent performance?

Every result is reported at three levels, and every claim names its level.

| Level | Measured by | Meaning |
|---|---|---|
| **I. Representation information** | the downstream GP with an independently development-tuned readout per arm (the Phase 10 protocol) | how much usable geometry the write contains, if an outsider calibrates it |
| **II. Autonomous utilisation** | (a) the downstream GP with the model's **native** readout; (b) the network's **own learner** in the Phase 8 entry state, using its own Q | what the system achieves with its own settings, without external calibration |
| **III. Fixed external calibration** | two shared readouts fixed now: square-root (s = ½, ε = 1/64) and linear (s = 1, ε = 1/64) | sensitivity to one externally chosen convention, the same for every arm |

The readout for each level is fixed by this plan before any Phase 11 result. No readout is chosen after seeing Phase 11 test results. All four readouts (native, square-root, linear, tuned) are reported for every arm.

## 2. Arms

### 2a. Parameter transplants (evaluation only, existing checkpoints)

A crossed design at D = 4:
- **prediction mechanism** {trained, untrained};
- **accumulation rate** {learned, fixed running mean};
- **history ε** {weak = e² (almost no recursion), strong = 0.03, development-optimised fixed, learned (about 0.13)}.

That is 16 cells per seed × 4 readouts. The development-optimised value is chosen on fresh development worlds (`p11-dev`) by e(1–10) at level II(a) (native), separately for each prediction-mechanism setting. The level-I and III results are reported for that same value.

### 2b. Independently trained controls (training; co-adaptation allowed)

Each uses the Phase 7 recipe, budget, streams and seeds 0–2, with only the named change. The existing Phase 7 Q7 is the "everything learned" arm.

| Control | Change | Tests |
|---|---|---|
| **T-rate** | rate fixed at the running mean, ε learned | is the learned rate needed once everything co-adapts |
| **T-ε-weak** | ε frozen at e² | training without recursion |
| **T-ε-strong** | ε frozen at 0.03 | training with excessive recursion |
| **T-ε-dev** | ε frozen at 0.1 (Phase 10's development choice, fixed now) | **the strongest fixed-constant control**: an externally tuned recursion strength that the network adapts to |
| **T-frozen-pred** | prediction mechanism frozen at initialisation; only the rate network and ε trained | does learned regulation of recursion work without a learned predictor (the A1 − A5:IIT interaction, after co-adaptation) |

### 2c. Conventional recursive AGOP with an equivalent tuning budget

All variants use the Phase 10 B3 (online RFM).

| Variant | Recursion strength | Tuning |
|---|---|---|
| **R-const** | constant ε_h | 30 configurations on training-world streams, the same streams the network is meta-trained on; then the same readouts |
| **R-anneal** | ε_t = ε₀ / (1 + t/τ), the IRLS-style decreasing smoothing schedule | (ε₀, τ) over the same 30-configuration budget |
| **R-evidence** | at each task, ε_h chosen from the grid by the task's GP marginal likelihood (empirical Bayes) | none (adaptive) |
| **R-online-cv** | for task t + 1, the ε_h with the lowest one-step-ahead prediction error on task t's examples (online validation) | none (adaptive) |

Each also gets its native readout (its own Q at its own ε_h).

## 3. Settings with more available improvement

Every setting is drawn on fresh worlds with 10 schedules × 30 streams per class.

| Setting | Levels | Needs retraining? |
|---|---|---|
| primary (Phase 10 cell), for replication | as Phase 10 | no |
| limited task histories | P = 4, 8, 12 | no |
| noise | σ = 0.3, 0.5 | no |
| unfamiliar function classes | Phase 10's prod, cubic, saw, gpsample, plus two fresh classes defined in the pre-registration: `rational` z/(1 + z²) of a projection, and `expquad` exp(−(u·Px)²)(v·Px) | no |
| **changing subspaces** | U rotates by a fixed angle (15° or 45°) at each unannounced family boundary, or U switches once mid-lifetime | zero-shot with existing networks; optional retraining (Tier 2) |
| **higher input dimension** | D = 8 and 16, with r ∈ {1, 2, 3} | yes: Q7, T-ε-dev and Q7init at each D (D made configurable, with the Phase 10 engineering checks) |

**Headroom rule (registered).**
- Each setting is analysed only if, on development worlds, the best development-tuned arm is ≥ 0.04 above the oracle on e(1–10). Otherwise it is reported as "ceiling".
- From Phase 10, the candidates with headroom are:
  - P = 4 (A1 − oracle 0.13);
  - 3 examples per task (0.065);
  - new target classes (0.047);
  - σ = 0.5 (0.034, marginal).

## 4. Hypotheses and quantitative predictions

Categories, thresholds and cluster bootstrap are as in Phase 10: superior, inferior, practically equivalent or inconclusive, at ±0.02, all three seeds, 2,000 resamples over schedules.

| | Contrast (level) | Prediction recorded now |
|---|---|---|
| **K1** learned vs tuned constant | Q7 (learned ε and rate) − T-ε-dev, at level II(a) native, primary cell | **equivalent** (\|Δ\| < 0.01). Phase 10's A4a\* suggests a tuned constant suffices at D = 4 |
| **K1′** the same in harder settings | changing subspaces, P = 4, D = 8 and 16, level II | superior in changing subspaces (Δ about −0.02 to −0.04) only if the learned rate network adapts; otherwise equivalent. Probability of superiority on all seeds in at least one harder setting: about 0.35 |
| **K2** learned vs adaptive conventional | Q7 − best of R-anneal, R-evidence, R-online-cv, at level II(a) | equivalent at the primary cell; inconclusive to equivalent elsewhere |
| **K3** interaction after co-adaptation | Q7 − T-frozen-pred, level I and II | superior by 0.02–0.03 at level II, smaller at level I; the A1 − A5:IIT effect persists in reduced form |
| **K4** representation information | Q7 − Q7init (level I), primary and harder settings | equivalent at the primary cell (Phase 10 replication); at D = 8 and 16, superior by 0.02–0.05 with probability about 0.4 |
| **K5** autonomous vs calibrated gap | (native − tuned) for each arm | large for untrained or weak-ε arms (about 0.1), about 0 for learned or tuned-ε arms. This quantifies how much external calibration hides |
| **K6** network's own learner (level II b) | Q7 − T-ε-dev and Q7 − Q7init with the network's own learner | Q7 ≈ T-ε-dev; Q7 superior to Q7init by more than 0.1 |

**Decision language for the final report.**
- **"Meta-learning regulates recursion where fixed procedures cannot"** needs K1′ or K2 superior on all seeds in at least one pre-registered setting with headroom, at level II, and not contradicted at level I.
- **"Meta-learning only finds a constant"** applies if K1 and K1′ are equivalent everywhere.
- Otherwise the result is reported as inconclusive, by setting.

## 5. Compute estimate

Training costs use Phase 7's measurement: about 2.5 CPU-hours per 5,000-step training at D = 4 with at most 3 concurrent.

| Block | Trainings | CPU-h |
|---|---|---|
| Transplants, conventional variants, all evaluation (D = 4) | 0 | about 6 |
| **Core trainings, D = 4:** T-rate, T-ε-weak, T-ε-strong, T-ε-dev, T-frozen-pred × 3 seeds | 15 | about 38 |
| Evaluation of the trained controls on every D = 4 setting | 0 | about 3 |
| **Tier 2:** D = 8 (Q7, T-ε-dev × 3; backbones) | 6 | about 21 |
| **Tier 2:** D = 16 (Q7, T-ε-dev × 3; backbones) | 6 | about 30 |
| **Tier 2:** changing-subspace training streams (Q7, T-ε-dev × 3) | 6 | about 15 |
| D = 8 / 16 and drift evaluation | 0 | about 4 |

**Totals:**
- **Core:** about 47 CPU-hours, about 15 h wall.
- **Full:** about 117 CPU-hours, about 40 h wall over several sessions.

Every stage is profiled before launch, as in Phase 10.

## 6. Literature added for Phase 11 (see `research/rsi_phase10_literature.md`, section 7)

- **IRLS with a decreasing smoothing parameter.** Daubechies, DeVore, Fornasier & Güntürk, *Iteratively reweighted least squares minimization for sparse recovery*, CPAM 2010. The classic adaptive ε schedule, and linear RFM generalises IRLS (Radhakrishnan et al. 2024). This motivates R-anneal.
- **Hypergradient and online step-size adaptation:**
  - Baydin et al., *Online learning rate adaptation with hypergradient descent*, ICLR 2018;
  - Schraudolph, stochastic meta-descent (1999);
  - Meta-SGD (Li et al. 2017).
  These are conventional and meta-learned ways to adapt an update strength online; R-online-cv is the simplest conventional member.
- **Empirical Bayes / automatic relevance determination for metric regularisation:** MacKay (1992); Tipping (2001). This motivates R-evidence.
- **Subspace tracking under drift:** PAST (Yang 1995); GROUSE (Balzano et al. 2010), with forgetting factors; Bayesian online changepoint detection (Adams & MacKay 2007). These are conventional baselines for the changing-subspace setting, added there as R-forget: recursive AGOP with an exponential forgetting rate tuned on the same budget.

## 7. Decisions needed

1. Approve the evaluation-only part (transplants, conventional variants, every D = 4 setting, changing-subspace zero-shot): about 9 CPU-h.
2. Approve the 15 core D = 4 trainings: about 38 CPU-h.
3. Approve any of the Tier 2 blocks: D = 8, D = 16, changing-subspace training.
4. Confirm that level II(a), the native readout, is the primary level for K1 and K2, as proposed. The other levels are reported with equal prominence.
