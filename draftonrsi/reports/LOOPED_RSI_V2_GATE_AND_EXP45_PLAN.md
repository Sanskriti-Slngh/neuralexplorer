# Gate follow-up and the finalised experiments 4–5 (2027-01-01; for review, with cost estimates; nothing new has been run)

`base_fresh` is **spent** (`runs_lrsi/v2/selector/EVALUATED`). It is not used again, for evaluation or analysis.

## 1. The gate's training loss, confirmed, and the 0.80 against 0.38 reconciled
- **Confirmed** (`srsi_lrsi/selector.py:193–196`): the gate's BCE uses only tasks with a correct winner (target 0) or a fixable failure (target 1). **Unfixable failures are masked out** (`keep = win_ok | fixable`). The gate was never trained to distinguish fixable from unfixable failures. Its output on unfixable tasks is an extrapolation.
- **Reconciliation:** confidence orders the three task types as **correct > fixable > unfixable.** On the 35-view `base_val` analysis (`runs_lrsi/v2/views35_deep.json`), mean q over all views gives:
  - fixable against correct: AUROC 0.154, so fixable tasks are *less* confident than correct ones;
  - fixable against unfixable: AUROC **0.802**, so fixable tasks are *more* confident than unfixable ones. The winner's mean q gives 0.13 and 0.77.
- **Why the gate inverts:** a gate trained only on fixable against correct learns "lower confidence → override". Applied to unfixable failures, which are lower still, it fires hardest there. So its fixable-against-unfixable AUROC falls below 0.5: **0.38** on `base_fresh`, against about 0.20 for a purely monotone low-confidence score.
- **The two numbers do not conflict.** The 0.80 says confidence *does* carry fixability information, but in the opposite direction to failure detection. The useful override region is a **middle band of confidence**, which a gate trained without unfixable examples cannot represent.
- The two numbers come from different sets (`base_val` 35 views, a monotone statistic; `base_fresh` 24 views, the learned gate), but they are consistent in direction.

## 2. What the gate should predict
- The decision is "replace the winner w with the ranker's proposed replacement r". Its value is **gain = 𝟙[r correct] − 𝟙[w correct] ∈ {−1, 0, +1}.** It is +1 only for a fixable failure *where the ranker picks a correct alternative*, 0 for unfixable failures (both wrong) or when both are right, and −1 when a correct winner would be overturned.
- Override **iff E[gain | features of w and r] > 0**, possibly with a margin.
- "Is there any correct alternative?" (fixability) is only an upper bound on the gain. On the fixable failures, the ranker's top non-winner was correct only 54% of the time, so a fixable task overridden with a wrong replacement gains nothing.
- The gate should therefore see **the specific replacement's features:** its ranker score relative to the winner's, its votes, q and stability. Unfixable tasks then enter training as gain 0, instead of being dropped.
- **Leakage:** if r comes from a ranker trained on the same tasks, r is overfit and the gain labels are optimistic. So r and its score must come from a ranker that has **not seen that task:** out-of-fold.

## 3. Proposed cross-validated comparison (only cached `selector_train` candidates; no new model inference; base model frozen)
**Data:** the 2,300 cached `selector_train` tasks, at 24 views (the primary setting), with 25-view q-weighted voting as the matched-compute reference.

**Protocol, two levels of 5-fold cross-validation grouped by task and stratified by family:**
1. **Out-of-fold ranker:** for each outer fold k, train the ranker (the primary S-sup F+R+T candidate scorer, 3 seeds, the same hyperparameters as before) on the other 4 folds. On fold k, record every candidate's ranker score and the proposed replacement r (the top non-winner). Every task thus gets an out-of-fold r.
2. **Gates, on the out-of-fold features:** task context (vote entropy, candidate count, q distribution, q-weighted margin, winner confidence), plus winner and replacement features (ranker scores and their difference, votes, q, stability, distance).
   - **G0, the current gate:** binary fixable-failure against correct-winner, unfixable masked.
   - **G1, three-class:** correct winner / fixable failure / unfixable failure. Override iff P(fixable) · ρ > P(correct), where ρ is the out-of-fold rate at which r is correct on fixable tasks, estimated on the training folds only.
   - **G2, direct expected gain:** a classifier over {−1, 0, +1} using r's features. Override iff E[gain] > 0.
   - Each gate is a small MLP (2 × 32) with the same hyperparameters, **trained by an inner 5-fold cross-validation over the out-of-fold features.** Every task's gate decision therefore comes from a gate that never saw it. Thresholds are fixed at the decision rules above (no tuning).
3. **Compared**, all out-of-fold, on 2,300 tasks, paired McNemar:
   - the q-weighted vote at 25 views (matched compute);
   - ranker only (out-of-fold, no gate);
   - G0, G1 and G2, each with the out-of-fold replacement.
   - Reported: accuracy, corrections and regressions against the vote and against ranker-only, oracle headroom recovered, override rate and precision, and AUROCs for failure, fixability (both comparisons) and gain.

**"Meaningful improvement" (fixed now):**
- a gate beats **both** ranker-only and the matched-compute vote by **≥ 1.0 point**, with p < 0.05 on each comparison (Holm over the 3 gates);
- this is **exploratory.** `selector_train` is training data and `base_fresh` is spent. Any winning gate would need a new, fresh, single-use set (`base_fresh2`, §4) before any claim.

**Compute estimate (Mac):**
- 5 outer folds × 3 seeds × the ranker on about 1,840 tasks at 24 views: about 7 s each, about 2 minutes;
- gates: seconds;
- analysis: seconds.
- **About 3–5 minutes**, inside the 1,248 s left of the approved selector budget. Proposed cap: 600 s.

## 4. Experiments 4–5, finalised
**Question:** does a structured demonstration memory with cross-attention improve **generation** (the oracle) and accuracy over the single-vector encoding, at matched training and inference compute?

**Arms** (both fine-tuned from the preserved 5-pass checkpoint on ARC-Mini `base`, with the same data order, seeds, optimiser state and hyperparameters as the V1 continuation):
- **Experiment 4 (memory):** keep the encoder's per-pair, per-cell outputs M (n_pairs × s² tokens, with positions and a pair index). Add **one cross-attention read from the grid tokens to M at the input injection**, computed once per example and reused across loops, with a **zero-initialised output projection**, so training starts exactly at the 5-pass model. About +0.2 M parameters.
- **Experiment 5 (control):** the current architecture, continued.
- **Parameter-matched control, optional (5b):** the same added cross-attention, but reading a memory built from the query input only (no demonstrations). This separates "more parameters and compute" from "access to structured demonstrations". Recommended, at about +50% GPU cost.

**Matched training compute:**
- The memory arm costs more per step, so **each arm gets the same measured GPU wall time,** fixed in advance (proposal: 40 minutes each on the RTX 4090).
- Passes, steps and FLOPs reached are reported. Matching steps instead would favour the memory arm's compute, so a secondary report at equal examples is given, taken from the control's checkpoint at the same number of examples.

**Matched inference compute:**
- Each arm's measured per-task wall time at 2 loops is profiled.
- The primary comparison is at **equal wall time:** the memory arm at 24 views against the control at the number of views with the same measured time (as with the selector).

**Independent evaluation set:**
- **`base_fresh2`:** 23 × 60 = 1,380 new instances of the same familiar-rule families from the ARC-Mini v3 generator under a new recorded seed. De-duplicated against `base`, `base_val`, `base_fresh` and `selector_train`, and **single-use.** No results on it are seen before the plan is frozen.
- Optional, your decision: fresh draws of the ARC-Mini **metatrain** families (3 families our backbone never trained on) as an *unfamiliar-rule* secondary. `lifetime` stays sealed.

**Primary comparison (fixed now):**
- the memory arm against the control, both with q-weighted voting at matched inference compute (24 views for the memory arm), on `base_fresh2`, exact accuracy;
- success is **≥ +2.0 points with p < 0.05** (McNemar) and no family worse by more than 3 tasks net.

**Secondaries (Holm):**
- the oracle at 24 views (generation headroom);
- the 8-view comparison;
- per-family results for the "never generated" families (repeat_k, cond_recolor, seq2, legend);
- the pairing-dependence gap;
- loop benefit (corrections and regressions after loop 2);
- 5b, if run.

**Rental:** the auto-stop monitor, as in V1, with no new instance.

**Cost estimates (nothing runs before approval):**

| item | where | estimate |
|---|---|---|
| implementation: memory module (zero-init, S1 and 5-pass loading), tests, synthetic end-to-end run | Mac | about 10 Mac minutes of tests and smoke runs |
| generating `base_fresh2` (+ optional metatrain fresh draws) | Mac CPU | under 1 minute |
| GPU training: arm 4 + arm 5 at 40 minutes each, plus profile, setup and idle | RTX 4090 | about 1.6 h, **about $0.75** (with 5b: about 2.3 h, about $1.05) |
| evaluation candidates on `base_fresh2`: 2 arms × 1,380 tasks × up to 35 views (+ matched views), 2 loops | Mac | about 25 Mac minutes (with 5b: about 37) |
| analysis and report | Mac | minutes |

## Result: gate cross-validation (2027-01-01; `runs_lrsi/v2/selector/gate_cv.json`; about 35 s of Mac time on battery, user-approved)
**Setup:** out-of-fold over 2,300 `selector_train` tasks at 24 views. 275 fixable failures and 682 unfixable. The out-of-fold replacement was correct on 50.9% of fixable tasks.

| method | accuracy | against the q-weighted vote at 25 (matched) | against ranker only | override rate / precision | failure AUROC | fixable vs correct | **fixable vs unfixable** | positive-gain AUROC |
|---|---|---|---|---|---|---|---|---|
| q-weighted vote at 25 | 0.5883 | — | — | — | — | — | — | — |
| ranker only | 0.5926 | +0.43 (31 / 21, p = 0.21) | — | — | — | — | — | — |
| G0, binary, unfixable masked | 0.5791 | −0.91 (74 / 95, p_holm 0.57) | **−1.35 (47 / 78, p_holm 0.042)** | 32% / 10.8% | 0.939 | 0.938 | **0.373** | 0.709 |
| G1, three-class | 0.5865 | −0.17 (51 / 55) | −0.61 (27 / 41) | 27% / 9.1% | 0.937 | 0.934 | **0.510** | 0.747 |
| G2, expected gain | 0.5861 | −0.22 (54 / 59) | −0.65 (32 / 47) | 24% / 10.6% | 0.783 | 0.738 | 0.497 | 0.632 |

- **None is meaningful** by the preregistered rule (≥ +1.0 point over both, Holm p < 0.05 on each).
- The original gate (G0) is significantly **worse** than ranking alone (p_holm 0.042), confirming the design flaw.
- Training on all three outcomes (G1) or on the replacement's expected gain (G2) **removes the inversion** (fixable vs unfixable 0.37 → 0.50). But it cannot separate fixable from unfixable failures **above chance**, so it removes G0's harm without adding benefit.
- Ranking alone remains the best selector, and it is not significantly better than the matched-compute vote. This is consistent with the `base_fresh` result (+1.0, p = 0.098).
- **Conclusion:** better gate objectives do not recover the selection gap from these features.
