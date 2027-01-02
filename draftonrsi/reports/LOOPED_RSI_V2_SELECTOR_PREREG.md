# Learned candidate selector: preregistration (2027-01-01, written before any candidate generation, training or evaluation)

**Approved by the user:**
- generate `base_fresh` as the independent evaluation set, with `lifetime` staying sealed;
- the selector experiment on the Mac, on AC power, under a **3,600 s cumulative cap**, anchored in the v2 Mac ledger as `selector_budget`, cap_abs 11,961.9 s;
- no GPU, no persistent updates, no verifier implementation; experiments 4–5 stay pending.

**Frozen base:** `runs_lrsi/v2/v1/base_v2_c.pt` (EMA). No base-model weight changes.

## Data
- **Source:** the ARC-Mini v3 generator (`draftonrsi_arc/.../srsi_arcmini`, imported read-only), with the dataset's recorded exclusions re-applied. Written to `data/arcmini_v3_fresh/` with sha256s.
- **Checks passed before use:**
  - regenerating 69 `base_val` episodes with their original keys reproduced them exactly (same generator, same exclusions);
  - every new episode was de-duplicated against `base`, `base_val` and each other, by content hash and by exact (query, target). 4 and 9 duplicates were dropped.
- **`base_fresh`:** 23 families × 60 = 1,380, keys ("base_fresh", i). **Single-use evaluation set:**
  - its candidates are generated from the visible files only;
  - its targets are read once, by the final evaluation script, which refuses a second run;
  - no decision is taken after seeing its results.
- **`selector_train`:** 23 × 150 generated, keys ("selector_train", i). A **fresh selector-training partition the backbone has never seen** (amendment 1). 10% of the tasks used are held out, stratified by family, as the validation split for early stopping, the gate threshold and baseline thresholds.
- **`base_seen`:** a small sample of ARC-Mini `base` (seen in pretraining), used only for the distribution-mismatch check.

## Amendment 1: the distribution mismatch
- **The mismatch:** the backbone was trained on `base`, so candidates on seen tasks are easier. Training the selector on fresh `selector_train` instances removes this mismatch by construction.
- **It is measured, not assumed.** Label-based candidate statistics are compared between `base_seen` and `selector_train` (both training data):
  - q-weighted-vote accuracy, oracle, fixable-failure rate;
  - the candidate count and q distributions.
- Label-free distribution statistics of `base_fresh` are compared with `selector_train` only at the final evaluation.

## Candidates and features
- 35 seeded views × 2 loops: `augmentations(35, seed_of("v2-eval-views", uid))`, as before. View counts 8, 16, 24 and 35 use the first N.
- Per view and loop: the grid, unrounded q, pooled grid-token z_H, and the encoder's task vector. Features are defined in `srsi_lrsi/selector.py`:
  - **B**, always: vote share, q-weighted vote share;
  - **F**, candidate;
  - **R**, representation;
  - **T**, trajectory;
  - task context for the gate.

## Models
- **Proposed set model (`SetSelector`):** per-candidate MLP, one self-attention layer across candidates, a candidate score and an override gate.
- **Training, fixed now:**
  - AdamW, lr 1e-3, weight decay 1e-4, batch 64 tasks, at most 30 epochs, early stopping after 4 epochs without improvement in validation loss;
  - **3 seeds, averaged as an ensemble** (mean log-softmax score, mean gate probability);
  - trained on all four view counts at once (each task contributes its 8-, 16-, 24- and 35-view candidate sets);
  - the **gate threshold τ** is chosen on the validation split by decision accuracy, then frozen.
- **Variants:**
  - **S-sup:** query labels of `selector_train`.
  - **S-demo:** no query labels. Demonstration pseudo-queries (each demonstration predicted from the other two; never in its own context), labelled by the demonstration outputs.
- **Decision modes (amendment 4):**
  - **both:** the gate decides whether to override the q-weighted winner; the learned score picks the replacement among the other candidates;
  - **rank:** the learned score over all candidates, no gate;
  - **gate:** the learned gate plus a rule replacement (the max-q non-winner).
- **Input ablations:** F, R, T, F+R, F+T, F+R+T (each always with B).
- **Simple statistical baselines (amendment 2):**
  - **B1, a conditional-logit scorer:** linear on B+F, softmax within the task, trained the same way;
  - **B2, a threshold rule:** override if the winner's mean q is below τ₁ (τ₁ chosen on validation), then pick the max-q non-winner;
  - the q-weighted vote (**the primary baseline**), plain vote, random candidate and oracle.

## The single primary comparison (amendment 6), fixed now
- **S-sup, F+R+T, mode "both", at 24 views**, against the **q-weighted vote at matched total inference compute**: N′ views, where N′ is the view count whose measured generation time (timing pass, `selector_train` tasks) equals the selector's generation time at 24 views plus its measured per-task forward time.
- N′ is computed from the timing and recorded before evaluation. The primary qvote baseline uses the first N′ views.
- **Metric:** exact accuracy (top-1) on all 1,380 `base_fresh` tasks. **Test:** two-sided exact McNemar.
- **Success:** **+2.0 points or more, with p < 0.05**, and no family worse than the baseline by more than 3 tasks net.

## Secondary comparisons (Holm–Bonferroni over the set, family-wise α = 0.05), each against the q-weighted vote at matched compute
1–3. S-sup F+R+T "both" at 8, 16 and 35 views.
4. S-demo F+R+T "both" at 24 views.
5–6. S-sup F+R+T in "rank" and "gate" modes at 24 views.
7–11. S-sup "both" at 24 views with inputs F, R, T, F+R and F+T.
12–13. B1 and B2 at 24 views.

**Reported for every configuration (amendment 5):**
- accuracy;
- the **percentage of oracle headroom recovered**, (acc − qvote) / (oracle − qvote);
- **corrections and regressions** against the q-weighted vote;
- per family and per level;
- matched-compute N′;
- measured wall time.

## Separately measured components (amendment 3), on `base_fresh`, primary model
- **Vote-failure detection:** AUROC of the gate probability for "the q-weighted winner is wrong".
- **Fixability prediction:** AUROC of the gate for fixable failures against correct winners, and against unfixable failures.
- **Replacement ranking:** on fixable failures, the share where the learned score ranks a correct candidate first among the non-winners, and the within-task AUROC.

## Budget and priority (amendment 8)
**Order:**
1. the timing pass;
2. `base_fresh` candidates;
3. `selector_train` candidates;
4. training and evaluation of the primary configuration plus the cheap secondaries;
5. then `selector_demo` and S-demo;
6. then `base_seen`, for the mismatch check.

**Scaling rule, applied after timing** (c = measured seconds per task at 35 views):
- K (tasks per family in `selector_train`) = min(100, ⌊(remaining − 1,380·c − 600 − reserves) / (23·c)⌋), where 600 s is reserved for training and evaluation.
- The reserves cover `selector_demo` (12 tasks per family × 3 demonstrations) and `base_seen` (10 per family).
- **If the budget is short:** drop `base_seen` first, then `selector_demo`, then reduce K (minimum 40 per family).
- Every part is ledger-guarded, stops itself before the cap, and is resumable.
