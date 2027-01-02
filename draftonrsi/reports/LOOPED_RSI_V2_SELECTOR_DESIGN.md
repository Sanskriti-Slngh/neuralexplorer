# Learned candidate selector: 35-view analysis and experiment design (2027-01-01, for review; no training)

**Status:**
- The analysis is read-only over the recorded 35-view × 2-loop predictions (`scripts/lrsi_v2_views35_deep.py` → `runs_lrsi/v2/views35_deep.json`; about 2 s of CPU, no model run).
- The selector experiment is **designed only**. Experiments 4–5 stay pending.
- The base model is the frozen 5-pass checkpoint throughout.

## Part A: read-only analysis of the 35-view predictions
- **Baseline:** the q-weighted vote over 35 views at loop 2 scores 0.599; the oracle (some view correct) 0.722.
- **Task outcomes:**
  - 827 tasks correct;
  - **169 fixable failures** (the vote is wrong but a correct minority candidate exists);
  - 384 unfixable failures (no view correct).
- **Families with the most fixable failures:** count_bar 27, colmap 19, cond_recolor 19, select_crop 15, gravity 13, select_pred 13, panel_mirror 11, sym_complete 11, exemplar 10.
- The 8 geometric classes are (k rotations, flip): (0,F) identity, (1,F), (2,F), (3,F), (0,T), (1,T), (2,T), (3,T). Only view 0 keeps the identity colour permutation.

### A1. Which transformations give correct minority answers

| family | P(view correct) by geometric class, (0,F) … (3,T) | correct views per fixable task | where the correct views fall in fixable tasks |
|---|---|---|---|
| **cond_recolor** | 0.007, 0.018, 0.020, 0.015, 0.004, 0.011, 0.016, 0.015 | 1.5 | spread over all classes; almost never the identity |
| **count_bar** | 0.39, 0.35, 0.40, 0.37, 0.44, 0.43, 0.48, 0.34 | **7.3** | spread; the correct answer is common, but a wrong answer is more common |
| **select_crop** | 0.17, 0.20, 0.23, 0.21, 0.28, 0.17, 0.21, 0.19 | 3.9 | spread, slightly more at (0,T) |
| **panel_mirror** | 0.18, 0.14, **0.27**, 0.15, 0.23, **0.24**, 0.25, **0.12** | 4.9 | **concentrated:** 16 at (2,F), 16 at (1,T), 11 at (2,T), **0 at the identity and 0 at (3,T)** |
| boolean (for contrast) | 0.73, 0.84, **0.97**, 0.82, 0.88, **0.96**, 0.81, 0.76 | 13.2 | concentrated at (2,F), (1,T), (0,T) |

- **Reading:**
  - In most families a correct answer comes from a *scattered* subset of views, with no single privileged transformation.
  - In panel_mirror and boolean, some geometric transforms clearly work better, and the identity view is not among the best.
  - In count_bar the problem is not generating the correct answer, which appears in about 7 of 35 views, but a **consistent wrong answer that outvotes it.**

### A2. Is a view's correctness predictable across instances of the same family?
- **Test:** within-task AUROC of a geometric-class prior estimated on the *other* half of the family's tasks (2-fold):
  - **family prior 0.528** overall;
  - **pooled prior 0.519** (no family label, which is not available at inference).
- **Family prior, where it helps:** boolean 0.67, exemplar 0.65, panel_mirror 0.59 and sym_complete 0.59. cond_recolor gets 0.43, count_bar 0.50 and select_crop 0.50.
- **Reading:** which view works is **mostly instance-specific**. It depends on the colour permutation and the grid, not only on the geometry. There is weak family-level regularity in a few geometric families. Since the family is unknown at inference, a fixed transformation prior is **not** a useful selector.

### A3. Are correct minority candidates distinguishable using inference-time information only?
- **Test:** on the 163 fixable tasks with at least one other non-winning candidate, the within-task AUROC of the correct minority candidate against the other non-winning candidates:
  - **max q 0.73**, q-weighted vote 0.72, mean q 0.69, mean q at loop 1 0.67, vote count 0.65, geometric diversity of its views 0.64;
  - loop-1 → loop-2 stability 0.53, the identity view 0.52, number of colours 0.52;
  - **shape and colour consistency with the demonstrations 0.50** (no information);
  - distance to the winner 0.46: correct minority answers are *further* from the winner than wrong minority answers, which tend to be near-misses of it.
- **Against the (wrong) winner:** the correct minority candidate has a higher *mean* q in 47% of tasks and a higher *max* q in 27%. Its vote count is higher in only 5%.
- **Shape and colour rules** inferred from the demonstrations almost never reject the winner (2 of 169 tasks on shape, 0 on colour). They are not useful filters here.
- **Reading:** among the *non-winners*, the correct minority answer is moderately identifiable (AUROC about 0.72). But **separating it from the confident wrong winner is close to chance on the features tested.** This is the core difficulty for a selector, and the reason internal representations are worth testing (Part B ablations).

### A4. Do disagreement, diversity and confidence predict when voting fails?
- **Confidence features predict vote failure strongly.** AUROC for "the vote is wrong", with the direction noted:
  - low q-weighted margin **0.93**;
  - low winner mean q **0.92**;
  - low mean q over all views 0.92;
  - low share of views with q > 0 0.90;
  - high vote entropy 0.80;
  - many distinct candidates 0.79.
- **Among failures, fixable against unfixable:** higher mean q over all views 0.80, higher winner mean q 0.77, larger q-weighted margin 0.74, q > 0 share 0.72. Entropy and candidate count give about 0.45–0.50.
- **Reading:** the model knows *when* the vote is unreliable (AUROC about 0.92). It also partly knows when a failure is *fixable*: fixable failures are more confident than hopeless ones. A selector can therefore decide **when to override** the vote, even if choosing *what* to pick is harder.

## Part B: proposed learned-selector experiment (nothing built or trained)

**Fixed parts:**
- **Frozen base:** the 5-pass checkpoint (EMA); no base-model weight changes.
- **Candidate generation:** 35 seeded views × 2 loops, as recorded. For each view and loop: the decoded grid, unrounded q, the pooled grid-token z_H (d = 256), and the encoder's task vector for that view (d = 256). Smaller view counts use the first 8, 16 or 24 views.

**Selector S_ω:**
- a set scorer over a task's candidates: per-candidate encoders, one self-attention layer across candidates (so candidates are compared with each other), a candidate logit, and a task-level **override gate** (keep the q-weighted vote or override it);
- about 5 × 10⁴ parameters.
- **Input groups, for the ablations:**
  - **F, candidate features:** vote share and rank, q-weighted vote, q statistics at loops 1 and 2 (mean, max, min), stability, geometric diversity, identity flag, distance to the winner, shape and colour consistency, number of colours;
  - **R, internal representations:** the mean of the producing views' z_H at loop 2 and of their task vectors, projected to 32 dimensions;
  - **T, trajectory:** the z_H change and q change from loop 1 to loop 2, per candidate;
  - task-level context for the gate: entropy, number of candidates, the q distribution.

**Training, on permitted training data only:**
- **Data:** ARC-Mini `base` (the training split). A stratified sample of **3,000 tasks** (about 130 per family), candidates generated by the frozen model exactly as at evaluation. 10% is held out for early stopping. Hyperparameters are fixed in advance (AdamW 1e-3, weight decay 1e-4, at most 30 epochs), with 3 seeds.
- **S-sup:** labels from `base` query targets (training labels).
- **S-demo:** **no query labels.** Each visible demonstration of a `base` task is a pseudo-query, predicted from the other demonstrations under the same 35 views; the candidates are labelled by the known demonstration output. This is the variant that can keep learning at deployment.
- **S-sup+demo:** both.
- **Caveat:** `base` tasks were seen in pretraining (familiar instances). The candidate distribution is therefore easier than at evaluation, which is reported.
- **One model serves all view counts:** during training, the number of views is sampled from {8, 16, 24, 35}.

**Independent, fresh evaluation** (`base_val` has informed several design decisions, so it is used only for development from here on):
- **Primary, `base_fresh`:** new instances of the same 23 families (23 × 60 = 1,380), generated by the existing ARC-Mini v3 builder (`scripts/arcmini_gate1.py`) under a **new, recorded seed**. An exact-grid deduplication check against `base` and `base_val` (inputs and outputs) runs before use. It is evaluated **once** per preregistered configuration; no tuning on it. **This needs your approval.**
- **Optional secondary, `lifetime`:** held-out rule structures; evaluator-only, approval needed. It tests whether the selector still helps under unfamiliar rules. It is never used for training or tuning.

**Comparisons:**
- **Baselines:** the **q-weighted vote (primary)**, plain vote, random candidate and oracle.
- **View counts:** 8, 16, 24 and 35.
- **Matched total inference compute:** the selector's overhead (recording z_H and task vectors, the forward pass) is measured in wall time on the same Mac. Each selector at N views is compared with the q-weighted vote at the N′ views of equal total wall time, from the measured curve (8 views 0.109 s per task, 16 0.190, 32 0.373, 35 0.479).
- **Ablations:** F only; R only (plus vote share); T only (plus vote share); F+R; F+T; F+R+T; and a linear F-only model as the simplest learned rule.
- **Also reported:** corrections and overturns (correct → wrong) against the q-weighted vote, per family and per level, the override gate's precision and recall, and selector calibration.

**Success, fixed before any run:**
- **Primary (S-sup, F+R+T):** at **matched total compute**, it beats the q-weighted vote on `base_fresh` by **≥ 2.0 points**, with p < 0.05 (McNemar), at ≥ 2 of the 4 view counts, and no family is worse by more than 3 tasks net.
- **S-demo, the RSI-relevant variant:** it beats the q-weighted vote at p < 0.05 at any view count, at matched compute.
- **Attribution:** ablations are interpreted only if the full model passes.
- **If nothing passes:** "not demonstrated under the tested conditions"; no further tuning on `base_fresh`.

**Compute, Mac only (estimates):**
- candidate and representation generation for 3,000 `base` tasks (35 views; query and demonstrations for S-demo): about 35 minutes;
- `base_fresh` generation and candidates: about 12 minutes;
- selector training: minutes on the CPU.
- **Total about 1 hour, no GPU.** Each stage needs your approval.

## Part C: verified persistent updates, and comparison with conventional continual learning
- **The persistent object** is the selector's weights ω (the base model stays frozen at this stage).
- **The stream** is a fixed, seeded order of unseen tasks: `base_fresh` in 3 orders, families interleaved and blocked (blocked orders test forgetting).
- **Per task:** the selector is first **evaluated on the task's query before any update on that task** (prequential).
- **Then an update is proposed** from the task's *visible demonstrations only:* hold-one-out episodes under the 35 views, with labels from the demonstration outputs, a few gradient steps on ω′, and a small replay buffer of earlier episodes.
- **Verified persistent update** (the RSI mechanism):
  - the separate-process verifier (required before S2) compares ω′ against ω on **reserved demonstrations** of recent tasks (the V role; never queries, never future tasks);
  - it uses a paired, statistical acceptance rule in the style of Task 7V: improvement beyond a margin, non-inferiority on retention;
  - it accepts and commits (S0 `VersionStore`, exact revert) or rejects;
  - only discrete decisions (accept or reject) return to the learner.
- **Conventional continual-learning comparison,** on the same stream, data, steps and compute:
  - **frozen** S-demo: no updates;
  - **unverified continual learning:** every proposed update applied, with the same replay;
  - optionally **continual learning + EWC;**
  - **verified updates,** as above.
- **Metrics:**
  - prequential accuracy on *future* queries;
  - **forgetting:** re-evaluating early-stream tasks' queries at the end;
  - the number and share of accepted updates;
  - verifier and update compute;
  - regressions introduced by accepted updates.
- **What this would show:** whether verification makes self-updates *safer* (less forgetting, fewer regressions) or *better* (higher future accuracy) than ordinary continual learning at the same compute. This is the N2-style question of the design, at the smallest scale.
- **Later step:** the same propose, verify, persist loop extends to edits of the base model proposed by the improvement head (experiment 6).

## Decisions needed from you
1. Approve generating `base_fresh`: fresh instances of the 23 families from the ARC-Mini v3 builder under a new seed, with the deduplication check. Also decide whether to add `lifetime` as a secondary, unfamiliar-rule evaluation.
2. Approve the selector experiment stages (candidate generation on `base`, then training, then the single evaluation on `base_fresh`) with their Mac budgets.
