# View-selection study: read-only analysis and a proposed learned-selector experiment (2027-01-01)

**Status:**
- The analysis is read-only over the recorded predictions of experiments 1–3 (`scripts/lrsi_v2_selection_analysis.py` → `runs_lrsi/v2/selection_analysis.json`; about 1 s of CPU, no model run).
- The selector experiment is **proposed only**: no training, no GPU. Experiments 4–5 stay pending.

**Setting:**
- The 8-views × 2-loops strategy on all 1,380 `base_val` tasks. Candidates are the distinct loop-2 answers of the 8 views.
- **Oracle (some candidate correct) 0.655; vote 0.557; gap 0.098** (135 tasks).
- **Task types:**
  - all candidates wrong: 476 (34%), which no selector can fix;
  - a single candidate that is correct: 384 (28%);
  - **mixed**, with at least one correct and one wrong candidate: 520 (38%). Only these can be helped by selection.
- All features are label-free (computable at deployment). Rules R0–R7 were fixed before looking at results. The per-family rule choice is 2-fold cross-validated over tasks.

## 1. Within-task confidence ranking (on the 520 mixed tasks)

| feature of a candidate | within-task AUROC (correct against wrong candidates) | picks a correct candidate (top-1) |
|---|---|---|
| **q-weighted vote** (Σ σ(q) over its views) | **0.871** | **0.787** |
| support over the 16 (view, loop ≤ 2) predictions | 0.843 | 0.756 |
| max q at loop 2 | 0.843 | 0.721 |
| stability-weighted vote | 0.838 | 0.744 |
| vote count | 0.831 | 0.740 |
| mean q at loop 2 / loop 1 | 0.734 / 0.728 | 0.577 / 0.575 |
| loop-1 → loop-2 stability | 0.633 | 0.508 |
| confidence change q₂ − q₁ | 0.628 | 0.458 |
| long-run stability over 16 loops (needs 8× the compute; reference only) | 0.640 | 0.498 |

- **Reading:** correctness *is* predictable within a task. **Agreement weighted by confidence** is the best label-free ranker (AUROC 0.87). Confidence alone is weaker when averaged (0.73), and better as a maximum (0.84).
- **Stability and confidence change carry little** (0.63), and long-run stability over 16 loops adds nothing, consistent with the loops being frozen.

## 2. Where the correct answer sits when the vote is wrong (135 tasks)
- **Unique answer** (given by one view only): **52 (39%)**.
- **Second most common:** **51 (38%)**.
- **Tied with the winner** (lost the tie-break): **32 (24%)**.
- **Correct candidate's vote count:** 1 view 64, 2 views 46, 3 views 20, 4 views 5. The winner often has 4–6 votes.
- So the correct answer is usually a minority, not a near-miss. Better tie-breaking alone could fix up to 24% of the gap.

## 3. Trajectory stability, confidence change, agreement
- Across all candidates, pooled over tasks, AUROC: q-weighted vote 0.952, support 0.919, count 0.910, max q 0.931, stability 0.772, Δq 0.678.
- **Within tasks** (what selection needs; §1): **agreement and max confidence predict correctness; stability and confidence change barely do.**

## 4. Do different families need different selection rules?
- **Descriptively, the best rule differs by family:**
  - q-weighted vote is best for sym_complete (0.42 → 0.63) and colmap;
  - max-q is best for count_bar, exemplar, panel_mirror and boolean (0.88 → 1.00);
  - support is best for select_crop, select_pred and objwise.
- **But choosing the rule per family, cross-validated, gives 0.571** (32 gained / 13 lost against the vote, p = 0.007). That recovers 14.1% of the gap, **no better than the single q-weighted rule** (17.8%).
- **With 60 tasks per family, family-specific rules do not beat one shared rule out of sample.** Families differ mainly in **oracle headroom:**
  - count_bar 0.43 against 0.73, sym_complete, colmap, exemplar and select_crop: large;
  - seq2, legend, repeat_k and cond_recolor: none, since the right answer is never generated.

## 5. How much of the 9.8-point gap simple deployable rules recover

| rule (fixed in advance) | accuracy | share of gap recovered | against vote (gained / lost, p) |
|---|---|---|---|
| R0 vote | 0.557 | 0 | — |
| **R3 q-weighted vote** | **0.575** | **17.8%** | **39 / 15, p = 0.0015** |
| R4 support over loops 1–2 | 0.563 | 5.9% | 18 / 10, p = 0.18 |
| R5 vote, then mean q | 0.560 | 3.0% | 11 / 7, p = 0.48 |
| R6 stability-weighted vote | 0.559 | 1.5% | 10 / 8 |
| R7 vote if repeated, else max q | 0.560 | 3.0% | 11 / 7 |
| R2 max of max q | 0.550 | −7% | 48 / 58 |
| R1 max of mean q | 0.496 | −63% | 50 / 135 |
| per-family rule choice (2-fold CV) | 0.571 | 14.1% | 32 / 13, p = 0.007 |

- **Reading:** simple rules recover **at most about 18%** of the gap (+1.7 points). Confidence on its own *hurts* (R1): it is informative only when combined with agreement.

## 6. Could demonstration consistency give label-free feedback for a selector?
- **Available now** (identity view, the 373 experiment-3 tasks, before refinement; not a random sample):
  - the share of visible demonstrations the model reproduces hold-one-out predicts query correctness with **AUROC 0.81**; negative demonstration loss gives 0.81. On the same tasks, q gives 0.87;
  - **P(query correct | all 3 demonstrations reproduced) = 0.75** (n = 51), against **0.22** otherwise.
- **Reading:** demonstration consistency is a strong *task-level* correctness signal computed from visible data only, with no query label. It comes close to the learned Q-head without being trained for it.
- **Not yet measured:** whether it discriminates *between views within a task*, which is what selection needs. That requires running the hold-one-out demonstrations under each of the 8 views, about 7 Mac minutes of inference (§7, step 0).
- **Why it matters for learning:** it provides **labels without query labels.** Each visible demonstration can be treated as a pseudo-query (context = the other demonstrations), with its known output labelling the candidates. That is a self-supervised training signal available at deployment.

---

## 7. Proposed learned-selector experiment (for review; nothing run)

**Selector S_ω:** a small permutation-invariant scorer over a task's candidates: a 2-layer MLP on per-candidate features, then a softmax within the task. It chooses top-1 and top-2 answers. It adds about 10⁴ parameters and does not touch the base model.

**Candidate features (label-free):**
- those of §1: count, q statistics at loops 1 and 2, Δq, stability, support, the identity flag;
- **per-view demonstration consistency** (the hold-one-out exactness and loss of each view's reasoning on the visible demonstrations, aggregated over the views giving the candidate);
- cheap **task-consistency checks** on the candidate grid: an output shape consistent with the demonstrations' input → output shape relation, and colours that appear in the demonstration outputs or the query input.

**Training regimes** (two, compared; this is the RSI-relevant comparison):
- **S-sup:** query labels of ARC-Mini **`base` training tasks** (legitimate training labels). A fixed sample of 3,000 `base` tasks, with candidates generated by the 5-pass model exactly as at evaluation.
- **S-demo:** **no query labels at all.** Episodes are built from visible demonstrations only: each demonstration becomes the target, the others the context, and candidates are labelled by the known demonstration output. This signal is available at deployment on any task.
- **Caveat:** `base` tasks were seen in pretraining, so S-sup's candidate distribution is more accurate than `base_val`'s. S-demo sees each task's own difficulty. This shift is one reason to compare the two.

**Independent evaluation:**
- All 1,380 `base_val` tasks, **never used for training, tuning or model selection**. S_ω's hyperparameters are fixed in advance and early stopping uses a held-out part of the `base` tasks.
- Reported per family and per level. Paired McNemar against the vote and against R3.

**Matched-compute controls:**
1. **Same candidates, no extra compute:** R0 vote, R3 q-weighted vote, a random candidate, and the oracle.
2. **Same extra compute spent on more views:** per-view demonstration consistency costs about 3 demonstrations × 8 views × 2 loops, roughly 3× the 8×2 query pass. The control spends that measured wall time on more views instead (for example 24–32 views × 2 loops, with R0 and R3). If more views are as good, the selector is not worth its compute.
3. **Ablations:** S-sup and S-demo without the demonstration-consistency features, and without the task-consistency features.

**Success (fixed before any run):**
- S_ω recovers **≥ 35% of the gap** (≥ +3.4 points over the vote) on `base_val`, with p < 0.05;
- **and** it beats both R3 and the more-views control at matched measured wall time;
- **and** no family is worse than the vote by more than 2 tasks net.
- The S-demo result is reported whether or not S-sup succeeds. If no version passes: "not demonstrated under the tested conditions".

**Steps and Mac compute (estimates; no GPU):**
- **Step 0, read-only:** per-view hold-one-out demonstration consistency on all 1,380 `base_val` tasks (about 7 min). This answers §6 *within task* before anything is trained.
- **Step 1:** candidates and features for 3,000 `base` tasks (query and demonstrations, about 20 min).
- **Step 2:** train S-sup and S-demo (seconds to minutes, CPU).
- **Step 3:** the more-views control on `base_val` (about 6 min).
- **Total about 35–40 Mac minutes**, under a ledger-anchored cap as before.

## 8. Pathway to persistent self-improvement
- **The selector as the first self-improving component:** S_ω is a small, separate, persistent module. S-demo's training signal (demonstration hold-one-out correctness) is **label-free and available on every new task**. Its weights can therefore be **updated online after each task**: the visible demonstrations give new labelled episodes.
- **Each update is a candidate persistent edit.** It is accepted only if the **separate-process verifier** (required before S2) confirms it on held-out demonstrations in the V/E roles, and it is committed through the S0 `VersionStore` with exact revert. That is the smallest complete instance of the RSI loop: propose an edit from experience, verify it independently, persist it.
- **First self-improvement test:** a frozen S-demo selector against an online-updated one, on a stream of `base_val` tasks in a fixed order, with accuracy on *future* tasks (never on tasks already used for updates). This is the design's N2-style comparison at small scale.
- **Toward the improvement head:** the selector's outputs (which views are right, which families are never generated, where demonstration consistency fails) become inputs for the learned improvement head (experiment 6), which proposes edits to the *base model*.
- **Constraint:** D5 (no pseudo-labels into base-model training) stays in force unless you change it. Selector learning uses demonstration labels, which are real visible labels, not pseudo-labels of queries.

## Step 0: preregistration (2027-01-01, approved by the user; written before the run)
**Scope:** read-only, at most 600 Mac-s on AC power, no training. Experiments 4–5 and selector training stay pending.

**Measurement:** `scripts/lrsi_v2_demo_consistency.py`.
- For every `base_val` task, each visible demonstration j is predicted from the **other two** (j excluded from its own context by index; asserted).
- Under the same 8 seeded views and 2 loops as the candidates.
- Per view: leave-one-out exactness and loss at loop 2, averaged over the 3 demonstrations.
- **Candidate features:** dc_exact and dc_loss, averaged over the views giving the candidate (also the max over views, and the sum).
- **Compute:** timed in the same run (32 tasks): the 8×2 query pass, 16×2 and 32×2 query passes, and the demonstration-consistency pass. The extra cost is expressed as an equivalent number of added views.

**Analyses, fixed now** (all reported separately for the 520 mixed tasks and for all 1,380 tasks):
1. Within-task AUROC of dc_exact and of −dc_loss for candidate correctness.
2. **Added information beyond the q-weighted vote (R3):**
   - (a) among within-task candidate pairs that R3 orders wrongly, how often dc orders them correctly;
   - (b) three combination rules, defined here before any result: **R8** = R3 × (0.5 + dc_exact); **R9** = dc_exact first, R3 as tie-break; **R10** = R3 first, dc_exact as tie-break. Plus the same three with −dc_loss in place of dc_exact (R8L, R9L, R10L).
3. On the 135 vote misses: how often the correct candidate has the highest dc (strictly, or tied), and how often R8–R10 pick it.
4. **Overturns:** on tasks where the vote is right, how many each rule changes to a wrong answer. Reported as gained / lost against the vote and against R3, with McNemar tests.
5. Loss against exactness: AUROC and rule accuracy, dc_loss against dc_exact.
6. The measured extra seconds per task, and the equivalent number of additional views from the 8 / 16 / 32-view timing curve.

## Step 0: results (2027-01-01)
**Run:** all 1,380 tasks in **466 of the 600 approved Mac-s** (ledger-anchored cap 7,834 s; ended at 7,700). No training.
- Each evaluated demonstration was excluded from its own context (asserted for every demonstration).
- Data: `runs_lrsi/v2/eval_full/demo_consistency.jsonl` (per task: per view and per demonstration, exactness and loss); `demo_consistency_timing.json`.
- Analysis: `scripts/lrsi_v2_step0_analysis.py` → `runs_lrsi/v2/selection_step0.json`.

**1. Within-task AUROC for candidate correctness** (the 520 mixed tasks; within-task values are only defined where a task has both kinds of candidate):

| feature | within-task AUROC | pooled AUROC, mixed tasks | pooled AUROC, all tasks |
|---|---|---|---|
| demonstration exactness (mean over the candidate's views) | 0.649 | 0.669 | 0.834 |
| −demonstration loss (mean) | 0.680 | 0.622 | 0.812 |
| demonstration exactness (best view) | 0.731 | 0.734 | 0.866 |
| **−demonstration loss (best view)** | **0.830** | 0.680 | 0.850 |
| q-weighted vote (R3), for comparison | **0.871** | 0.872 | 0.952 |
| vote count, for comparison | 0.831 | 0.878 | 0.910 |

- Pooled values over all tasks are inflated by differences in difficulty *between* tasks. For selection only the within-task column counts.

**2. Information beyond the q-weighted vote:**
- **Pairs R3 orders wrongly** (183 pairs of a correct and a wrong candidate, the wrong one scored ≥ by R3): −demonstration loss orders **64%** of them correctly; demonstration exactness 44%, with 35% ties.
- **The preregistered combinations add almost nothing over R3** (all 1,380 tasks):

| rule | accuracy | gap recovered | against vote (gained / lost) | against R3 (gained / lost, p) |
|---|---|---|---|---|
| R3 q-weighted vote | 0.5746 | 17.8% | 39 / 15 | — |
| **R8** R3 × (0.5 + demonstration exactness) | **0.5768** | **20.0%** | 46 / 19 | 10 / 7, p = 0.63 |
| R8L R3 × exp(−demonstration loss) | 0.5761 | 19.3% | 42 / 16 | 4 / 2, p = 0.69 |
| R10 / R10L R3, then demonstration tie-break | 0.5746 | 17.8% | 39 / 15 | 0 / 0 |
| R9 / R9L demonstration first, then R3 | 0.494 / 0.478 | −65% / −82% | 65 / 153, 71 / 181 | 39 / 151, 48 / 182 |
| demonstration consistency only (exactness / loss) | 0.478 / 0.478 | −81% / −82% | 58 / 167, 71 / 181 | — |

**3. Correct minority answers when the vote is wrong (135 tasks):**
- The correct candidate has the highest −demonstration loss **strictly in 71 (53%)**. It has the highest demonstration exactness strictly in 49 (36%) and tied in 45.
- Rules led by demonstration consistency pick the right answer in 58–71 of these 135, against 39 for R3.

**4. Overturned correct answers** (769 tasks where the vote was right):
- demonstration consistency only: **167 (exactness) and 181 (loss)**; R9 / R9L: 153 / 181;
- against **15 for R3**, 19 for R8 and 16 for R8L.
- Demonstration consistency recovers many minority answers, but it overturns far more correct majority answers than it fixes.

**5. Loss against exactness:** demonstration **loss is more informative** than exact demonstration accuracy.
- Within-task AUROC 0.68 against 0.65 (mean over views), 0.83 against 0.73 (best view).
- 64% against 44% of R3's misordered pairs.
- On its own, though, it overturns even more correct answers.

**6. Compute (measured in the same run, 32 tasks, MPS):**
- The demonstration-consistency pass takes **0.292 s per task, 2.67× the 8×2 query pass** (0.109 s). 16×2 takes 0.190 s and 32×2 0.373 s.
- At a marginal 0.011 s per extra view, the demonstration pass costs the same as **about 27 additional views** (roughly 35 views × 2 loops in total).

**Reading (no new experiment started):**
- Demonstration consistency carries **real but mostly redundant** within-task information. Its best form (the best view's leave-one-out loss, AUROC 0.83) is no better than the vote count (0.83) and below the q-weighted vote (0.87).
- It identifies a correct minority answer in about half of the vote misses, but would overturn about 22–24% of correct answers if used alone. The preregistered combinations add **+0.2 points, not significant** (10 / 7 against R3).
- At the price of about 27 extra views, the fixed-rule evidence does **not** justify it yet. Whether a *learned* selector could use it nonlinearly, or whether spending the same compute on about 35 views simply does better, is untested. The more-views accuracy has not been measured; only its timing has.

## More-views control: 35 views × 2 loops (2027-01-01)
**Run:** read-only, all 1,380 tasks, 661.5 s of the 720 s cap (0.479 s per task), no training.
- The views are the same seeded list extended, so the first 8 are exactly Phase A's. This run's 8×2 vote reproduces Phase A exactly (0.5572, 0 disagreements).
- Data: `runs_lrsi/v2/eval_full/views35.jsonl`. Analysis: `scripts/lrsi_v2_views35_analysis.py` → `runs_lrsi/v2/views35_analysis.json`.

| views × 2 loops | vote | q-weighted vote | oracle (some view right) | selection gap (oracle − q-weighted) |
|---|---|---|---|---|
| 8 | 0.557 | 0.575 | 0.655 | 0.080 |
| 16 | 0.571 | 0.594 | 0.687 | 0.093 |
| 24 | 0.576 | **0.599** | 0.712 | 0.113 |
| 35 | 0.581 | **0.599** | 0.722 | 0.122 |
| 8 + demonstration consistency (R8), the same compute as 35 views | — | 0.577 | 0.655 | — |

**Paired comparisons (McNemar):**
- **Matched compute:** 35×2 q-weighted vote against 8×2 R8 (with demonstration consistency): **47 gained / 16 lost, p = 0.0001, +2.3 points.**
- **Matched compute, plain vote:** 35×2 vote against 8×2 R8: 41 / 35, p = 0.57. No difference.
- 35×2 q-weighted vote against 8×2 R3: 49 / 15, p < 0.001.
- 16×2 q-weighted vote against 8×2 R3: 42 / 15, p = 0.0005 (+2.0 points), at measured 1.7× the 8×2 query time, **cheaper than demonstration consistency**.
- 35×2 vote against 8×2 vote: 51 / 18, p = 0.0001.

**Reading:**
- **At matched compute, spending the demonstration-consistency budget on more views is better:** +2.3 points with the q-weighted vote.
- **Accuracy saturates at about 24 views** (0.599), but the **oracle keeps rising** (0.655 → 0.722), so the **selection gap widens to 12.2 points at 35 views.** More views generate more correct answers than any simple rule can pick.
- **Per family:**
  - the largest gains over 8×2 R3 are exemplar 0.35 → 0.48, colmap 0.47 → 0.57, select_crop 0.23 → 0.32 and panel_mirror 0.28 → 0.35;
  - **cond_recolor's oracle rises from 0.07 (8 views) to 0.32 (35 views)** while its selected accuracy stays 0. Some "never generated" answers do appear with enough views, but are never picked;
  - count_bar's oracle is 0.85 against 0.40 selected.
- Experiments 4–5 and selector training remain pending.
