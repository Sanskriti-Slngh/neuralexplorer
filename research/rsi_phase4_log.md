# Latent RSI, Phase 4: running log

Plan: `research/rsi_phase4_plan.md`, approved 2026-12-21 with additions: a strong conventional online-mixture baseline after Jerfel et
al. (writable priors, no self-modifying neural editor) with compute and memory matched, not just parameters; achievable adaptation kept
apart from the privileged oracle; untouched final evaluation families; the editor-swap experiments kept; no rule changes after results;
stop before any further redesign. Started 13:02 on 2026-12-21. The session stalled for about 8 hours (nothing ran) before 21:00.

Code: `experiments/rsi/p4_tasks.py`, `p4_model.py`, `p4_pretrain.py`, `p4_train.py`, `p4_eval.py`, `p4_refs.py`. Results: `results/rsi/p4/`.

## Decisions made before any network was trained on Phase 4 tasks

1. **Families** as planned. Kinds and scales: `p4_tasks.py`; every kind has E[y^2] = 4 (checked, 3.84 to 4.13).
   **Final kinds, untouched until the very end:** `relu-tanh`, `tree-oblique`, `sine-relu`, `axis-lines`, `three-lines`. They are evaluated
   once, after everything else, and no decision uses them.
2. **No linked streams in Phase 4** (the plan said "switch, or linked"): nonlinear families do not have a natural shared hidden plane.
   Training streams are `switch` streams of `relu`, `tree`, `sine`, `line` and `plane` families.
3. **Fresh reference:** a Gaussian process (RBF) tuned on training kinds only. The plan's "small MLP fitted by gradient steps" is
   dropped (a GP is the stronger fresh learner on 10 points and needs no tuning of a training schedule).
4. **The "told the family" comparison, made computable.** The plan compared late gains, but the told learner has no history, so its late
   gain is zero by construction. Defined instead (all early errors = mean error after 1 to 3 probe examples):
   - *testable kind:* (GP early − told early) / GP early ≥ 0.05;
   - *share of the told gap closed* by a model after 12 tasks: (early(0) − early(12)) / (early(0) − told early), using the model's own
     fresh early error early(0);
   - *remaining gap:* (early(12) − told early) / early(0).
5. **Achievable reference** (reported only, no rule uses it): knows the kind, estimates the family's structure from its earlier tasks
   (type-II maximum likelihood, 4 restarts; exact model averaging over all depth-2 tree skeletons). Not computed for `tree-deep`,
   `mixture`, `tree-oblique`, `axis-lines`, `three-lines`. A smoke test showed this estimator overfitting `relu-wide` and `sine-two` (worse
   than a fresh learner); wherever it is worse than the GP, the achievable level is reported as unknown, not as a ceiling.
6. **Entry check:** fresh settled error (after 10 probe examples, no history) at most max(0.15, 1.25 × the GP's) on every training kind.
7. **Step A readings** (P3 = Phase 3 architecture, MoS = mixture of strategies, OM = online mixture, B6 = hand-coded), on testable
   development kinds, using the gain after 12 tasks in points of the model's own fresh early error:
   - "P3 within 2 points of B6" on every testable development kind (seed mean) → the architecture still relies on given structure.
   - "MoS beats P3": MoS's 95% interval above P3's on at least 2 testable development kinds, in all 3 seeds.
   - "Strategies transfer": P3 or MoS closes at least 50% of the told gap on at least 2 testable development kinds, in all 3 seeds.
   - No testable development kind → stop.
8. **Step B trigger (as approved; point estimates):** on at least 2 testable development kinds, in all 3 seeds, the better of P3 and MoS
   closes less than 50% of the told gap **and** has a remaining gap of at least 0.10. OM is reported next to them but is not part of the
   trigger (it was added after the trigger was approved).
9. **Budget matching:** MoS, OM and the bank all run M = 4 slots plus a fresh learner side by side (5 recursive-least-squares paths) on the
   same frozen backbone, with the same lifetime state (slot adapters, covariances, means, counts); measured CPU time per step and state
   size are reported for every model. P3 runs 2 paths; the Transformer's state grows with the stream.
10. **Backbones:** pretrained on single tasks of the training kinds, each with a fresh structure (never a family), 4,000 steps, seeds 0, 1,
    2 and 9. Fresh error after 10 examples: 0.27, 0.25, 0.24, 0.25.
11. **Cost fix before training:** the multi-slot forward pass ran its end-of-task write twice per position (for queries and for the next
    example); it now runs once and is shared (identical results). Seconds per 1,000 steps, one job alone: P3 318, MoS 220, OM 616, bank 677,
    Transformer 250. Trained weights: P3 14,294, MoS 5,515, OM 5,515, bank 27,854, Transformer 135,233. Lifetime state, floats: P3 4,989;
    MoS, OM and bank 12,105 each (equal by construction); the Transformer keeps every past example.
12. **Tests:** `test_p4.py` 5 passed (told = exact Bayes; the mixture oracle identifies its component; training targets match their
    families; the bank equals OM at initialisation; every model runs the evaluation).
13. **No learning-curve evaluations this phase** (cost); every checkpoint is kept every 2,500 steps, so curves can be computed later.
14. **Stage A0 passes; Step A started:** job list `experiments/rsi/p4_jobs_stepA.txt` (tuning 3 rates × 4 model families on seed 9; P3, MoS,
    OM, Transformer at 3 seeds × 20,000 steps with the tuned rate; B6 and the references at evaluation only). Projected 8 to 9 hours.

## Step A result (05:16, 2026-12-22). Output: `results/rsi/p4/report_A.txt`, `verdicts_A.json`

- All 12 runs, tuning and evaluations finished with no failures. Chosen rates: P3 0.003, MoS 0.003, OM 0.0003, Transformer 0.003.
- Every development kind is testable (told gap 33 to 55%).
- Entry: MoS, OM and the Transformer pass. **P3 fails** (fresh settled `sine` error 0.35 against the 0.32 limit). B6 fails (by design: it
  is Gaussian on raw inputs).
- Readings: P3 is not within 2 points of B6; MoS beats P3 only on `tree-deep` (not met); neither closes 50% of the told gap anywhere.
- **Step B trigger met** on all four development kinds (the better of P3 and MoS closes 15 to 26% of the told gap, remaining gap 0.24 to
  0.53). It also holds on MoS alone, so P3's entry failure does not change it. **Step B starts automatically.**
- **Two measurement bugs found after Step A, before any Step B run; neither touches training, the trigger or a rule:**
  1. The matched probe was reversed (the fresh learner was given the experienced one's leftover error), so it read about 0 everywhere.
     Fixed: the experienced learner gets the fresh learner's leftover error, as in Phase 2.
  2. The editor swap disabled the multi-slot models' sticky slot weights (the swapped state looked like "no previous task"), so MoS's
     swap read exactly 0 and OM's was understated. Fixed by testing "a previous task exists" with the task count instead of the "task in
     progress" flag; this is the same condition in normal running (checked: MoS seed 0's validation loss recomputes to 0.5187, as logged).
  All Step A models are re-evaluated with the fixed code (files `eval2.pt`); `report_A.txt` keeps the original numbers.

## Step B success criteria, fixed now (before any Step B training)

Models: the bank (M = 4), the bank with M = 1, the bank with fixed features; 3 seeds × 20,000 steps; the rate tuned for the bank (3 rates,
5,000 steps, seed 9) and shared by both ablations. The bank succeeds only if, **in all 3 seeds**:
1. it passes the entry check (rule 6);
2. no harm after a switch: on every testable development kind, averaged over the three old kinds, announced early harm below 5% of fresh
   early error and unannounced settled harm below 0.05;
3. it closes at least 50% of the told gap on at least 2 testable development kinds (Step A's best was below 50% on all four);
4. on those kinds its gain after 12 tasks has a 95% interval entirely above both MoS's and B6's for the same seed index (B6 has one run);
5. the one-slot swap puts at least half of the bank's strategy effect in a single slot, on those kinds (strategy effect = early error with
   a fresh bank minus with the experienced bank, experienced knowledge; slot effect = the same with only slot j experienced).
Readings: bank ≈ OM (within 2 points of gain on every kind) → the learned editor adds nothing over conventional writes. Bank ≈ bank with
M = 1 → the bank is not what helps. Bank ≈ bank with fixed features → the writable features are not what helps.
**The final kinds are evaluated once, after Step B, for every model; no decision depends on them.**

## Step B result (16:42, 2026-12-22). Output: `results/rsi/p4/report_B.txt`, `verdicts_B.json`; final kinds `report_final.txt`

- All 56 jobs finished with no failures. Bank rate tuning: 0.0003 / 0.001 / 0.003 → validation 0.519 / 0.525 / 0.515; chose 0.003 (shared
  by both ablations). At the user's request the runner ran at most 2 jobs from about 12:30 to 14:24 (a cap file `max_jobs` was added to
  `p2_run.py`; restarting the runner sent bankfix seed 2 back to its step 7,500 save). No result depends on this.
- The report for Step B reads the Step A models from `eval2.pt` (the fixed probe and swap); their within-task errors are unchanged.
- **The bank does not succeed:** criterion 1 fails (fresh settled `sine` 0.32 to 0.34 > 0.319), criterion 2 fails (unannounced settled harm
  up to 0.059 on `tree-deep`), criterion 3 fails (at most 31% of the told gap); 4 and 5 not reached.
- Readings: bank ≠ OM (bank 4 to 14 points better everywhere; the two use different tuned rates); bank ≠ M = 1 (M = 1 collapses);
  bank vs fixed features within 2 points on 8 of 9 kinds (`sine` +3.3), so the rule reads "differs" on one kind only.
- Final kinds evaluated once; no model reaches 50% of the told gap on any of them.
- Findings: `research/rsi_phase4_findings.md`. Stopped before any redesign, as instructed.
