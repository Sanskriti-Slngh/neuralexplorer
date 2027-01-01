# S1 diagnostic: backbone or adaptation? Preregistration (2026-12-31, written before any diagnostic run)

**Approved by the user:** 8 ARC-AGI-1 training tasks, four adaptation conditions, Mac only, the existing 40k-step checkpoint. Also: no retraining, no GPU, no change to D1, no development test outputs, no confirmation access, no S2. The S1 checkpoint, the Gate B predictions and the Gate B report are preserved unchanged. A pilot on one task comes first, then a runtime estimate and a budget request before the Mac ledger cap (3,600 s) is exceeded.

**Question.** Gate B failed: A1 solved 2 of 200 development tasks at pass@2. Which of these is responsible? Possibly more than one.
- **(B) backbone capability:** the trunk does not solve familiar training tasks even with their own learned embeddings;
- **(M) adaptation mismatch:** the Gate B adaptation differs from how embeddings were trained in three ways: all 16 prefix positions instead of position 0, one vector shared across augmentations instead of one per augmentation, and different augmentations for adaptation and voting;
- **(G) unfamiliar-task generalization:** the trunk plus a well-matched adaptation still fails on tasks it never trained on.

## Fixed materials

- **Checkpoint:**
  - `runs_lrsi/s1/pretrain/last.pt` (step 40,000): the live and EMA weights and the 224,000 × 256 embedding table;
  - `runs_lrsi/s1/base.pt`: the Gate B base, EMA weights with phi0[0] plus the mean ARC-AGI-1 row.
- **Row mapping:** ARC-AGI-1 rows are pid = 100·i + j. Here i is the task's position in the training store and j indexes `augmentations(100, seed_of("pretrain", "arcagi1", uid))`.
- **Verified before use:**
  - the local training-store hashes match the pretraining manifest;
  - the uid order matches the manifest;
  - base.pt's phi0 equals the EMA phi0 plus the mean of rows 0–39,999.
- **Tasks:** the first 8 of `np.random.default_rng(seed_of("lrsi-s1-diag-tasks")).permutation(400)` over the training-store order. The pilot is the first of these.
- **Examples per task:**
  - adaptation demonstrations: every demonstration but the last (as in Gate B's primary protocol);
  - held-out examples: the last demonstration plus the task's test pair or pairs, with their outputs taken from the ARC-AGI-1 training store.
  - The script refuses any development or confirmation id.
- **Evaluation:** 16 supervision steps.
  - The fixed evaluation augmentations are V = `augmentations(8, seed_of("gateb-vote", uid))`, Gate B's voting set, identical for every adaptation condition.
  - Device: Mac MPS, fp32. The float64 stablemax loss is computed on the CPU when the device is MPS; CPU and CUDA behaviour is unchanged.

## Measurements

**Check 1, original learned embeddings (run first):**
- For each task, the first 8 of its 100 pretraining augmentations (P; j = 0 is the identity).
- Every pair of the task (all demonstrations and test pairs, all of which were in pretraining) is evaluated under augmentation j, with its own row j.
- Three prefix settings:
  - **own-row, EMA weights** (primary): EMA phi0 + row j at position 0;
  - **own-row, live weights** (secondary; the table was trained against the live weights);
  - **A0 prefix**: base.pt's phi0, with no task information.
- Row norms are reported. Pretraining drew each ARC-AGI-1 (task, augmentation) about 3 times on average, and 9% of rows were never updated. This is computed from `pretrain.log`, before any run.

**Checks 2–3, four adaptation conditions** on the same tasks and examples. All use the base.pt model and the same sampler seed, optimiser (AdamW, lr 1e-2, no weight decay), K = 100, batch 32 and n_max = 16 as Gate B.

| condition | parameters adapted | vector(s) | adaptation augmentations |
|---|---|---|---|
| a (= Gate B A1, `act.adapt_act` unchanged) | all 16 prefix positions (4,096) | one, shared | Gate B's adaptation set A = `augmentations(8, seed_of("gateb-adapt", uid))` |
| b | position 0 only (256), added to phi0 | one, shared | A |
| c | position 0 only | one, shared | V (identical to evaluation) |
| d | position 0 only | one per augmentation (vector j predicts under augmentation j) | V |

Comparisons: check 2 is a vs b; augmentation identity is b vs c; check 3 is c vs d. The pre-adaptation state (the A0 prefix) is measured once per task.

**Metrics,** per condition, on the adaptation demonstrations and on the held-out examples, each under V. Check 1 uses its own augmentations, P.
- **exact accuracy:** per (example, augmentation), the decoded grid after inverting the augmentation, compared with the target; and pass@2 per example after voting over the 8 augmentations, as in Gate B;
- **valid-grid rate:** the share of (example, augmentation) outputs that decode to a grid;
- **loss:** the mean per-sequence stablemax cross-entropy at the final step, normalised as in training. It is reported before and after adaptation, for demonstrations and held-out examples;
- **secondary:** for a and b, the demonstration loss and accuracy under their own adaptation augmentations A, and the adaptation-loop loss (first and last step).

Demonstration loss alone is never taken as evidence of learning. An improvement counts only with held-out exact accuracy, valid-grid rate and held-out loss reported beside it.

## Interpretation rules (fixed now)

With 8 tasks and about 16 held-out examples, the results are descriptive: no significance claims, and every count is reported.

- **(B) backbone**, from check 1's primary own-row EMA per-(example, augmentation) exact accuracy:
  - ≥ 0.5: the backbone fits familiar tasks;
  - 0.1–0.5: it fits them partially;
  - < 0.1: it does not fit familiar tasks, even with their own embeddings.
  - If the A0 prefix is within 0.05 of own-row, the embeddings carry little task information. This is expected here if the rows are barely trained; see the prediction below.
- **(M) mismatch** is supported if b, c or d beats a on held-out exact accuracy and on valid-grid rate, with held-out loss not worse. It is attributed to the factor that differs: parameter count (a vs b), augmentation identity (b vs c) or shared vs separate (c vs d). If no condition beats a, no mismatch effect is demonstrated under the tested conditions.
- **(G) generalization** cannot be measured on training tasks, whose examples were all in pretraining. If the best condition recovers familiar tasks, whether it transfers to unfamiliar ones stays open until that condition is run on development tasks under Gate B's protocol. That run is outside this approval and would be proposed, not run.
- More than one factor may be responsible. A result for one does not rule out another.

**Prediction, recorded before running:** each row was trained only about 3 draws on average, so own-row accuracy may sit close to the A0 prefix. If so, check 1 measures mostly the trunk. The conclusion would then be about pretraining coverage (less than one pass over the data) rather than about the embedding design.

## Budget

- **Ledger:** `runs_lrsi/s0/mac_ledger.jsonl` (cap 3,600 s; 1,802 s remaining after the fix tests). AC power is required.
- **Units:** each run unit (check 1 per task, the pre-adaptation state per task, each condition per task) goes through `budget.guarded`, which refuses before the cap would be exceeded.
- **Pilot:** 1 task, all units. After it, the measured runtime for the remaining 7 tasks is reported, and budget is requested before any unit past the cap.

## Addendum (2027-01-01, written before these runs): two extra checks, approved by the user

Both follow from the open questions after 3 of 8 tasks: (i) is the answer right at an earlier step and then drifting? (ii) does the backbone solve the easier ARC-Mini puzzles it also trained on? Script: `scripts/lrsi_s1_diag_extra.py`. They run after the main 8-task run finishes.

- **X1, per-step check 1:** the same 8 ARC-AGI-1 tasks, the same 8 pretraining augmentations and the same three prefixes.
  - Scored at every supervision step 1–16, and at the model's own halting step: the first step whose Q-head logit is above 0, else 16. That is how training counted exactness.
  - Reported: exact accuracy per step, the best step, exactness at the halting step, the mean halting step, and the share exact at any step.
  - Step 16 must reproduce check 1's numbers; a test checks this in code.
- **X2, ARC-Mini check 1:** 8 fixed ARC-Mini v3 base tasks, the first 8 of `np.random.default_rng(seed_of("lrsi-s1-diag-arcmini")).permutation(23000)` in base-store order. Each uses its 8 pretraining augmentations (rows 40,000 + 8k + j) and every pair (the demonstrations plus the query and target), scored as X1.
  - These are pretraining data: the base store, verified against the manifest. No other ARC-Mini split is read.
  - 58% of ARC-Mini rows were never updated in pretraining; their rows are reported.
- **Interpretation:**
  - If the best-step or halting-step exactness is well above step 16 (≥ 0.1 above it), the step-16 evaluation understated the backbone, and "drift after the answer" is a finding.
  - If ARC-Mini own-row exactness is ≥ 0.5 while ARC-AGI-1 stays < 0.1, the backbone learned the easier puzzles but not ARC-AGI-1.
  - If both stay < 0.1, the evidence for "no meaningful puzzle-solving skill learned in pretraining" is strong under these conditions.
- **Budget:** 16 units at about 60–125 s each, about 1,300–1,600 s. Each unit is under `budget.guarded` with a 300 s reserve. This needs Mac budget beyond the current 12,600 s cap, requested separately.

**Approval (2027-01-01):** the Mac cap is raised to 14,200 s for X1 and X2, which run after the main run. The preregistered thresholds above are unchanged. Reporting requirements set by the user:
- **X1:** the *retrospective best step*, chosen with the answers known, is an oracle number and not deployable. The *model's own halting step*, selected independently through the Q-head, is the deployable number. They are reported separately, and only the halting-step number counts as deployable performance. Per-step exact accuracy, valid-grid rate and loss are reported for steps 1–16.
- **X2:** embedding exposure is reported beside accuracy: per task, the rows never updated and the row norms. Draw counts per row were not logged in pretraining; the only exposure figure is the pretraining-wide mean of about 3 draws per ARC-AGI-1 row and about 0.65 per ARC-Mini row, from `pretrain.log`.
- After X1 and X2: no further experiments and no retraining. The combined results go to the user for the next architectural or training decision.

**Deviation (2027-01-01, user-approved): gradient accumulation for batch 32.**
- **Why:** task 6e02f1e3 is the only one of the 8 that adapts at batch 32 (4 adaptation demonstrations × 8 augmentations). On the 16 GB Mac, batch 32 used 15 GB of memory plus about 15 GB of swap, and condition a thrashed.
- **Charged:** the unit was stopped after 2,719.7 s and charged as crashed (`s1_diag_a`, status `crashed: SystemExit: 143`). It produced no result.
- **Change, for every batch above 24 (only this task):** the 32 slots are processed as 2 × 16. Each half's loss is scaled by 16/32 and backpropagated, then one optimiser step is taken. The loss and gradient equal the full batch's, as tested (`test_micro_batch_accumulation_gives_the_full_batch_step`).
- **What differs:** only the exploration random draws are taken per half, so the halting stream differs from an unsplit run. For this task, condition a runs through `diag.adapt_prefix(mode="full")` with accumulation, not `act.adapt_act`, so it is not bit-identical to Gate B's code.
- **Recorded:** `batch` and `micro_batch` in each result.

**Budget and safety (2027-01-01, user-approved):**
- **Caps:** the total Mac cap is 16,500 s. The main run is capped at 14,700 s so that X1 and X2 keep 1,800 s; if the budget runs short, X1 and X2 take priority over unfinished adaptation units.
- **After the split:** the process holds about 7.8 GB (15 GB while thrashing). The split-batch condition a took 407 s, as projected without thrashing.
- **Watchdog:** a unit is stopped, with no relaunch, if it runs past its limit (700 s for an adaptation unit, 300 s for any other) or the process stays above 12 GB for three checks in a row. A crashed unit also stops the chain.
- **No automatic budget increases.**
- **Stochastic deviation, restated:** on task 6e02f1e3 only, exploration draws are taken per half-batch. Halting therefore follows a different random stream from an unsplit run, while the per-step loss and gradient are unchanged.

**Deviation: early termination of the adaptation comparison (2027-01-01, user decision).**
- **Stopped:** after 4 of the 8 preregistered tasks had all four conditions (a740d043, 41e4d17e, a9f96cdd, 6e02f1e3), the user stopped the remaining adaptation units, citing diminishing information gain and compute constraints.
- **Task 5 (29ec7d0e):** check 1 and the pre-adaptation state are complete. Condition a was terminated after 132 s and charged with no result (ledger `s1_diag_a`, crashed: SystemExit: 143, plus a `user_stop` note).
- **Not run:** 29ec7d0e a–d, and 56ff96f3, a1570a43 and 5ad4f10b pre and a–d.
- **Consequence:** the adaptation comparison covers 4 tasks (16 held-out examples), not 8. Its conclusions are stated for those 4 only.
- **Check 1 on the remaining tasks:** for 56ff96f3, a1570a43 and 5ad4f10b it comes from X1 at step 16. That is the same computation: the same rows, augmentations, prefixes, 16 steps and metrics, and the step-16 equivalence is tested in code. It is also checked on the real data for the 5 tasks that have both.
- **Unchanged:** all completed results are preserved, and the evaluation criteria are unchanged.
