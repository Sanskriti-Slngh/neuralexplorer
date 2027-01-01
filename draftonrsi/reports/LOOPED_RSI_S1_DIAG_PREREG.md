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
