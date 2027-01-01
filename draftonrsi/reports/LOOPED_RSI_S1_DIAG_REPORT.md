# S1 diagnostic: results (in progress)

Protocol: `reports/LOOPED_RSI_S1_DIAG_PREREG.md`. Raw data: `runs_lrsi/s1/diag/results.jsonl`. Device: Mac MPS, fp32. The Gate B artefacts are unchanged.

## Pilot: task a740d043 (2026-12-31)

About the task: 3 demonstrations and 1 test pair; outputs differ in size from the inputs (5–7 × 6–7 → 2–3 × 2–3). Adaptation used 2 demonstrations, and 2 examples were held out (the last demonstration and the test pair). Evaluation is 8 augmentations × 16 steps.

**Check 1, original learned embeddings** (all 4 pairs were in pretraining; each pair is evaluated under its own 8 pretraining augmentations; all 8 rows were updated, norms 0.8–1.6):

| prefix | exact (of 32) | valid grid | loss | pass@2 (of 4) |
|---|---|---|---|---|
| own row, EMA | 0.031 (1) | 0.84 | 2.71 | 0 |
| own row, live weights | 0.000 | 0.81 | 3.01 | 0 |
| A0 prefix (averaged rows) | 0.000 | 1.00 | 5.95 | 0 |

**Adaptation conditions** (evaluated under the fixed augmentations V; 16 sequences for demonstrations and 16 for held-out examples):

| condition | adaptation s | demo loss | held-out loss | valid grid, demos | valid grid, held-out | exact, demos | exact, held-out | pass@2, held-out |
|---|---|---|---|---|---|---|---|---|
| before adaptation (A0 prefix) | — | 5.94 | 6.08 | 1.00 | 1.00 | 0 | 0 | 0/2 |
| a: 16 positions, shared vector, Gate B's augmentations | 205 | 2.19 (1.36 under its own A) | 3.86 | 0.75 | 0.50 | 0 | 0 | 0/2 |
| b: position 0, shared vector, Gate B's augmentations | 211 | 1.37 (1.21 under A) | 2.43 | 0.56 | 0.31 | 0 | 0 | 0/2 |
| c: position 0, shared vector, same augmentations | 200 | 1.17 | 2.18 | 0.31 | 0.31 | 0 | 0 | 0/2 |
| d: position 0, one vector per augmentation, same augmentations | 199 | 0.84 | 3.00 | 0.75 | 0.81 | 0 | 0 | 0/2 |

**Pilot reading** (one task, descriptive only):
- **Backbone:** 0.031 exact with the task's own embeddings, below the preregistered 0.1 band.
- **Embeddings carry task information:** own-row loss is 2.7, against 5.9 for the A0 prefix.
- **Adaptation:** no condition produced an exact answer. On loss, b and c beat a; d fits the demonstrations best but has the worst held-out loss of b–d, while keeping the most valid grids.
- **Mismatch criterion not met:** the preregistered test requires exact accuracy and valid-grid rate to improve together, and neither did on this task.

**Mac compute:** 931 s of units plus 17.5 s of tests and verification. The ledger now stands at 2,746 of 3,600 s.

**Budget (2027-01-01):** the user approved 8,000 s more for the remaining 7 tasks, raising the Mac cap from 3,600 to 11,600 s (ledger entry `cap_raised`). The run uses `--cap-s 11600`.

**Correction (2027-01-01):** an update sent during the run said held-out loss ordered a > b > c on all three of the first tasks. That is wrong: on task 2 (41e4d17e), b (1.15) was worse than a (1.10). The ordering held on 2 of the 3 tasks.

**Cap (2027-01-01):** raised to 14,200 s for X1 and X2 (ledger `cap_raised`). The main run was launched with the 11,600 s cap, so a chain script relaunches it at the approved 12,600 s to finish any refused units (done units are skipped), then runs X1 and X2 at 14,200 s.

## Consolidated results (2027-01-01)

**Scope as run:**
- Check 1 on 8 ARC-AGI-1 training tasks (tasks 1–5 from the check-1 units, 6–8 from X1 at step 16; on tasks 1–5 the two agree exactly: identical exact flags, loss difference 0.0);
- the adaptation comparison on 4 tasks: 8 held-out examples and 64 held-out sequences. It was stopped early by the user; see the preregistration deviation;
- X1 on the 8 ARC-AGI-1 tasks and X2 on 8 ARC-Mini base tasks.

Mac compute: 10,846 of 16,500 s. That includes the 2,720 s lost to thrashing and the 132 s user-stopped unit. Summary tables are in `runs_lrsi/s1/diag/summary.json` (`scripts/lrsi_s1_diag_summary.py`).

### 1. Backbone on familiar tasks (check 1, X1, X2)

| | ARC-AGI-1 training (8 tasks, 296 sequences) | ARC-Mini base (8 tasks, 256 sequences) |
|---|---|---|
| own row, EMA: step 16 | 0.017 (5) | 0.062 |
| own row, EMA: **halting step (deployable)** | **0.017** | **0.078** |
| own row, EMA: retrospective best step (oracle, not deployable) | 0.017 (step 3) | 0.094 (step 2) |
| own row, EMA: exact at any step (oracle) | 0.024 | 0.121 |
| own row, live weights: halting step | 0.014 | 0.051 |
| A0 prefix (averaged rows): halting step | 0.000 | 0.027 |
| valid grid at the halting step (own row, EMA) | 0.94 | 0.91 |
| mean halting step (own row, EMA) | 10.6 | 10.2 |
| loss at step 1 → step 16 (own row, EMA) | 0.61 → 1.25 | 0.63 → 1.50 |

**Per-step exact accuracy,** own row, EMA, steps 1–16:
- ARC-AGI-1: 0.000, 0.014, 0.017, 0.017, 0.014, 0.014, 0.017, 0.017, 0.014, 0.014, 0.014, 0.014, 0.014, 0.014, 0.014, 0.017;
- ARC-Mini: 0.031, 0.094, 0.086, 0.078, 0.066, 0.062, 0.066, 0.066, 0.066, 0.062, 0.062, 0.066, 0.066, 0.066, 0.066, 0.062.

The valid-grid rate is flat, at 0.92–0.94 for ARC-AGI-1 and 0.86–0.92 for ARC-Mini. Loss rises monotonically at every step for all three prefixes in both datasets. The full per-step tables are in `summary.json`.

**Per-task results:**
- ARC-AGI-1: own-row EMA exact at step 16 is non-zero on 3 of 8 tasks (a740d043 1/32, 6e02f1e3 3/48, 5ad4f10b 1/32). At the halting step, 6e02f1e3 reaches 0.104.
- ARC-Mini at the halting step, with the number of the task's 8 rows never updated:

  | task | halting-step exact | rows never updated |
  |---|---|---|
  | 7c00641e | 0.41 | 4 |
  | 44f41f1e | 0.19 | 5 |
  | 24fa4b05 | 0.03 | 6 |
  | the other 5 | 0 | 2–6 |

**Embedding exposure:**
- ARC-AGI-1: every row of the 8 tasks was updated except 3 of the 64 (row norms 0.4–1.8). Pretraining averaged about 3 draws per row.
- ARC-Mini: 36 of the 64 rows were never updated (mean norm 0.12–0.70). The pretraining average was about 0.65 draws per row. Per-row draw counts were not logged.

**Against the preregistered rules:**
- **(B) backbone:** ARC-AGI-1 own-row exact is 0.017, below 0.1: it does not fit familiar tasks, even with their own embeddings.
- **Drift:** the halting step is not ≥ 0.1 above step 16 (ARC-AGI-1 +0.000, ARC-Mini +0.016), so step-16 evaluation did not understate the backbone. Only the oracle "any step" number is higher, and it is not deployable.
- **ARC-Mini:** 0.078 at the halting step, below 0.5, so the rule "learned the easier puzzles but not ARC-AGI-1" does not apply.
- **Both below 0.1:** per the rule fixed in advance, the evidence that no meaningful puzzle-solving skill was learned in pretraining is **strong under these conditions**. The qualification is that 2 of 8 ARC-Mini tasks are partly solved (0.19 and 0.41), and on those the task embedding matters (7c00641e: 0.41 own row against 0.06 averaged).

### 2. Adaptation comparison (4 tasks; held-out = last demonstration + test pair, under the fixed evaluation augmentations)

| condition | demo exact (of 80) | demo pass@2 (of 10) | demo loss | held-out exact (of 64) | held-out pass@2 (of 8) | held-out loss | held-out valid |
|---|---|---|---|---|---|---|---|
| before (A0 prefix) | 0 | 0 | 2.92 | 0 | 0 | 3.04 | 0.98 |
| a: 16 positions, shared vector, Gate B's augmentations | 0 | 0 | 1.05 | 0 | 0 | 1.70 | 0.88 |
| b: position 0, shared vector, Gate B's augmentations | 0 | 0 | 0.84 | 0 | 0 | 1.28 | 0.83 |
| c: position 0, shared vector, same augmentations | 0 | 0 | 0.71 | 0 | 0 | **1.15** | 0.83 |
| d: position 0, one vector per augmentation, same augmentations | **8 (0.10)** | **2** | **0.46** | 0 | 0 | 1.25 | **0.95** |

Per-task held-out loss (tasks a740d043 / 41e4d17e / a9f96cdd / 6e02f1e3):

| condition | a740d043 | 41e4d17e | a9f96cdd | 6e02f1e3 |
|---|---|---|---|---|
| before | 6.08 | 1.12 | 1.20 | 3.74 |
| a | 3.86 | 1.10 | 0.81 | 1.02 |
| b | 2.43 | 1.15 | 0.65 | 0.88 |
| c | 2.18 | 1.07 | 0.60 | 0.76 |
| d | 3.00 | 0.59 | 0.69 | 0.73 |

- **(M) mismatch, under the preregistered criterion** (held-out exact and valid-grid rate both improve, loss not worse): **not demonstrated**. Held-out exact is 0 in every condition.
- **Descriptively:** Gate B's procedure (a) is never best.
  - Position 0 only (b) improves held-out loss over a on 3 of 4 tasks; task 2 is the exception.
  - Matching the augmentations (c) improves on b on 4 of 4 tasks.
  - Separate vectors (d) are the only condition to fit the adaptation demonstrations exactly (8 of 80) and keep valid grids, but their held-out exact is still 0.
  - So the mismatch affects loss and validity, and on familiar tasks it is not what limits exactness.
- **(G) generalization to unfamiliar tasks:** not measurable here, as preregistered. Gate B's development result (A1 2/200) is the only evidence, and it was measured with condition a.

### 3. Observations not preregistered (descriptive; each needs a check before it is relied on)

- **More loops do not help:**
  - exact is flat from step 2 to step 16;
  - loss rises at every step, in both datasets and for every prefix;
  - the Q-head halts early (around steps 4–8) on wrong answers on some tasks.

  In this checkpoint the recursion does not refine answers.
- **Train/eval loss gap:** the training-batch loss was 0.32 over steps 36k–40k, against 0.61 (step 1) to 1.25 (step 16) on the same training examples in evaluation.
  - **Likely explanation, a hypothesis:** in pretraining, each example's embedding row is updated by sign-SGD at every supervision step while the slot holds that example, so the logged loss uses a row already fitted to that example. Evaluation uses fixed rows.
  - This would also explain why later loops drift with a fixed prefix: the trunk co-adapted with a prefix that changes across steps.
  - **Alternatives not excluded:** the precision and device difference (trained in bf16 on CUDA, evaluated in fp32 on MPS), or an evaluation-path defect.
  - Gate B, run in the training precision on CUDA, also failed, so the failure itself is not a diagnostic artefact.
