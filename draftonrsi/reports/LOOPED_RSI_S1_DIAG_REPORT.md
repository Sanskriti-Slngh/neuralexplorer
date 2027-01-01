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
