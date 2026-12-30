# Task H1: criteria fixed before any model result (2026-12-30)

Purpose: show that Qwen3-1.7B-Base reliably learns newly generated concepts, and that the measured
learning curves leave room for a better learning mechanism. H1 makes no claim about self-improvement.

**Protocol.** One concept = 64 training examples arriving in 4 chunks of 16, 6 updates of batch 8 after each
chunk (24 updates). Accuracy is measured by greedy generation and exact checking before training and after each
chunk, on 24 iid and 24 ood instances. Only the `train` split is used; `selection` and `evaluation` stay sealed.

**Learning rate.** Chosen from {3e-4, 1e-3, 3e-3} by mean AULC (average of iid and ood) over all 7 kinds.
If the best value is at the edge of the grid, extend by one step in that direction.
The baseline is then run on fresh concepts (`stream`) and criteria are judged on those only.

| | Criterion | Threshold |
|---|---|---|
| C0 | Concepts are not already known | zero-shot accuracy <= 0.15 averaged over kinds |
| C1 | The model learns them | final iid accuracy >= 0.70 in at least 6 of 7 kinds |
| C2 | There is headroom for a better learner | mean AULC between 0.20 and 0.85, and mean final ood accuracy <= 0.90 |
| C3 | Retention is measurable | every stream reports accuracy when learned and at the end |

Also reported, without a threshold: in-context reference (8 worked examples, no training), seconds per
concept, and the SD of AULC differences, which fixes how many paired lifetimes H3 needs.

GPU cap for H1: 90 minutes. A failed criterion is reported as failed; the environment may then be revised,
and any revision is recorded here.
