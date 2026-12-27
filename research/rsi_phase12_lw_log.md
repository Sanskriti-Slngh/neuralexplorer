# Phase 12 learned geometry writer: log

## 2026-12-26
- 21:10 User approval (8 requirements). Code written; tests all pass. Bug found and fixed before any training: the writer's mode attribute shadowed the base model's bank `mode` (the network-only path then differed from Stage 0-E by 0.37); renamed, network path now bit-identical to Stage 0-E. Square root for the differentiable R* readout replaced by an exact eigen-square-root with a stable divided-difference backward (Newton-Schulz diverged at rank 1).
- 21:38 Profile: 2.0-2.1 CPU-s per training step (42 streams x 72 tasks), ~77 CPU-s per arm per split. Plan committed (9a0e0d6): 6 trainings x 2000 steps, ~9.3 CPU-h projected, stop rule 13.
- 21:41 Wave 1 (6 trainings) launched.
- 21:44 Analysis code committed before any b or c1 result (7b7c7d2). Evaluation path check on split a: network R* score 0.43926, identical to Stage 0-E.
- 22:29 Review items 1-8 addressed before any b or c1 result (18fb808): hash checks before confirmation evaluations, arm dedup, recovery since change (new/returning), ratio bootstrap for masked comparisons (unmasked identical to registered), parameter/information difference documented, directional ablation arm on b, e(1-3) reporting, family-transition and held-out wording. Trainings continue unchanged.
- 00:24 (12-27) Wave 1 complete: 6/6 trainings, 0 failed, 24,089 CPU-s (6.69 CPU-h); network_unchanged = True on all six. Final-step training losses (fresh worlds each step, not comparable across steps): dir 0.404/0.416/0.410, rw 0.416/0.426/0.419. Wave 2 (57 selection evals on split a) launched.
