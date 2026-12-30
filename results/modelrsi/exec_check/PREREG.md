# Execution-checking baseline (written before running, 2026-12-30)

**Change.** A calculator checks each arithmetic statement the model writes. At the first false one, it corrects that single number and the model continues
from there, up to 8 times per answer. It does not know the hidden rule, the reference solution or the answer.

**Test.** The 21 H1 stream concepts, with the adapters saved right after each was learned, against H1's recorded answers to the same problems. No training.

| | Requirement |
|---|---|
| E1 | Mean gain (familiar and unseen averaged) has a 95% paired bootstrap interval above 0 |
| E2 | On average at most 1% of answers that were right become wrong |

**Predictions, stated in advance.** Large gains for sequences, digit functions and math operations. No gain for graph traversal, pipelines or code, which
contain no checkable arithmetic. At most a small gain for dynamic programming, whose errors are mostly rule errors.

**Limit.** The idea came from reading errors on these same concepts, so this establishes a baseline and does not confirm an effect. Confirmation on new concepts
is H1b's job. Cap: 900 s.
