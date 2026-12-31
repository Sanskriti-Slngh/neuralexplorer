# Environment v2 difficulty check (written before any model saw v2, 2026-12-30)

**Question.** Can Qwen3-1.7B-Base with H1's learner learn, execute and generalise on v2, with room left to improve?

**Runs.** 28: 4 concepts of each of the 7 kinds, `train` split, seeds 1000-1003, each from a fresh adapter. Budget, learning rate and learner exactly as in H1 (64 examples,
24 updates). Scored before training (this is Base) and after every 6 updates on 24 familiar and 24 unseen problems. The final adapter is also scored with the arithmetic checker. This
replaces the earlier plan of 14 concepts from four kinds, because all seven kinds have changed since.

**Primary score:** *valid* (right answer and right working).

| | Criterion | Threshold |
|---|---|---|
| D0 | Not known beforehand | Mean valid before training at most .05 |
| D1 | Learnable | Familiar valid after training at least .20 in at least 6 of 7 kinds |
| D2 | Room to improve | Mean familiar valid at most .85, mean unseen valid at most .85 |
| D3 | Generalisation can be measured | Unseen valid at least .05 in at least 4 of 7 kinds |
| D4 | Luck is rare | At most 15% of right answers have wrong working (v1: 23%) |

**Verdict.** All five pass: validated for the next experiments. D1 or D3 fails: kinds below the threshold are named and left out of later decisions, provided at least 4 kinds with at least
one in each family remain; otherwise the environment is revised first. D0, D2 or D4 fails: revise first.

**Also reported, no threshold.** Learning versus execution: how much of the missing accuracy the checker recovers. *Pair* and *long* separately. Comparison with v1 per kind; differences above
.15 are marked. Four concepts per kind give rough per-kind values.

**Cap:** 3,000 GPU-seconds.
