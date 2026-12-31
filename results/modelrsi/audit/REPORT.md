# Implementation audit of H1 and its baselines

2026-12-30. CPU checks on recorded data and separately written code. H1's results, preregistration and `tasks.py` are unchanged. Line numbers refer to commit 202df2f.

## Confirmed bugs (small)
| | Where | Effect |
|---|---|---|
| The calculator can fail to repair an answer | `mrsi/checker.py:41-43` | 2 of 1,008 answers keep a false statement after 8 corrections. In one, the model added a digit to the corrected number. Both were scored wrong |
| GPU time not logged if a run crashes | `scripts/exec_check.py:47` | None in the finished run |
| Description says replay displaces new examples | `scripts/replay.py:3-4` | Wording only: all 64 are used, their repeats are cut |

## Potential confounds
1. **Only the final answer is scored** (`mrsi/tasks.py:116-121`). By valid working, unseen falls from .30 to .17 and familiar from .59 to .53. For sequences, .35 becomes .01,
   and shuffled answers alone would score .29. H1 still fails C1: one kind reaches .70, not two.
2. **Unseen mixes length with new pairs** in pipelines and code (`tasks.py:223-226`). For the other kinds it is mainly length.
3. **Some familiar tests barely test the rule.** Look-back 4 matters in 11% of familiar problems (`tasks.py:305`). About a third of graph answers equal plain ascending order. 62 of 72
   familiar code tests have a solution that was a training target.
4. **Held-out pairs appear in 2 to 5 of 64 code training prompts** (`tasks.py:345-347`).
5. **Replay favours older concepts** (`mrsi/learner.py:36`), so age and rehearsal are mixed.
6. **Checking uses more compute**, because each correction regenerates the rest of the answer.
7. **Invented words can repeat within a stream** (`tasks.py:107`): "brip" in H1 stream 1.

Environment v2 repairs 1 to 4 and 7. Item 5 is addressed by a new replay rule that has not been run. Item 6 is reported as a cost.

## Verified as designed
- Adapters persist through a lifetime. Only the optimizer and warm-up reset per concept (`mrsi/lifetime.py:30`, `learner.py:25-26`).
- Replayed examples enter the gradient: a mixed batch equals the weighted sum of its parts (relative error 6e-6).
- Replayed items come only from earlier concepts, never from tests. Update counts are equal. Before the first replay, losses match H1 exactly in all three streams.
- The checker sees only the prompt and generated text. All 748 answers it left alone are identical to H1's.
- 80,640 targets agree with separate solvers. No H1 test prompt occurs in training.

## Retention: is the knowledge gone, or only its expression?
- **Not a formatting problem.** Outside code, the final model's exact score on earlier concepts is .017. Ignoring format gives .038, against .033 for shuffled answers.
- **Knowledge is mostly lost, but not entirely.** See [the retention probe](../h1_probe/REPORT.md): given the right format, the final model still prefers the correct rule 50% of
  the time, against 22% for models that never saw it and 95% right after learning. It almost never produces the right working by itself.
