# Phase 2 plan: which failures remain after fair training?

Written 2026-12-19. **Status: approved by the user on 2026-12-19, with the additions in the change log.**
Background: [rsi_findings.md](rsi_findings.md). Networks, code and laptop are the same as in Phase 1. No new architecture.

## Questions

1. **Negative transfer.** After training on streams where the family changes, does experience still impair adaptation to
   families of a kind never seen in training? Does the harm grow with the amount of experience?
2. **Saturation.** Do more tasks keep improving the ability to learn, or do gains stop earlier than they have to?
3. **DeltaNet recovery.** In Phase 1b, six examples after a switch, DeltaNet's error was 0.87 to 1.39 and the Transformer's 0.15 to
   0.34. Does that difference survive mixed-family training?

## Three traps in Phase 1b that this design removes

- **The plateau may have been the task's, not the network's.** Each task had 6 examples for 4 unknowns, so one task nearly gives away
  the family's single hidden direction. An ideal learner should also stop improving after a task or two. Saturation
  can only be judged against an ideal learner, on families that take many tasks to learn.
- **Some harm after a switch is unavoidable.** If nothing announces the switch, one example is not enough for any learner to notice it.
  So I test with an announcement, where no harm is necessary, and without one only after six examples, which are enough to solve
  the task alone.
- **Gains on a new family are impossible if families share nothing.** The best possible result is then "no harm". To test for real
  gains, some streams must contain families that share hidden structure.

## Task streams

Tasks stay linear, with 4 inputs and noise 0.1. A stream has 48 examples. Tasks are short (2 or 3 examples, fixed in Stage 0) or long (6),
in proportions that vary by stream, up to 22 tasks. Switch times are random.

| Kind of family | What its tasks share | Used for |
|---|---|---|
| `mean` | a centre | training |
| `line` (Phase 1's `subspace`) | one hidden direction | training |
| `plane` | two hidden directions | training |
| `none` | nothing | training |
| `ellipsoid` | directions that matter to different degrees | **held out** |
| `offset-line` | a centre and a direction together | **held out** |
| `two-lines` | each task lies on one of two hidden directions | **held out** |

- **Unlinked streams:** families are independent. The best possible effect on a new family is zero harm.
- **Linked streams:** all families in the stream lie in one hidden plane. Experience can then help with the next family. Training uses
  lines in the plane; the held-out test uses ellipses in it.
- **Announcement:** in half the streams, an input marks the first task of each new family. A second input says whether
  announcements are in use.

Held-out kinds are not used for tuning or for choosing anything. No network sees them until the main runs have finished.

## Training and controls

Transformer, DeltaNet and SRWM, 4 layers, 3 seeds each, under two conditions with the same kinds and number of examples:

- **stay:** each stream keeps one family. This is the control that shows what switching adds.
- **switch:** families change within a stream, half linked and half unlinked.

| Control | How |
|---|---|
| Size | SRWM widened from 64 to 76, so all three have about 135,000 to 139,000 weights |
| Training budget | Same 20,000 steps, batch of 96 streams and data seeds |
| Tuning budget | Same 3 learning rates for each network, 5,000 steps, `switch` streams, chosen on training kinds only |
| Compute | CPU time reported. At equal steps DeltaNet and SRWM have so far used more CPU than the Transformer, so a failure by them would not be from getting less |
| Undertraining | **No failure is claimed until it survives a rerun with twice the steps** |
| Memory | DeltaNet keeps 4,096 numbers, SRWM 18,544, the Transformer 256 per example. The Transformer is also tested seeing only its last 16 examples, which is also 4,096 |
| Simple fix | Every network is also tested when restarted every few tasks. If that removes a failure, no new architecture is needed for it |

The last two controls need no extra training. MAML and MALTML are left out: they have no memory that runs along a stream.

## Measurements

- *Fresh* is the same network with empty memory. All comparisons use the same test tasks and examples.
- *Early error:* average error after 1, 2 and 3 examples. *Settled error:* error after 6.
- **4,000 test streams per result** (600 before), with 95% intervals resampled over streams, separately for each seed.

**Knowledge or mechanism?** Every change in error is split in two:

| Part | Measured by |
|---|---|
| Reusable knowledge | total change minus the mechanism part, together with the error before any example |
| Adaptation mechanism | the matched probe: fresh and experienced networks start with the same leftover error |

- A change counts as mechanism only if the probe has the same sign for every target (fresh, middle, experienced).
- The main verdicts use `ellipsoid` and `two-lines`. They have no centre to learn, so only the mechanism can help there.
  `offset-line` can improve through both, and tests the split itself.
- The probe can create tasks larger than any seen in training, and a network may fail on size alone. Such cases are
  reported but not counted.
- A mechanism gain is **family-specific** if it appears only within the current family, and **general** if it also appears on a
  held-out kind.

**Ideal learners.** For each kind I compute the best possible error (a) with no experience, (b) after *n* tasks and (c) when told the
family. (a) and (c) are exact; (b) is estimated by sampling.

## Tests

1. **Negative transfer:** 0, 1, 2, 4 or 8 tasks from an old family, then a new one. Old: `mean`, `line`, `plane`. New: the three held-out kinds, plus
   a new family of a trained kind. Announced and unannounced.
2. **Saturation within a family:** probe after 0, 1, 2, 4, 8 and 12 short tasks of `plane`, `ellipsoid` and `two-lines`.
3. **Saturation across families:** linked streams, probe on a new family after 0, 1, 2 and 4 families.
4. **Recovery:** error at each of the first 6 examples after a switch, then after 1, 2 and 4 more tasks of the new family, against a fresh
   network that saw only the new family.

## Decision rules

**Entry check.** Fresh error after 6 examples must be below 0.15, on training kinds and on each held-out kind. Otherwise that
network or kind gives no verdict.

**1. Negative transfer,** after 8 old tasks, `switch` training, unlinked streams:

| Verdict | Condition |
|---|---|
| Remains | Announced: early error at least 5% above fresh. Or unannounced: settled error at least 0.05 above fresh. Interval above zero in all 3 seeds, in at least 2 of 3 held-out kinds, **and it survives doubled training** |
| Solved | The interval rules out harm of that size in every seed and kind, **and** the network keeps at least half the within-family gain of its `stay` version |
| Avoided by ignoring experience | No harm, but the within-family gain is lost |
| Unresolved | Anything else, reported kind by kind |

"Grows with experience" needs more harm after 8 old tasks than after 1, interval above zero in all 3 seeds.

**2. Saturation.** Late gain = the gain from task 4 to task 12 (across families: from family 1 to 4). A kind counts only if the ideal
learner's late gain is at least 5% of the fresh error.

| Verdict | Network's late gain as a share of the ideal's |
|---|---|
| Saturates too early | interval entirely below 50% in all 3 seeds, **and it survives doubled training** |
| Keeps improving | interval entirely above 50% in all 3 seeds |
| Unresolved | anything else |

**3. DeltaNet recovery.** Excess = settled error minus fresh settled error, unannounced switch, held-out kinds.

| Verdict | Condition |
|---|---|
| Persists | DeltaNet's excess is at least 0.05 above the Transformer's, interval above zero, all 3 seeds, **and it survives doubled training** |
| Fixed by training | `stay` shows the difference, and `switch` rules out one of 0.05 in all 3 seeds |
| Unresolved | anything else |

If it persists, two checks say why. If the 16-example Transformer recovers, the amount of memory is not the cause. If DeltaNet recovers
when the switch is announced, it has trouble noticing the switch, not dropping the old family.

## What the results would mean

| Result | Conclusion |
|---|---|
| Harm solved, gains keep up with the ideal | Training was the problem. No case for a new architecture on these tasks |
| Harm remains in DeltaNet and SRWM, not in the Transformer | The gap is how a fixed memory is updated or cleared |
| Harm remains in all three | The gap is general |
| Harm solved, but gains stop early | The gap is continued improvement |
| Restarting removes the harm and keeps most of the gain | A simple existing fix is enough for that failure |

My predictions: switch training removes most of the Transformer's harm; DeltaNet improves but still recovers more slowly; all three
capture less than half of the ideal's late gain. I am least sure about SRWM, which may fail the entry check again.

## Stages and runtime

Laptop only, 5 jobs at a time, no GPU and no paid services. Estimates scale the Phase 1b timings for longer streams and the wider
SRWM; the new code has not been timed.

| Stage | Work | CPU-hours | Elapsed |
|---|---|---|---|
| 0 | Code, tests, ideal learners. Fix the short-task length. Check that the rules label hand-built learners correctly | under 2 | capped at 1 hour |
| 1 | Tuning: 9 short runs | 3.5 to 5 | 45 to 70 min |
| 2 | Main: 18 runs (3 networks, 2 conditions, 3 seeds) | 28 to 39 | 6 to 8.5 hours |
| 2b | Evaluation | about 3 to 5 | about 1 hour |
| **Total, stages 0 to 2b** | | **37 to 51** | **about 9 to 12 hours** |
| 3, only if a failure or entry check needs it | `switch` runs at 40,000 steps, 3 seeds per network affected | up to 39 | 2 to 6 hours for one network, up to 8.5 for all |

Training will save its progress every 2,500 steps, so an interruption loses little.

**Stop points.** I stop and report instead of continuing if:
- no kind lets even the ideal learner make a 5% late gain (saturation could not be tested on these tasks);
- the rules mislabel a hand-built learner;
- timing in Stage 1 puts Stage 2 above 12 hours.

If SRWM's tuning runs are still far from the entry check, it still runs in Stage 2, but a third failure there is reported as "could not be
trained within this budget", not as an adaptation failure.

## Limits accepted in advance

- Small networks and linear tasks. Held-out kinds are new in structure, but still linear. A pass does not show transfer to
  different types of function.
- A gain in linked streams shows use of structure that families share. It is not evidence of open-ended self-improvement.
- Three seeds can show a consistent effect, not measure how often training fails.
- The probe is less clean for SRWM, whose knowledge and mechanism share weights. Its results are shown for each target.

## Change log

**Added at approval, before any code was run:**

1. **Two ideal learners for every held-out kind** (the user's requirement: tell real adaptation failures from missing information).
   - *Ceiling:* the best possible learner that knows the kind of family but not the particular one. It shows what the information allows.
   - *Training-kinds ideal:* a perfect learner that only knows the kinds used in training. It shows what perfect training could
     have taught.

   | Ceiling gains | Training-kinds ideal gains | Network gains | Label |
   |---|---|---|---|
   | no | | | **insufficient information** |
   | yes | no | no | **not covered by training** |
   | yes | yes | less than half of it | **adaptation failure** |
   | yes | yes | at least half of it | no failure |

   "Gains" means at least 5% of the fresh error, as elsewhere. For saturation, the 50% rule is applied against the training-kinds
   ideal, and the share of the ceiling is reported next to it.
2. **One more input says whether the stream is linked.** Without it, even an ideal learner would partly expect a new family to resemble
   the last one, so some harm after an announced switch would be unavoidable. With it, the ideal harm is exactly zero.
3. **Learning curves and checkpoints.** Weights are kept every 2,500 steps. Curves cover validation loss, competence, within-family gain
   and held-out harm. The held-out curves are computed only after all main runs finish.
4. **Heat.** At most 5 jobs. The runner checks every 30 seconds and pauses its own jobs if other programs are using the processor (the
   video experiments above all), or if macOS reports a heat limit. It never touches other programs.

**Changes in Stage 0, before any network was trained:**

5. **A second kind in linked streams.** Training used lines in the hidden plane. The ideal learner that knew only lines got much worse on the
   held-out ellipses (+158% error), so the test could never have shown a network failure. Families that fill the whole plane (`disc`) were
   added to training. Each linked family is now a line or a disc with equal chance.
6. **The ideal learners' sampler was wrong at first.** The ceiling came out worse than the training-kinds ideal in places, which is impossible.
   Examples are now added gradually. The first output is kept as `ideal_pilot_2.pt` and `ideal_pilot_3.pt`, and is not used.
7. **Rule for the short-task length (2 or 3), written before the corrected numbers for both lengths were known:** take the length at which more
   of the four saturation tests (`plane`, `ellipsoid`, `two-lines`, linked `ellipse`) have a late gain of at least 5% for *both* ideals. If tied,
   take the larger total late gain of the training-kinds ideal.
8. **Stage 0 result: short tasks have 3 examples.** Both ideals gain in 3 of the 4 saturation tests at that length, and in 2 of 4 with 2
   examples. Tripling the particles moved early errors by 0.014 or less, except for the training-kinds ideal on linked `ellipse` (up to 0.036
   at the middle point, which no rule uses). `ellipsoid` can be learned (late gain 11%), but the training kinds give no late gain there, so it
   can only be labelled "not covered by training" or "keeps improving" for saturation.
   No stop condition was met. Final ideal numbers use 400 streams per test and run next to the main training.

**Stage 1 result, before the main runs:**

9. **Learning rates,** by validation loss on training kinds after 5,000 steps (0.0003 / 0.001 / 0.003): SRWM 0.709 / 0.666 / **0.644**; DeltaNet
   0.696 / **0.566** / 0.652; Transformer 0.691 / 0.521 / **0.498**. SRWM and the Transformer picked the highest rate tried, so an even higher one
   might suit them better. The grid was not extended: every network keeps the same tuning budget.
10. **Runtime.** With five jobs at once, steps take 1.3 to 2 times the processor time of one job alone. Projected Stage 2: 47 CPU-hours, 10
    hours elapsed with the longest jobs first, about 11 with pauses. That is below the 12-hour stop point.
11. **The entry check is now enforced inside every rule.** A trial of the report on untrained networks labelled them "saturates too early".
    Fixed, with a test, while the main runs were in their first minutes and before any of them had been evaluated. The rule itself is unchanged.

**Stage 2 result, before any held-out evaluation was read:**

12. **All 18 main runs and 8 final ideal jobs finished with no failures,** in 8.1 hours elapsed (02:12 to 10:16 on 2026-12-20), with no heat
    warning. Final validation loss on training kinds, seeds 0/1/2, `stay` then `switch`: Transformer 0.405/0.413/0.403 and 0.434/0.452/0.454;
    DeltaNet 0.475/0.446/0.431 and 0.484/0.483/0.475; SRWM 0.567/0.565/0.547 and 0.574/0.510/0.568. The ideal jobs ran next to the last
    training runs. No rule was changed.

**Stage 2b result (main runs, 20,000 steps), provisional where the rules require doubled training.** Full output: `results/rsi/p2/report_main.txt`,
verdicts in `verdicts_main.json`.

13. **Entry check:** SRWM `switch` seeds 0 and 2 fail (training-kind settled error up to 0.18 and 0.17); seed 1 and all `stay` runs pass. DeltaNet and the
    Transformer pass everywhere.
14. **Negative transfer:** Transformer `switch` **solved** (early harm 1-3%, settled at most 0.017, keeps 79-95% of the `stay` gain). DeltaNet `switch`
    **remains, provisionally** (early harm 7-10%, settled +0.056 to +0.072, all seeds and all 3 held-out kinds, grows with more old tasks; down from
    105-144% in `stay`). SRWM: no verdict. The matched probe puts DeltaNet's harm in the mechanism (same sign on every target).
15. **Saturation:** DeltaNet and Transformer `switch` **saturate too early, provisionally** on `plane` and both linked tests; `two-lines` and
    `offset-line` unresolved; `ellipsoid` not covered by training. Networks are also far below the ideal on training kinds (e.g. `line` after 12
    tasks: 33-49% of fresh early error removed against 95%).
16. **DeltaNet recovery:** unresolved (excess over the Transformer 0.067 / 0.051 / 0.041; the third seed is below 0.05). No doubled run is needed for it.
17. **Stage 3 is required** for all three networks (SRWM: entry check; DeltaNet: transfer and saturation; Transformer: saturation): 9 `switch`
    runs at 40,000 steps with the same learning rates, queued after the 144 learning-curve evaluations. No rule was changed.

**Stage 3 result (doubled training, 40,000 steps, `switch`, 3 seeds per network), 2026-12-20.** Output: `results/rsi/p2/report_double.txt`,
`verdicts_double.json`. Nine runs, no failures; the laptop ran on battery twice (the runner dropped to two jobs) and shared the processor
briefly with an `ncm2` benchmark.

18. **Entry check:** every doubled run passes, SRWM included (training-kind settled error 0.085 to 0.123).
19. **Negative transfer, final:** Transformer **solved** (early harm 0-1%, settled at most 0.014, keeps 93-107% of the `stay` gain). DeltaNet
    **remains** (early 5-6%, settled +0.061 to +0.066, all seeds and kinds, grows with more old tasks). SRWM **remains** (early 9-12%, settled
    +0.040 to +0.051). In both, the matched probe puts the harm in the mechanism, with the same sign on every target.
20. **Saturation, final:** all three networks **saturate too early** on `plane`, linked `ellipse` and linked `mix` (16-36% of the training-kinds
    ideal's late gain); `two-lines` and `offset-line` unresolved; `ellipsoid` not covered by training. Doubled training raised the gains
    (DeltaNet `line` after 12 tasks 35-43% -> 56-59%, `plane` 6-11% -> 12-14%) but they remain far below the ideal (95% and 59%).
21. **DeltaNet recovery:** **persists** at 40,000 steps (excess over the Transformer 0.059 / 0.057 / 0.051). At 20,000 steps it was unresolved
    (one seed at 0.041), so this verdict rests on the doubled runs only. DeltaNet also recovers slowly when the switch is announced, so it has
    trouble dropping the old family, not noticing the switch. The 16-example Transformer recovers (+0.005).
22. **Restarting memory every 4 tasks** cuts DeltaNet's harm to 3.7% / 0.025 but keeps only 17% of its 57% `line` gain: not a sufficient fix.
