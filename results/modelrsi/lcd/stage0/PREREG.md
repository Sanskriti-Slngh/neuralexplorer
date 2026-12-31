# Learner-conditioned diagnosis, Stage 0: are the look-alike learners real?

Written 2026-12-30, before any GPU step. Design: [LEARNER_CONDITIONED_DIAGNOSIS.md](../../../../modelrsi/docs/LEARNER_CONDITIONED_DIAGNOSIS.md). Code: `modelrsi/scripts/lcd_stage0.py`, `modelrsi/mrsi/lookalike.py`.
**Hard cap: 7,200 GPU-seconds.** Stage 1 does not start automatically, whatever the result.

## Question
Do learners with similar reports and different planted causes really need different interventions, by more than measurement noise? No reader is trained here.

## The eight mechanisms of the design
| Expected remedy | Mechanism | Stage 0 |
|---|---|---|
| Rehearse old examples | **Lost**: long training on the new concept without replay | yes |
| Rehearse old examples | Corrupted: replay contained wrong solutions | no |
| Help while answering | **Overridden**: old concept kept, the newest takes over | yes |
| Help while answering | Rule known, arithmetic slips | no |
| Stronger training on the new concept | **Steps too small** | yes |
| Stronger training on the new concept | Replay crowds out new learning | no |
| No change | Healthy | no |
| No change | **Looks weak but at its limit**: hard concept | yes |

"Expected" is a guess. The answer is what is measured. Stage 0 fills four rows of the matrix; the other four are reported as not measured.

## Learners
An old concept (24 updates), then a new one. 64 examples each. Three streams (old, new, hard): digits, pipelines, graph; sequences, code, dynamic programming; operations, digits, graph. The calculator is on for all, as in the healthy learner of the diagnosis test.

| Mechanism | How it is made |
|---|---|
| Lost | New concept only, learning rate 2e-3, for *n* updates |
| Overridden | New concept with half of each batch replayed (24 updates), then *b* updates on the new concept only |
| Steps too small | New concept with replay, at a learning rate that is too low |
| At its limit | Hard concept with replay, normal settings |

**Doses** come from two separate streams, by rule, the first step that meets its target:
- *b* in 6, 12, 18: old problems right at most .10 in both streams, old rule still recognised at least .75.
- *n* in 24, 48, 72, 96: old rule recognised at most .45. If none does, the fallback is **forced loss**: the adapter is shrunk to .5, .25 or .1 before training on the new concept. That is artificial and will be said so.
- Learning rate in 3e-4, 2e-4, 1e-4: new problems right at most .15 in both.
- If no step meets a target, the closest is used and marked "not met". The run goes on; S1 and S2 then judge.

"Recognised": the model prefers the right working over three with wrong rules (chance .25). It uses the hidden rule, so it checks the planted cause and is never a signal.

## Interventions
From the learner's saved state, 12 updates each, repeated three times with different data orders:

| | |
|---|---|
| **No change** | It continues under its own settings |
| Rehearse | 6 of 8 examples per batch are old ones |
| Help while answering | Training as in no change; two similar worked examples are shown for each problem |
| Stronger training | Learning rate 2e-3, otherwise its own settings |

**Utility:** mean of validly solved new and old problems, 32 each, never used for reports or signals. Transfer is not measured.

## Reported in any case
1. Full matrix of utility, and separately old and new problems.
2. Noise: spread between repeats of the same intervention, against the spread between interventions. Differences with 95% bootstrap intervals over repeats and problems. The three streams are not resampled, so intervals speak for these streams only.
3. For each mechanism: the best intervention, **all interventions within .03 of it (equally good, no unique answer is forced)**, those clearly worse, and those undecided.
4. Measured seconds for each kind of signal.

*Clearly worse* means: at least .03 lower on average, interval above zero, and lower in all three streams.

## Criteria
| | Pass |
|---|---|
| S1 Reports alike | In both pairs: scores on old and new problems differ by at most .10 on average (larger of the two), and a nearest-average rule on the report tells at most 4 of 6 learners apart |
| S2 Causes real | Old rule recognised: lost at most .50, overridden at least .75, gap at least .20 in every stream |
| **S3 Different interventions** | *Lost / overridden:* each one's best is clearly worse for the other. *Too small / at its limit:* for the first, no change is clearly worse than its best; for the second, no change is within .03 of the best |
| S4 Answers about itself | Median over 8 statements: spread between mechanisms larger than between wordings |

**Readings fixed in advance**
- S1 or S3 fails for a pair: that pair cannot be used in Stage 1 as it is. The other pair is judged on its own.
- One remedy works for both members: reported as that, a fact about these learners. It is not evidence that signals are useless.
- S4 fails: arms C1 and C2 cannot be tested with this learner. A and B are not affected.
- **A failed criterion here says that this test bed is not ready. It does not show that learner-conditioned discovery, or the generator architecture, cannot work.** With three streams and doses set by hand, that could not be shown.
- If Stage 0 fails, the environment is not redesigned. The report says what failed, why, and whether the generator can go ahead meanwhile.
