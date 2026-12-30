# H1 diagnostic: examples or updates? (written before running, 2026-12-30)

**Question.** H1 was still improving slowly at update 24. Is it limited by the number of examples or by the number of updates?

**Design.** 7 concepts, one per kind, `train` split, behaviours not used anywhere in H1. Learner, learning rate and tests as in H1. Updates 1-24 are run once,
then the run branches from the identical state:
- **New:** 4 more chunks of 16 new examples, 6 updates each (128 examples, 48 updates).
- **Repeat:** the same 24 further updates on the first 64 examples (64 examples, 48 updates).

**Measure.** Accuracy averaged over familiar and unseen problems. Paired differences over the 7 concepts, 95% bootstrap interval.

| Reading | Requirement |
|---|---|
| More updates help | Repeat at 48 minus update 24: interval above 0 |
| New examples help beyond updates | New at 48 minus Repeat at 48: interval above 0 |
| Inconclusive | The interval contains 0; not reported as "no effect" |

Also reported: familiar and unseen separately, kinds reaching 0.70 on familiar problems, and error types. With 7 concepts, only large effects can be detected.

**This does not re-judge H1.** H1 failed C1 at 24 updates, whatever happens here. Budget: H1's unused 2,190 s.
