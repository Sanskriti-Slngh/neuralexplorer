# Environment v2: built, all checks pass

2026-12-30. Code: `modelrsi/mrsi/tasks2.py`, splits: `modelrsi/mrsi/splits_v2.json`. Checks: `scripts/env2_audit.py` (1 minute, CPU), results and file hashes in
`audit.json`. v1 is unchanged. **No model has seen v2.**

| Audit finding in v1 | In v2 |
|---|---|
| About half of right unseen answers had wrong working | Every answer is scored as final answer, *valid* and *steps*; valid is primary |
| Stopping early could give the right answer | The answer never equals an earlier result |
| Sequences with one dominant answer | Such rules are excluded |
| Look-back of 4 mattered in 11% of familiar problems | Every problem needs it |
| A third of graph answers matched plain ascending order | None do; none match another visiting mode either |
| 62 of 72 familiar code tests used a trained program | None behave like a trained program |
| Held-out pairs visible in buggy training programs | Never |
| "Unseen" mixed length with new pairs | Separate labels: *pair* and *long* |
| Repeated invented words | Unique within a stream |

**All 13 checks pass**, over 49,280 problems (7 kinds, 40 concepts each). Every target agrees with a separately written solver. Shuffling right answers between problems
scores at most .10 for any kind.

**First attempts failed, and the environment was changed, not the thresholds:**
- K8: 3 programs that were not equivalent passed the hidden tests. Tests per problem went from 12 to 60.
- K12: too few held-out-pair programs in some code concepts. The minimum went from 3 to 6.
- Rule counts: graph and `evaluation` had under 400 behaviours. Ranges were widened, and graph got a fourth visiting mode.

**For review (reported, no pass mark)**
- **Graph rules have close relatives.** 4,864 of 6,191 agree with a rule in another split on over 90% of probe problems. None exceeds 98%. The splits are clean of
  equivalent rules, not of similar ones.
- All list operations occur in every split. Only their combinations are new.

**Not yet known**
- **Difficulty.** v2 rules have more parts and tests cannot be passed by luck, so scores will probably be lower than on v1. The preregistered check (28 runs, about
  half an hour of GPU) has not been run.
- v2 is not connected to the training loop yet. `lifetime.py` still loads v1.
