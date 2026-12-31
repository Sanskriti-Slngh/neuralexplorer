# Environment v4: audit and difficulty check (preregistration)

**Written 2026-12-30, before the v4 audit or any v4 GPU work.** It is frozen before execution: once the check has started, nothing here changes.

## Background
- v3 failed its preregistered check (`../env_v3/difficulty/verdict.json`). D1 failed: graph .135 and DP .167 were below .20. D4 failed: 22.5% of right answers had wrong working, and DP supplied 67 of the 119.
- That verdict, and every v1, v2 and v3 file and result, stay unchanged. The v4 audit checks v3 against recorded hashes (K15).
- **Approved:** v4 without DP, at most **2,300 GPU-s**.

## What v4 is
- **Code:** `modelrsi/mrsi/tasks4.py`.
- **Kinds:** v3 with DP removed. Six kinds remain:
  - math: ops, seq, digits;
  - algo: pipe, graph;
  - code: kit.
- **No other change.** Each remaining kind keeps v3's rules, problem generators, scoring and split table (`splits_v3.json`, used unchanged and checked by hash).
- **Fresh randomness:**
  - new namespaces (`v4/...`) for fingerprints, concepts and data;
  - check seeds **1100–1103** (v2 and v3 used 1000–1003).
  - Before execution, the 24 check concepts share no problem with v3's check (0 of 2,679 prompts). One small-kind rule recurs by chance.
- **Graph is kept and unchanged**, as the review asked.

## Audit (CPU), `modelrsi/scripts/env4_audit.py`
- Generated from v3's audit. It runs v3's checks K1–K13 on v4, plus:
  - K14: v2 unchanged;
  - K15: v3 unchanged (code, split table, preregistration, failed verdict).
- **Behaviour target:** ≥ 400 in selection and evaluation for every small kind.
- **Pass:** all checks. A failure is fixed by changing the environment, never a threshold, and the audit is rerun.

## Difficulty check (GPU), `modelrsi/scripts/env4_difficulty.py`
- **Concepts:** 24, i.e. 6 kinds × 4, `train` split, seeds 1100–1103.
- **Procedure:** H1's learner, 64 examples, 24 updates. Scored before training and every 6 updates (plain execution). The final adapter is also scored with the arithmetic checker.
- **Cap:** 2,300 GPU-s. Before each concept the driver checks that 130 GPU-s remain.
- **Exploratory graph arm:**
  - graph concepts 1100 and 1101 with 12 updates per chunk (48 in all);
  - runs only after all 24 preregistered concepts, and only if 220 GPU-s remain for each;
  - **not a criterion.**

### Criteria
All criteria use plain, unassisted execution and exact-match grading (`grade1`), as in v3.

| | Criterion | Threshold |
|---|---|---|
| D0 | Not known beforehand | Mean valid before training ≤ .05 |
| D1 | Learnable | Familiar valid ≥ .20 in ≥ 5 of 6 kinds (v3: 6 of 7, i.e. at most one kind below) |
| D2 | Room to improve | Mean familiar valid ≤ .85 and mean unseen valid ≤ .85 |
| D3 | Generalisation measurable | Unseen valid ≥ .05 in ≥ 4 of 6 kinds (v3's 4, not lowered) |
| D4 | Luck | **See "D4" below** |

**Verdict rule (as v3):**

| Result | Consequence |
|---|---|
| All pass | Validated |
| D1 or D3 fails | The kinds below threshold are named and left out of later decisions, provided ≥ 4 kinds with ≥ 1 per family remain; otherwise revise |
| D4 | Kinds above the luck-rate limit are always left out; D4 fails (revise) only if too few kinds remain (see D4) |
| D0, D2 or D4 fails | Revise |

### D4
**Decided by the user on 2026-12-30, before the check:** the per-kind luck rate.

- **Definition.** For each non-code kind, the *luck rate* is the number of right answers whose working is not valid, divided by the number of outputs whose working is not valid. It is measured at update 24, over familiar and unseen problems together.
- **Criterion D4.** Every non-code kind with a luck rate above **.15** is named and **left out of later decisions**. D4 passes if the kinds that remain number at least 4, with at least 1 per family. This counts these kinds together with any left out by a failed D1 or D3. Otherwise D4 fails, and the environment is revised.
- **Why this definition.**
  - The share of right answers that are lucky depends on how much has been learned. When valid is low, chance hits on small answer spaces dominate it. For example, a wrong computation still ends on the right answer about 1 time in 10 when answers are taken mod 10.
  - The luck rate does not depend on that. It detects answers that are guessable without the procedure: v3's DP had .38.
  - The v4 audit's K12 gives the chance level directly: a wrong problem's answer is right .062–.099 of the time in math.
- **Disclosure.** This definition was chosen after seeing v3's data, where every kind except DP had a rate of .10 or less. v4's fresh seeds make the check an independent test of it.
- **Not a criterion, always reported** (review finding 1): the share of right answers that are lucky, as an aggregate (code included, v3's definition), for non-code kinds, and per kind.
- **Projection from v3's data without DP,** reported now so that it can be compared with the outcome: non-code share 20% (52 of 260); aggregate share 11.7%.

### Also reported, whatever the verdict, with every failure listed (`report.json`, field `failures`)
**1. Lucky right answers (review finding 1).**
- Reported as an aggregate (code included, as v3), for non-code kinds, and per kind.
- Each is given as a share of right answers, and also as a rate among wrong working.
- **Code cannot have a lucky answer:** it is graded by running the program, so `valid` equals `answer`. It therefore appears only in the aggregate.

**2. Equivalent working (finding 2).**
- **Audit on v3** (`../env_v3/equivalence_audit.json`, `scripts/env3_equivalence_audit.py`): exact matching rejected **1** answer whose working was strictly equivalent, out of 1,152 outputs. It was in ops (`0*2` written for `2*0`). The other 118 lucky answers have truly wrong working.
- **In v4**, valid under strict equivalence (`mrsi/equivalence.py`) is reported beside exact matching, per kind.
- **Rule:** exact matching stays the grade for the criteria and for H1b. If equivalence grading would change any criterion's outcome, or raise any kind's familiar or unseen valid by more than .02, the verdict still stands as graded. But H1b does not start until that grading question has been reported and decided.

**3. Ceiling kinds (finding 3).**
- Each kind is reported with its final familiar and unseen valid, its learning speed (AULC of familiar valid over updates 0–24, and the first update reaching ≥ .5), and its learning curve.
- A kind with familiar or unseen valid > .85 is classed **"ceiling: learning speed and retention only"**. Final-accuracy differences on it are not read as headroom.
- In v3, code (kit) was at .969 / .958. If it stays above .85, H1b keeps it in streams for retention and learning speed, and reports MDEs with and without ceiling kinds.

**4. Graph (finding 4).** The v3 failure is not assumed to be sampling noise.
- **Already found on CPU** (v2 + v3 traces, 8 concepts):
  - the familiar valid mean is about .17 in both versions, and differs by traversal mode;
  - 95 of 159 failures start at the first waiting list, and in almost all of them the right node is visited but the waiting list is wrong (missing nodes 69, wrong order 52, extra nodes 25);
  - the training loss is low (0.03–0.06), while valid is still rising at update 24.
- **v4 reports,** per graph concept: mode, curve and first-error types. It also reports the 48-update exploratory arm.
- "Slow to learn at 24 updates" and "not learnable" are distinguished only descriptively.

**5. Execution (finding 5).**
- Execution-assisted results (arithmetic checker) are reported separately from plain execution, together with the share of unseen failures that are arithmetic slips.
- Plain execution stays the primary learning measurement here and in H1b (the verifier's `learning`).

**6. Comparisons:** with v3 per kind, and seconds per concept.

## Run conditions
- Approved cap 2,300 GPU-s.
- AC power only. Only when no other GPU experiment is running (the other session has confirmed).
- H1b's calibration requires a passed `env_v4/difficulty` (documented amendment in `../h1b_headroom/calibration/PREREG.md`).
