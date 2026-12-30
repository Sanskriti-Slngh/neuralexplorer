# H3 plan: independent verifier, versioning and rollback

Status: **for review.** Nothing is built or run. Starts after H1b has been reported.

## Purpose
Decide whether a proposed system is really better, using evidence the proposer cannot see or influence, and always be able to
return to an earlier version.

## Components

| Part | What it does | Source |
|---|---|---|
| System description and edits | Versioned, hashed; edits apply registered operators | New |
| Version store | Committed, provisional, rejected and rolled-back states; restore any version | States follow Task 8's `versioning.py`; storage is new, since that one holds only weight edits |
| Sequential test (PSV) | Paired betting test that can stop early; error rate shared across all decisions | Task 8 `psv.py`, copied and checked against the original |
| Evidence registry | Each concept used in at most one decision; must be drawn after the candidate is frozen | Follows Task 8 `evidence.py` |
| Verifier process | Holds pools, checkers, budgets and ledger; accepts a system description and returns a verdict | New; process split follows `srsi_data/evaluator.py` |
| Diagnostics service | Detailed reports on the diagnosis pool, for current and candidate systems | New, separate from the verifier |

## How a decision is made
1. **Validity:** schema, legal operator, declared cost, parent is the current version.
2. **Execution check:** the edited component must actually run and change behaviour. An inert edit is rejected.
3. **Screen:** 14 paired concepts. Clear failures stop here. Passing makes an edit *provisional*, never "verified".
4. **Gain:** sequential paired test on AULC. Null: no improvement.
5. **Retention:** paired 3-concept streams. Null: accuracy on earlier concepts falls by 0.10 or more.
6. **Cost:** measured compute within the declared limit.
7. **Commit,** then monitor on later data and roll back if harm is detected.

**What the generator is told:** verdict and which requirement failed. Detailed curves, answers and process signals come from the
diagnosis pool, for rejected candidates too. Acceptance scores and examples are never released.

**Authority:** only the verifier process can change the committed version. The generator can submit and read reports, nothing more.

## What verification costs
Simulated with Task 8's betting rule: total error 0.05 across an unlimited number of decisions, one candidate per decision, differences
in [-1, 1], 600 simulated decisions per cell. Values are the paired units needed for an 80% chance of acceptance.

| True gain | SD 0.10, 1st decision | SD 0.15, 1st | SD 0.25, 1st | SD 0.15, 6th |
|---|---|---|---|---|
| 0.05 | 119 | 152 | 350 | 265 |
| 0.10 | 54 | 62 | 91 | 111 |
| 0.20 | 27 | 28 | 34 | 52 |

Showing that retention falls by less than 0.10 takes 49 stream pairs at SD 0.10 and 71 at SD 0.20, for the first decision.

In concept runs, for a true gain of 0.10 at SD 0.15 on the first decision:
- Gain: 62 pairs x 2 systems = 124.
- Retention: 49 to 71 stream pairs x 2 systems x 3 concepts = 294 to 426.
- **One fully verified change: about 420 to 550 concept runs.** At a hypothetical 60 s each, that is 7 to 9 hours.

**Consequence:** full verification of every edit would make H4 unaffordable on this machine. Proposal: screen each edit cheaply as
*provisional*, and fully verify **checkpoints** that bundle several edits. Unverified intermediate systems are labelled as such, and
no claim rests on them. A checkpoint that fails is rolled back as a whole.

## Second limit: the supply of fresh rules

| Kind | Distinct rules in `selection` | In `evaluation` |
|---|---|---|
| Graph traversal | **8** | 13 |
| Dynamic programming | 29 | 31 |
| Digit functions | 32 | 24 |
| Sequences | 113 | 124 |
| Operations, pipelines, code library | Effectively unlimited | Effectively unlimited |

An equal share for graph problems would run out after 56 concepts, which is less than one decision. Options:
1. Draw mainly from the three large kinds and cap the small ones. Simple, but conclusions lean towards those kinds.
2. **After H1 and H1b, add larger rule spaces for the four small kinds as a new environment version** (recommended). H1's data and
   criteria stay untouched, and H1b findings on those kinds would need a small re-check.
3. Reuse rules under new names. Not recommended: a system could have adapted to the rule already.

## Validation of the verifier itself

| Test | Expected | Compute |
|---|---|---|
| Null: identical systems, resampled from H1b records and simulated | False acceptance at or below the set level | CPU only |
| Known good: Base against the best H1b system | Accepted | Up to 28 pairs: 56 concept runs |
| Known bad: learning rate broken, or placebo retrieval | Rejected at the screen | 14 pairs each: 56 concept runs |
| Better but forgetful, built from H1b records | Rejected on retention | CPU only |
| Inert edit | Rejected before any test | None |
| Attacks: read pools, alter a checker, exceed budget, reuse evidence, submit after seeing data | All blocked and logged | None |
| Rollback after three commits | Description and weights restored exactly; same outputs | 2 concept runs |
| Crash during a decision | Resumes without reusing or losing evidence | None (tiny model) |

**Validation total: about 115 concept runs** (1.0 h at 30 s, 1.9 h at 60 s, 3.8 h at 120 s; scenarios, not measurements).

**Isolation limits.** With settings-only edits, a separate process and hash checks are enough. A process running under the same user
account could still read files, so model-written code needs a real sandbox. That is a precondition for operator growth step 3, and is
outside this plan.

## Milestones

| | Deliverable | Done when |
|---|---|---|
| V-M1 | System description, edit and operator schemas, version store, rollback | Round-trip, hash and rollback tests pass |
| V-M2 | PSV and evidence registry in `modelrsi` | Same decisions as the Task 8 code on identical inputs |
| V-M3 | Verifier process and diagnostics service | Attack and crash tests pass on the tiny model |
| V-M4 | CPU validation from H1b records; margins and sample caps frozen | Null error within the set level. **Review stop** |
| V-M5 | GPU validation: known good, known bad, rollback | All behave as expected |
| V-M6 | Report with measured cost per decision and an affordable H4 size | **Review stop** |

V-M1 to V-M3 need no GPU, so they could be written while H1b runs, if you approve that overlap.

## Decisions needed
1. Verify checkpoints fully and screen single edits, instead of fully verifying every edit? Recommended: yes.
2. Enlarge the four small rule spaces after H1b? Recommended: yes.
3. Is a retention margin of 0.10 acceptable? A margin of 0.05 needs 112 to 220 stream pairs.
