# H3 plan: independent verifier, versioning and rollback

Status: **approved 2026-12-30 with a 0.05 retention margin.** Non-GPU parts are built in parallel with H1b, isolated from it until
integration testing.

Progress: V-M1 and V-M2 are done. V-M3 is partly done: the verifier process, attack tests and crash tests exist, while the diagnostics
service and the contamination-check gate for environment v2 do not. All of it has run on synthetic systems only.
Accumulating evidence across experiences and generations: [H3_ACCUMULATION.md](H3_ACCUMULATION.md).

**Revised 2026-12-30: four measurements.** The verifier now tests learning, process, transfer and retention, counting only validly worked answers. Where this plan says "gain", read
the goal named by the edit. The other three each get the 0.05 no-loss rule that was approved for retention, against the previous and the first certified system.
- All requirements must hold together, so the extra ones do not raise the chance of a false certificate.
- They cost more evidence: pairs for an 80% chance go from 139 to 153 at SD 0.10, and from 182 to 211 at SD 0.15 (300 simulated decisions each, a true gain of 0.10, no
  true loss, independent noise). The cost tables below are about 10% to 16% too low.
- Certification uses environment v2, now [built](../../results/modelrsi/env_v2/REPORT.md). The gate that makes the verifier require its audit file is still to be built.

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

## Three levels of trust

| | **Screened** | **Probation** | **Certified** |
|---|---|---|---|
| Purpose | Discard poor edits cheaply | Let the search build on a promising edit | Establish a real improvement |
| Applies to | One edit | A stack of up to 5 screened edits | A checkpoint: a bundle that should persist |
| Evidence | 14 paired concepts | 28 further paired concepts, plus monitoring while in use | Sequential test on fresh concepts |
| Rule | 80% lower bound on gain above 0 | Gain still positive; rolled back automatically on signs of harm | Gain above 0 **and** loss of retention below 0.05 **and** cost within limit |
| Error guarantee | None | None (approximate intervals) | Yes: at most 5% chance of any false certificate per experiment |
| Concepts from | Verifier's own part of `train` | Same | `selection`, each used once |
| Can become the persistent system | No | No, exploratory copy only | Yes |
| May be called an improvement | No | No | Yes |

With differences of SD 0.15, the screen passes a true gain of 0.10 95% of the time, a gain of 0.05 65%, no change 21%, and a loss of 0.10 almost
never.

**Before screening,** an edit must pass free checks: schema, legal operator, declared cost, correct parent, and proof that the edited part
actually ran and changed behaviour.

**Two pointers.** The *certified* version moves only on certification. The *exploratory* version may include probation edits and returns to the
certified one if probation fails, the stack reaches 5 without a certificate, or certification fails.

**Enforced in code:** every version carries its status, and the report writer refuses to describe an uncertified version as an improvement.

**Outcomes stay separate.** Each requirement ends as *supported*, *refuted* or *inconclusive*. Reports list refuted and inconclusive certificates
apart. An inconclusive one keeps its probation status and can be continued on fresh concepts at no extra error.

**Three claims stay separate:** one modification, a sequence of modifications, and the cumulative system. A certificate supports only the
cumulative claim for the exact version tested, against the certified version it replaces.

## Protecting earlier capabilities
- **Primary:** loss of retention below **0.05**. The 0.10 boundary is reported as exploratory and can never authorise acceptance.
- **No slow drift.** Several certificates could each lose just under 0.05. So from the second certificate on, retention must also be
  within 0.05 of the *first* certified system, not only the previous one.
- **No hidden losses in the average.** Results are listed per kind. Any kind with an estimated loss above 0.05 is named beside the headline.
- **Every report states gains and losses together,** including results that fail the 0.05 limit but would have passed at 0.10.
- **Not covered:** general abilities from pretraining, such as ordinary text or code. Certificates say so.

**What the generator is told:** verdict and which requirement failed. Detailed curves, answers and process signals come from the
diagnosis pool, for rejected edits too. Screening, probation and certification scores are never released.

**Authority:** only the verifier process can change either pointer.

## What verification costs
Simulated with Task 8's betting rule, 600 decisions per cell. Up to 4 certificates per experiment, each at error level 0.0125. Values are
the pairs needed for an 80% chance of passing.

| SD of paired differences | Gain, if truly 0.10 | Retention within 0.05, if truly unchanged |
|---|---|---|
| 0.05 | 60 | 116 |
| 0.10 | 66 | 136 |
| 0.15 | 76 | 175 |
| 0.20 | 88 | 260 |

Retention sets the size. It needs streams of several concepts, and the same streams also test gain, so the two costs do not add up as
the previous version of this plan assumed.

| Step | Concept runs (SD 0.10 to 0.15) | Hours at a hypothetical 60 s |
|---|---|---|
| Screen one edit | 14, plus 14 whenever the reference system changes | 0.2 to 0.5 |
| Probation for a stack | 56 | 0.9 |
| First certificate, 2-concept streams | 544 to 700 | 9 to 12 |
| First certificate, 3-concept streams | 816 to 1,050 | 14 to 18 |
| Later certificates, with the extra comparison to the first | 1.5 times as many | |

Moving the margin from 0.10 to 0.05 is what makes certificates this expensive. The stream length is chosen from H1 and H1b: the shortest
that still shows forgetting.

**Does this scale?** For 100 candidate edits, using 3-concept streams at SD 0.10:

| Policy | Concept runs |
|---|---|
| Certify every edit | 81,600 or more |
| Screen all (reference system rerun 10 times), 10 probation stacks, 2 certificates | about 4,100 |

That is about 20 times cheaper, yet still about 69 hours at 60 seconds a run. Ways to reduce it further, to be tested on H1b records
without GPU time:
1. Stop a screen after 5 pairs when an edit is clearly worse.
2. Reuse the reference system's results across edits screened against it.
3. Shorter learning budgets at the screen, if they rank edits the same way as full ones.
4. Reuse trained adapters for edits that change only how answers are produced. These need no new training.
5. Predict screen outcomes from logged results, to order candidates only. Such a prediction never replaces a test.

## Second limit: the supply of fresh rules

| Kind | Distinct rules in `selection` | In `evaluation` |
|---|---|---|
| Graph traversal | **8** | 13 |
| Dynamic programming | 29 | 31 |
| Digit functions | 32 | 24 |
| Sequences | 113 | 124 |
| Operations, pipelines, code library | Effectively unlimited | Effectively unlimited |

These counts are also slightly optimistic: some rules behave identically across v1 splits (see `h1/RUN_NOTES.md`). Certification therefore
uses **environment v2**, approved for after H1b and [preregistered](../../results/modelrsi/env_v2/PREREG.md) with behaviour-based splits.
Its target of 400 rules per kind gives 2,800 `selection` concepts, enough for about 5 or 6 first certificates with 3-concept streams.

## Validation of the verifier itself

| Test | Expected | Compute |
|---|---|---|
| Null: identical systems, resampled from H1b records and simulated | False acceptance at or below the set level | CPU only |
| Known good: Base against the best H1b system | Passes screen and probation | Up to 28 pairs: 56 concept runs |
| Known bad: learning rate broken, or placebo retrieval | Rejected at the screen | 14 pairs each: 56 concept runs |
| Better but forgetful, built from H1b records | Not certified at 0.05, even if it would pass at 0.10 | CPU only |
| Slow drift: several steps losing 0.04 each | Stopped by the comparison with the first certified system | CPU only |
| Report on an uncertified version | Report writer refuses to call it an improvement | None |
| Inert edit | Rejected before any test | None |
| Attacks: read pools, alter a checker, exceed budget, reuse evidence, submit after seeing data | All blocked and logged | None |
| Rollback after three commits | Description and weights restored exactly; same outputs | 2 concept runs |
| Crash during a decision | Resumes without reusing or losing evidence | None (tiny model) |

**Validation total: about 115 concept runs**, about 1.9 hours at a hypothetical 60 s. These test screening, probation and rollback. The first real
certificate is a separate, much larger cost and is not part of this total.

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

## Isolation from H1b while both are in progress
- H3 code lives in `mrsi/verify/`. It imports nothing from H1b code, and H1b imports nothing from it.
- H3 development uses synthetic data and the tiny model only. It does not read H1b records before V-M4.
- H3 tests draw from seeds reserved for testing. They never draw from `selection` or `evaluation`.
- Separate ledgers. No GPU use by H3 before V-M5.
- V-M4 is the integration point and has a review stop.
