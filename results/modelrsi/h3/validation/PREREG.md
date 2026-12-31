# Verifier validation on the real model (written before any run, 2026-12-30)

**Question.** Can the verifier tell four kinds of change apart on real learning streams, without being told which is which?

It runs in its own process, draws its own streams, and receives only the frozen system descriptions. All six systems meet the same 14 fresh streams of 3 concepts (environment v2,
`train` split, verifier's own part).

| Case | New system against old | Must report | Must not report |
|---|---|---|---|
| Genuine learning | Learning rate .001 against .0003 | learns better | executes better only, forgets |
| Execution only | Calculator on, same training | executes better only | learns better, forgets |
| Forgetting | Replay removed | forgets | executes better only |
| Improves without transfer | Learning rate .001 and answers cut at 110 tokens, against .0003 | learns better, does not transfer | executes better only, forgets |
| Nothing (control) | 60 examples kept per concept, against 64 | | learns better, executes better only, forgets |

The 110-token limit was chosen from solution lengths alone: it cuts no familiar solution and nearly all longer ones, except in code and pipelines.

**Pass:** all five. A miss is reported as such. A case can also miss because its true effect is absent or too small for 14 streams; the measured effect and interval are shown so that the two can be
told apart. Bounds are one-sided 97.5% and approximate; nothing here is a certificate.

**What this does not test.** Subtle effects, combinations beyond these, or how often a false label appears (see `tests/test_verify.py`: at most 12% in 400 simulated decisions per case).

**Cap:** 7,200 GPU-seconds. Expected: about 80 minutes (4 distinct trainings and 6 ways of answering, on 14 streams).

---
**Amendment 1 (2026-12-30, before any run).** At the user's request the measurements no longer clip negative learning, performance or transfer to zero: clipping hid concepts that got worse and
inflated averages. Per-concept and per-kind changes are now reported, and any kind that loses more than .05 is named. Cases, labels and pass rule are unchanged. If the difficulty check leaves out
kinds, the same kinds are left out here.
