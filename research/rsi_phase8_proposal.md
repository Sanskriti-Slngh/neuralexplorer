# Phase 8 proposal (DRAFT, 2026-12-25, awaiting approval; nothing in it has been run)

## Where Phase 7 ended

Under rules fixed in advance, on three seeds and independent evaluation worlds (`research/rsi_phase7_findings.md`):
- **Replicated:** experience written into the input metric Q during a lifetime, with no gradient step, speeds up the network's own learning of unseen-family tasks; the effect is learned, needs accumulation, is caused by Q, and is world-specific.
- **Failed:** being *better than the conventional learner* at first contact. Claim 1 (examples 1–3) fails; Claim 3 (examples 1–10) ties AGOP.
- **Diagnosed (exploratory, C6):** Q carries all of the benefit and is nearly as good as an oracle Q. The carried bank state carries only harm on an unseen family, and masks Q on the first examples. With Q alone the failed rules would have passed on the worlds examined, except that absolute error on examples 1–3 would still trail AGOP by 0.03–0.05.

## The question for Phase 8

Can the network itself use its written Q without being hurt by its carried bank on an unfamiliar family, and does that make it a better learner of unseen problems than the conventional one?

## Option A — evaluation only (no training; about 1 CPU-hour)

Test the existing nine checkpoints under one fixed lifetime rule, **"Q-only lifetime"**: the bank is reset at every task start, for the whole lifetime including the 48-task history, so Q is written and used with no bank at all. This is cleaner than the C6 intervention (there, Q was written while the bank was active).

- Fourth independent world set (`cross-rep8`), references rebuilt, paired across arms.
- Claim 1 (S1, B1, examples 1–3) and Claim 3 (T1–T8, examples 1–10) applied **unchanged**, each seed separately, plus one new absolute rule on examples 1–3: e(same48) < e_AGOP(same48), interval excluding 0. On C6's numbers that last rule is expected to **fail**; it is included so a pass on the others cannot be read as beating AGOP early.
- Reported with it: what the rule costs on families the lifetime *has* seen (the training-class diagnostic), since resetting the bank discards same-family reuse.
- **Limit:** the reset is imposed by the experimenter, not learned. A pass shows that the lifetime-written metric by itself is sufficient; it does not show the network knows when to rely on it.

## Option B — training (needs approval; about 2.5 CPU-hours per training)

Let the network learn the decision instead of imposing it. Two candidate arms, each at seeds 0–2 (7.5 CPU-hours per arm), same streams, steps and learning rate as Phase 7:

- **Q8f — metric plus fresh learner, no bank.** The simplest system the diagnosis points to. It also trains the starting learner under the geometry it will actually see, which targets the second, smaller cost (the worse first step).
- **Q8g — learned use of the bank.** Q7 with one added learned gate, a function of the existing context features, scaling how much carried bank prior enters a newly announced task. Keeps same-family reuse where it helps.

Training streams would need unfamiliar-family starts for the gate to have something to learn from; the Phase 7 new-family tail already provides them.

## Pre-registration (to be fixed in a dated addendum before any run)

- Claim 1 and Claim 3 unchanged, on a new world set, each seed judged separately, seeds never pooled.
- Arms compared against Q7 (does the change help?), N7, untrained references, AGOP and the oracle, with absolute errors and different-world controls at every cell.
- Ladder: Claim 1 with the absolute early rule on all seeds = the goal statement met at first contact for a one-level, hand-designed-form mechanism; Claim 1 without the absolute rule = better gain than the conventional learner but not better error; otherwise not met.

## What Phase 8 cannot show, stated now

The update's form stays hand-designed and there is one level of self-modification. Passing every rule above would show a network that improves part of its own learning rule during its lifetime and thereby learns unseen problems better. It would not show recursion or compounding, and the held-out families would still share the training worlds' structure.

## Recommendation

Option A first: it is cheap, uses no training, and tells us whether Option B is worth its compute. Then Q8f, as the smallest trained change.
