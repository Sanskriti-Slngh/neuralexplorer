# Phase 7 proposal (DRAFT, 2026-12-24; nothing runs before approval)

## Motivation (from the Phase 6 findings and Addenda 1–2)

- In Phase 6, the networks learned a world-specific *weight prior* (Sig) that helps linear training families. It hurts unseen nonlinear families.
- Their adapters barely capture the subspace.
- Given the true subspace at the input, the same learners would gain up to 0.12 on unseen classes.
- Separately, carrying family-specific priors to a new family costs +0.11 to +0.19.

## Proposed change (one architectural change, one training change)

**1. Lifetime-written input metric (architecture).** The lifetime state gains Q [D×D], initialised to I. The input to the backbone becomes Q·x.
- At each task close, a learned writer net updates Q. Its inputs are per-task statistics the model already has: the posterior mean of the output weights, back-projected to input space through the backbone Jacobian (a learned, AGOP-like signal).
- The meta-parameters (writer weights) are trained by outer-loop gradient only. Within a lifetime, Q changes only by the network's own writes: no gradient updates.
- This is the candidate "learning-algorithm state". It changes how every later task is learned (its input geometry), not what any task's answer is.

**2. New-family training objective (training).** In training streams, the last 8 tasks of each 48-task window come from a training family *not* used earlier in that window, and that window's loss is weighted × 2.
- Writes that help new families are rewarded.
- Writes that only memorise familiar families are not.
- The held-out classes stay unseen.

## Arms (seed 0 pilot, matched to Phase 6: 5000 steps, 12 × 480 examples)

| Arm | Description | Role |
|---|---|---|
| Q7 | bank + Q writer + new-family objective | main arm |
| Q7-reset | Q7 with Q reset to I at every task (writes cannot accumulate) | ablation: accumulated learning-mechanism state |
| N7 | bank without Q + new-family objective | separates the objective from the architecture |
| L6 (exists) | Phase 6 reference | reused |

Cost: about 3 × 2.2 CPU-hours of training plus about 20 minutes of evaluation, roughly 7 CPU-hours.

## Pre-registered rules

All rules use the same cells, statistics and streams as Phase 6, and the same held-out classes, which stay unseen.

- **S1 (unchanged):** for Q7, same48 − P0 ≤ −0.02, upper bound < 0, on ≥ 3 of 4 held-out classes.
- **B1 (unchanged):** g(Q7) − g_c(AGOP) ≥ 0.02, interval excluding 0.
- **M1, mechanism:**
  - Q-subspace capture ‖Q U‖² / ‖Q‖² after the prefix: same world − different world ≥ 0.10, interval excluding 0.
  - Swapping Q between worlds carries ≥ 50% of G6.
- **M2, accumulation:** Q7 − Q7-reset ≤ −0.02 on the S1 metric, interval excluding 0.
- **M3, objective vs architecture:** Q7 − N7 ≤ −0.02, interval excluding 0.

**Claim ladder, fixed now:**
- S1 + B1 + M1 + M2 would support "the network changes its own learning mechanism during its lifetime, and this makes it better at unseen problems than a conventional statistical learner". It would be a single-seed claim, pending a 3-seed replication.
- S1 without M1/M2 is reported as transfer only, with no mechanism claim.
- No claim of recursive self-improvement (repeated improvement of the improver) is made in Phase 7.
