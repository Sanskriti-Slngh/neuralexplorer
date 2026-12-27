# DRAFT (not approved, not run): learned geometry writer at D = 16 and D = 32

Date: 2026-12-27. Drafted because follow-up D's frozen rule read **OUTPERFORMS**: the learned writer beats dominant-direction
suppression on all seeds, both learners, c1 and b (`research/rsi_phase12_supp_findings.md`).

**Nothing here runs without approval. It needs training** (network, writer and transformer at the new dimensions), and probably
GPU time.

## Why scale, and what the D = 4 results do and do not license

What D = 4 shows:
- The writer's gain is reliable but small: −0.007 to −0.010 against the network.
- Its mechanism is context-dependent spectral shaping of the write:
  - it reinforces a correct, solitary dominant direction;
  - it suppresses the dominant direction when the world looks rank-2 or the direction is stale.
- It is not selective discovery of the missing direction.

Why scale matters:
- At D = 4 there are only 2–3 irrelevant directions, so "which direction to strengthen" is nearly trivial.
- At D = 16 / 32 the number of plausible directions grows, and so does the cost of a stale direction.
- Three things become distinguishable there:
  - whether conditional shaping is worth more than fixed rules;
  - whether selectivity ever appears;
  - whether a sequence model learns the same thing in context.

What D = 4 does not license:
- Any claim that the learned writer beats *conditional* conventional rules. None has been tested (see Gate 0).
- Any claim about an in-context Transformer.
- Any claim that the network is equivalent to online RFM at the new dimensions. The user's instruction applies: **no conventional
  baseline is replaced by the network on the grounds of earlier equivalence.** Online RFM and R-evid run as their own pipelines.

## Gate 0 (D = 4, evaluation only, ~0.5 CPU-h; recommended before any scale-up)

A conditional suppression rule, conventional with three parameters, in the same harness as the writer:
- λ = sigmoid(a + b · log(λ2/λ1 of Macc) + c · logit(u1ᵀ Ĝnet u1)), with λ < 0 allowed (sharpening) via λ ∈ [−0.5, 1].
- The rule may sharpen as well as suppress, which is what the writer does.
- Tune (a, b, c) on split a by grid or Nelder–Mead on R* e(1-10). Evaluate on b and c1 against net, dir and supp@tuned, with both
  learners.

Branches, frozen now:
- If conditional suppression captures ≥ 80% of the writer's gain on all seeds (both learners, c1), the writer's contribution is a
  rule a human can write down. The scale-up should then be about the **principle**: spectral shaping conditioned on estimated rank
  and staleness, compared with whitening, RFM matrix powers and novelty-seeking updates. It should not be about the learned network.
- If it captures < 50%, the learned writer contains something beyond the hypothesised rule, and the scale-up below is justified.
- Between 50% and 80%: run the scale-up with the conditional rule as the main conventional comparator.

## Scale-up design (D = 16 and D = 32)

**Worlds.**
- Multi-index targets g(Uᵀx), with relevant rank r ∈ {1, 2, 4} at D = 16 and r ∈ {1, 2, 4, 8} at D = 32.
- Phase 10–12 classes for training (quad, bump, abs, sine-two analogues, lifted to rank r).
- Unfamiliar classes (prod, cubic, saw, gpsample) used only at evaluation.
- Environments:
  - the seven Phase 11–12 schedules (stationary, gradual, abrupt, recurring, svs, svs-rec, rec3), plus two new ones;
  - **stale-dominant**: at a change, the previous dominant direction leaves the subspace and the old second direction becomes
    dominant. A previously useful direction becomes irrelevant.
  - **decoy**: the previous dominant direction stays in the target as a small, high-frequency term a · sin(ω u_oldᵀx). It produces
    large gradient mass at a fraction of inputs but little predictive value, so gradient-outer-product writes are actively misled.
  - Defaults: a and ω chosen so that the decoy carries about 30% of gradient energy but under 5% of explained variance (fixed on
    the training distribution before any evaluation).

**Arms.** Every arm is evaluated through identical downstream learners: GP R* and the network's own learner with fresh states.

| arm | what it is | trained / tuned on |
|---|---|---|
| net | the Q7-drift architecture retrained at D | training worlds |
| dir | learned residual writer retrained on the frozen net | training worlds; checkpoint selected on split a |
| rw | reweight-only control | as dir |
| online RFM | recursive AGOP, its own pipeline (not the network) | dev split a (ε_h, s_h, rate) |
| R-evid | Phase 11 C*, its own pipeline | dev split a |
| supp (fixed) | A = I − λuuᵀ on the network's write and on online RFM's write | dev split a |
| **cond-supp** | Gate 0's conditional rule, on the network's write and on online RFM's write | dev split a |
| ICL Transformer | decoder trained on the same task distribution and number of tasks; the full history (72 tasks × 5 examples) plus the probe examples in context; predicts query targets | training worlds; size matched to net and 10× larger |
| P, I | oracle subspace and identity geometries (reference) | — |

**Primary** (pre-registered before any D = 16 evaluation; thresholds fixed):
- P1: dir − best conventional (min over online RFM, R-evid, supp, cond-supp; dev-selected) ≤ −0.010 on GP R* e(1-10), with the CI
  below 0 on all three seeds, at D = 16 on reserved confirmation worlds.
- P2: the same sign on all seeds at D = 32 (replication; the threshold is not required).

**Secondary** (reported, no claim without confirmation):
- dir against the ICL Transformer (matched and 10×) on the same probes.
- Equivalent examples saved.
- Gain by environment, especially stale-dominant and decoy.
- Selectivity (Δshare2, Δlog κ) and selective presence (not present2 alone).
- Rank inference: does σ track the true rank, and does that transfer to r = 4 and 8?

**Controls:**
- Shuffled-history geometry.
- Norm-matched cells.
- Independent worlds and unseen noise / history length.
- Divergent-stream exclusion.

## Compute and order (estimates to be replaced by profiling)

| step | work | where | rough cost |
|---|---|---|---|
| 0 | Gate 0 at D = 4 (evaluation only) | laptop | ~0.5 CPU-h |
| 1 | profile net / writer / transformer step cost at D = 16 | laptop | ~0.5 CPU-h |
| 2 | D = 16: net (3 seeds), writer + rw (3 seeds each), transformer (2 sizes × 3 seeds), conventional tuning, evaluation | ORCD GPU likely (needs approval) | to be set from step 1 |
| 3 | D = 32 replication, only if P1 is met | as step 2 | about 2–4 × step 2 |

Stop rules:
- Stop after step 1 to report costs and request approval.
- Stop after step 2 if P1 is not met: no D = 32 and no redesign.

## Relation to the earlier proposal (in-lifetime α adaptation)

Deployment-time adaptation of the writer's residual strength is still the only route to the stated goal in this architecture.
Follow-up D sharpens what α would have to adapt to: the rank and staleness context. It also suggests a better-targeted adaptive
scalar: the sign and size of the write's spectral shaping, rather than α alone.

The α-headroom check (~0.4 CPU-h, evaluation only) and Gate 0 are both cheap and independent. Running both before any scale-up is
the most decisive next use of the remaining 1.2 CPU-h of the extra budget.

## Update 2026-12-27: Gate 0 and the α check were run (follow-up E)

- **Gate 0: WRITER BEYOND.** Conditional suppression captures 0%. Per the branch above, the scale-up is justified. cond-supp remains
  in the arm list as a conventional control, not as the main comparator; the main comparators are online RFM, R-evid and the ICL
  Transformer.
- **α: NO HEADROOM.** The trained strength is optimal and per-world adaptation loses. The "relation to the earlier proposal" section
  is superseded: in-lifetime adaptation of the writer's strength is not a route to the stated goal here.
- Still a draft. It needs approval, training and probably GPU time.
