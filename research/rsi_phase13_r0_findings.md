# Phase 13 R0 pilot: findings (2026-12-28)

Plan: `research/rsi_phase13_r0_plan.md` (frozen, commit 4cc94f7, before any training). Code: `experiments/rsi/p13_r0.py`, plus two
eval-only add-ons written after the report: `p13_r0_mechseeds.py` (amendment 1 for seeds 1–2) and `p13_r0_supp.py` (supervision
contrasts). Results: `results/rsi/p13/r0/` (`report.txt`, `gate.json`, `mech_dir_seeds.txt/json`, `supervision_contrasts.txt`,
`execution_note.md`, `runner.log`). D = 16, GP R\* readout, e(1-10), split a, paired cluster bootstrap 95% CIs.
Compute: **41,807 of 57,600 CPU-s** (11.6 of 16 CPU-h). That includes ~1,100 CPU-s wasted on an abandoned pre-evaluation; see `execution_note.md`.

**Everything below except the gate is exploratory.** Split a selects both the checkpoint and the arm. The original P1 endpoint (dir as
registered) is untouched by R0.

## 1. Gate (frozen): NOT PASSED

| arm (seed 0) | selected step | net − X | ρ = (net − X)/H_priv5 | X − dir |
|---|---|---|---|---|
| dirA (aux loss) | 2000 | +0.0096 [+0.0076, +0.0120] | 0.084 | −0.0003 [−0.0014, +0.0007] |
| dirH (wider, spectral inputs) | 1250 | +0.0096 [+0.0074, +0.0123] | 0.084 | −0.0003 [−0.0014, +0.0006] |
| **dirAH** (both) = X\* | 1750 | +0.0099 [+0.0077, +0.0127] | **0.087** | **−0.0006 [−0.0019, +0.0006]** |
| dirS (aux only; diagnostic) | 1000 | +0.0078 [+0.0061, +0.0097] | 0.068 | +0.0015 [+0.0005, +0.0024] |

H_priv5(a) = 0.114 [0.107, 0.123]. Gate: ρ(X\*) ≥ 0.15 **and** X\* − dir ≤ −0.005 with CI < 0. Observed: ρ = 0.087 and −0.0006 with
the CI spanning 0, so the gate is **NOT PASSED** on both conditions. Per the plan, R1 is not proposed.

The three hypotheses of the redesign:
- **H-obj** (auxiliary true-gradient direction loss): dirA − dir = −0.0003 [−0.0014, +0.0007]; dirAH − dirH = −0.0003
  [−0.0012, +0.0006]. **No measurable effect.**
- **H-cap** (4× wider writer with equivariant spectral-projector inputs): dirH − dir = −0.0003 [−0.0014, +0.0006]. **No measurable effect.**
- **H-info** (supervised direction learning, dirS): it reaches only ρ = 0.068, and it is *worse* than dir (+0.0015 [+0.0005, +0.0024]) and
  dirA (+0.0017 [+0.0008, +0.0028]). This is a bound on these architectures, inputs, objective and 2,000-step budget. **It is not an
  information-theoretic ceiling (amendment 5).**

All four arms reach the same plateau of the auxiliary loss on the training batches. 1 − cos(Gw, T5) falls from 0.56 at step 25 to about
0.50 by step 1,000 and stays there:

| arm | mean over the last 400 steps |
|---|---|
| dirA | 0.503 |
| dirAH | 0.496 |
| dirS | 0.503 |

Neither direct supervision nor 4× capacity moves the writer's direction prediction beyond cosine ~0.5 from causal inputs. For comparison
(reachability run): GP gradients from the same 5 examples reach 0.31, and from 40 examples 0.83.

## 2. Mechanism at D = 16 (amendment 1): the D = 4 mechanism survives, somewhat weaker

T16a dir checkpoints at their selected steps, split a, development worlds. R = (e_net − e_interv)/(e_net − e_dir).

| seed | gain net − dir | R(matched_u1) | R(complement) | matched_u1 − dir | cos to truth: dir / matched_u1 / complement (net 0.42) |
|---|---|---|---|---|---|
| 0 | +0.0093 [+0.0076, +0.0111] | **0.78** | 0.15 | +0.0020 [+0.0011, +0.0029] | 0.480 / 0.461 / 0.447 |
| 1 | +0.0098 [+0.0078, +0.0123] | **0.67** | 0.08 | +0.0032 [+0.0022, +0.0044] | 0.480 / 0.461 / 0.445 |
| 2 | +0.0098 [+0.0080, +0.0122] | **0.74** | 0.18 | +0.0025 [+0.0018, +0.0033] | 0.479 / 0.462 / 0.443 |

D = 4 (M0, GP readout) for comparison: R(matched_u1) 0.83–0.91, R(complement) 0.13–0.32.

Readings:
- By the frozen reading (≥ 0.5), the writer's **per-task strength along the dominant direction u1 still carries most of the gain at D = 16**
  on every seed.
- The remainder is significant: matched_u1 − dir has CI > 0 on all seeds.
- Additivity falls from ~1.0 at D = 4 to 0.75–0.93. Some of the gain at D = 16 needs both parts together.
- Native-path and writer-path net agree on seed 0 (difference 0.0000).

## 3. Attribution (amendment 7): regulation, not discovery; privileged supervision adds nothing measurable

Seed 0, each arm at its selected checkpoint.

| arm | privileged supervision | gain | R(matched_u1): regulation | R(complement): other directions | cos to truth |
|---|---|---|---|---|---|
| dir | no | +0.0093 | 0.78 | 0.15 | 0.480 |
| dirA | yes | +0.0096 | 0.82 | −0.05 | 0.503 |
| dirH | no | +0.0096 | 0.75 | 0.03 | 0.478 |
| dirAH | yes | +0.0099 | 0.75 | −0.00 | 0.508 |
| dirS | yes | +0.0078 | 0.89 | −0.27 | 0.495 |

- **Regulation of existing directions.** For every arm, 75–89% of the gain is reproduced by giving the network's own write the arm's
  per-task strength along u1. The improvements come from better regulation of the existing dominant direction.
- **Direction discovery.** Privileged supervision does raise the write cosine to the true gradient (0.48 → 0.50–0.51). That improvement
  does not show up in error:
  - dirA ≈ dir and dirAH ≈ dirH;
  - the off-u1 changes retain ≤ 0 of the gain in the supervised arms;
  - in dirS, the purely supervised direction changes are harmful (R(complement) = −0.27) even though its cosine (0.495) is higher than dir's.

  So cosine to the true-gradient write is not the quantity that limits error. Moving directions toward the truth without the right
  per-task strength does not help.
- **Privileged supervision** contributes no measurable gain at fixed architecture (both contrasts −0.0003, CIs spanning 0).

## 4. ICL Transformer audit (amendment 6; no training)

Implemented and tested before R0 (`test_p13_icl.py` 11/11; details in the plan, section 5):
- Positional coverage is fixed: (recency, slot) embeddings, recency clipped at the training maximum of 71.
- The protocol is reconciled to n = 0–10, with icl_e = probe_e.
- Matched exposure: 2,000 steps = 84,000 lifetimes.
- Supervision differences are stated.

No Transformer training was run. GPU training still needs approval.

## 5. What this means for the goal (my reading)

1. **Redesign has run its course.** Three distinct redesign hypotheses (objective, capacity, supervised information) each change error by
   ≤ 0.0006 at D = 16. The learned writer appears to sit at a stable solution: per-task strength regulation along u1. Redesigning the writer
   further (R1 as proposed) is unlikely to change the research direction.
2. **The robust, reproducible finding is mechanistic.** The learned representation update is a per-task, label-dependent strength controller
   on the network's dominant update direction. This holds at D = 4 and D = 16 (3 seeds each), and it transfers to unseen classes and worlds
   (Phase 12 A–C). It is not a learned direction-discovery mechanism, and supervised direction learning from causal inputs plateaus at
   cosine ~0.5 within these budgets.
3. **What is and is not settled about the baselines:**
   - At D = 4, Gate 0 found that a 3-parameter conventional rule on the accumulated spectrum ratio and the write's agreement with u1
     cannot predict the strength (nothing better than λ = 0).
   - M0 showed that the writer sets the strength from label–input relations (label shuffling destroys the gain).
   - Still untested: a conventional per-task strength rule that uses **label-dependent** causal statistics (e.g. the label-weighted mean b,
     y statistics). This is the strongest remaining conventional baseline for the mechanistic claim, and it would be eval-only plus a small
     fit.
   - Whether the effect size (−0.009 on split b at D = 16) clears P1's registered −0.010 on the conf worlds is open. The T16a projection
     said likely not.
