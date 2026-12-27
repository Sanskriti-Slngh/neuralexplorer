# Phase 12 LW follow-up E: Gate 0 (conditional suppression) and α headroom (findings)

Date: 2026-12-27. **EXPLORATORY, evaluation only.** No training, no architecture change. Plan frozen before computing:
`research/rsi_phase12_gate_plan.md` (commit 516fd0c). Code: `experiments/rsi/p12_gate.py`, `experiments/rsi/p12_gate_analyse.py`.
Report: `results/rsi/p12/lw/gate/report_gate.txt`; numbers: `summary_gate.json`. **15 of 15 outputs, 0 failed.**
The registered LW verdict is unchanged.

**Budget overrun.** This study used **1.99 CPU-h against the 1.22 approved**, 0.77 CPU-h over. My cost estimate used an
idle-machine profile and was about 2× low: the tuning took 1.13 CPU-h, not 0.5, and the α jobs 0.65, not 0.33. I noticed when the
tuning finished. The remaining evaluation jobs (0.20 CPU-h) were already running and were needed to read the tuning out, so I let
them finish and started nothing else. The Phase 12 LW extra budget now stands at **6.77 of 6 CPU-h**.

## Short answer

1. **Gate 0: WRITER BEYOND.**
   - The 3-parameter conditional suppression/sharpening rule, tuned on split a, selects λ ≈ 0 (it becomes the network) on every
     seed.
   - It captures 0% of the writer's gain on c1 and b, for both learners.
   - No setting in the grid improves on the network. That includes settings with the writer's own pattern: suppress when the
     geometry looks rank-2, sharpen when it looks rank-1.
   - Follow-up D's description of the writer's u1 log-odds pattern is accurate, but **reproducing that pattern conventionally gives
     nothing**. The gain must come from the writer's direction changes off the u1 axis, consistent with Stage A1 (directions ≈ 2/3
     of the gain).
2. **α headroom: NO HEADROOM.**
   - The trained point α = 1 is the best global α on every seed (selected on b, and also best on c1).
   - A causal rule that picks α from the previous probe in the same world is *worse* than α = 1: −0.0012 to −0.0018 (GP), with CIs
     below 0.
   - Only in-sample oracles, which are optimistic and suffer selection noise, show gains.
   - In-lifetime adaptation of the writer's strength cannot help in this architecture, just as adapting the rate could not help in
     Phase 11.

## Gate 0

**Tuning (split a, schedules 0–4, R* e(1-10)).** Grid of 36 configurations, plus 6 refinements around the best.

| seed | net | dir | best (a, b, c) | best score | runner-up | share of split-a gain |
|---|---|---|---|---|---|---|
| 0 | 0.43310 | 0.42499 | (−0.7, 0, 0): λ = −0.002 | 0.43311 | (−0.7, 0.75, 0) 0.43312 | −0.00 |
| 1 | 0.43332 | 0.42468 | (−0.7, 0, 0) | 0.43333 | (−0.7, 0, −0.75) 0.43342 | −0.00 |
| 2 | 0.43154 | 0.42397 | (−0.7, 0, 0) | 0.43154 | (−0.7, 0.75, 0) 0.43178 | −0.00 |

- Every move away from λ ≈ 0 makes the score worse: fixed sharpening, fixed suppression, and conditioning on the spectrum ratio or
  on the write's agreement with u1.
- The rule's form can express the writer's measured σ pattern. With b > 0 it suppresses more when λ2/λ1 is high (rank-2) and
  sharpens when it is low (rank-1). It still does not help.

**Downstream (c1, e(1-10), seeds 0 / 1 / 2).**

| learner | cond − net | dir − cond | share captured |
|---|---|---|---|
| GP | +0.0000 / +0.0000 / +0.0000 | −0.0083 / −0.0083 / −0.0068 | −0.00 / −0.00 / −0.00 |
| own | +0.0000 / +0.0000 / +0.0000 | −0.0103 / −0.0105 / −0.0078 | −0.00 / −0.00 / −0.00 |

- b is the same: dir − cond is −0.0071 / −0.0080 / −0.0076 (GP) and −0.0095 / −0.0119 / −0.0106 (own).
- By rank on c1 (GP), dir − cond is −0.010 to −0.012 in rank 1 and −0.004 to −0.005 in rank 2.
- Pairing checks against follow-up D: exact (0.0).
- **Reading (frozen): WRITER BEYOND.** Every share is < 0.5.

**What this changes in follow-up D's account.**
- Follow-up D measured *what* the writer does along u1: it reinforces u1 in rank-1 worlds and suppresses it in rank-2 worlds or
  when u1 is stale.
- Gate 0 shows that this u1-axis behaviour, implemented conventionally, is worth nothing. So it is not the source of the gain.
- What remains is the writer's change of the write's directions: it rotates weight among the directions orthogonal to u1, and it
  uses the examples' inputs and targets, not only gradients.
- No conventional rule tested reproduces that: fixed and conditional suppression, wpow:2, wqp:0.5, reweighting, and Stage 0-E's
  projection, secant and GP-gradient writes.

## α headroom

AlphaWriter scales the trained writer's residual: g′ = ĝ + α Σ c_b V_b. α = 1 reproduces the trained writer exactly and α = 0 the
network to 7e-6.

**Levels, GP e(1-10), seeds 0 / 1 / 2:**

| α | b | c1 | c1 rank 1 | c1 rank 2 |
|---|---|---|---|---|
| 0 | 0.4245 / 0.4255 / 0.4249 | 0.4178 / 0.4180 / 0.4166 | 0.354 / 0.354 / 0.353 | 0.488 / 0.489 / 0.487 |
| 0.5 | 0.4188 / 0.4196 / 0.4189 | 0.4111 / 0.4120 / 0.4109 | 0.345 / 0.345 / 0.345 | 0.484 / 0.486 / 0.484 |
| **1** | **0.4175 / 0.4175 / 0.4173** | **0.4095 / 0.4097 / 0.4098** | **0.342 / 0.342 / 0.343** | **0.484 / 0.484 / 0.484** |
| 1.5 | 0.4198 / 0.4190 / 0.4181 | 0.4115 / 0.4111 / 0.4109 | 0.345 / 0.344 / 0.344 | 0.484 / 0.484 / 0.484 |
| 2 | 0.4237 / 0.4217 / 0.4202 | 0.4155 / 0.4140 / 0.4135 | 0.351 / 0.349 / 0.348 | 0.486 / 0.485 / 0.485 |

- The training already placed the writer at the best strength. The curve is smooth with a single minimum at α = 1, in both ranks
  and for both learners. Own learner: α* = 1 on every seed.

**Headroom on c1** (gain over α* = 1; positive = better):

| policy | GP | own |
|---|---|---|
| H_lag (causal; previous probe, same world) | −0.0016 / −0.0018 / −0.0012 (CIs < 0) | −0.0021 / −0.0024 / −0.0014 |
| oracle per stratum (in-sample) | +0.0001 / +0.0001 / +0.0003 (CIs include 0) | +0.0011 / +0.0006 / +0.0017 |
| oracle per stream (in-sample) | +0.0062 / +0.0059 / +0.0062 | +0.0117 / +0.0097 / +0.0113 |
| oracle per probe (in-sample) | +0.0170 / +0.0161 / +0.0162 | +0.0258 / +0.0228 / +0.0241 |

- The lagged rule departs from α = 1 at about 60% of probes and loses every time. The best α at one probe does not predict the best
  α four tasks later in the same world.
- The in-sample oracle gains are what choosing among five curves after seeing the answer is worth: mostly selection noise, not an
  exploitable signal.
- **Reading (frozen): NO HEADROOM.** The GP H_lag is < 0.003, and negative, on all seeds.

## What this means for the goal and the next step

- **The route to the stated goal through this architecture is closed at D = 4.**
  - Deployment-time improvement would have to adapt the update rule within a lifetime.
  - Phase 11 showed the rate has no exploitable variation.
  - Follow-up E shows the writer's strength has none either.
  - The writer's useful content is not a scalar that feedback could tune: it is a direction-changing map, fixed after meta-training.
- **The representation and update-rule result stands, and is stronger.** Neither fixed nor conditional conventional suppression
  reproduces it. Per the frozen Gate 0 branch, a **scale-up is justified**.
  - `research/rsi_phase13_scale_draft.md`, with cond-supp included as a (weak) comparator and online RFM, R-evid and an in-context
    Transformer as the main comparators.
  - It needs training, probably GPU time, and approval.
- **For the stated goal**, a different design would be needed: one where the update rule itself has state that changes with
  experience and where that variation has headroom. An example is a writer conditioned on a slowly accumulated lifetime summary,
  meta-trained so that its behaviour at task 60 differs usefully from task 5.
  - The α result says such headroom must come from the *content* of the update, not its strength.
  - Before building anything, it would first need its own evaluation-only headroom test, for example whether a per-world
    re-optimised writer (oracle) beats the global writer by more than noise.

The registered verdict is unchanged. Nothing was trained. No RSI claim is made.

## Compute

| | CPU-h |
|---|---|
| Gate 0 tuning (3 jobs) | 1.13 |
| Gate 0 evaluation (6 jobs) | 0.20 |
| α (6 jobs) | 0.65 |
| **total** | **1.99** (approved: 1.22; overrun 0.77) |
| Phase 12 LW extra budget | **6.77 of 6** |

## Addendum 2026-12-27 (Phase 13 M0): correction to the Gate 0 interpretation

The statement that the writer's dominant-direction (u1-axis) behaviour "is not the source of the gain" is **wrong**
(`research/rsi_phase13_m0_findings.md`).
- A control that applies the writer's **exact per-task** strength along u1, while keeping the network's remaining directional
  distribution (matched_u1), retains 83–91% of the GP gain and 84–113% of the own-learner gain.
- The writer's off-u1 changes retain only 13–32%.
- What Gate 0 actually showed: this per-task strength cannot be predicted by simple conventional features (accumulated λ2/λ1, the
  write's agreement with u1). The writer computes it from label-dependent evidence; shuffling labels within a task destroys the gain.

The Gate 0 result itself stands (the conditional rule captured 0%); only its interpretation is corrected.
