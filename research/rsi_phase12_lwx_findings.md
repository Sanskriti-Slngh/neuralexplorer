# Phase 12 learned writer: exploratory follow-up and Stages A–B findings (2026-12-27)

**EXPLORATORY.** Evaluation only, with no training and no architecture change.

- **Plans:** research/rsi_phase12_lwx_plan.md and research/rsi_phase12_lwx2_plan.md. Definitions, readings and branch conditions
  were frozen and committed before computing.
- **Reports:** results/rsi/p12/lw/x/report_x.txt and results/rsi/p12/lw/x2/report_x2.txt, with summary JSONs.
- **The registered verdict is unchanged** (research/rsi_phase12_lw_findings.md): primary on c1 NOT MET, dir − net −0.0083 /
  −0.0083 / −0.0068 against the −0.010 threshold. Nothing here re-tests it or moves a threshold.

"Consistent" means the 95% paired cluster-bootstrap CI excludes 0 in the same direction on all three seeds. The figures are for c1
(the confirmation worlds); b agrees unless noted.

- **Learners:**
  - `gp`: the registered downstream GP with the R* readout;
  - `own`: the frozen Q7-drift network's own neural learner, in an identical fresh state (bank reset, task count kept, only
    Macc and Q = Qof(Macc) differ between arms);
  - `life`: each arm's own full lifetime state.
- **Arms:** net = original network; dir = trained direction writer; rw = reweight-only control.

## 1. Q7's own neural predictions (approved item 1)

| c1, e(1–10) | seed 0 | seed 1 | seed 2 |
|---|---|---|---|
| own: dir − net | −0.0103 [−0.0138, −0.0074] | −0.0104 [−0.0130, −0.0081] | −0.0078 [−0.0102, −0.0054] |
| own: rw − net | −0.0003 [−0.0019, +0.0008] | +0.0004 [−0.0009, +0.0015] | −0.0003 [−0.0007, +0.0002] |
| life: dir − net | −0.0105 [−0.0138, −0.0076] | −0.0107 [−0.0133, −0.0082] | −0.0085 [−0.0109, −0.0062] |
| gp: dir − net (registered values, recomputed exactly) | −0.0083 | −0.0083 | −0.0068 |

- **The writer improves Q7's own neural predictions, consistently, and by more than it improves the GP** (b: −0.0095 / −0.0119 /
  −0.0105).
- It does so both in identical fresh states and in each arm's real lifetime state.
- The reweight-only control does nothing for Q7's own learner.
- **Own-learner headroom:** net 0.50 versus 0.41 with the true-subspace geometry, so the writer recovers about 11% of it.
- **e(1–3):** −0.0033 / −0.0039 / −0.0013 (own, c1), not consistent. The own learner's gain, like the GP's, comes mostly after
  3 examples.
- **Per environment (own, c1):** negative in all 7 on most seeds. Seed 0 abrupt and seed 2 rec3 have CIs that include 0.
- **By k_eff:** no gain at k_eff ≤ 2 (k_eff = 1–2 on seed 0 is +0.0114, worse). The gain is present from k_eff ≥ 3.

## 2. Writer geometry: corrected decomposition and the second direction (item 2)

**Corrected decomposition (c1, R*, all seven environments, seed 0; seeds 1–2 within ±1 point):**

| | rank 1: share of identity → P gap closed | rank 1: off-subspace mass | rank 2: share closed | rank 2: off-subspace mass |
|---|---|---|---|---|
| net | 63% | 0.234 | 34% | 0.169 |
| dir | 69% | 0.192 | 37% | 0.174 |
| rw | 63% | 0.233 | 34% | 0.173 |

In rank-1 stationary worlds the writer halves the off-subspace mass and closes more of the gap (seed 0: off-subspace mass 0.106 →
0.053; gap closed 80% → 88%).

**Second direction (rank-2 worlds, k_eff ≥ 1, c1; dir − net):**
- second-direction strength c₂/c₁: +0.035 to +0.039 (from about 0.21);
- second direction present: +0.036 to +0.048 (from about 0.84 to 0.88);
- top-2 subspace alignment: +0.011 to +0.013.

All three are consistent. On-subspace mass falls slightly (−0.005 to −0.007). The writer trades a little in-subspace mass for a
better balance between the two true directions.

The reweighting control lowers the second-direction strength in stationary worlds and leaves alignment unchanged.

## 3. Per class, and genuinely unfamiliar classes (item 3)

**Held-out classes** (held out from gradient training; used for checkpoint selection). dir − net is consistent for every class and
both learners on c1:
- GP: quad −0.011 to −0.014; abs −0.006 to −0.008; bump −0.006 to −0.007; sine-two about −0.005;
- own: quad −0.018 to −0.024; abs −0.005 to −0.009; bump −0.005 to −0.006; sine-two about −0.004.

**Unfamiliar classes** (prod, cubic, saw, gpsample: never used in any training, selection or tuning). Probes are drawn in the same
worlds. dir − net on c1:

| class | gp | own |
|---|---|---|
| prod | −0.012 to −0.013 | −0.019 to −0.022 |
| cubic | −0.007 to −0.010 | about −0.008 |
| saw | −0.015 to −0.017 | −0.006 to −0.010 |
| gpsample | −0.009 to −0.010 | −0.006 to −0.007 |

All are consistent. **The gain transfers to classes never seen in any training,** and is as large as or larger than on the
held-out classes. This is expected: the writer improves the input geometry (the subspace), which every function of Uᵀx shares.
b agrees at e(1–10) for all eight classes and both learners. At e(1–3), own cubic has CIs including 0 on two seeds on b and on all
three on c1.

The reweighting control gains at most about 0.001.

## 4. Sample efficiency (item 4)

- **Measure:** the examples the network geometry needs to match the writer geometry's error after n examples (c1, pooled curves,
  95% bootstrap CIs).

| learner, classes | n_net(3) | n_net(5) | n_net(7) |
|---|---|---|---|
| gp, held-out | 3.13–3.14 | 5.22–5.27 | 7.38–7.45 |
| gp, unfamiliar | 3.19–3.21 | 5.35–5.40 | 7.49–7.57 |
| own, held-out | 3.08–3.11 | 5.17–5.27 | 7.39–7.47 |

- **About 4–8% fewer examples** for the same error, growing slightly with n. After 10 examples the network does not reach the
  writer's error within the probe's 10 examples (> 10).
- The reweighting control saves 0–1%.

## 5. Shuffled-world geometry control (item 5)

| c1, e(1–10) | gp | own |
|---|---|---|
| dir_shuf − net_shuf (gain with irrelevant history) | +0.0014 / −0.0007 / −0.0004 (all CIs include 0) | +0.0005 / +0.0019 / +0.0018 (all CIs include 0) |
| dir − dir_shuf (value of relevant experience) | about −0.136 | about −0.159 |
| net − net_shuf | about −0.128 | about −0.148 |

**With another world's history the writer has no advantage.** Its gain exists only when the geometry was written from the stream's
own relevant experience. It is not a generically better-regularised matrix.

The reweighting control, by contrast, gains about −0.005 (GP) on shuffled geometry. That is a generic smoothing effect, absent with
matched history.

## Stage A: what the writer learns

**A1. Directions versus eigenvalue shape versus magnitude** (cells U_a diag(s_b) U_aᵀ m_c; three-factor Shapley; c1):

| | directions | eigenvalue shape | magnitude | total |
|---|---|---|---|---|
| gp | −0.0044 to −0.0055 | −0.0024 to −0.0030 | 0.0000 (by construction) | −0.0068 to −0.0083 |
| own | −0.0045 to −0.0063 | −0.0029 to −0.0036 | −0.0004 to −0.0005 | −0.0078 to −0.0104 |

- About two-thirds of the gain is the change of directions and one-third the change of eigenvalue shape.
- **Norm-matched** (the writer geometry rescaled to the network's Frobenius norm): own −0.0098 / −0.0100 / −0.0075, gp unchanged.
  Q7's native map does depend on the norm, but the writer's advantage is not a magnitude effect.
- **Subspace split** (privileged; analysis only):
  - GP: neither the writer's change inside the true subspace nor its change outside it reproduces the gain alone (each about
    0 to −0.001). The useful change is a coordinated rotation that spans both blocks.
  - own: each half gives about half to two-thirds of the gain (rel share 46% / 65% / 69%).

**A2. Matched versus shuffled histories, the interaction I = (dir − net) − (dir_shuf − net_shuf):**
- c1: gp −0.0097 / −0.0076 / −0.0064; own −0.0108 / −0.0124 / −0.0096.
- b: gp −0.0071 / −0.0063 / −0.0063; own −0.0062 / −0.0094 / −0.0084.

All are consistent. The writer's gain depends on relevant lifetime experience.

**A3. Reading (fixed rule): "mixed" on both splits and both learners.**
- The interaction is consistently negative, so this is not generic regularisation. The shuffled gain is consistent only for own
  on b.
- But the privileged in-subspace part does not reach 50% of the change on every seed, so "relevant-direction recovery" in the strict
  sense defined is not established.
- The descriptive evidence leans toward experience-dependent direction correction:
  - higher alignment and second-direction strength;
  - lower off-subspace mass in rank 1;
  - no gain with irrelevant history.

**A4. Growth with experience.** The gain does not grow steadily with experience.
- **Changing environments (k_eff bins ~4, 8, 16, 32, 64), c1:**
  - gp: about −0.004 to −0.009 at ~4, about −0.007 to −0.010 at 8–32, and smaller at 48–72 (−0.003 to −0.004);
  - own: similar, at about −0.010 at 8–32.
- **Stationary (lifetime tasks 4, 8, 16, 32, 64):** gp about −0.003 at task 4 (CIs include 0), then −0.005 to −0.019, with wide CIs.
- The gain appears after about 3–8 tasks in a world, then plateaus. It shrinks again in long segments, where both geometries
  approach their limit.

## Stage B conditions (fixed rule)

- **B1: holds.** own dir − net is consistent on c1 and b.
- **B2: does not apply.** The GP and the own learner both improve.
- **B3: holds.** The rank-2 gain is less than half the rank-1 gain on every seed (c1: gp −0.012 versus −0.004; own −0.011 to −0.016
  versus −0.004 to −0.005).

## B3: why rank 2 lags (c1; b agrees)

Rank-2 probes (k_eff ≥ 1) are classified as recovered, then insufficient evidence, estimation failure, then retention failure:

| | recovered | insufficient evidence (5 inputs) | estimation failure | retention failure |
|---|---|---|---|---|
| net | 83–85% | 5.4% | 2.1% | 7.5–8.8% |
| dir | 88% | 4.4% | 1.1% | 5.9–6.4% |

- **Evidence:** even true gradients at the stored 5 inputs lack the second direction in about 5% of probes. Using all 40 observed
  inputs would add evidence in only 1.2%, so more examples per task would barely help.
- **Retention is the largest failure for the network** (about 8%): the second direction appears in the writes but not in the
  accumulated geometry.
- The writer cuts estimation failures by half (−0.010, consistent) and retention failures by a quarter (−0.017 to −0.024,
  consistent).
- **Mechanism:** relative to the network's own estimate in the same state, the writer's write puts less weight on the already
  dominant direction (ρ₁ −0.068 to −0.071) and more on the undiscovered true direction (ρ₂ +0.045). It does the **opposite of
  reinforcing discovered directions**: it learned a discovery bias.
- **Remaining rank-2 deficit:** the second direction is present in 88% of probes, yet the writer closes only 37% of the identity →
  P gap in rank 2, against 69% in rank 1. So the residual rank-2 error is mostly wrong-direction mass and imbalance, not a missing
  direction.

## B1: independent worlds, unseen settings, conventional comparison

The worlds use a new tag, p12-lwx-ind, generated for the first time here. Fresh trajectories come from the frozen,
hash-verified checkpoints. 15 of 15 jobs completed with 0 failures (1.43 CPU-h). All values are e(1–10), dir − net, 95% CIs by
seed. The rank and equivalent-example lines of the report are also e(1–10).

| setting | gp | own | consistent? |
|---|---|---|---|
| independent worlds, training settings | −0.0067 / −0.0072 / −0.0073 | −0.0070 / −0.0097 / −0.0082 | yes, both |
| noise 0.03 (training 0.1) | −0.0042 / −0.0047 / −0.0046 | −0.0051 / −0.0064 / −0.0050 | yes, both |
| noise 0.3 | −0.0025 / −0.0010 / −0.0016 | −0.0028 / −0.0026 / −0.0038 | gp yes; own no (seed 1 CI includes 0) |
| 3 examples per history task (training 5) | −0.0082 / −0.0103 / −0.0092 | −0.0091 / −0.0094 / −0.0121 | yes, both |
| 10 examples per history task | −0.0049 / −0.0047 / −0.0046 | −0.0058 / −0.0069 / −0.0041 | yes, both |

- **The gain reproduces on completely independent worlds** (training settings):
  - held-out classes: gp about −0.007, own about −0.008;
  - unfamiliar classes: gp prod −0.011 to −0.012, cubic −0.007 to −0.008, saw −0.017 to −0.018, gpsample about −0.009, all
    consistent;
  - own on unfamiliar classes: consistent except cubic seed 1.
- **It survives every unseen setting**, but its size depends on the setting:
  - it is largest when history tasks carry less evidence (3 examples: −0.008 to −0.012);
  - it is smaller with more evidence (10 examples: about −0.005) and with less noise (−0.004 to −0.006);
  - it nearly vanishes with high noise (−0.001 to −0.004). There, the rank-1 gain is gone (gp +0.002 to −0.001) and only the
    rank-2 gain remains (about −0.004).
- **Task difficulty:**
  - when difficulty comes from fewer examples per task, the gain grows (3 > 5 > 10 examples per task);
  - when difficulty comes from noise or from rank 2, it shrinks.
  - So the advantage is not a general function of difficulty. It is largest when the network's own 5-example gradient estimate is
    poor but not noise-dominated, which is exactly the regime the writer was trained in, and below it.
- **Equivalent examples saved:**
  - n_net(5) is 5.1–5.4 (gp) and 5.0–5.4 (own) across settings, so about 2–8% of examples. It is highest for 3 examples per task
    and for unfamiliar classes (about 5.35).
  - For own in rank-2 worlds n_net(5) is 4.86–5.0: no saving at 5 examples, because rank-2 gains appear later in the probe.
- **Against the strongest conventional rules** (identical downstream evaluation):
  - the writer beats wpow:2, the best causal rule of Stage 0-E, by −0.0085 to −0.0090 (gp) and −0.009 to −0.011 (own);
  - it beats wqp:0.5 by −0.011 to −0.015.
  - The network itself also beats wpow:2 (gp −0.0017), so the ordering is writer < network ≤ best conventional rule.
  - Under every unseen setting the writer beats wpow:2 consistently. With 10 examples per task wpow:2 equals the network.
  - Phase 10–11 adaptive recursive AGOP (online RFM, R-evid) matched the network, so it is represented by net.
- **Rank:**
  - training settings: gp rank 1 about −0.009 and rank 2 −0.004 to −0.006; own rank 1 about −0.013 and rank 2 −0.001 to −0.006
    (seed 0 CI includes 0).

B2 did not apply: the writer improves Q7 itself, so there is no information-loss question between the GP and Q7.

## Compute

- Follow-up: 1.33 CPU-h (8 of 8 outputs).
- Stage A and B3: 0.66 CPU-h (12 of 12; one rank-2 job rerun after a check-tolerance fix).
- B1: 1.43 CPU-h (15 of 15).
- Total: **3.42 CPU-h of the approved 6**, plus a few minutes of smoke tests. 0 outputs are missing. Phase 12 overall is about 97.5
  CPU-h, counting the 100-hour budget plus this approval.

## Addendum 2026-12-27 (follow-up D; exploratory)

The B3 statement above, "it learned a discovery bias", is corrected by `research/rsi_phase12_supp_findings.md`. The B3 numbers stand:
full-batch trajectories reproduce them to 3 decimals, and excluding the single divergent stream (c1 seed 2, rec3/bump) changes one
value by 0.001.

The interpretation changes:
- The weight moved off u1 is redistributed in proportion, slightly anti-selectively, not targeted at v2.
- The writer's suppression is conditional: it reinforces u1 in rank-1 worlds and suppresses it in rank-2 worlds and when u1 is
  stale.
- Fixed suppression of the same size recovers the second direction more often, but does not reproduce the downstream gain.
- The writer beats the best fixed suppression on all seeds (frozen rule: OUTPERFORMS).
