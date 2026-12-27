# Phase 12 LW follow-up D: is the learned "discovery bias" a mechanism or simple suppression? (findings)

Date: 2026-12-27. **EXPLORATORY, evaluation only.** No training, no architecture change. Plan frozen before computing:
`research/rsi_phase12_supp_plan.md` (commit f98b8d5). Code: `experiments/rsi/p12_supp.py`, `experiments/rsi/p12_supp_analyse.py`.
Full report: `results/rsi/p12/lw/supp/report_supp.txt`; numbers: `summary_supp.json`.

The registered LW verdict (primary NOT MET: dir@sel − net −0.0083 / −0.0083 / −0.0068 on c1, needs ≤ −0.010) is unchanged.
**9 of 9 outputs present, 0 failed.** This study used 1.36 CPU-h, so the Phase 12 LW extra budget stands at 4.78 of 6 CPU-h.

## Short answer

1. **Simple suppression does not reproduce the writer's advantage.**
   - The best fixed suppression captures 0–14% of the writer's gain on c1, and supp@matched captures −16% to +13%.
   - dir − supp@tuned is negative with the CI excluding 0 on all seeds, both learners, c1 and b. The frozen rule therefore reads
     **OUTPERFORMS**.
2. **But the "discovery bias" is not selective discovery.** I retract that description.
   - Inside the space left after removing the dominant direction, the writer moves weight to v2 **slightly less** than in
     proportion. Δshare2 is −0.004 to −0.009 and Δlog κ is −0.04 to −0.07, both consistent on c1 and b. The frozen reading is
     **ANTI-SELECTIVE**.
   - Your arithmetic holds per seed: the proportional prediction is 27.8% against 27.7% observed. The v2 gain in rank-2 worlds is
     generic suppression of u1.
3. **What the writer does that fixed suppression cannot: context-dependent suppression.**
   - When the dominant direction is correct and alone (rank-1 worlds, u1 in the subspace), the writer **reinforces** it:
     σ = −0.10 to −0.34.
   - In rank-2 worlds it suppresses it strongly: σ = +0.46 to +0.51.
   - Within each rank, it suppresses more as u1 becomes misleading.
   - A fixed λ helps rank-2 worlds and hurts rank-1 worlds, so it nets about zero. The writer's lead over suppression is mostly in
     **rank-1** worlds (GP −0.011 to −0.014), against −0.002 to −0.005 in rank-2.
4. **Second-direction recovery is not where the downstream gain comes from.**
   - supp@matched recovers the second direction **more** often than the writer: 88–90% against 87–89%.
   - Yet it is *worse* than the original network downstream on GP (+0.0007 to +0.0011 on c1).

## 1. Suppression baseline (conventional writer; same harness and inputs as the learned writer)

**Rule.** Gw = unitF(A Gnet Aᵀ), with A = I − λuuᵀ and u the dominant eigenvector of the accumulated geometry.

**Property tests.**
- Constant log-odds shift: 2 log(1 − λ), exact to 1e-6.
- The weight distribution inside u⊥ is unchanged (1e-7).
- λ = 0 reproduces the stored network geometries (≤ 2.6e-5).

**λ selection on split a only.** The selection criterion was the same as for the writer checkpoints.

| seed | λ=0 | 0.1 | 0.2 | 0.3 | 0.5 | 1.0 | → λ_tuned | writer dir@sel on a | λ_matched |
|---|---|---|---|---|---|---|---|---|---|
| 0 | 0.4393 | 0.4392 | 0.4397 | 0.4410 | 0.4481 | 0.4861 | 0.1 | 0.4311 | 0.217 |
| 1 | 0.4394 | 0.4394 | 0.4401 | 0.4416 | 0.4491 | 0.4872 | 0.0 | 0.4309 | 0.202 |
| 2 | 0.4383 | 0.4382 | 0.4388 | 0.4403 | 0.4471 | 0.4859 | 0.1 | 0.4304 | 0.241 |

No fixed λ improves on the network by more than 0.0001 on the development worlds; the writer improves on it by about 0.008. For
seed 1, λ_tuned = 0 (supp@tuned *is* the network). supp@matched (λ ≈ 0.2: the writer's median per-write suppression) is the
non-degenerate check for every seed.

**Downstream, e(1-10).** Each row gives seeds 0 / 1 / 2. Every CI for dir − supp excludes 0 unless marked.

| split, learner | dir − net | supp@tuned − net | supp@matched − net | dir − supp@tuned | dir − supp@matched |
|---|---|---|---|---|---|
| c1 GP | −0.0083 / −0.0083 / −0.0068 | −0.0000 / 0 / −0.0000 | +0.0007 / +0.0008 / +0.0011 | −0.0083 / −0.0083 / −0.0068 | −0.0090 / −0.0091 / −0.0079 |
| c1 own | −0.0103 / −0.0104 / −0.0078 | −0.0001 / 0 / −0.0011 | −0.0000 / −0.0003 / −0.0010 | −0.0102 / −0.0104 / −0.0067 | −0.0102 / −0.0102 / −0.0068 |
| b GP | −0.0070 / −0.0080 / −0.0076 | −0.0002 / 0 / −0.0002 | +0.0003 / +0.0005 / +0.0004 | −0.0069 / −0.0080 / −0.0073 | −0.0073 / −0.0084 / −0.0080 |
| b own | −0.0095 / −0.0119 / −0.0105 | −0.0010 / 0 / −0.0008 | −0.0015 / −0.0012 / −0.0020 | −0.0085 / −0.0119 / −0.0097 | −0.0080 / −0.0107 / −0.0085 |

By rank (c1 GP), dir − supp@tuned is:
- rank 1: −0.0136 / −0.0119 / −0.0114;
- rank 2: −0.0030 / −0.0049 / −0.0022.

On own e(1-3), c1, dir − supp is not consistent: the CIs include 0 on seeds 0 and 2. This matches the known absence of a gain at
first contact.

**Decision (frozen rule): OUTPERFORMS.** dir − supp@tuned < 0 with the CI excluding 0 on all seeds, both learners, c1 and b. The
share of the gain captured on c1 is GP 0.00 / −0.00 / 0.00 and own 0.01 / −0.00 / 0.14.

## 2. Selective discovery versus generic suppression (rank-2 worlds, every valid write)

**Aggregate reproduction (c1, all valid writes).**

| | ρ1 network → writer | ρ2 network → writer | proportional prediction | observed ρ2 |
|---|---|---|---|---|
| seed 0 | 0.645 → 0.575 | 0.232 → 0.277 | 0.2777 | 0.2770 |
| seed 1 | 0.642 → 0.569 | 0.233 → 0.278 | 0.2802 | 0.2779 |
| seed 2 | 0.647 → 0.577 | 0.233 → 0.277 | 0.2790 | 0.2773 |

The observed values sit at or slightly *below* proportional redistribution on every seed, and the same holds on b and for k ≥ 1 (B3's
subset: 0.2764 vs 0.2759).

**Per write (the direct test; dir, c1).**
- **share2(w) − share2(n)** is −0.0040 / −0.0036 / −0.0093, consistent. share2 is v2's share of the weight left after excluding u1.
  Pure suppression leaves it exactly unchanged: supp gives 0.0000.
- **Δlog κ** (v2 against the mean irrelevant direction) is −0.054 / −0.044 / −0.071, consistent.
  - For calibration, suppression gives +0.08 (tuned) and +0.15 (matched). Removing an off-subspace part of u1 also removes some
    irrelevant weight.
  - The writer is therefore less selective than suppression of the same size would be. Only about 49% of its writes have Δlog κ > 0.
- On b: −0.0038 / −0.0034 / −0.0081 and −0.059 / −0.046 / −0.070.
- **Reading: ANTI-SELECTIVE**, agreeing on c1 and b. The weight the writer removes from u1 goes to v2 and to the irrelevant
  directions, marginally favouring the irrelevant ones.

## 3. Mechanism validation

**(a) Misleading dominant direction.** σ = logit(ρ1_n) − logit(ρ1_w), where positive means suppression; m is u1's off-subspace mass.

- c1, dir:
  - m < 0.1: σ = 0.05 / 0.12 / 0.19;
  - m ≥ 0.5: σ = 0.21 / 0.35 / 0.29;
  - contrast +0.16 / +0.23 / +0.10, consistent.
- b: contrast +0.23 / +0.28 / +0.18.
- First write in a new world (u1 inherited from the previous world) against k ≥ 1: +0.10 / +0.12 / +0.06 (c1) and
  +0.18 / +0.17 / +0.12 (b), consistent.
- The reweight control is inconsistent in sign, and supp is constant by construction.
- **Yes: the writer suppresses more when the dominant direction is misleading.**

**Post hoc (descriptive; defined after seeing (a)–(b)): σ by world rank × m**, c1, seeds 0 / 1 / 2:

| | m < 0.1 | 0.1 ≤ m < 0.5 | m ≥ 0.5 |
|---|---|---|---|
| rank 1 | −0.32 / −0.20 / −0.10 (reinforces) | −0.08 / +0.04 / +0.00 | +0.00 / +0.18 / +0.11 |
| rank 2 | +0.46 / +0.49 / +0.51 | +0.57 / +0.58 / +0.55 | +0.61 / +0.66 / +0.60 |

b is the same pattern. The writer conditions on two things:
- **Whether the current world has more than one relevant direction.** It cannot see the rank directly; it has to infer it from the
  accumulated spectrum and the incoming write.
- **Whether u1 is stale.** It reinforces a correct, solitary dominant direction and suppresses the same direction when another
  direction is relevant or u1 is wrong.

A fixed λ cannot do this, which is why the best fixed λ is about 0.

**(b) Evidence that another direction is relevant (u1 correct, m < 0.1, rank 2).**
- Privileged evidence e_true (true-gradient mass off u1): the top − bottom tertile is +0.066 / +0.009 / −0.016 (c1). Not
  consistent: the writer's suppression does not track the *true* evidence beyond what it can see.
- The network's own estimate e_net: −0.28 / −0.29 / −0.34. The writer suppresses *less* when the incoming write already spreads
  weight off u1, and more when the write is concentrated on u1. This is compression of the write's log-odds toward a target.
  - Caution: this binning uses ρ1_n, which also enters σ, so it describes the rule's shape and is not independent evidence.
- **Reading: no evidence-tracking beyond the network's own estimate** (frozen rule: False on c1 and b).

**(c) Harmful versus beneficial corrections.**

Downstream, per probe geometry (|Δ| > 0.005), c1, seed 0; the other seeds are within ±0.01:

| | beneficial | mean gain | harmful | mean loss | better / worse (sign) |
|---|---|---|---|---|---|
| dir, GP | 34.6% | −0.051 | 22.0% | +0.043 | 57.5% / 39.7% |
| dir, own | 32.5% | −0.076 | 22.4% | +0.065 | 55.0% / 41.1% |
| supp@tuned, GP | 13.1% | −0.021 | 12.9% | +0.020 | 40.4% / 50.5% |
| supp@matched, GP | 19.6% | −0.031 | 23.2% | +0.029 | 40.2% / 55.1% |
| rw, GP | 14.6% | −0.029 | 14.4% | +0.024 | 39.8% / 48.0% |

- The writer changes many predictions in both directions. Its benefit is a ≈ 3:2 ratio of beneficial to harmful corrections, not
  a uniform small improvement.
- Fixed suppression is balanced (tuned) or net harmful (matched).
- Per write, by distance to the normalised true projector, the writer's write moves closer in 50–53% of rank-1 writes and only
  37–42% of rank-2 writes; it moves further in 53–57% of rank-2 writes.
  - The writer's rank-2 benefit therefore does not come from writes that are individually closer to the truth. It comes from how
    they accumulate (retention).
  - Fixed suppression is per-write harmful in 64–72% of rank-1 writes.

**(d) Rank-2 diagnostics without numerically divergent streams.**
- Only **1 of 1120 streams** is divergent (c1, seed 2, rec3/bump; the stratum flagged in B3). b has none.
- Full-batch trajectories reproduce the published B3 classes to 3 decimals: net 0.851 / 0.834 / 0.845 and dir 0.888 / 0.881 / 0.884
  on c1.
- Excluding the divergent stream changes one value by 0.001 (dir seed 2: 0.884 → 0.883). **The B3 results are not a numerical
  artefact.**
- New:
  - supp@tuned recovers +0.024 (seeds 0 and 2) more than net;
  - supp@matched recovers +0.050 to +0.054 more, i.e. **more than the writer** (+0.037 to +0.048);
  - dir − supp@tuned recovered: +0.012 / +0.048 (λ = 0) / +0.016.

**(e) Why identity and random full-rank geometries "beat" the learned model on second-direction presence.** Rank-2 probes,
k_eff ≥ 1, c1:

| geometry | on-subspace | s2 | present2 | **selective presence** | c_min | max irrelevant | GP e(1-10) |
|---|---|---|---|---|---|---|---|
| net (s0) | 0.831 | 0.219 | 0.852 | 0.515 | 0.132 | 0.138 | 0.4876 |
| dir (s0) | 0.826 | 0.255 | 0.889 | **0.561** | 0.149 | 0.136 | **0.4835** |
| supp@matched (s0) | 0.818 | 0.257 | 0.902 | 0.543 | 0.150 | 0.145 | 0.4854 |
| I | 0.500 | 1.000 | 1.000 | 0.112 | 0.250 | 0.250 | 0.5343 |
| rand4 | 0.501 | 0.288 | 0.919 | 0.055 | 0.103 | 0.397 | 0.5635 |
| rand2 | 0.500 | 0.139 | 0.568 | 0.042 | 0.053 | 0.446 | 0.6392 |

present2 = (s2 ≥ τ) looks only *inside* the true subspace. An isotropic geometry has s2 = 1 by definition, and a random full-rank
one usually has both in-subspace eigenvalues non-negligible, so both pass while putting half their weight on irrelevant
directions. With the irrelevant directions counted, the ordering reverses:
- selective presence: dir 0.55–0.56, net 0.50–0.52, I 0.11, rand4 0.06;
- the GP error agrees.

present2 measures non-collapse, not discovery. It should not be read alone, and earlier reports that quote it are to be read with
this caveat.

## 4. What this means

- **The writer's advantage is real and not reproducible by fixed suppression** (OUTPERFORMS, by the frozen rule).
- **Its mechanism is mis-described as "discovery bias".** It is better described as **context-dependent spectral shaping of the
  write**:
  - sharpen toward u1 when u1 is correct and the world looks rank-1;
  - flatten (suppress u1) when the world looks rank-2 or u1 is stale.
  - The redistributed weight is not targeted at the missing true direction: it is proportional, slightly anti-selective.
- The rank-2 recovery improvement is reproduced, and exceeded, by fixed suppression. Most of the writer's downstream lead over
  suppression comes from **rank-1 worlds**, where it does the opposite of suppression.
- Consequence for baselines: the strongest conventional comparator implied by this result is a **conditional** suppression rule.
  Example: λ as a function of the accumulated spectrum's λ2/λ1 and of the agreement u1ᵀĜnet u1. No such rule has been tested. Until
  one is, "the learned writer beats conventional rules" holds only against fixed rules (suppression, wpow:2, wqp:0.5, reweight).
- **Part 4 branch (frozen): OUTPERFORMS → a D = 16 / D = 32 experiment is drafted, not run**, in `research/rsi_phase13_scale_draft.md`.
  It adds the conditional-suppression baseline above, because the frozen decision rule compares only against fixed suppression.

The registered verdict is unchanged. Nothing was trained. No RSI claim is made: the writer was meta-trained offline with external
gradients and its rule does not change during deployment.

## Compute

| | CPU-h |
|---|---|
| λ selection on split a (3 jobs) | 0.45 |
| mechanism jobs, b and c1 (6 jobs) | 0.91 |
| **this study** | **1.36** (plus ~2 min tests) |
| Phase 12 LW extra budget used | **4.78 of 6** |

## Addendum 2026-12-27 (follow-up E)

Gate 0 (`research/rsi_phase12_gate_findings.md`) implemented the conditional u1-axis shaping described in sections 3 and 4 as a
3-parameter conventional rule, tuned on split a. The tuned rule is λ ≈ 0 on every seed and captures 0% of the gain. The σ pattern
reported here is an accurate description of the writer, but it is not the source of its advantage. That lies in the writer's
direction changes off the u1 axis.

## Addendum 2026-12-27 (Phase 13 M0): correction to the Gate 0 interpretation

The statement that the writer's dominant-direction (u1-axis) behaviour "is not the source of the gain" is **wrong**
(`research/rsi_phase13_m0_findings.md`).
- A control that applies the writer's **exact per-task** strength along u1, while keeping the network's remaining directional
  distribution (matched_u1), retains 83–91% of the GP gain and 84–113% of the own-learner gain.
- The writer's off-u1 changes retain only 13–32%.
- What Gate 0 actually showed: this per-task strength cannot be predicted by simple conventional features (accumulated λ2/λ1, the
  write's agreement with u1). The writer computes it from label-dependent evidence; shuffling labels within a task destroys the gain.

The Gate 0 result itself stands (the conditional rule captured 0%); only its interpretation is corrected.
