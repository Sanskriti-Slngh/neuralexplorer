# Phase 12 Stage 0-E: findings (evaluation only)

Date: 2026-12-26. Pre-registration: `research/rsi_phase12_stage0e_plan.md` (commit 825ee3c). The analysis code (0a024d4) was
committed before any split-b, c0 or e0 result existed. The split-a selection (`results/rsi/p12/s0e/selected.json`, 8a902bd) was
frozen before wave 2 ran. Full report: `results/rsi/p12/s0e/report.txt`; machine-readable: `decisions.json`.

Nothing was trained. The Q7-drift networks (seeds 0–2) stayed frozen. The Stage 0 results and verdicts are unchanged.
`p12-conf-s1` was never generated. No RSI claim is made.

**Coverage.** All 171 expected outputs are present: network trajectories 24/24, diagnostics 12/12, write rules 135/135. All three
seeds are present on every split. Wave 1 had 25 jobs and wave 2 had 26 jobs, with 0 failed. Compute: 5.26 CPU-h against a cap of
8. Phase 12 total: about 85.5 of 100 CPU-h.

## Answer to the question the study was set

> Is there a genuine opportunity for a learned geometry writer beyond conventional mathematical corrections?

**The opportunity exists only in principle. None of the conventional corrections reaches any part of it.**

- **Primary (e0, independent worlds): NOT MET.** The best causal write rule from split a, `wpow:2` with its readout, is *worse*
  than the network with its strongest readout-only correction, R\*:

  | Seed | Δ (95% CI) |
  |---|---|
  | 0 | +0.0016 [+0.0011, +0.0022] |
  | 1 | +0.0014 [+0.0009, +0.0019] |
  | 2 | +0.0016 [+0.0011, +0.0022] |

  The pre-registered threshold was −0.010.
- **No causal write rule beats the network on any seed or any split.** Twelve rules were tested from the same 5 stored examples:
  - equal weights;
  - power reweighting;
  - projection onto the current subspace;
  - per-direction rules;
  - secant (finite-difference) gradients;
  - GP posterior-mean gradients;
  - a 50/50 mixture.

  Every one is worse, by +0.001 to +0.071.
- **Privileged headroom at the same 5 inputs is H_priv = 0.044 on e0** (0.0441 / 0.0442 / 0.0437, adjusted CIs far below
  zero). This rule writes the AGOP of the *true* function gradients at the 5 stored inputs, through the network's own schedule. A
  perfect write (the true per-task projector, `wtrueP`) is −0.065.
- Under the pre-registered rule, a privileged opportunity of at least 0.02 remains that conventional causal rules do not reach.
  **An opportunity for a learned writer exists in principle. Whether it can be learned from 5 examples is not established.** The
  best conventional rule leaves 103–104% of H_priv in place.
- **Readout-only corrections are already exhausted.** On every seed, R\* is the existing tuned grid readout `d0.125:0.5`. No
  spectral readout beats it on the network's geometry, including the privileged known-rank projector. The grid readout's gain
  over the native readout is 0.004.

The opportunity is therefore entirely on the write side. It means producing gradient directions closer to the true function's
than the network's own prediction gradients. Every conventional estimator tested does worse than the network's own gradients:
GP gradients by +0.007 and secants by +0.048. A learned writer would have to beat the network's own gradient estimate from the
same 5 examples. Stage 0-E cannot say whether that is possible without training.

## Item 1: corrected k_eff = 0 analysis (requirement 1)

The registered Stage 0 row (NaN) is preserved in `results/rsi/p12/s0/report.txt`. The NaN came from averaging without skipping
strata that have no eligible probes. The counts match the user's reconstruction.

| Split | Total | stationary | gradual | abrupt | recurring | svs | svs-rec | rec3 |
|---|---|---|---|---|---|---|---|---|
| b | **695** | 0 | 0 | 182 | 46 | 335 | 52 | 80 |
| c0 | **686** | 0 | 0 | 168 | 37 | 351 | 50 | 80 |

The report gives every eligible environment separately for each seed. Pooled over the eligible environments only (c0, seeds
0/1/2):

| Geometry | Error (c0) |
|---|---|
| learned (network) | 0.507 / 0.510 / 0.509 |
| identity | 0.468 |
| new world's true projector | 0.299 |
| previous world's true projector | 0.629 |

Learned minus identity:

| Split | Seed 0 | Seed 1 | Seed 2 |
|---|---|---|---|
| c0 | +0.039 [+0.014, +0.066] | +0.041 [+0.016, +0.070] | +0.041 [+0.015, +0.069] |
| b | +0.028 [−0.003, +0.042] | +0.033 [+0.005, +0.050] | +0.030 [+0.002, +0.043] |

At a change instant, before any write of the new world, the network's stale geometry is **worse than no geometry**. It still
recovers part of the gap to the previous world's projector. The per-environment rows show the same pattern. The largest costs are
in rec3 and svs-rec, where the c0 identity contrast is +0.02 to +0.09.

## Item 2: observation count × gradient estimation (requirement 2)

The four cells are N5, N10, T5 and T10: network or true gradients, at 5 or 10 examples. c0, EQ lineage, six changing
environments, seeds 0/1/2:

| Order | First step | Second step |
|---|---|---|
| A: observations first | 5→10 examples: +0.028 / +0.028 / +0.029 | then true gradients: +0.035 / +0.035 / +0.034 |
| B: estimation first | true gradients at 5: +0.063 / +0.063 / +0.062 | then 5→10 examples: +0.0005 (all seeds) |

- Interaction (obs|N − obs|T): +0.027 / +0.028 / +0.028, all CIs ≥ +0.025.
- The NS lineage gives the same picture: interaction +0.023, and order B's observation step is +0.0003.
- The recorded prediction (|obs|T| < 0.003 and interaction > 0.02) is **met** on b and c0.
- The pattern holds in stationary, abrupt and gradual separately.

**Reading.** With true gradients, 5 examples are as good as 10. Extra observations help only because they average down the
network's biased gradient estimates. So Stage 0's "observations 28%" share is entirely an interaction with estimation. It is not
a separate data limitation.

## Item 3: decomposition of the apparent AGOP bias (requirement 3)

The three corrections, all relative to the true current projector P:

| Code | Correction | Operation |
|---|---|---|
| O | outdated / off-subspace mass | P·X·P |
| M | missing current directions | filled in at the mean retained eigenvalue |
| W | directional weighting | retained eigenvalues equalised |

All three together give P exactly. Shapley shares of the error reduction X → P on c0, τ = 0.05 (b agrees):

| Geometry | Environment | O | M | W |
|---|---|---|---|---|
| T64-EQ (true gradients, equal history) | six changing | 51% | 47% | 3% |
| | stationary | 33% | 60% | 7% |
| | abrupt | 0% | 90% | 10% |
| | gradual | 101% | 5% | −6% |
| T64-NS (true gradients, network schedule) | six changing | 59–63% | 32–36% | 5% |
| | stationary | 4–5% | 55–59% | 37–41% |
| | gradual | 41–45% | 39–41% | 16–18% |
| **N5-NS (the network itself)** | six changing | **90–91%** | 13–14% | −4 to −5% |
| | stationary | **85–88%** | 16–18% | −3 to −4% |
| | abrupt | 87–90% | 15–16% | −3 to −5% |
| | gradual | 91% | 13% | −4 to −5% |

The recorded prediction (W largest in stationary and O largest in gradual, for T64-EQ) is half met on b and c0. Stationary is not
met (M is largest); gradual is met.

**How to read O for estimated geometries.** The O operator removes *all* mass outside the current true subspace. For true-gradient
geometries in a stationary world, that mass is only outdated history, and it is small (T64-NS stationary: 4–5%). For the network's
own geometry, O is 85–88% *even in the stationary environment*, where nothing becomes outdated. There it measures mass that the
network's 5-example gradients put in wrong directions. So the user's three candidate causes come out as follows:

- **Incorrect directional weighting:** not the problem. Equalising hurts slightly (−3 to −5%).
- **Missing directions:** a minor part (13–18%). Probes that lack a current direction entirely are 1.3–1.4% in stationary and
  gradual, and about 10% in abrupt.
- **Historical geometry becoming outdated:** large only for equal-weight lineages in gradual (101%). Under the network's own
  schedule it is a minority.
- **The dominant term for the network is a fourth cause:** off-subspace mass from biased gradient estimation. The O operator
  captures it together with outdatedness.

## Item 4: spectral projectors against the current readout grid (requirement 4)

These are readout differences against the tuned grid on the network geometry N5-NS, c0, all seven environments, seeds 0/1/2.
Positive means worse.

| Readout | − grid |
|---|---|
| native Q²/λmax | +0.0039 / +0.0039 / +0.0041 |
| estimated rank (er) | +0.014 |
| eigenvalue thresholding (th, best causal spectral) | +0.0077 / +0.0075 / +0.0078 |
| equalised retained eigenvalues (eq) | +0.012 |
| known rank (kr, privileged) | +0.0052 / +0.0051 / +0.0059 |
| true projector P (reference) | −0.098 |

- On the network's geometry, no spectral readout beats the grid in any environment on b or c0. The closest is `th` in abrupt
  (+0.002, CI spans 0). Some spectral readouts do beat the grid on the *true-gradient* geometries, for example `kr` and `eq` in
  gradual for T5-NS (−0.003 to −0.011). There the directions are right and only the spectrum needs fixing.
- Even the privileged known-rank projector is worse than the grid. The geometry's eigen-directions are wrong, not just its
  eigenvalues or its rank.
- Recorded predictions:
  - T64-EQ spectral recovers > 50% of the T64→P step in stationary and abrupt: **not met** (3–10%).
  - Network spectral gain < 0.01: met (there is no gain).

## Item 5: stationary, abrupt and gradual separately, with a projector-history control (requirement 5)

The NS ladder on c0 (seeds 0/1/2) gives every writer the network's own schedule:

| Step | stationary | abrupt | gradual |
|---|---|---|---|
| network native | 0.406 / 0.409 / 0.406 | 0.448 / 0.447 / 0.449 | 0.424 / 0.423 / 0.423 |
| + grid readout = R\* | 0.398 / 0.400 / 0.397 | 0.446 / 0.445 / 0.446 | 0.419 / 0.418 / 0.418 |
| + 10 examples | 0.377 / 0.380 / 0.379 | 0.417 / 0.418 / 0.417 | 0.393 / 0.393 / 0.394 |
| true gradients, same 10 inputs | 0.357 / 0.359 / 0.357 | 0.384 | 0.366 |
| true per-task projectors through the same history (Pt-NS) | 0.334 | 0.352 / 0.350 / 0.352 | 0.348 / 0.346 / 0.347 |
| true current projector | 0.332 | 0.335 | 0.332 |

- **Projector-history control.** Pt-NS minus the current projector shows what the network's *schedule* costs with perfect
  writes: 0.002 in stationary, 0.015–0.016 in abrupt, and 0.014–0.016 in gradual. The network minus Pt-NS shows what the *write
  content* costs: 0.064, 0.094 and 0.071. The write content dominates in every environment.
- **In gradual,** equal-weight accumulation of true projectors (Pt-EQ) gives 0.427. That is worse than the network itself,
  because averaging the whole drifting history is badly outdated. The network's schedule gives 0.347 from the same projectors.
  The recorded prediction (Pt-NS better than Pt-EQ in gradual on every seed) is **met**. The Stage 0 EQ ladder therefore
  overstated outdatedness in gradual. Under the network's own schedule, outdatedness is a small part of the gap.

## Item 6: causal write rules from the 5 available examples (requirement 6)

All results are on e0, the confirmatory split; b agrees. Each rule uses its tuned readout from split a. The numbers are the error
over all seven environments and Δ against the network with R\*:

| Rule | Error s0 / s1 / s2 | Δ vs net + R\* |
|---|---|---|
| net (original, R\* readout) | 0.4239 / 0.4244 / 0.4237 | 0 |
| network, native readout | 0.4277 / 0.4283 / 0.4275 | +0.004 |
| `wpow:2` (rule\*, selected on a) | 0.4256 / 0.4258 / 0.4253 | +0.0016 / +0.0014 / +0.0016 |
| `weq:0.3` | | +0.0016 to +0.0022 |
| `wpow:0.5` (best write-only, native readout) | | +0.0012 to +0.0021 |
| `wdir` | | +0.003 |
| `wqp:0.5` | | +0.004 |
| `wgp` (GP-posterior gradients) | | +0.007 |
| `wmix:0.5` | | +0.015 |
| `wsec` (secants) | | +0.048 |
| `wqp:0` | | +0.064 |
| `wsecqp` | | +0.071 |
| `wtrue` (privileged: true gradients, same 5 inputs) | 0.3798 / 0.3802 / 0.3800 | **−0.044** |
| `wtrueP` (privileged: perfect per-task write) | 0.3594 / 0.3585 / 0.3593 | **−0.065** |

- **PRIMARY:** rule\* − (net + R\*) = +0.0016 [+0.0011, +0.0022]; +0.0014 [+0.0009, +0.0019]; +0.0016 [+0.0011, +0.0022].
  **NOT MET.** The b split gives the same: +0.0019 / +0.0017 / +0.0019.
- **S1:** rule\* − native network = −0.002, with adjusted CIs below 0. All of that gain is the readout. The grid readout alone
  is worth 0.004.
- **S2:** best write-only rule − native network = +0.0001 / +0.0000 / −0.0006, with CIs spanning 0. There is no write-side gain.
- **S3 and S4:** the privileged headroom is listed above. Both have adjusted CIs far from 0.
- The recorded prediction ("primary not met") is met.

## Summary of the recorded predictions

| Item | Prediction | b | c0 / e0 |
|---|---|---|---|
| 2 | \|obs\|T\| < 0.003 and interaction > 0.02 | met | met |
| 3 | W largest in stationary; O largest in gradual (T64-EQ) | stationary not met, gradual met | same |
| 4 | T64-EQ spectral recovers > 50% (stationary and abrupt) | not met | not met |
| 4 | network spectral gain < 0.01 | met | met |
| 5 | Pt-NS < Pt-EQ in gradual | met | met |
| 6 | primary not met | not met (estimation) | **primary NOT MET on e0** |

## What this means for the next step (no action taken)

1. **Conventional corrections are exhausted.** This covers readout corrections (grid, spectral at known or estimated rank,
   thresholding, equalisation) and write rules from the 5 examples (reweighting, projection, secant, GP). None of them improves
   on the network.
2. **The remaining opportunity is large but privileged.** A writer that put the true function's gradient directions at the same
   5 inputs through the same schedule would gain 0.044. That is 4.4 times the pre-registered threshold.
3. **What a learned writer would need to do.** The dominant defect is mass in wrong directions from the network's 5-example
   gradient estimates. It is not weighting, not rank, and mostly not outdated history. A learned writer would have to estimate
   the true gradient directions better than the network's own prediction gradients do, from the same 5 labelled examples. No
   conventional estimator we tried does that. This is a hard target, and it is close to asking for a better learner rather than
   a better memory.
4. Testing whether such a writer can be learned requires training (a Stage 1). That needs the user's approval. Nothing has been
   started. About 14.5 CPU-h of the 100 remain, and `p12-conf-s1` is still reserved and never generated.

## Addendum 2026-12-27 (interpretation only; verdicts unchanged)

The decomposition reading above ("dominant defect = off-subspace mass, O share about 90%") is superseded by the corrected analysis in research/rsi_phase12_lw_findings.md §6: O injects the true subspace, so O alone gives about 100% for the identity and 73–104% for random geometries. The network's O share differs from these controls (rank 1: 116–118% because W hurts; rank 2: 64–84% with missing directions M 19–30%), and the informative quantities are the share of the identity → P gap it closes (63% rank 1, 33% rank 2, R*) and its off-subspace mass (about a third of isotropic).
