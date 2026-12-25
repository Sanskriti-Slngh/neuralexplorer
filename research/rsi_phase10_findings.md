# Phase 10 findings: does the Q7-written geometry's advantage come from learning? (2026-12-25, Stage 1)

**Rules.** `research/rsi_phase10_plan.md`, pre-registered at 12:37 (`13c9b82`) with addendum 1 at 12:39, before any output, and applied mechanically by `experiments/rsi/p10_report.py`.

**Raw output** (all in `results/rsi/p10/`):
- `report.txt`, `decisions.json`, `tuned.json` (development choices);
- `geom/` (every geometry) and `errs/` (every downstream error);
- `tests.txt` (all pass, including the exact reproduction of section X);
- `geometry_similarity.txt` (descriptive, computed after the report).

The log is `research/rsi_phase10_log.md`.

**Compute.** About 4.4 CPU-hours of the 70 allowed: 111 evaluation jobs, plus one rerun after a path bug, plus tests. No training.

**Decision tree.** H1 *fails conclusively*, and H2 is *conventional matches* with the untrained model practically equivalent. **STOP-TRAINING**: Stages 2 and 3 are not run. The gate retraining stays paused.

## 1. The answers

| Question | Answer |
|---|---|
| **Does learning contribute?** | **Not materially to downstream learning.** At the primary cell, trained minus untrained (same architecture, same pretrained backbone) is −0.006 on examples 1–10, with the interval inside ±0.02 on every seed. That is **practically equivalent**, which is shown, not merely a failure to show superiority. On examples 1–3 it is −0.002 to −0.004, also equivalent. The unannounced variable-length test gives the same result. Learning **does** change the matrix: 95% of the trained geometry's energy lies in the true subspace, against 76% untrained. That gain barely reaches the GP, because every good geometry is already within 0.02–0.03 of the oracle. |
| **Which component contributes?** | **None materially.** In the 2 × 2 × 2 transplant, the main effects of the prediction mechanism, the rate network and the history ε are all practically equivalent: \|effect\| ≤ 0.006. The pretrained versus random backbone and the bank's pooling are also equivalent. Fixing ε at its initial value e² costs 0.017–0.018 (inconclusive, just under the threshold). But a fixed ε chosen on development worlds (0.1) recovers the trained result exactly. **What matters is a strong recursion; learning its strength does not.** |
| **Do strong conventional methods reproduce the advantage?** | **Yes.** A conventional one-pass recursive AGOP (an online recursive feature machine with Q7's normalisation and accumulation) is practically equivalent to the trained network on every seed: A1 − B3 = −0.006. So is the batch shared-metric GP fitted by marginal likelihood: A1 − B5b = +0.003. Section X's 0.064 advantage over AGOP-sum is accounted for by conventional operations (section 4). |
| **Does the approach generalise?** | The trained network beats the best conventional estimator by ≥ 0.02 at only **4 of 12** off-training levels, where 9 were needed: noise 0.3 and 0.5, 3 examples per task, and 1 unit per target. It also wins at short histories (4 and 12 tasks). Where it wins clearly, with scarce per-task data, the **untrained** network wins equally. That advantage belongs to the network's architecture, its predictor on pretrained features, not to learning. Trained minus untrained is practically equivalent at 13 of 18 levels and superior only at 1 unit per target (−0.023) and on two seeds of the mixed history. |
| **What claim is defensible?** | Section 9. |

## 2. Primary cell: absolute errors

Fresh worlds `p10-test`, announced, fixed-length streams, 10 schedules × 30 streams per held-out class. The cell is the first task of an unseen family after 48 same-world tasks. Network rows average seeds 0–2; per-seed values are within 0.003 of each other.

| Arm | What | e(1–3) | e(1–10) | e(1–10) − oracle |
|---|---|---|---|---|
| A1 | trained Q7 | 0.507 | **0.331** | +0.022 |
| A2 | untrained Q7, same pretrained backbone | 0.510 | 0.337 | +0.028 |
| A4a\* | trained, history ε fixed at the development choice (0.1 / learned / 0.1) | 0.507 | 0.331 | +0.022 |
| B3 | **recursive AGOP (online RFM), one pass**: ε_h = 0.3, s_h = ½ | 0.507 | 0.337 | +0.029 |
| B3m | B3, configuration fitted on training worlds (ε_h = 1, s_h = ½) | 0.512 | 0.341 | +0.033 |
| B5b | shared-metric GP, batch multi-pass reference | 0.508 | **0.328** | +0.020 |
| B5o | shared-metric GP, online refit | 0.520 | 0.341 | +0.033 |
| B2 | per-task normalised AGOP, evidence-weighted predictor, no recursion | 0.532 | 0.364 | +0.056 |
| B4 | Stein moments (plain, first order only) | 0.542 | 0.391 | +0.082 |
| B1 | AGOP-sum, the section X reference | 0.548 | 0.394 | +0.086 |
| B5s | shared-metric GP, one-pass gradient steps | 0.590 | 0.452 | +0.144 |
| – | identity (fresh GP) | 0.638 | 0.485 | – |
| – | oracle U Uᵀ | 0.496 | 0.308 | 0 |

**Pre-registered contrasts** (e(1–10), per seed, cluster-bootstrap 95% intervals over schedules):

| Contrast | Seed 0 | Seed 1 | Seed 2 | Verdict |
|---|---|---|---|---|
| H1: A1 − A2 | −0.006 [−0.009, −0.002] | −0.006 [−0.010, −0.003] | −0.006 [−0.009, −0.003] | **practically equivalent** on all seeds → H1 fails conclusively |
| H2: A1 − B\* (B3) | −0.006 [−0.009, −0.003] | −0.006 [−0.009, −0.003] | −0.006 [−0.010, −0.003] | **practically equivalent** → conventional matches |
| H2b: A1 − B\*\* (B5b) | +0.003 [−0.002, +0.008] | +0.003 [−0.003, +0.008] | +0.002 [−0.003, +0.008] | practically equivalent |

Further contrasts:
- A1 is superior to B1 (−0.064), B2 (−0.033), B4 (−0.060) and B5s (−0.121), on every seed.
- A1 is equivalent to B3m (−0.010) and B5o (−0.010).
- Stream-level (naive) intervals are almost the same as the cluster intervals: the schedule grouping inflates uncertainty very little here.

**Headroom** (requested check). On examples 1–3, B3 and A2 are within 0.011–0.014 of the oracle. That is a **ceiling**: superiority by 0.02 on examples 1–3 was nearly impossible for either comparison, so the e(1–3) verdicts carry little information. On examples 1–10, A2 and B3 are 0.028–0.029 above the oracle. Superiority by 0.02 was possible there, but only if A1 came within 0.009 of the oracle; it came within 0.022.

So the primary cell has **limited headroom**. The equivalence verdicts still stand, because their intervals lie inside ±0.02. The zero-shot levels with more headroom are in section 6: at 4-task histories, at new target classes and at 1-unit targets, trained-minus-untrained reaches −0.013 to −0.023.

## 3. Which component (H3, H4)

**The 2 × 2 × 2 transplant** (e(1–10), seed averages; P = prediction mechanism, R = rate network, E = history ε; T = trained, I = initial):

| | E = T (ε ≈ 0.13) | E = I (ε = e²) |
|---|---|---|
| P = T, R = T | **0.331** (A1) | 0.348 (A4a) |
| P = T, R = I | 0.344 (A3a) | 0.344 |
| P = I, R = T | 0.338 | 0.339 |
| P = I, R = I | 0.354 | 0.337 (A2) |

**Main effects** (trained minus initial, averaged over the other two factors), per seed:
- prediction mechanism: +0.000 / −0.001 / −0.000;
- rate network: −0.005 / −0.006 / −0.006;
- history ε: −0.001 / +0.000 / −0.000.

All are practically equivalent.

**There is an interaction.** The strong recursion of the trained ε (about 0.13) helps only together with the trained prediction mechanism and rate: 0.331 against 0.348. With both untrained, it hurts: 0.354 against 0.337. Every difference is ≤ 0.023.

**Knock-outs** (A1 − knock-out):

| Knock-out | e(1–10) difference | Verdict |
|---|---|---|
| rate fixed at the running mean (A3a) | −0.013 | equivalent |
| ε reset to e² (A4a) | −0.017 to −0.018 | inconclusive (interval −0.022 to −0.013) |
| ε fixed at the development choice (A4a\*) | 0.000 | equivalent |
| bank reset at every history task (A7) | −0.003 to −0.006 | equivalent |

**Backbone (H4).** Untrained network with the pretrained backbone, minus the same with a random backbone: −0.002 to −0.004, practically equivalent.

**History ε chosen on development worlds.** The candidates scored as follows:
- the learned value (0.135 / 0.137 / 0.131): 0.354;
- 0.1: 0.353–0.354;
- 0.3: 0.355–0.357;
- e²: 0.373–0.378.

So training found a good recursion strength, one a 7-point development search also finds. The pre-registered A4b retraining (fixed ε = 0.1) was not run, because the decision tree stopped training.

## 4. The ladder: what explains section X's advantage (e(1–10), every step on every seed)

| Step | What changes | Δ e(1–10) | Verdict |
|---|---|---|---|
| B1 → B2 | per-task Frobenius normalisation of the gradient outer products, and the evidence-weighted GP predictor | −0.030 | superior |
| B2 → B3 | **recursion**: each task's predictor fitted in the current metric, its gradient taken through the map, metric updated, as in a recursive feature machine run online | −0.027 | superior |
| B3 → A2 | replace the conventional GP predictor by the **untrained** network's own predictor and write | 0.000 | equivalent |
| A2 → A1 | **meta-learning** | −0.006 | equivalent |

Section X's AGOP comparison was against B1. Of the 0.064 gap, about 0.057 is normalisation plus recursion, which are conventional operations Q7's write happens to contain, and about 0.006 is learning.

**Recursion strength** (development worlds, e(1–10)):

| Setting | Error |
|---|---|
| no recursion (ε_h = e²) | 0.385–0.386 |
| ε_h = 0.3 | 0.364 |
| ε_h = 1 | 0.365 |
| ε_h = 0.03 (too strong; it locks in early estimates) | 0.43–0.46 |
| B2 (normalised, no recursion) | 0.392 |
| B1 | 0.420 |

## 5. What the geometries look like (descriptive; `geometry_similarity.txt`)

**Fraction of the unit-norm geometry's energy inside the true subspace** (isotropic ≈ 0.375):

| Geometry | Capture |
|---|---|
| trained A1 | 0.95 |
| B5b (batch shared-metric GP) | 0.91 |
| B3 (recursive AGOP) | 0.81 |
| untrained A2 | 0.76 |
| A4a (trained, ε = e²) | 0.72 |
| B2 | 0.61 |
| B1 | 0.58 |

**Pairwise Frobenius cosines:**

| Pair | Cosine |
|---|---|
| A1 ~ A2 | 0.95–0.96 |
| A1 ~ B3 | 0.96 |
| A2 ~ B3 | 0.98 |
| A1 ~ B5b | 0.95–0.96 |
| A1 ~ B1 | 0.83 |

**What this shows:**
- The untrained network and online RFM write almost the same matrix.
- Training concentrates it further into the subspace.
- At this cell the GP converts the extra concentration into at most 0.006 lower error, because the remaining error is mostly the learner's, not the geometry's: the oracle geometry is 0.308.

## 6. Zero-shot axes (same networks; development-tuned choices unchanged; e(1–10); categories per seed)

| Level | A1 | A2 | B3 | Oracle | A1 − A2 | A1 − B3 | H2 |
|---|---|---|---|---|---|---|---|
| r = 1 | 0.261 | 0.269 | 0.265 | 0.245 | equiv ×3 | −0.003, equiv | no |
| r = 2 | 0.433 | 0.445 | 0.446 | 0.401 | equiv ×3 | −0.013 to −0.015 | no |
| r = 3 † | 0.504 | 0.510 | 0.525 | 0.477 | equiv ×3 | −0.020 to −0.021 (2 superior, 1 inconclusive) | no |
| noise 0.03 † | 0.322 | 0.338 | 0.335 | 0.308 | equiv / equiv / inconcl. | −0.013, equiv | no |
| noise 0.3 † | 0.422 | 0.429 | 0.443 | 0.392 | equiv ×3 | −0.021 to −0.022, superior ×3 | **yes** |
| noise 0.5 † | 0.400 | 0.401 | 0.422 | 0.366 | equiv ×3 | −0.021 to −0.023, superior ×3 | **yes** |
| P = 4 tasks | 0.419 | 0.432 | 0.482 | 0.288 | inconclusive ×3 | −0.062 to −0.064, superior | yes |
| P = 12 | 0.404 | 0.401 | 0.429 | 0.329 | equiv ×3 | −0.024 to −0.031, superior | yes |
| P = 24 | 0.358 | 0.362 | 0.371 | 0.320 | equiv ×3 | −0.010 to −0.013, equiv | no |
| P = 96 † | 0.313 | 0.323 | 0.323 | 0.300 | equiv ×3 | −0.010, equiv | no |
| P = 192 † | 0.374 | 0.379 | 0.373 | 0.363 | equiv ×3 | +0.001, equiv | no |
| 3 examples per task † | 0.425 | 0.425 | 0.505 | 0.360 | equiv ×3 | −0.078 to −0.083, superior | **yes** |
| 10 examples per task | 0.309 | 0.313 | 0.309 | 0.297 | equiv ×3 | 0.000, equiv | no |
| target units 1 † | 0.437 | 0.460 | 0.460 | 0.416 | **superior ×3 (−0.023)** | −0.023, superior | **yes** |
| target units 6 † | 0.413 | 0.421 | 0.424 | 0.386 | equiv ×3 | −0.011, equiv | no |
| history of new classes † | 0.424 | 0.431 | 0.430 | 0.366 | equiv ×3 | −0.005 to −0.009, equiv | no |
| mixed history † | 0.350 | 0.371 | 0.365 | 0.314 | superior / superior / inconcl. | −0.011 to −0.015 | no |
| new target classes † | 0.572 | 0.590 | 0.586 | 0.525 | inconclusive ×3 (−0.018) | −0.013 to −0.014 | no |

† = off-training. H2 holds at 4 of 12 off-training levels (9 needed): **the advantage does not survive meaningful shift.** The pattern:
- **Scarce per-task data.** The network's write beats conventional recursive AGOP by a lot when tasks have 3 examples or the history has only 4 tasks. The *untrained* network does just as well there (A1 ≈ A2), so this is the inductive bias of the network's predictor (a Bayesian linear model on pretrained features), not learning.
- **More data.** With 10 examples per task or 192 tasks, every method converges.
- **Noise.** At high noise the network's write is about 0.02 better.

## 7. Secondary test, bridge and cost

**Secondary: unannounced, variable-length streams** (`p10-var-test`).

| | A1 | A2 | B3 | B5b | Identity | Oracle |
|---|---|---|---|---|---|---|
| e(1–3) / e(1–10) | 0.603 / 0.407 | 0.607 / 0.415 | 0.605 / 0.417 | 0.602 / 0.409 | 0.732 / 0.578 | 0.586 / 0.378 |

A1 − A2 is −0.008 to −0.010, equivalent. A1 − B3 is −0.010 to −0.012, equivalent. Same conclusion as the primary cell.

**Different-world history** (the geometry from another world). Every method imports the wrong geometry and does worse than no history (0.485). The untrained network is hurt least: A1 0.585, A2 0.564, B3 0.609, B5b 0.626 on e(1–10).

**Bridge to section X.** Section X's own convention reproduces its stored results **exactly** (test_p10 2, max difference 0). On the same worlds the new convention gives:

| | e(1–3) / e(1–10) |
|---|---|
| A1, new convention | 0.490–0.491 / 0.308 |
| A1, section X | 0.489–0.490 / 0.309–0.310 |
| B1, new convention | 0.530 / 0.375 |
| B1, section X | 0.531 / 0.376 |

The A1 − B1 contrast is −0.067 / −0.068 / −0.068 (new) against −0.066 / −0.067 / −0.068 (section X). **The change of convention does not explain anything**: the difference is ≤ 0.002.

**Cost and information access** (building one stream's geometry from 48 tasks):

| Method | CPU per stream | State kept | Access |
|---|---|---|---|
| trained Q7 (A1) | 29.6 ms | lifetime state (bank, Macc, Q) | one-pass online, no gradient step |
| B1 / B2 / B4 | 0.01–0.12 ms | D² | one-pass online |
| B3, recursive AGOP | 0.27 ms | 2D² | one-pass online |
| B5s | 2.7 ms | 3D² | one-pass online, gradient steps |
| B5o | 28.3 ms | 3D² plus all past data | online refit, multi-pass |
| B5b | 50.2 ms | all data | batch multi-pass reference |

The conventional one-pass method that matches Q7 (B3) is about 100 times cheaper per stream. Every job peaked below 0.4 GB.

## 8. Mechanism, as far as these results establish it

The geometry Q7 writes is an **online recursive feature machine**. At each task end:
1. take the input-gradient outer product of the current predictor at the task's examples;
2. normalise it;
3. fold it into a running mean;
4. map the mean to the metric that the next task's predictor works in.

Each part of that form is a conventional operation that accounts for a measured part of the gain over AGOP-sum:
- per-task normalisation, with an evidence-weighted predictor: −0.030;
- recursion with a strength in the right range: −0.027.

We designed that form in Phase 7.

Given the form:
- the network's own untrained predictor does exactly as well as a GP (0.000);
- meta-learning adds −0.006, practically equivalent.

What training does:
- It sets the recursion strength (ε about 0.13) to a value a simple development search also finds (0.1).
- It concentrates the written matrix further in the true subspace (capture 0.76 → 0.95), which the downstream GP converts into almost no gain at this cell.

Not established: whether that extra concentration would matter for a learner with more headroom than this GP, or at larger D.

## 9. The defensible claim

**Supported.** In these streams, the input geometry the network writes during its lifetime is a near-oracle metric for a downstream GP. Its quality comes from the form of the write, a recursive, per-task-normalised accumulation of input-gradient outer products (an online recursive feature machine), and not from meta-learning:
- the same architecture untrained gives a practically equivalent geometry (within 0.006 on every seed);
- so does a conventional one-pass recursive AGOP estimator, at about 1% of the cost;
- and so does a batch shared-metric GP.

The network's architecture helps over conventional per-task GPs only when tasks have very few examples, and then untrained as much as trained.

**Not supported:**
- that the network learned a better way to build or accumulate its geometry;
- that meta-learning contributes materially to its transfer benefit;
- that the advantage over AGOP reported in Phase 9 section X reflects learning. It reflects normalisation and recursion; section X's numbers stand, its interpretation changes;
- any form of recursive self-improvement.

## 10. Limits

- **Limited headroom at the primary cell:** examples 1–3 are at ceiling; on examples 1–10 every good arm is within 0.02–0.03 of the oracle.
- **Grid edge:** several arms' downstream ε optimum sits at the lower edge of the pre-registered grid (1/64). This applies to every arm alike. A1's untuned native map gives 0.337 against 0.331 tuned.
- **Scope:** one training recipe, three seeds; D = 4 only (Stage 2b was not triggered); one downstream learner (the GP).
- **Not run:** the retrained controls (A3b, A4b) and the in-context transformer, because the decision tree stopped training.
