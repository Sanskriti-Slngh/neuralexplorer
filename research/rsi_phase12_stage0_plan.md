# Phase 12 Stage 0: pre-registration (evaluation only)

Date: 2026-12-26. Approved by the user the same day: Stage 0 items A-D, including the evaluation-only geometry memory. The user
counts the memory as an architectural modification *of the evaluation controller* and approved it explicitly. No training, and
nothing for Stage 1. This document was committed before any Stage 0 result existed. Code: `experiments/rsi/p12_s0.py` (runs),
`experiments/rsi/p12_s0_analyse.py` (selection, report, coverage check), `experiments/rsi/test_p12s0.py` (engineering and leakage
tests; all pass). Results go to `results/rsi/p12/s0/`. The existing results in `results/rsi/p12/head/` and `head2/` are not
modified, and the Phase 11 and headroom verdicts are unchanged.

The networks are the frozen Phase 11 drift-trained Q7-drift networks, seeds 0-2. They have the same predictor, the same geometry
writer (the task AGOP through Q), the same ε and the same readout as in the headroom study. Only what the controller does with
the geometry changes.

## 0. The user's eight requirements and where each is met

| # | Requirement | Where |
|---|---|---|
| 1 | The causal controller never receives true world identities, change points, return indicators or future observations, including during memory allocation and writing; explicit leakage tests | §2.1, tests in §6 |
| 2 | Causal retrieval against matched privileged retrieval with identical update rules; absolute improvement and fraction of the matched oracle gain recovered | §2.2, §2.5 |
| 3 | Simple retrieval controls: most recently inactive memory, random, equal-weight mixing; does recognition contribute beyond retaining alternatives? | §2.3, H12.3b |
| 4 | Separate detection accuracy, correct memory identification, retrieval timing and downstream improvement | §2.4 |
| 5 | Prioritise 0-B: how much of the 0.10 gap comes from insufficient observations, biased geometry estimation, recursive accumulation and downstream prediction | §3, run first |
| 6 | Independent confirmation sets for Stage 0 and any future Stage 1 | §1 |
| 7 | Privileged rate results are restricted-oracle results; 0.004 is not a mathematical ceiling | §5, proposal addendum |
| 8 | Preserve existing results, stay within the remaining budget, stop before training or further redesign | §7 |

## 1. Worlds (requirement 6)

| Set | Tag | Use |
|---|---|---|
| a | `p12-dev-a` (existing) | all selection: controller configurations, readouts, environment-level choices |
| b | `p12-dev-b` (existing) | exploratory estimates |
| c0 | `p12-conf-s0` (**new**) | **Stage 0 confirmation**. Generated once, used for no choice |
| c1 | `p12-conf-s1` | **reserved for a future Stage 1**. Never generated in Stage 0. The code asserts that it is not among the sets |

Each set has 40 streams per (environment, held-out class): 10 schedules × 4. The environments are the headroom study's seven:
stationary, gradual, abrupt, recurring, svs, svs-rec and rec3. 0-C has its own environments (§4).

## 2. 0-A: causal retrieval with a memory of stored geometries

### 2.1 Controller and information (requirement 1)

`mem:A:T:I:CR:SIG:TD:TR` is defined in `p12_s0.py`. The controller sits on top of the network's own rate: every write uses the
network's η except a retrieving write, which uses η = CR. Its three parts:

| Part | Privileged version (o) | Causal versions |
|---|---|---|
| A: allocation of memory slots | the slot is the true world | a new slot when the change detector fires on a completed task and nothing is retrieved. K = 4 slots, least recently used replaced |
| T: retrieval trigger | the completed task is the first task of a return | **c**: the best stored slot's log-evidence for the completed task exceeds the current geometry's by more than TR nats. **d**: the change detector fires |
| I: which memory | the true world's slot | **e**: largest evidence. **n**: most recently active other slot. **r**: random other slot. **m**: equal-weight mix of all stored slots |

- **Detector.** z_SIG > TD, with at most one detection per 2 tasks. SIG is evid (identity vs current geometry) or geo; the z-scores
  use the headroom study's null calibration (split a, stationary streams).
- **Candidates** are the stored slots other than the one written at the previous close. Retrieval happens only at the close of a
  completed task, after observing it.
- **Causal** means no o in A, T or I. A causal controller is handed a `Poison` object in place of the stream information, and
  every use of it raises (indexing, membership test, iteration, truth value). This covers allocation and memory writes, because
  they are inside the same controller.
- **Information a causal controller does use:** the completed tasks' examples, the network's own state and outputs, its own memory,
  and the development-set z calibration.
- **Leakage tests** (`test_p12s0.py`), for 7 causal specifications on recurring and rec3:
  - (i) the run completes with Poison;
  - (ii) the outputs are bit-identical when deliberately scrambled privileged information is supplied instead;
  - (iii) future invariance: replacing every observation from task 40 on leaves every geometry and decision before task 40
    bit-identical;
  - (iv) every specification in the selection grid and the ablations is classified causal;
  - (v) every specification with an oracle part fails if given Poison, which shows that the guard is active.

### 2.2 Matched privileged comparison (requirement 2)

- **Matched oracle:** `mem:o:o:o:CR`, with the same base rule, the same CR as the selected causal controller, and retrieval at the
  same moment (the close of the first returning task). It is tested equal to the headroom study's `lrecall2:a:CR`.
- **Reported:** the absolute improvement over `learned`, and the **fraction of the matched oracle gain recovered**,
  f = Δ(causal) / Δ(matched oracle), on the returning environments. The CI is the ratio of the means within each bootstrap
  resample.
- **Also reported:** the fraction of the immediate oracle's gain (`lrecall2:i:CR`). The immediate oracle retrieves before the
  returning task is seen, so no causal controller can reach it.

### 2.3 Simple controls (requirement 3)

- **Tuned simple controls:** the detector-triggered families `det-n` (most recently inactive memory), `det-r` (random) and `det-m`
  (equal-weight mix). Each is tuned on split a with its own grid, so they are not handicapped.
- **Matched ablations** (not tuned): the selected recognition trigger with choice n, r or m instead of the evidence argmax.
- `learned` is the no-memory reference.

### 2.4 Decomposition (requirement 4)

**Factorial.** All 8 combinations of oracle vs causal for allocation (A), trigger (T) and identification (I, oracle vs evidence),
at the causal controller's selected parameters. The main effect of each oracle component is averaged over the other two.

Accuracy measures (privileged information is used only in the analysis, after the run):

| Measure | Definition |
|---|---|
| Detection | for the allocation detector, the share of true changes detected within 0 / 1 / 3 tasks, crediting only detections before the next change; and the false-alarm rate per unchanged task |
| Trigger | the share of true returns followed by a retrieval within 0 / 1 / 3 tasks (before the next change); and the retrieval rate on tasks outside return windows |
| Identification | a retrieval is correct if the retrieved slot's majority world (over its writes so far) is the task's true world |
| Recognition AUC | statistic: best stored evidence minus current evidence. Positives: first returning tasks. Negatives: tasks without a change. Computed with oracle memory (`mem:o:c:e`) and with causal memory, next to the change-detection AUC on the same streams |
| Timing | latency of the first correct retrieval after each return (0 = at the returning task's close) |
| Downstream | e(1-10) by tasks since the return: 0 (instant; nothing causal can act yet), 1, 2-3, ≥ 4. Also the false-retrieval cost in the environments without returns |

### 2.5 Selection and hypotheses

**Grid on split a.**
- `crec`: SIG ∈ {evid, geo} × TD ∈ {1, 2, 3} × TR ∈ {0, 0.5, 1, 2} × CR ∈ {0, 0.1}, 48 configurations.
- Each det family: SIG × TD × CR, 12 configurations.

**Selection rule:** per seed and family, the configuration with the lowest mean native e(1-10) over all seven environments (equal
weight, all probes) on split a. Ties go to the first configuration in grid order.

**Pools.**
- returning: recurring, svs-rec, rec3;
- non-returning: stationary, gradual, abrupt, svs;
- all seven.

**Hypotheses** (confirmatory on c0; per seed; cluster bootstrap over schedules):

| Hypothesis | Statistic and prediction | Falsified if |
|---|---|---|
| H12.2 (recognition) | recognition AUC with oracle memory ≥ 0.85 | < 0.75 |
| H12.3 (achievable retrieval) | f ≥ 0.50 on the returning pool, and a non-returning cost < +0.003 | f < 0.25 (pooled over seeds) |
| H12.3b (recognition beyond retaining alternatives) | crec − best tuned simple control (lowest split-a score among det-n, det-r, det-m, per seed), all-seven pool: crec better (≤ −0.005, adjusted CI below 0 on all seeds) | equivalent (within ±0.005) or worse |

Prior for H12.3b: equivalence is plausible in recurring and svs-rec, where two worlds alternate and recency is always right. A
gain, if any, is most likely in rec3.

**Stage 1 gate (unchanged from the proposal).** Causal retrieval improves the returning pool by ≥ 0.010 against `learned` on all
three seeds on c0 (point ≤ −0.010, adjusted CI below 0), at a non-returning cost ≤ +0.003. Passing the gate only allows Stage 1
to be proposed: it needs separate approval, and the user must decide what to do if a simple control does as well.

## 3. 0-B: where the remaining 0.10 comes from (requirement 5; run first)

### 3.1 Geometries

All accumulators below use **oracle accumulation**: the equal-weight mean of every write made in the current true world (earlier
visits included). This removes rate and timing.

| Geometry | Writes |
|---|---|
| `learned` | the network as is (its own η, its own writer) |
| `omean:rec` x5 / x10 | the network's own writes from 5 / 10 examples per task. 10 is within training: tasks of 10 examples were trained, and the buffer holds 12. Examples 1-5 are the original ones; 6-10 come from an independent generator, so the stream generator's draws are unchanged (tested) |
| `omean:nonrec` x5 / x10 | the same, but the network computes each write with its metric held at the identity: no feedback of the accumulated geometry into the writes |
| T5 / T10 | true-function gradients at the first 5 / 10 observed inputs |
| T64 | true-function gradients at 64 fresh inputs |
| GPn:nr | GP posterior-mean gradient (the conventional rules' writer) from n ∈ {5, 10, 40} examples, identity map |
| GPn:rc | the same through the current geometry, mapped as C\* = R-evid maps it (ε 0.3, s 1) |
| P | the true subspace |

For tree tasks, whose gradient is zero almost everywhere (piecewise constant), the true-function gradient is that of the
Gaussian-smoothed function: σ 0.3, antithetic Stein estimate with 256 samples, projected onto the true subspace (tested). A true
gradient that is exactly zero at every observed input (which happens for relu tasks) gives a zero write; it is kept.

### 3.2 Readouts

- Every geometry is read through the network's native readout and through each of the 20 Phase 10 downstream readouts (`DN.DOWN`).
- The *tuned* readout of each geometry type is chosen on split a: the lowest mean e(1-10) over all seven environments, per seed.
- The true subspace is also read through the headroom study's oracle reference readout (ε 1/32, s 1).

### 3.3 The ladder

Scored on probes where the current world already has at least one write (k_eff ≥ 1). The primary pool is the six changing
environments; stationary is reported separately. The change-instant probes (k_eff = 0) are reported apart: no write can help
there, only prediction or retrieval.

| Step | Geometry | The step removes |
|---|---|---|
| L0 | `learned`, native readout | — |
| L1 | `omean:rec` x5, native | the weighting and timing of the recursive accumulation |
| L2 | `omean:rec` x5, tuned readout | downstream readout calibration |
| L3 | `omean:rec` x10, tuned | insufficient observations (network) |
| L4 | `omean:nonrec` x10, tuned | the recursive feedback of the accumulated metric into the writes |
| L5 | T10, tuned | the learned writer's estimation error at the same inputs (a fit from few examples, plus network bias) |
| L6 | T64, tuned | finite evaluation points |
| L7 | P, tuned | AGOP bias: the AGOP of the true functions is not the projector |
| ref | P, oracle reference readout | (the headroom study's "true subspace" row) |

**The user's four sources:**

| Source | Steps |
|---|---|
| insufficient observations | L2→L3 + L5→L6 |
| biased geometry estimation | L4→L5 + L6→L7 |
| recursive accumulation | L0→L1 + L3→L4 |
| downstream prediction | L1→L2, and the L7 / ref floor: the downstream GP's own error given the true subspace, which no geometry can remove |

**Order dependence.** Because the ladder's order matters, single substitutions from L2 are also reported: x10 alone, non-recursive
x5, T5, and every GP writer.

**Bias vs noise of a write:** the capture tr(P G)/tr(G) of single writes (bias plus noise) against the capture of the world-mean
write (bias).

### 3.4 Hypotheses

Confirmatory on c0, with estimates from b. The gap is L0 − ref on the k_eff ≥ 1 probes.

| Hypothesis | Prediction | Falsified if |
|---|---|---|
| H12.4a | L0→L1 (timing) closes < 20% of the gap | ≥ 20% |
| H12.4b | L2→L7 (what is written) accounts for > 60% of the gap | ≤ 40% |
| Recorded prediction, no falsifier | L2→L3 (more network observations) closes < 25% of the gap | — |

## 4. 0-C: volatility dose-response

- **Environments:** `vol-h{8,4,2}-{fresh,rec}`. A lifetime of 144 tasks: stable U{16..28}, then a volatile phase of U{16..48}
  tasks with a change at its start and a per-task change probability h ∈ {1/8, 1/4, 1/2}, then a change into a final stable world.
  Worlds are fresh, or two alternating. Probes every 4 tasks (36).
- **Caveat:** the learned schedule is extrapolated beyond N = 72, the training lifetime. Constants are unaffected.
- **Controllers:**
  - `learned`;
  - causal Nassar, the headroom study's split-a selection `nassar:0.125:0.3:0.2` (frozen);
  - the **environment-level oracle**: per (environment, seed), the best of const {0.1, 0.2, 0.3, 0.4, 0.5, 0.7} and floor
    {0.1, 0.2, 0.3, 0.4} on split a.
- **H12.5** (confirmatory on c0). The gain over `learned` (both variants of a hazard pooled) at h = 1/2 is at least twice the gain
  at h = 1/8, for the environment-level oracle (primary) and for Nassar. Falsified if |gain(1/2) − gain(1/8)| ≤ 0.003 (flat).

## 5. 0-D: the restricted-oracle rate result on fresh worlds (requirement 7)

- **Controllers,** with their split-a selections frozen and the **original, unchanged** `p12_head` / `p12_head2` code, on c0:
  - learned;
  - const:0.3 and floor:0.3;
  - the per-seed Nassar and soft:evid selections;
  - oreset:0.2:0.6;
  - the per-seed environment-level oracle;
  - the piecewise oracle. Its seed-0 coordinate-descent selection per environment is cross-seed transfer for seeds 1-2.
- **H12.1** (renamed: "restricted-oracle rate result", no longer "rate ceiling"). Every causal rate controller (const, floor,
  Nassar, soft:evid) is equivalent to `learned` within ±0.01 on the six changing environments pooled, on all three seeds.
  Falsified if any is superior by ≥ 0.01 with its adjusted CI below 0 on all seeds.
- **Terminology.** The oracles (oreset, environment-level, piecewise) are reported as **restricted-oracle results**. They are lower
  bounds on what a privileged rate controller could gain, **not a ceiling**: the families are restricted (k- and environment-
  dependent only, local search, not per stream). The proposal's "privileged ceiling of about 0.004" is corrected accordingly in a
  dated addendum.

## 6. Inference, coverage and tests

- **Contrasts:** controller − reference per stream, averaged over probes, pooled with equal weight over environments and held-out
  classes. Intervals come from a cluster bootstrap over schedules (2000 resamples).
- **Adjusted intervals:** the confirmatory tests are H12.1, H12.2, H12.3, H12.3b, H12.4a, H12.4b, H12.5 and the Stage 1 gate (8
  tests), so m = 8 and the adjusted intervals are at level 0.05/8. A category holds if it holds at the adjusted level on all three
  seeds.
- **Categories** with margin μ: superior if the point ≤ −μ and the CI is below 0; inferior if the point ≥ +μ and the CI is above 0;
  equivalent if the CI lies within ±μ; otherwise inconclusive. μ = 0.01 for H12.1; μ = 0.005 for H12.3b.
- **Everything not named here is exploratory.** Results on b are estimates; c0 decides.
- **Coverage:** `p12_s0_analyse.py verify` lists every expected (set, seed, controller) output and reports anything missing before
  any result is reported.
- **Tests** (`test_p12s0.py`, all pass):
  - the extended streams reproduce the original streams exactly;
  - true gradients match central differences;
  - the tree gradient lies in the subspace;
  - the fast path equals the original controllers bit-for-bit;
  - `mem:o:o:o` equals `lrecall2:a`, and equals `learned` without returns;
  - the leakage tests of §2.1;
  - the memory mechanics;
  - oracle-mean bookkeeping;
  - unit-norm writes;
  - the volatility streams.

## 7. Compute and stopping (requirement 8)

| Item | CPU-h (measured 1.3-1.6 CPU-s per controller per environment and class) |
|---|---|
| 0-A grid on a | about 3.2 |
| 0-A on b and c0 | about 1.2 |
| 0-B | about 1.9 |
| 0-C | about 1.3 |
| 0-D | about 0.4 |
| **Stage 0 projection** | **about 8 (cap 10)** |

- **Budget.** Used before Stage 0: about 72.6 of the authorised 100 CPU-h. After Stage 0: at most 82.6.
- **If the projection exceeds the cap,** cut in this order: 0-C on c0, then the geo half of the 0-A grid. Any cut is reported.
- **Running:** at most 3 jobs at once, through the existing runner (battery and heat pausing).
- **Stopping point:** after the Stage 0 report and a comparative recommendation (learned retrieval vs learning better geometry
  updates). Nothing is trained and nothing is redesigned without approval.
