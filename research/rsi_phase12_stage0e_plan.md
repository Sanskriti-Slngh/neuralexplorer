# Phase 12 Stage 0-E: pre-registration (evaluation only)

Date: 2026-12-26. Approved by the user as "a revised evaluation-only study within the remaining 19.8 CPU-hours. No training or
architecture redesign."

**Purpose.** Establish whether there is a genuine opportunity for a learned geometry writer beyond conventional mathematical
corrections.

Code: `experiments/rsi/p12_s0e.py`, tests `test_p12s0e.py` (all pass), analysis and report `p12_s0e_analyse.py`. The analysis code
is written and committed before any split-b, c0 or e0 result is read. Results go to `results/rsi/p12/s0e/`.

Nothing is trained. The Q7-drift networks (seeds 0–2) stay frozen. Stage 0 results and verdicts are preserved unchanged; corrections
are dated addenda.

## 0. The user's seven requirements and where each is met

| # | Requirement | Where |
|---|---|---|
| 1 | Correct the k_eff = 0 analysis; report each eligible environment separately; preserve the original registered result | §2 |
| 2 | Interaction between observation count and gradient estimation, both intervention orders | §3 |
| 3 | Decompose the AGOP bias into directional weighting, missing directions and outdated history | §4 |
| 4 | Spectral projectors (known rank, estimated rank, thresholding, equalisation) against the current readout grid | §5 |
| 5 | Stationary, abrupt and gradual separately, with a control that accumulates true per-task projectors through the same history | §6 |
| 6 | Alternative causal write rules from the 5 available examples, against the original network and the strongest readout-only correction | §7 |
| 7 | Primary ≥ 0.01 paired improvement on all three seeds, CIs excluding zero; independent evaluation worlds; reserved set preserved | §7.3, §1 |

## 1. Worlds (requirement 7)

| Split | Tag | Role |
|---|---|---|
| a | p12-dev-a | selection: readouts, spectral parameters, write rules |
| b | p12-dev-b | estimation: diagnostics (items 1–5), write rules |
| c0 | p12-conf-s0 | diagnostic replication (items 1–5), as in Stage 0 |
| e0 | p12-wr-s0 | **new, independent evaluation worlds** for the item-6 primary |

- `p12-conf-s1` stays reserved for any future Stage 1. It is never generated (asserted in code and tests).
- Each split has 7 environments × 4 held-out classes × 40 streams (10 schedules), with probes every 4 tasks (18 probes).

## 2. Item 1: corrected k_eff = 0 analysis

**What went wrong.** The registered 0-B change-instant row printed NaN, and the Stage 0 log and findings claimed that every probe has
k_eff ≥ 4.
- The claim came from a check that printed only stationary and gradual. There the world id never changes, so k_eff = p ≥ 4.
- The NaN came from pooling. The report averaged over all six changing environments and over streams; gradual and many streams
  have no eligible probe, and that mean does not skip missing values.
- The user's independent reconstruction finds 686 eligible probes on c0 and 695 on b. This is confirmed:

  | | abrupt | recurring | svs | svs-rec | rec3 | stationary, gradual |
  |---|---|---|---|---|---|---|
  | b | 182 | 46 | 335 | 52 | 80 | 0 |
  | c0 | 168 | 37 | 351 | 50 | 80 | 0 |

**What is preserved.** The registered result (NaN) stays in `results/rsi/p12/s0/report.txt`. The correction is reported separately.

**Corrected analysis.** On b and c0, per seed and per eligible environment, on the k_eff = 0 probes:
- the number of probes;
- e(1-10) of the learned network (native readout);
- the registered L2 geometry (oracle accumulation, x5, tuned), which at k_eff = 0 holds the previous world's mean;
- T64 (EQ, tuned);
- the previous world's true projector (tuned), the best possible stale geometry;
- the new world's true projector (tuned);
- identity;
- learned − true projector and learned − previous projector, with cluster-bootstrap CIs.

The pooled row averages only over environments with eligible probes, skipping missing values. The analysis is descriptive, with no
hypothesis.

## 3. Item 2: observation count × gradient estimation

Cells are the writers {network N, true gradients T} × {5, 10 examples}, all with tuned readouts, on the k_eff ≥ 1 probes.

| Quantity | Definition |
|---|---|
| Δobs given N | e(N5) − e(N10) |
| Δobs given T | e(T5) − e(T10) |
| Δest at 5 | e(N5) − e(T5) |
| Δest at 10 | e(N10) − e(T10) |
| **Order A** (observations first) | observations = Δobs given N; then estimation = Δest at 10 |
| **Order B** (estimation first) | estimation = Δest at 5; then observations = Δobs given T |
| **Interaction** | I = Δobs given N − Δobs given T = Δest at 5 − Δest at 10 |

- **Lineages.** Both quantities are reported under both lineages:
  - EQ, the registered equal-weight-per-true-world accumulation; network writes are Stage 0's oracle-accumulation recursive writes;
  - NS, the network's own learned schedule. It replays the η of the seed's 5-example learned trajectory, the same for every writer.
    NS of the network's own writes reproduces its geometry exactly (tested).
- **Further cells:** the conventional estimator {GP, T} × {5, 10, 40}, and non-recursive network writes {Nn, T} × {5, 10}.
- **Pools:** six changing environments pooled; stationary; abrupt; gradual.
- **Recorded prediction (no falsifier):** |Δobs given T| < 0.003 and I > 0.02. Observations would then help mainly by improving the
  gradient estimate, not by adding evaluation points.

## 4. Item 3: decomposing the apparent AGOP bias

Take an accumulated geometry X, normalised to λmax = 1, and the current world's true projector Pn (rank r ∈ {1, 2}). There are
three corrections, with threshold τ:

| Correction | Operation |
|---|---|
| **O** (outdated history removed) | X ← Pn X Pn |
| **M** (missing directions filled) | current-subspace directions with eigenvalue < τ·max in Pn X Pn are added at the mean retained eigenvalue |
| **W** (directional weighting equalised) | X ← projector onto the eigenvectors of X ≥ τ·max |

- All 8 subsets are evaluated, applied in the order O, M, W. The full set gives Pn exactly (tested). Each cell gets its own tuned
  readout.
- **Reported:**
  - the cell errors;
  - **Shapley shares** of the X → Pn error reduction for O, M and W (averaged over all orders);
  - the two extreme orders O→M→W and W→M→O.
- **Geometries:**
  - T64-EQ (primary, the registered L6 geometry);
  - T5-EQ, T64-NS, T5-NS;
  - the network's N5-EQ and N5-NS.
- **Threshold:** τ = 0.05. Sensitivity at τ = 0.02 and 0.1 for T64-EQ.
- **Also reported:** the share of probes with a missing direction, and capture.
- **Recorded prediction:**
  - stationary: W has the largest share;
  - gradual (EQ lineage): O has the largest share;
  - abrupt: mainly W, with some M.

## 5. Item 4: spectral projectors as readout-only corrections

Each correction transforms the geometry, then reads it out through the standard downstream map with ε ∈ {1/32, 1/8, 1/2, 2, 8} and
power 1:

| Correction | Transform | Type |
|---|---|---|
| KR (known rank) | projector onto the top-r eigenvectors, r = true rank | privileged: restricted oracle |
| ER (estimated rank) | projector onto the top-r̂, r̂ at the largest eigen-ratio | causal |
| TH(τ) (eigenvalue thresholding) | eigenvalues < τ·max set to 0, the rest kept | causal |
| EQ(τ) (equalisation of retained eigenvalues) | as TH(τ), with the retained eigenvalues set to 1 | causal |

- τ ∈ {0.05, 0.1, 0.2, 0.3, 0.5}.
- **Comparisons:**
  - the current readout grid (Stage 0's 20 downstream readouts, tuned);
  - the network's native readout.
- **Selection:** per seed and geometry on split a, the lowest mean e(1-10) over the seven environments, all probes; ties go to list
  order.
- **Geometries:** the network's N5-NS (its own geometry) and N5-EQ, plus T64 and T5 under both lineages.
- **The strongest readout-only correction, R\*,** is the best of {native, the 20 downstream readouts, ER, TH, EQ} for the
  network's own geometry, selected on split a. KR is privileged and excluded from R\*.
- **Recorded prediction:**
  - for T64-EQ in stationary and abrupt, the best causal spectral readout recovers > 50% of the T64 → P step;
  - for the network's own geometry, it improves on the tuned current grid by < 0.01.

## 6. Item 5: stationary, abrupt and gradual separately

Every quantity in §3–§5 is reported for stationary, abrupt and gradual separately; the six-changing pool and the other environments
are secondary.

**Projector-history control:** the true per-task projectors Pt accumulated through the same history, under both lineages.
- Pt-EQ equals Pn in stationary and abrupt at k_eff ≥ 1 (tested). In gradual it is the equal-weight mean of a drifting subspace,
  i.e. outdated.
- Pt-NS uses the network's schedule (recency-weighted, with no reset at changes).
- The gap Pt − Pn is the cost of the history alone, with perfect writes.

**Ladders per environment:**
- the registered ladder L0..L7;
- an NS-lineage ladder: network native → tuned readout → R\* → N10 → Nn10 → T10 → T64 → Pt-NS → Pn.

**Recorded prediction:** in gradual, Pt-NS is better than Pt-EQ.

## 7. Item 6: alternative causal write rules from the 5 available examples

### 7.1 Rules

Each rule replaces the network's per-task write inside its own trajectory. The rest stays the network's:
- its learned η;
- its recursion through Q = Qof(Macc);
- its native readout.

The causal rules use only the task's 5 examples, the network's own fit on them, and the current geometry. They receive a guard object
instead of the stream information, and any access raises (tested).

| Rule | Write |
|---|---|
| net | the network's own (identical to `learned`, tested bit-for-bit) |
| weq:τ, τ ∈ {0.1, 0.3, 0.5} | per-task equalisation: projector onto the write's eigenvectors ≥ τ·max |
| wpow:β, β ∈ {0.5, 2} | spectral flattening / sharpening of the write |
| wqp:κ, κ ∈ {0, 0.5} | recursive denoising: the part of the write inside the current geometry's subspace, plus κ × the rest |
| wdir | per-example *directions*: sum of unit per-example gradient outer products (removes energy weighting) |
| wsec | model-free secant outer product of the 5 examples |
| wsecqp | wsec, then wqp:0 |
| wgp | GP posterior-mean gradient AGOP through the current geometry (the conventional writer) |
| wmix:0.5 | equal mix of net and wsec |
| wtrue (privileged) | AGOP of the true-function gradients at the same 5 inputs |
| wtrueP (privileged) | the true per-task projector (a perfect write) |

**Readouts per rule:** native, the 20 downstream readouts, and the causal spectral corrections (ER, TH, EQ × 5 ε). The best is
selected on split a per seed and rule.

### 7.2 Selection (split a, per seed)

| Selection | Rule |
|---|---|
| rule\* | the causal rule other than net, with its tuned readout, with the lowest mean e(1-10) over the seven environments, all probes |
| best write-only rule | the causal rule other than net with the lowest native-readout score |
| R\* | as §5 |

### 7.3 Primary (confirmatory, on e0)

For each seed, Δ = e(rule\*, its readout) − e(net, R\*). The difference is paired per stream, taken over the seven environments
with equal weight and all probes, with a cluster bootstrap over schedules within (environment, class).

**Primary met if Δ ≤ −0.010 and the 95% CI lies entirely below 0 on all three seeds.**

### 7.4 Secondary (e0; Bonferroni α = 0.05/4)

- **S1:** rule\* (its readout) vs the original network (native).
- **S2:** the best write-only rule vs the original network (native).
- **S3:** wtrue (tuned readout) vs net with R\*. This is the privileged headroom at the same 5 inputs and the same schedule:
  H_priv = −Δ.
- **S4:** wtrueP vs net with R\*: the perfect-write headroom.

Every rule is reported per environment on b and e0 as exploratory.

### 7.5 Pre-registered interpretation

| Outcome | Conclusion |
|---|---|
| Primary met | A conventional causal write rule already gains ≥ 0.01 beyond the strongest readout correction. A learned writer would have to beat rule\*. |
| Primary not met, and H_priv ≥ 0.02 with its adjusted CI above 0 on all seeds | A privileged opportunity of at least 0.02 remains that conventional rules do not reach. An opportunity for a learned writer exists in principle; whether it is learnable from 5 examples is not established. |
| Primary not met, and H_priv < 0.01 on all seeds | No meaningful opportunity for any writer at this observation budget after readout correction. |
| Otherwise | Inconclusive. |

**Also reported:** the share of the privileged headroom left after rule\*, (e(rule\*) − e(wtrue)) / (e(R\*) − e(wtrue)).

**Recorded prediction:** primary not met.

## 8. Compute and stopping

| Item | CPU-h (measured: 1.4 CPU-s per trajectory and 0.045 s per readout, per environment and class) |
|---|---|
| Network trajectories with writes and schedule (a, b, c0, e0) | about 0.4 |
| Diagnostics on a (full readout grid) | about 1.4 |
| Diagnostics on b and c0 (selected readouts only) | about 0.2 |
| Write rules on a (all readouts) | about 1.8 |
| Write rules on b and e0 (selected readouts) | about 1.4 |
| **Projection** | **about 5.2 (cap 8)** |

- **Budget.** Used so far: about 80.2 of the authorised 100. After this study: at most 88.2.
- **If the projection exceeds the cap,** cut in this order: c0 diagnostics, then the τ sensitivity and T5 decomposition cells, then
  the write rules on b. Never cut a or e0.
- **Running:** at most 3 jobs at once, through the existing runner (battery and heat pausing).
- **Stopping point:** after the report and findings. Nothing is trained; no Stage 1; no redesign.
