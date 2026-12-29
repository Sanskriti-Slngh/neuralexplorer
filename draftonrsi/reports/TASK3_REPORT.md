# Task 3 report: demonstration sensitivity and adaptive computation

Date: 2026-12-28.
- **Backbone:** the frozen Task 2B checkpoint (`runs2b/frozen/selected.pt`, SHA-256 `0e75f47e…c211a`, verified before every stage). No backbone parameter was trained.
- **Data:** only the base partition's internal subsets. These are the 960-episode instval set and training-subset episodes: a 960-episode "trainsample", 40 per family, and a disjoint 6,000-episode halting fit set.
- **Not accessed:** held-out sets, metatrain, ARC-AGI-1 and ARC-AGI-2. The dataset is unchanged.
- **Not implemented:** generator, verifier and self-improvement.

## Answers

1. **The backbone depends on demonstrations, but not on input→output pairing, and it does not adapt to a changed output rule.**
   - Removing the demos or using another family's demos gives 0% exact. Demos from a different episode of the same family give 5.8% (original 27.9%).
   - Deranging which output goes with which input costs nothing: 27.9%.
   - When demo outputs follow a consistent new colour rule, the model produces the new answer for 3.4% of queries and the *old* rule's answer for 23.1%.
   - Consistent colour relabelling of the whole episode is followed (28.1%). A control shows that most of this, 23.2 points, comes from relabelling the query alone with the original demos, so it reflects colour handling driven by the query rather than reading a rule from the demos.
2. **Oracle headroom is large.**
   - With privileged per-loop correctness, choosing the right intermediate prediction reaches 36.1% query / 34.1% episode exact accuracy, against 28.3% / 26.0% for the best fixed depth.
   - Matching loop-16 accuracy needs only 1.29 mean loops.
3. **Learned halting meets the loop-count criterion but not a latency advantage.** It uses 1.87 mean loops (−88% vs fixed 16) with −0.9 points episode exact. The paired 95% CI is [−3.0, +1.3], so the ≤1-point loss is met by the point estimate only. It reaches similar accuracy to stability stopping with 3.8 fewer loops, and is +10.0 points above random stopping at the same loops. **In measured latency, fixed 4 loops dominates it**: 1.62 ms and 26.0% query accuracy, against 2.65 ms and 25.9% for learned halting, because per-loop decision overhead uses up the savings.

## 1. Compute (measured; shared watchdogs)

| budget | cap | used | stages (s) |
|---|---|---|---|
| GPU, M5 MPS on AC power (`runs3/gpu_ledger.json`) | 1,800 s | **447 s (7.5 min)** | sensitivity 247.3, feature cache 69.4, query-only probe 34.8, halting fit 21.5, real early-exit latency 74.2 |
| CPU (`runs3/cpu_ledger.json`, enforced via RLIMIT_CPU) | 900 s | **79 s**, plus about 15 s of unit tests | sensitivity 40.9, cache 14.5, probe 5.8, halting 2.7, latency 15.2 |

No full backbone retraining, no budget extension, no held-out evaluation. Feature caches (`runs3/cache_*.npz`, 62 MB) are regenerable and not committed.

## 2. Part A: demonstration sensitivity (`runs3/sensitivity.json`, `probe_query_only_relabel.json`)

All results are per query against the condition's expected answer. "Changed" means the prediction differs from the original-demonstration prediction at the same depth.

**Dependence tests** (instval, 1,080 queries):

| condition | exact @1 | @4 | @8 | @16 | cell @16 | changed @16 |
|---|---|---|---|---|---|---|
| original | 0.087 | 0.260 | 0.283 | **0.279** | 0.818 | – |
| removed (no demos) | 0.000 | 0.000 | 0.000 | 0.000 | 0.083 | 1.00 |
| shuffled pairings (derangement) | 0.090 | 0.269 | 0.287 | **0.279** | 0.809 | 0.49 |
| same-family demos (other episode) | 0.020 | 0.053 | 0.059 | 0.058 | 0.673 | 0.93 |
| other-family demos | 0.001 | 0.002 | 0.000 | 0.000 | 0.362 | 1.00 |

**Adaptation tests.** These use consistent counterfactual colour rules. π is a permutation of colours 1–9 with 0 fixed. Each kept query is verified: one injective colour map relates every demo and the expected answer; every expected-output colour is demonstrated; and the change is visible. 994 queries were kept for relabelling and 942 for the output-rule change; the rest were skipped because a colour was not demonstrated.

| condition | new rule (correct) @1 | @4 | @16 | old rule's answer @16 |
|---|---|---|---|---|
| cf_relabel: π on all demos and the query (expected π(target)) | 0.085 | 0.251 | **0.281** | 0.003 |
| *control: π on the query only, original demos* (diagnostic, not verifiable) | 0.074 | 0.226 | **0.232** (follows π) | 0.029 |
| cf_output: π on demo outputs only (expected π(target)) | 0.003 | 0.027 | **0.034** | **0.231** |

The trainsample (960 training-subset episodes) gives the same picture: original 0.295, shuffled 0.293, same-family 0.075, cf_relabel 0.281, cf_output 0.035 (old-rule answer 0.254).

**How to read these tests:**
- **Removed, other-family and same-family** show the model *needs* demonstrations, including episode-specific content (colours and parameters), not only family identity. Dependence alone does not show rule learning.
- **Shuffled = original** shows the model treats the demonstrations as an unordered collection. It does not use which output goes with which input.
- **cf_output** is the direct test of correct adaptation to a changed rule. The model mostly keeps the old rule. It follows the new rule only in families whose output colours are themselves the task parameters, `QBfDBScs` (0.29) and `daCbhyzc` (0.33).
- **cf_relabel** looks like adaptation, but the control shows 23.2 of its 28.1 points occur without the relabelled demos. The demos contribute at most about 5 points.

**Per family** (instval, exact @16 for original / shuffled / same-family / cf_relabel / cf_output new rule / cf_output old-rule answer):

| family | orig | shuf | same | relabel | out:new | out:old |
|---|---|---|---|---|---|---|
| 9NqP9sGU | 1.00 | 1.00 | 0.25 | 0.97 | 0.00 | 0.97 |
| QfFKb3t2 | 0.97 | 0.97 | 0.33 | 0.97 | 0.00 | 0.97 |
| gVmQ7zac | 0.97 | 1.00 | 0.20 | 0.97 | 0.00 | 0.94 |
| WXFqRz6U | 0.74 | 0.69 | 0.09 | 0.59 | 0.00 | 0.66 |
| cLpAqHMF | 0.70 | 0.68 | 0.15 | 0.70 | 0.00 | 0.78 |
| cenVXPA4 | 0.53 | 0.47 | 0.00 | 0.59 | 0.00 | 0.00 |
| BmszN4Ff | 0.50 | 0.55 | 0.28 | 0.55 | 0.00 | 0.54 |
| QBfDBScs | 0.30 | 0.31 | 0.00 | 0.36 | **0.29** | 0.04 |
| BmszN4Ff_1 | 0.28 | 0.23 | 0.17 | 0.17 | 0.00 | 0.30 |
| daCbhyzc | 0.20 | 0.28 | 0.00 | 0.33 | **0.33** | 0.00 |
| 46doKrgA | 0.15 | 0.17 | 0.00 | 0.10 | 0.00 | 0.00 |
| XzUjuEvz | 0.15 | 0.17 | 0.03 | 0.33 | 0.00 | 0.09 |
| 12 other families | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 |

## 3. Part B: oracle halting headroom (instval; `runs3/halting.json → partB`)

These bounds use per-loop correctness, which is privileged, so none of them is a deployable method.

| policy | mean loops | exact query | exact episode |
|---|---|---|---|
| fixed 1 / 2 / 4 / 8 / 16 | 1 / 2 / 4 / 8 / 16 | 0.087 / 0.185 / 0.260 / **0.283** / 0.279 | 0.097 / 0.179 / 0.237 / **0.260** / 0.252 |
| oracle: stop at the earliest correct loop (else at 1) = max achievable | 1.80 | **0.361** | **0.341** |
| oracle: stop at the earliest *stable* correct loop | 1.74 | 0.304 | 0.280 |
| oracle: minimum loops matching loop-16 accuracy | **1.29** | 0.279 | 0.258 |

- **Earliest correct loop:** 94 queries at loop 1, 116 at 2, 72 at 3 and 34 at 4, with a long tail to 16. **690 of 1,080 queries (64%) are never correct at any depth.**
- **Unstable answers:** 88 queries are correct at some loop but wrong at loop 16; that is the gap between 0.361 and 0.279.

## 4. Part C: learned adaptive halting (`runs3/halting.json → partC`, `runs3/latency.json`)

**Method:**
- **Model:** the backbone is frozen. The halting head is a 2-layer MLP (64 units) over causal per-loop features: loop index; size-head and cell confidence (max-prob, entropy, low-confidence fractions); change vs loops t−1 and t−2; stability run length; relative hidden-state change; and two 128-d latents (size-token and mean canvas hidden state). `tests/test_task3.py` checks that features at loop t are identical whether or not later loops run. The head never sees targets, generator identities or future states.
- **Objective:** expected utility, Σ_t π_t (correct_t − λ·t/16), with π_t the stop probability from the halting hazards. This rewards waiting for a later correct loop, so premature incorrect stops are penalised.
- **Fitting:** λ ∈ {0.05, 0.1, 0.2, 0.4}, fitted on cached features of the 6,000-episode training-subset fit set (6,781 queries).
- **Selection:** cross-fitted inside instval. Episodes are split into two folds by uid hash (468 / 492). Each fold's λ and threshold come from the other fold: fewest loops subject to episode exact ≥ fixed-16 − 1 point. The same procedure selects the confidence threshold and the stability run length. Random stopping uses a constant hazard set to match the learned policy's mean loops per fold, evaluated in exact expectation.
- **Inference:** real early exit. Halted queries are removed from the batch and later loops run on fewer sequences. For every policy, predictions are identical to the cached all-loop predictions (0 mismatches) and stop loops match the simulation.

**Results** (instval; selected λ = 0.4 in both folds, thresholds 0.02 and 0.84):

| policy | mean loops | exact query | exact episode | measured ms/query |
|---|---|---|---|---|
| fixed 1 | 1 | 0.087 | 0.097 | 0.47 |
| fixed 2 | 2 | 0.185 | 0.179 | 0.94 |
| fixed 4 | 4 | 0.260 | 0.237 | **1.62** |
| fixed 8 | 8 | 0.283 | 0.260 | 3.19 |
| fixed 16 | 16 | 0.279 | 0.252 | 6.35 |
| random, matched loops | 1.87 | 0.147 | 0.142 | 2.29 (one draw) |
| confidence stopping | 11.61 | 0.265 | 0.244 | 7.29 |
| stability stopping | 5.70 | 0.270 | 0.248 | 5.45 |
| **learned halting** | **1.87** | 0.259 | 0.243 | 2.65 |
| oracle (privileged) | 1.80 | 0.361 | 0.341 | 2.19 |

**Paired episode-bootstrap comparisons** (learned minus comparator; 5,000 resamples):

| comparison | Δ exact episode [95% CI] | Δ mean loops [95% CI] |
|---|---|---|
| vs fixed 16 | −0.009 [−0.030, +0.013] | −14.13 [−14.22, −14.03] |
| vs fixed 8 | −0.018 [−0.038, +0.002] | −6.13 [−6.22, −6.03] |
| vs fixed 4 | +0.005 [−0.010, +0.021] | −2.13 [−2.22, −2.03] |
| vs stability | −0.005 [−0.022, +0.011] | −3.83 [−4.05, −3.60] |
| vs confidence | −0.001 [−0.022, +0.020] | −9.73 [−10.18, −9.29] |
| vs random (matched) | **+0.100** [+0.083, +0.118] | 0.00 [−0.10, +0.10] |
| vs oracle | −0.098 [−0.118, −0.079] | +0.08 [−0.05, +0.19] |

**Pilot criteria:**

| criterion | result |
|---|---|
| Responds appropriately to changed demonstration rules | **No**: 3.4% follows the changed output rule, 23.1% keeps the old rule. Relabelling success is mostly query-driven. |
| Oracle accuracy–compute frontier established | **Yes**: figure 2, table §3 |
| Learned halting ≥ 20% fewer loops than fixed 16 with ≤ 1 point exact loss | **Met on point estimates**: −88% loops, −0.9 points (CI lower bound −3.0) |
| Compared with fixed 8; better than or a useful trade-off vs simpler methods | **Partly**: −6.1 loops vs fixed 8 at −1.8 points (CI [−3.8, +0.2]). Same accuracy as stability and confidence stopping with fewer loops; far above random. But in wall-clock latency it is worse than fixed 4 at equal accuracy. |

**How learned halting works.** It mainly stops immediately on queries it predicts will never be solved (64% of queries never are), and runs longer on likely-solvable ones. Its accuracy stays below fixed 8 and far below the oracle, because it does not recover the 88 queries that are correct only at intermediate loops.

Figures (`runs3/figures/`):
- `1_demo_sensitivity.png`: dependence and counterfactual response vs loops.
- `2_accuracy_compute_frontier.png`: fixed depth, policies and oracle frontier.
- `3_accuracy_vs_latency.png`: measured early-exit latency.
- `4_earliest_correct.png`: earliest-correct and earliest-stable-correct distributions.

## 5. Limitations

- **Scope:** all results are on internal base-partition subsets of familiar families, with one backbone and one seed. Halting thresholds come from folds of about 480 episodes, so the CIs are wide, and the fold-0 threshold (0.02) differs greatly from fold 1 (0.84).
- **Counterfactuals:** they cover colour permutations only. Spatial or structural rule changes were not tested, because their expected outputs cannot be verified without the generator. About 9–13% of queries were excluded by the identifiability filter, and the query-only probe has no verified expected answer.
- **Latency:** latency reflects this implementation (Python per-loop feature computation and batch compaction on MPS). A fused implementation might change the comparison with fixed 4.
- **Interpretation:** successful halting is a compute-allocation result, not evidence of computational abstraction or recursive improvement.

## 6. Does the evidence support proceeding to generator training?

**Only as a targeted test, not as a continuation that assumes the backbone adapts from demonstrations.**
- **What argues against assuming it:** the backbone conditions on demonstrations for family identity and parameters. It ignores input–output pairing and does not adapt to a changed output rule (3.4%). Earlier, Task 2B showed it fails unfamiliar families (0.3%).
- **What makes it a useful test:** that is exactly the gap a weight-update generator would have to close, and Part A provides clean, verified probes for it. These are cf_output, with a 3.4% "new rule" and 23.1% "old rule" baseline, and the same-family swap.
- **Recommendation:** if you proceed, the first preregistered target should be cf_output and dev-family accuracy, not familiar-family accuracy. The oracle headroom (+8 points from choosing intermediate predictions) and the halting results suggest a cheap verifier-like selection signal is also worth studying, but neither shows rule learning.
