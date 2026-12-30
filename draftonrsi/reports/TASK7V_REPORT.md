# Task 7V diagnostics: shrinkage replay, continuous vs exact scoring, valid sequential acceptance

**Branch and budget:** `design/stat-verifier` (from `design/task8-persistent`). Approved caps: 5 GPU-min and 5 CPU-min. **Used: GPU 86.1 s, CPU 8.1 s** (`runs7v/gpu_ledger.json`, `runs7v/cpu_ledger.json`); GPU ran on AC power (`runs7v/power_log.jsonl`).

**Scope:**
- Inference only. Nothing was trained.
- τ unchanged (0.1). No flood-fill optimisation. No sealed or test data.
- All analyses were pre-specified in the `scripts/task7v.py` docstring before running, except the `decompose` stage, which is labelled **post hoc**.

**Data roles:**
- Historical / calibration: the 7SF outcomes rows (training stream 400,000+) and 7S-B train rows; new calibration episodes at stream index 470,000+.
- Reporting: the val_in held-out half (64 episodes).

Nothing on validation tuned anything.

## 1. Offline empirical-Bayes shrinkage (existing 7S results; `runs7v/shrinkage_7SF.json`, `shrinkage_7SB.json`)

**Model:** normal–normal, per hypothesis slot. The noise variance of a 4-instance check comes from a replicate identity on check data only.

**Variants:**
- **EB_hist:** hyperparameters from historical **check** data only (no fresh labels).
- **EB_online:** from earlier validation episodes' checks only.
- **EB_label:** prior from historical **fresh-query** outcomes (uses labels; a reference).

The acceptance rule is unchanged; only the ranking changes.

### 7S full-run candidates (64 held-out episodes; W on 64 fresh queries; incremental gain over H1)

| policy | checks | W | incremental gain over H1 [CI] | apparent gain (score used to select) | realised gain over no-update |
|---|---|---|---|---|---|
| exhaustive, raw check | 8 | 2.154 | 0.173 [0.138, 0.208] | **2.680** | 2.409 |
| EB_hist exhaustive | 8 | 2.125 | 0.202 [0.168, 0.237] | **2.434** | 2.438 |
| EB_online exhaustive | 8 | 2.152 | 0.175 [0.142, 0.208] | 2.396 | 2.411 |
| EB_label exhaustive | 8 | 2.117 | 0.209 [0.174, 0.244] | 2.457 | 2.446 |
| EB_hist prior top-2 | 3 | 2.141 | 0.186 [0.149, 0.222] | 2.399 | 2.422 |
| slot prior top-2 (raw) | 3 | 2.142 | 0.185 [0.148, 0.221] | 2.531 | 2.421 |
| learned verifier top-2 (7SF) | 3 | 2.099 | 0.228 [0.194, 0.261] | n/a | 2.464 |
| random-2 / Taylor-2 | 3 | 2.191 / 2.218 | 0.136 / 0.109 | n/a | n/a |
| H1 alone / **C1 alone** | 0 | 2.327 / **1.963** | 0 / **0.364** | n/a | n/a |
| oracle best of 8 (upper bound) | n/a | 2.034 | 0.293 | n/a | n/a |

**Paired W reductions:**

| comparison | Δ W [95% CI] |
|---|---|
| EB_hist − raw exhaustive | +0.030 [−0.009, 0.069] |
| EB_label − raw exhaustive | +0.037 [0.011, 0.064] |
| EB_online − raw exhaustive | +0.002 [−0.035, 0.039] |
| EB_hist − learned verifier | −0.026 [−0.064, 0.011] |
| EB_hist − C1 | −0.162 [−0.199, −0.126] |

**7S-B (7H-C specialist candidates), same pattern:**
- Raw exhaustive: apparent 2.945 against realised 2.675.
- EB_hist: apparent 2.747 against realised 2.721.
- Paired reductions against raw: EB_hist +0.046 [−0.012, 0.107]; EB_label +0.049 [0.004, 0.096]; EB_online +0.004 [−0.046, 0.054].

**Reading:**
1. **Shrinkage removes the winner's curse in the *estimate*.** Raw exhaustive overstates the selected candidate's gain by 0.27 W in both candidate sets; EB_hist and EB_label overstate it by about 0.00–0.03.
2. **The *selection* improvement is small.** With check-only hyperparameters it is not significant. With historical labels it is significant but small (+0.04–0.05). Online shrinkage over 64 episodes gives nothing.
3. **The fitted shrinkage weights are small:** τ²/(τ²+σ²) = 0.02–0.30. A 4-instance check is so noisy that the posterior is mostly the slot's historical mean, so EB ≈ slot prior.
4. **Neither shrinkage nor any selection rule approaches C1.**

## 2. Inference-only measurement: exact-match vs continuous vs label-free scores (`runs7v/scores_*.npz`, `analysis.json`)

**Edits:** 14 per episode: no-update, H1, h1–h6 (7SF), C1, C1mix, E_R, E_SH, E_RM, E_DN.

**Instances per episode:**
- POOL (36): the 4 support check instances + queries 1–32;
- REF (32): queries 33–64, the held-out reference;
- RET (32): base-distribution retention instances.

The REF means reproduce 7SF (e.g. H1 2.333 against 2.327; C1 1.952 against 1.963).

**Scores:**
- **W:** wrong-loop area (the decision metric).
- **CW:** cell-level area.
- **LW:** loss area.
- **UW:** label-free confidence area.
- **SW:** label-free stability area.

### 2.1 Reliability: correlation of an n-instance POOL paired difference with the REF W difference

| score | A (vs H1): n = 1 / 4 / 16 / 36 | B (vs C1): n = 1 / 4 / 16 / 36 |
|---|---|---|
| W, exact | 0.12 / 0.28 / 0.45 / **0.58** | 0.23 / 0.43 / 0.65 / **0.75** |
| CW, cell | 0.16 / 0.25 / 0.37 / 0.43 | 0.24 / 0.40 / 0.57 / 0.64 |
| LW, loss | 0.11 / 0.12 / 0.21 / 0.28 | 0.22 / 0.27 / 0.48 / 0.56 |
| UW, label-free confidence | **0.30 / 0.37** / 0.40 / 0.40 | **0.42 / 0.52** / 0.55 / 0.55 |
| SW, label-free stability | 0.05 / 0.11 / 0.22 / 0.30 | 0.13 / 0.23 / 0.38 / 0.47 |

REF's own split-half reliability (16 against 16 queries) is 0.29 for A and 0.60 for B. The differences among set A candidates are tiny relative to instance noise.

### 2.2 Fixed-n selection (pick the best on n POOL instances; realised REF W gain over the incumbent)

| | n = 4 | n = 8 | n = 16 | n = 36 | oracle |
|---|---|---|---|---|---|
| A vs H1: W | 0.174 | 0.182 | 0.208 | 0.260 | 0.321 |
| A vs H1: LW | **0.211** | **0.234** | **0.250** | 0.256 | |
| A vs H1: CW | 0.189 | 0.212 | 0.231 | 0.251 | |
| A vs H1: UW (label-free) | 0.188 | 0.208 | 0.202 | 0.219 | |
| B vs C1: W | 0.060 | 0.125 | 0.146 | 0.185 | 0.236 |
| B vs C1: LW | **0.135** | **0.158** | **0.175** | 0.198 | |
| B vs C1: UW (label-free) | 0.033 | 0.031 | 0.030 | 0.032 | |

**LW − W, paired (post hoc `decompose`):**

| set | n = 4 | n = 8 | n = 16 |
|---|---|---|---|
| A vs H1 | +0.037 [−0.002, 0.077] | +0.052 [0.009, 0.096] | +0.042 [0.009, 0.077] |
| B vs C1 | +0.075 [0.021, 0.134] | +0.033 [−0.008, 0.073] | +0.030 [0.001, 0.061] |

CW − W includes 0 at every n.

**Reading:**
- **Continuous loss is a better *selection / elimination* score at small n** (4 of 6 comparisons with CI > 0), although it correlates *less* with REF W overall. The two differ because selection depends on ordering at the top, and correlation on all pairs.
- **The exact metric is the most reliable *estimate* at n ≥ 4.**
- **Label-free confidence correlates best at n ≤ 4 but plateaus**, which indicates bias. It **fails as a selector when harmful candidates exist** (B vs C1: 0.03 against W's 0.06–0.19). So label-free scores must never decide acceptance; at most they are a PPI-style control variate validated on labels.

### 2.3 Valid sequential acceptance on the actual per-instance data

- **Betting test validity** (simulated at the null boundary, α = 0.05, n = 36): type-I error 0.006–0.025 for Bernoulli, three-point and Beta distributions. It is valid and conservative.
- **Acceptance procedure:** an IUT of three components, each tested by the betting test with Bonferroni over candidates:
  - W gain > δ = 0;
  - acc8 non-inferiority (margin 0.02);
  - retention non-inferiority on RET (margin 0.02).

  Looks at 4, 8, 16 and 36 instances, with successive elimination.

| incumbent | rule | acceptance rate | instances used | realised REF gain | erroneous accepts (against noisy REF) |
|---|---|---|---|---|---|
| no-update (A) | betting (**safe**) | **0** | 36 | 0 | 0 |
| no-update (A) | paired t + Bonferroni (**semi-safe**) | 0.27 | 29.3 | 0.64 | 0 |
| H1 (A) | betting | 0 | 36 | 0 | 0 |
| H1 (A) | paired t | 0.17 | 34.8 | 0.05 | 0 |
| C1 (A) | both | 0 | 36 | 0 | 0 |
| C1 (B) | betting | 0 | 36 | 0 | 0 |
| C1 (B) | paired t | 0.09 | 34.6 | 0.03 | 0 |

**Which component blocks (post hoc `decompose`):** pass rate of each component with the betting test, and the approximate n needed, from the empirically optimal betting growth rate.

| incumbent | W gain: pass / n needed | acc8 non-inferiority (0.02): pass / n needed | retention non-inferiority (0.02): pass / n needed |
|---|---|---|---|
| no-update | **0.99 / ≈ 20** | 0.04 / ≈ 71 | 0.00 / ≈ 119 |
| H1 | 0.00 / ≈ 620 (32% of pairs have no positive effect) | 0.00 / ≈ 239 | 0.00 / ≈ 239 |
| C1 | 0.00 / no positive effect in 56% | 0.00 / ≈ 239 | 0.00 / ≈ 239 |

**The 239 is a hard limit, not a weak test:**
- When every observed paired difference is exactly 0, excluding "mean ≤ −ε" at level α/K needs about log(K/α)/ε observations. With ε = 0.02 and K = 6, that is ≈ 239 (the rule-of-three argument; any valid test has this order).
- **Certifying non-inferiority on a 0/1 metric at a 2% margin cannot be done per task with tens of instances.**

**Reading:**
- **Large effects are certifiable rigorously with about 20 instances**, e.g. the efficiency gain of any edit over no-update.
- **Small effects need hundreds of paired instances.** Examples: about 0.15 W over H1; correctness and retention non-inferiority at 2%.
- These amounts exist only when evidence is **pooled across experiences** (persistent commits), not per task.
- The semi-safe t rule accepts more, with no observed errors against REF, but its guarantee is only asymptotic.

## 3. What the diagnostics establish (under the tested conditions)

1. **Winner's curse:** confirmed and quantified (0.27 W overstatement). EB shrinkage corrects the estimate but barely improves selection.
2. **Continuous labelled loss** improves small-n *selection* (+0.03–0.08 W) but not estimation. Exact match stays the decision metric.
3. **Label-free scores** are unsafe as selectors when harmful candidates exist.
4. **Rigorous acceptance** is feasible per task only for large effects. For small effects and tight non-inferiority margins, the data, not compute, are binding (hundreds of instances). This sets the tier structure of the design (`TASK7V_DESIGN.md`).
5. **Sample size:** one seed, 64 held-out episodes, flood fill only.
6. **C1** remains better than every selection rule here; nothing changed that verdict.

**Files:**
- `scripts/task7v.py` (stages shrinkage, measure, analyze, decompose);
- `runs7v/` (shrinkage_*.json, scores_*.npz, measure_meta.json, analysis.json, decompose.json, ledgers, power log, stdout logs).
