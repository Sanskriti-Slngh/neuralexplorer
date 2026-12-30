# Task 7H-C report: support-dependent improvement headroom (primary diagnostic)

**Protocol:** TASK7HC_PLAN.md §2 and its amendment §4 (`dda3bc2` and the amendment commit), unchanged.
- **Arms:** E_R, E_SH, E_RM and E_DN (family-only episodes), plus C1mix (5-family mixture; equal-compute control). Each runs 250 steps × 4 episodes from C1's factors, with C1's objective, τ = 0.1, and AdamW 3e-4 with warm-up 10 and cosine to 10%.
- **Evaluation:** validation only; **no sealed data**; on AC power; one seed.
- **Not run:** the optional τ = 0.2 arms.

**Unchanged:** H1, all earlier results, and the thresholds (none was changed after results were seen).

## 1. Verdict (preregistered criteria)

**Meaningful family-specific headroom beyond C1 was not demonstrated under the tested conditions** (250 steps from C1, τ = 0.1, lr 3e-4, one seed).
- **What P1 required:** headroom ≥ 0.25 loops over the equal-compute control in at least 2 of 4 families.
- **What it got:** only SH reached it.
- **Specificity** (P2 restricted to P1 families) was therefore not demonstrated either.
- **What this does not show:** that C1 is near-optimal, or that specialisation is impossible.

**What was observed** (reported as observations; the threshold and decision rule are unchanged):

| family f | W: C1 | W: C1mix (control) | W: E_f (own family) | **C1mix − E_f** (95% CI) | E_f vs C1 | acc(8) E_f − C1mix | retention E_f − C1mix | P1 |
|---|---|---|---|---|---|---|---|---|
| R | 1.729 | 1.644 | 1.501 | **0.143** [0.113, 0.172] | 0.229 [0.198, 0.257] | −0.0005 | 0.000 [−0.006, 0.006] | ✗ (below 0.25) |
| SH | 2.688 | 2.657 | 2.332 | **0.325** [0.267, 0.386] | 0.356 [0.294, 0.421] | +0.002 | −0.004 [−0.014, 0.006] | **✓** |
| RM | 1.983 | 1.939 | 1.715 | **0.224** [0.162, 0.289] | 0.269 [0.216, 0.323] | +0.003 | −0.002 [−0.010, 0.004] | ✗ (just below 0.25) |
| DN | 1.473 | 1.422 | 1.364 | **0.058** [0.036, 0.081] | 0.108 [0.082, 0.137] | 0.000 | +0.002 [0.000, 0.006] | ✗ |

All four family-specific edits improve on the equal-compute control with CI lower bounds > 0, without loss of correctness or retention. The gains are **below the preregistered 0.25-loop threshold in three of the four families.**

**Cross-family matrix** (W on the 32 val_in episodes of the column family; lower is better):

| edit ↓ / family → | R | SH | RM | DN |
|---|---|---|---|---|
| C1 | 1.729 | 2.688 | 1.983 | 1.473 |
| C1mix | 1.644 | 2.657 | 1.939 | 1.422 |
| **E_R** | **1.501** | 2.595 | 1.953 | 1.354 |
| **E_SH** | 1.899 | **2.332** | 2.644 | 1.726 |
| **E_RM** | 1.897 | 2.900 | **1.715** | 1.502 |
| **E_DN** | 1.833 | 2.763 | 2.084 | **1.364** |

**Matched vs best mismatched specialist** (paired CI of W_mismatched − W_matched):
- R: +0.332 [0.280, 0.380]
- SH: +0.263 [0.220, 0.307]
- RM: +0.238 [0.170, 0.310]
- DN: −0.010 [−0.042, 0.022]; E_R is as good on DN

So matched beats every mismatched edit in **3 of 4 families**. Specialists are often **worse than C1 off their own family**: E_SH on RM scores 2.644 against C1's 1.983. This pattern is consistent with **family-specific structure in the optimal edits**, of a size mostly below the preregistered threshold.

**Deployment depth** (chosen on episodes 0–15, reported on 16–31) moved by at most one loop:
- SH: E_SH 5 vs C1mix 6;
- R, RM, DN: unchanged (4, 4, 3).

## 2. Training trajectories: plateau or insufficient optimisation?

**Own-family validation W** (selection half, episodes 0–7) at steps 0 / 50 / 100 / 150 / 200 / 250:

| arm | W trajectory | reading |
|---|---|---|
| E_R | 1.715 → 1.680 → 1.576 → 1.547 → 1.514 → 1.504 | flattening, still slightly decreasing |
| E_SH | 2.791 → 2.691 → 2.492 → 2.436 → 2.406 → **2.352** | **still decreasing** at step 250: optimisation is likely incomplete |
| E_RM | 1.982 → 1.834 → 1.766 → 1.744 → 1.676 → 1.703 | near a plateau; noisy |
| E_DN | 1.398 → 1.381 → 1.330 → 1.305 → 1.275 → 1.287 | near a plateau |
| C1mix (own-family W for R / SH / RM / DN) | R 1.715 → 1.641; SH 2.791 → 2.758; RM 1.982 → 1.916; DN 1.398 → 1.375 | small, non-monotone changes (for example R 1.58 at 50, 1.77 at 100) |

**Training objective** (mean per 50-step window):
- specialists: E_R 0.15 → 0.15; E_SH 0.19 → 0.16; E_RM 0.18 → 0.16; E_DN 0.11 → 0.10;
- C1mix: 0.16 → 0.16, flat.

**Readings:**
- **SH:** the 0.325-loop headroom is probably a lower bound, given its still-decreasing curve.
- **R, RM, DN:** near plateaus at this lr and τ.
- **Not done:** no training was extended (as instructed).

## 3. Edit structure

**Residuals relative to C1** (ΔW_e − ΔW_C1):
- **Size:** relative norms 0.11 (E_DN), 0.114 (E_R), 0.146 (E_RM), 0.160 (E_SH), and 0.082 (C1mix).
- **Overall direction:** every edit stays close to C1 in direction (cosine 0.987–0.997).
- **Pairwise cosines between the family residuals:** E_R|E_DN 0.64, E_R|E_RM 0.31, E_RM|E_DN 0.29, E_R|E_SH 0.26, E_SH|E_DN 0.16, **E_SH|E_RM −0.04**.

The families' improvements point in **different directions**, most clearly SH against RM. This is consistent with the P2 pattern.

**Generalisation (reported):**

| edit | val_out (DG) W | val_out acc(8) | val_hard (long SH) W | val_hard acc(8) |
|---|---|---|---|---|
| C1 | 2.034 | 0.977 | 5.576 | 0.948 |
| C1mix | 1.989 | 0.981 | 5.489 | 0.955 |
| E_R | **1.883** | 0.987 | 5.670 | 0.853 |
| E_SH | 2.298 | 0.955 | **4.540** | **0.986** |
| E_RM | 2.245 | 0.970 | 6.488 | **0.797** |
| E_DN | 2.059 | 0.994 | 6.238 | 0.866 |

- **E_SH** transfers its gain to longer serpentines.
- **E_RM, E_DN and E_R** lose substantial loop-8 accuracy on val_hard: a cost of specialisation off-family.

**Retention** (val_ret acc(8); three-sided subset in brackets):
- C1 0.994 (0.993); C1mix 0.994 (0.993); E_R 0.994 (0.993); E_SH 0.990 (0.993); E_RM 0.992 (0.993); E_DN 0.996 (1.000).
- All are within the 0.02 tolerance of C1mix.

## 4. H1's edit variation (from the plan, `runs7hc/h1_inspection.json`)

- **H1's edits show both effects:**
  - **directional collapse** across supports (pairwise cosine ≥ 0.998 per matrix; the projection cannot change direction);
  - **complete magnitude suppression** (raw edits 2.5–7.9 τ; the projection always binds).
- **Comparison with the specialists:** the specialists' residuals differ from each other by much more than H1's edits differ across supports. H1's edits deviate about 1% from their mean, while the specialists' residuals are 11–16% of C1's norm with pairwise cosines −0.04 to 0.64.
- **What follows:** under the tested conditions, H1 is not producing the kind of family-dependent variation that the specialists show can modestly improve its own family.

## 5. Compute

| ledger | cap | used |
|---|---|---|
| GPU `runs7hc/gpu_ledger.json` | 900 s (15 min) | **743.6 s**: E_R 131.6, E_SH 136.9, E_RM 136.6, E_DN 135.9, C1mix 139.7, core evaluation 43.2, val_out/val_hard 19.8 |
| CPU `runs7hc/cpu_ledger.json` | 300 s | 50.0 s (smoke) |
| CPU checks `runs7hc/cpu_ledger_checks.json` | 120 s | 15.1 s (H1 inspection) |

The core evaluation was reserved before training and ran in full; no component was skipped.

## 6. Limitations

- **Single seed;** CIs are over validation episodes; validation sets were also used in 7H-B.
- **Fixed training budget:** 250 steps from C1 at a fixed lr. SH had not plateaued.
- **One edit space (τ = 0.1):** C1 sits at that bound, so specialists could only re-orient within it, not grow. The τ = 0.2 diagnostic was not run.
- **Training-data reuse:** specialists reuse C1's training episodes (the family-f subset of the 7-PoC cache, about 1.25 passes).

## 7. Artefacts

| path | contents |
|---|---|
| `runs7hc/core_eval.json` | cross matrix with per-episode W and acc(8), T_dep, retention with per-instance correctness, residual analysis, criteria |
| `runs7hc/extra_eval.json` | val_out and val_hard |
| `runs7hc/train_*.json` | objective every 5 steps; own-family validation W every 50 steps plus step 0 |
| `runs7hc/ckpt/*.pt` | final projected edits and resumable training checkpoints |
| `runs7hc/h1_inspection.json` | the H1 inspection |
| ledgers, `runs7hc/power_log.jsonl`, `runs7hc/run_stdout.log` | compute, power and run logs |
| `scripts/task7hc.py`, `scripts/task7hc_inspect.py` | the code |
