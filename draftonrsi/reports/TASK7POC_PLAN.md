# Task 7-PoC plan: can the learned generator reduce reasoning computation through weight modifications?

**Revised direction (reviewer, after Task 7B):**
- **The claim:** a proof of concept that the learned generator can autonomously modify a reasoning network's weights to reduce subsequent inference computation.
- **The comparator:** it does **not** need to beat a model that has had extensive external efficiency training.
- **Preserved:** Task 7B (`3399aa5`), its preregistration, results, checkpoints and the unattainable-Gate-O verdict on base S1.
- **Task 8A:** stopped before any work was produced, so nothing from it needs preserving.

**Status:** plan only. Nothing has been trained. It needs review and authorisation before any run.

## 1. Setting (everything reused unless stated)

| item | choice |
|---|---|
| reasoning model | **S0** = `runs5dr/ckpt/flood_original_step5000.pt` (primary starting model; frozen; never fine-tuned here) |
| efficiency reference | **S1** = `runs7b/ckpt/S1.pt` (Task 7B). Used **only** as a reference for achievable efficiency; it is not a base and not a success criterion. |
| generator | the Task 7B integration (`srsi_meta/flood_adapt.py`, `srsi_meta/meta_train.py`): stabilised G1 (40,098 parameters), fresh initialisation, first order, rank-4 edits of the 8 block matrices, τ = 0.1, K = 4 (K = 8 diagnostic). GPU-verified (`runs7b/mps_check.json`: bitwise LoRA-Adam equivalence at initialisation on MPS; meta-step within 1.4e-6 of CPU). |
| objectives | unchanged from TASK7B_PREREG §3.1: multi-depth support loss; outer objective = loop-8 loss + 1 × mean loss over loops 1–8 + 1 × retention hinge + 0.1 × magnitude + 0.01 × smoothness |
| data | **no rebuild:** the existing Task 7B validation and sealed splits (`runs7b/data/`, manifests unchanged). Sealed test targets are unsealed once, only by the final-evaluation stage. |
| depth | T_max = 8 (primary); loops 9–16 diagnostic |
| architecture | unchanged; nothing new is introduced |

### 1.1 Three-sided grids in training coverage (the 7B retention fix)

In Task 7B, S1's retention loss was entirely on grids with a side of 3 (the size head never output side 3), because every training family uses sides of at least 4. The fix adds coverage **to the training streams only**:

- **A fifth meta-training family, B (the 5D-R base distribution):** sides 3–6, wall density U(0.15, 0.5), stratified over the five 5D-R difficulty bins. That is `srsi_env.flood_families.base_instance`, already implemented and already used for retention data.
  - **Episodes:** a B episode has 16 support and 32 query instances from that distribution, and makes up 1 in 5 meta-training episodes.
  - **Share of three-sided grids:** about 29% of base-distribution instances (149 of 512 in val_ret).
- **The retention hinge's set R** (16 base-distribution instances per episode, including three-sided grids) is unchanged.
- **Exclusion:** the training streams still exclude every prior, validation and sealed grid (`runs7b/data/train_exclusion_hashes.json`).
- **Evaluation is unchanged:**
  - val_in and test_in keep the four structural families;
  - retention is measured on val_ret and test_ret (sides 3–6), with a separate three-sided subset.

## 2. Methods and matched budgets

**Matched per-episode experience and feedback:** every task-local method receives the same episode's **16 labelled support instances**. It makes **K = 4** forward and backward passes of the **same multi-depth support loss**, edits the **same parameter space**, and is evaluated on the same fresh queries with the edit merged. The generator's extra inputs (gradient features, the support-loss and accuracy-by-loop summary, the pooled state) are all computed from those same passes; it gets no additional data or labels.

| id | method | per-episode budget | cross-episode experience |
|---|---|---|---|
| B0 | S0 frozen | none | none |
| B1 | conventional dense Adam / SGD on the 8 matrices (not rank-matched) | K = 4, same support | none |
| B2 | conventional LoRA-Adam / LoRA-SGD (the generator's exact rank-4 space, same A₀) | K = 4, same support | none |
| B3 | metasgd (learned per-slot step sizes only) | K = 4, same support | meta-trained like G1 |
| **G1** | the learned generator | K = 4, same support | meta-trained on E episodes |
| C1 | **constant rank-4 edit** trained on S0 with the generator's outer objective | none (one edit for every episode) | **the same E episodes and the same number of optimiser steps as G1** (total-experience matched) |
| C2 | C1 + conventional LoRA-Adam per episode | K = 4 | as C1 |
| R1 | S1 (reference only) | none | 4,800 full-parameter steps |

**Conventional learning rates:**
- **B1 and B2:** tuned on val_in for S0, with the 7B grids and their bounded extension.
- **lr₀** (G1's inner rate) = LoRA-Adam's selected rate.
- **Why tuning must be redone:** the 7B tuning was never run, and it targeted S1.

**Reading the comparisons:**
- **G1 vs B1 and B2:** does the learned update rule beat conventional optimisers under identical per-episode experience?
- **G1 vs C1 and C2:** is G1's benefit task-conditioned, or reproducible by one global edit trained on the same experience?

C1/C2, metasgd and S1 are **reported, not success criteria**: by the revised direction, the proof of concept does not require beating external training.

## 3. Metrics (definitions unchanged from TASK7B_PREREG §4.1)

- **Accuracy at depth t:** acc(t), t = 1..16, on fresh queries.
- **Wrong-loop area:** W = Σ_{t ≤ 8} (1 − acc(t)). It is a frontier summary, **not** executed loops or latency.
- **Matched-accuracy target:** **α₀ = pooled val_in acc_S0(8) − 0.01 = 0.895.** S0's loop-8 accuracy is 0.9053 on val_in (`runs7b/generic.json`); the target is the starting model's own accuracy at its deployed depth. It is fixed now and applied to every method. The S1-derived α₁ = 0.989 is reported as a secondary target.
- **Deployment depth:** T_dep(m) = min{T ≤ 8 : val acc_m(T) ≥ α₀}, chosen on validation only. A method that never reaches α₀ is reported as "fails to reach the target".
- **Realised compute:** test accuracy at T_dep; inference FLOPs at T_dep; **measured latency** of fixed-depth inference with the **edit merged** (CPU 1 thread batch 1; MPS batch 256), on the same hardware as S0 at T_dep(S0).
- **Retention:** loop-8 accuracy and W on test_ret, under each test_in episode's edit (averaged over episodes), including the three-sided subset.
- **Adaptation cost:** wall-clock time (MPS, CPU) and FLOPs per episode.
- **Amortisation:** N\* = adaptation cost / per-query saving, in FLOPs and in wall-clock time, against S0 and against LoRA-Adam.
- **Oracle diagnostics:** first-correct and sustained depth. These are not deployable.
- **Stability halting** (k = 1, 2): executed loops and accuracy.

## 4. Prospective success criteria (sealed test_in, 100 episodes × 64 fresh queries; base S0; K = 4)

Episode-level paired bootstrap 95% CIs. One meta-training seed: this is a proof of concept, and seed variance is unmeasured and stated.

| id | criterion |
|---|---|
| **PC1 depth reduction** | T_dep(G1) ≤ T_dep(S0) − 2 **and** test acc_G1(T_dep(G1)) ≥ α₀ − 0.01, **and** W_S0 − W_G1 ≥ 1.0 loop with CI lower bound > 0 |
| **PC2 correctness at the deployed maximum** | acc_G1(8) − acc_S0(8): CI lower bound ≥ −0.02 |
| **PC3 retention** | test_ret loop-8 accuracy under G1's edits ≥ S0's − 0.02 (CI lower bound), with the three-sided subset reported |
| **PC4 realised acceleration** | measured latency at T_dep(G1) with the merged edit < S0's latency at T_dep(S0), on both latency configurations |
| **PC5 beyond conventional adaptation** (matched per-episode experience) | the paired CI of W_conv − W_G1 has lower bound > 0, **and** T_dep(G1) ≤ T_dep(conv), where conv = the validation-selected best of B1/B2 |

**Claims and what they require:**
- **Proof of concept A** ("the learned generator autonomously modifies weights to reduce subsequent inference computation at matched accuracy"): PC1–PC4.
- **Proof of concept B** ("…better than conventional adaptation with the same experience and feedback"): additionally PC5.
- **Each is reported separately.** A without B would mean adaptation reduces computation, but the learned rule adds nothing over a conventional optimiser.

**Reported, not criteria:**
- test_out and test_hard;
- C1 and C2 (task conditioning vs a global edit);
- metasgd;
- **fraction of S1's achievable efficiency:** (W_S0 − W_G1) / (W_S0 − W_S1);
- the task-dependence diagnostics of 6C-T (shuffled-family support, cross-family matrix, constant-correction index);
- K = 8; amortisation; generator health.

**Scope:** the environment varies input distributions, not the rule. Success would show **depth reduction through learned weight modification on a fixed computation**. It would not show algorithm discovery, abstraction, or improvement of the learning mechanism itself.

## 5. Gates (enforced in code; no gate is relaxed after the fact)

**Prospective attainability rule (lesson from 7B):** before a gate stage runs, the code checks that the criterion is achievable from the base's *measured* headroom. If it is not, the stage stops with "unattainable", and that is reported rather than run.

| gate | criterion (unchanged from TASK7B_PREREG §4.2 except the base) | attainability (measured) |
|---|---|---|
| **G-MPS** | already passed (`runs7b/mps_check.json`) | – |
| **Gate O: fixed-episode overfit check, on S0** | G1 meta-trained for 200 steps at meta-lr 1e-2 on the 4 fixed episodes. Pass: W on their outer query sets falls by ≥ 1.0 loop vs S0; acc(8) no lower than −0.01; R1/R2 health (TASK6CT_PREREG §3). | S0's W on these episodes = **4.36** (`runs7b/generic.json`), so the threshold is attainable. S1 reaches 0.55 there, showing ≥ 3.8 loops are achievable by weight changes. |
| **Pilot health** | meta-lr ∈ {1e-3, 3e-3, 1e-2}, the first 150 steps of the 1,000-step schedule; selection on val_in W among healthy candidates. If none is healthy, it is reported prominently and the main run does not proceed. | – |
| **Correctness stop** | if a stage's W gain comes with a val_in loop-8 accuracy loss > 0.02, or a val_ret loss > 0.02, against S0: stop for review | – |

## 6. Stages and compute (MPS; AC power required; costs from `runs7b/profile.json`)

**Two phases:**
- **Phase 1** produces the gates and pilot.
- **Phase 2** (main meta-training and the final sealed evaluation) runs **only** if Gate O and pilot health pass.

**Proposed default: stop for review after Phase 1.** Alternatively, the reviewer can authorise automatic continuation when both gates pass.

| phase | stage | content | estimate |
|---|---|---|---|
| 0 | `cache` (CPU) | meta-training stream with family B: 1,000 meta-steps × 4 episodes (16 support / 32 query / 16 retention); the pilot uses its first 150 steps | about 120 CPU-s |
| 1 | `tune` | B1/B2 on S0, K = 4, 4 val_in episodes per family (+ K = 8 at the selected rate) | 3 GPU-min |
| 1 | `overfit` | Gate O on S0 | 5 GPU-min |
| 1 | `pilot` | 3 meta-lr × 150 steps + val_in scoring | 11 GPU-min |
| | **Phase 1 total** | | **about 19 GPU-min, 2 CPU-min** |
| 2 | `train_g1` | 1,000 meta-steps at the selected meta-lr (1.35 s per step) | 23 GPU-min |
| 2 | `train_metasgd` | 1,000 steps (its adaptation costs about half of G1's) | 13 GPU-min |
| 2 | `train_constant` (C1) | the same 4,000 episodes, 1,000 steps × 4 episodes per step, the same objective | 5 GPU-min |
| 2 | `select` | T_dep of every method on val_in (128 episodes, with adaptation) | 4 GPU-min |
| 2 | `final_eval` | sealed test_in/out/hard/ret, all methods (S0, S1, B1/B2 × 2, metasgd, G1, C1, C2), diagnostics, latency with merged edits | 8 GPU-min |
| | **Phase 2 total** | | **about 53 GPU-min** |
| | **Overall** | | **about 72 GPU-min + 2 CPU-min** |

**Requested caps:** a new ledger `runs7poc/gpu_ledger.json`, capped at **80 GPU-min** (Phase 1 ≤ 25); CPU ≤ 5 min (`runs7poc/cpu_ledger.json`).
- **Checks** (smoke, MPS re-verification if code changes) go to a separate checks ledger and are reported.
- **Uncharged development compute** is recorded, as in 7B.
- **Every stage** checks AC power and refuses to start if its estimate exceeds the remaining budget.

**Amortisation estimate (for interpretation):**
- **Adaptation:** about 88 GFLOPs per episode (K = 4 on 16 support instances); G1 adds about 3% in FLOPs and is 2.0× LoRA-Adam in MPS wall-clock time.
- **Saving:** 63 MFLOPs per loop per query.
- **Break-even:** with ΔT = 2 loops against S0, after about 700 queries per episode in FLOPs.

## 7. Implementation (small; no new architecture)

- **`scripts/task7poc.py`:** imports the Task 7B stage machinery, with OUT = `runs7poc`, base = S0, the α₀ definition, the five-family generator stream, the stages above, and the C1 constant-edit trainer (an extension of `train_edit` that uses the generator's outer objective and stream).
- **`srsi_env/flood_families.py`:** add `base_episode(idx, n_S, n_Q, excl)`, built on the existing `base_instance`. Existing functions and data are unchanged.
- **Tests, added to `tests/test_task7b.py` or a new `tests/test_task7poc.py`:**
  - family B episodes contain three-sided grids at about the base-distribution rate, and exclude sealed/validation hashes;
  - the C1 trainer reuses the identical episode stream and step count as G1;
  - the attainability check refuses an unattainable threshold;
  - α₀ is computed from S0 only;
  - final evaluation unseals exactly once and logs it;
  - an end-to-end smoke test on CPU.
- **Code reused unchanged:** the 7B generator integration, losses, metrics and data store. The full existing suite must still pass.

## 8. Known limitations

- **One meta-training seed;** CIs are over episodes. A second G1 seed (+23 GPU-min) is optional if the reviewer extends the budget.
- **Depth reduction vs S0 is the easier claim.** S1 shows that ordinary training achieves about 3.85 loops of W reduction. A G1 success therefore shows that *the generator can produce depth-reducing edits from support experience*, not that it is the best way to do so. C1, C2 and S1 are reported so this stays visible.
- **The function is fixed** (input-distribution variation only), so success is not evidence of abstraction.
- **The edits act on all loops alike** (shared blocks), and the readout is frozen.
- **Sealed sets** are the 7B ones, built before family B existed. They have no B-family test episodes; retention (test_ret) covers the base distribution, including three-sided grids.

## 9. Decisions requested

1. **Approve the plan,** including PC1–PC5 and the split into proof of concept A and B.
2. **Budget:** 80 GPU-min and 5 CPU-min. Stop after Phase 1 (default), or continue automatically when the gates pass?
3. **Family B:** 1 in 5 meta-training episodes (proposed), as the retention-coverage fix.
4. **Optional:** a second G1 seed.

## Preregistration addendum (reviewer approval of `3056a5e`; frozen before any training)

**Approved decisions:**
- S0 is the primary base and S1 a reference only.
- PC1–PC5, with proof of concept A = PC1–PC4 and B = A + PC5.
- Budgets: GPU 80 min (cap 4,800 s on `runs7poc/gpu_ledger.json`), with Phase 1 (tune, overfit, pilot) ≤ 25 min; CPU 5 min (`runs7poc/cpu_ledger.json`, cap 300 s).
- Family B makes up 20% of meta-training episodes.
- One meta-training seed.
- Phase 2 **continues automatically** when every Phase 1 gate passes.

**Implementation details, fixed now** (`scripts/task7poc.py`, `srsi_env/flood_families.base_episode`):

1. **Meta-training stream.**
   - **Indexing:** episode index idx = (step − 1) · 4 + j, with family = (R, SH, RM, DN, B)[idx mod 5] and stream index 300,000 + idx div 5.
   - **Episode contents:** 16 support, 32 query and 16 retention instances (5D-R base distribution).
   - **Family B episodes:** `base_episode` (sides 3–6; 39% of instances are three-sided).
   - **Data:** pre-generated (`runs7poc/cache/`). The research-only family label is stripped before an episode reaches any method.
2. **Pilot and main run.** The pilot runs the first 150 steps of the 1,000-step schedule. The main G1 run **continues the selected candidate's pilot checkpoint**: the same schedule, stream and optimiser state.
3. **metasgd** uses G1's selected meta-learning rate. It is reported only, and is skipped (and reported as skipped) if running it would leave less than the select + final estimates in the budget.
4. **C1 (constant rank-4 edit).**
   - **Experience:** the identical 1,000 × 4 episodes in the same order. For each episode, the generator's outer objective, i.e. the **same query and retention experience** (reasoning + compute surrogate + retention hinge + magnitude, with the constant edit in place of the adapted edit), **plus** the multi-depth loss on the episode's support (G1 sees support labels through its inner updates).
   - **Optimisation:** AdamW, lr 1e-3, 50-step warm-up, cosine to 5%, clip 1.0, τ-projection.
   - **C2** = S0 with C1 merged, followed by LoRA-Adam at S0's tuned LoRA-Adam rate.
5. **Selection (`select`, validation only).**
   - **Scope:** every method's T_dep for α₀ on val_in (all 128 episodes); the best conventional method among B1/B2 by val_in W; val_ret loop-8 accuracy under the edits of the first 32 val_in episodes.
   - **Correctness stop:** G1's val_in loop-8 accuracy or val_ret loop-8 accuracy more than 0.02 below S0's.
   - **Freezing:** everything is written to **`runs7poc/selection.json`**, including checkpoint sha256 values. That file's sha256 is logged with the single unseal. `final` refuses to run without it, and no selection is revisited after unsealing.
6. **Final evaluation (`final`).** The sealed test targets are unsealed **once** (the 4 sealed splits, logged).
   - **Splits:** every frozen method on test_in, test_out and test_hard, loops 1–16, with the edit merged. Retention: every test_in episode's edit applied to test_ret, loops 1–8, also split into three-sided and side ≥ 4.
   - **Accuracy trade-off (approval item 1):** the PC1 threshold is unchanged. **Test accuracy of G1 at T_dep(G1) against S0's test accuracy at T_dep(S0)** is reported with an episode-paired 95% CI, as is the loop-8 accuracy difference.
   - **Support dependence (item 3):**
     - G1 vs C1 (paired W);
     - **shuffled-family support:** the support of the episode at the same position in the next training-family block (test_in is ordered R, SH, RM, DN, 25 each), for G1 and LoRA-Adam;
     - **cross-family matrix:** edits from family f's support applied to family g's queries, 10 episodes per family, for G1 and LoRA-Adam.
   - **Costs, kept separate (item 4):**
     - **inference acceleration:** measured fixed-depth latency with merged edits at each method's frozen T_dep (MPS batch 256; CPU 1 thread batch 1), and inference FLOPs;
     - **adaptation cost:** wall-clock time and FLOPs per episode;
     - **total learning + inference cost** for fixed workloads, and amortisation. These are reported in separate tables.
7. **Stop conditions** (enforced in `run_all`):
   - Gate O unattainable or failed;
   - no healthy pilot candidate;
   - main G1 run not healthy (R1/R2) or non-finite;
   - C1 non-finite;
   - the validation correctness stop;
   - any stage whose profiled estimate exceeds the remaining budget (or the Phase 1 sub-budget);
   - no AC power.

   The success criteria are not modified after results are seen.

**Verification:**
- **Tests:** `tests/test_task7poc.py`, 5 tests:
  - family B coverage and exclusion;
  - the 20% family share, with the label hidden, and the cache equal to on-the-fly generation;
  - C1 receiving exactly the same query and retention sets as G1;
  - attainability, and α₀ derived from S0 only;
  - `final` refusing without a frozen selection.
- **Smoke:** the end-to-end smoke test (`runs7poc/smoke/`) asserts exactly one granted unseal per sealed split.
- **Full suite:** 169 passed.
- **Development compute:** recorded in `runs7poc/uncharged_dev_compute.json` (216.5 CPU-s).
