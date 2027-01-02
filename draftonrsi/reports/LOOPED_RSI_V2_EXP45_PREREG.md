# Experiments 4 / 5 / 5b: structured demonstration memory. Preregistration (2027-01-01, before any training or evaluation)

**Approved by the user:**
- experiments 4, 5 and 5b (with the parameter-matched control);
- an RTX 4090 rental under a **hard $1.30 total cap**, including setup and automatic shutdown;
- **4,200 additional Mac-seconds** on AC power for implementation checks, fresh data and evaluation (ledger anchor `exp45_mac_budget`);
- fresh draws of the three unfamiliar **metatrain** families as a secondary evaluation.
- **Untouched:** `lifetime` and all sealed test sets. No persistent updates, no verifier, no further architecture experiments.
- **Preserved:** the 5-pass checkpoint (`runs_lrsi/v2/v1/last.pt`, `base_v2_c.pt`) is read only, and every earlier negative result stands.
- **Frozen before evaluation:** all checkpoints, selection rules, hypotheses and comparisons (`runs_lrsi/v2/exp45/frozen_plan.json`, with checkpoint sha256s rechecked at evaluation).

## Hypotheses
- **H4:** a structured memory of the demonstrations (per-pair, per-cell encoder tokens), read by cross-attention from the query grid, improves accuracy over the single-vector encoding at matched compute. This shows especially as a higher **generation ceiling** (oracle) and on the **previously missing families**.
- **H4-use:** if H4's arm gains, the gain depends on the *content* of the demonstrations in memory. Shuffling the memory's input–output pairing, or giving it another task's demonstrations (with the task prefix unchanged), should hurt.
- **H5b:** the added parameters and compute alone (5b, memory of the query only) do not reproduce H4's effect.

## Arms
All arms fine-tune from the 5-pass state with weights, EMA, optimiser, sampler and RNG restored (identical data order at the start), batch 256, bf16, and the V1 hyperparameters.

| arm | change | added parameters |
|---|---|---|
| **4** | `MemoryRead` (pair-index embedding + multi-head cross-attention, zero-initialised output) reads the context pairs' encoder tokens; added to the grid injection, computed once per example and reused across loops | the same in 4 and 5b |
| **5** | none (the current architecture continued) | 0 |
| **5b** | the same `MemoryRead`, reading a memory built the same way from the pair (query, query): same parameters and cost, no demonstration content | the same as 4 |

- New parameters have their own AdamW, with the same hyperparameters. The loaded optimiser state for the existing parameters is unchanged.

## Matched compute
- **Training:** equal measured GPU wall time per arm: **ARM_S = 2,400 s each.** Passes, steps and examples are reported.
- **Equal exposure:** arm 5 also exports a snapshot the first time its examples drawn reach arm 4's final count (**A5eq**).
- **Inference:** measured on the Mac (32 `selector_train` tasks, no labels) at 8, 24 and 35 views.
  - A5's matched view count is the smallest N with time_A5(N) ≥ time_A4(24), capped at 35; likewise for 8 views.
  - These counts are fixed in the frozen plan before any target is read.

## Data (fresh, from the ARC-Mini v3 generator, read-only, with the recorded exclusions)
- **`base_fresh2`:** 23 familiar-rule families × 60 = 1,380, keys ("base_fresh2", i). **Single-use.** De-duplicated against `base`, `base_val`, `base_fresh` and `selector_train`.
- **`metatrain_fresh`:** 3 unfamiliar families (dilate_k, cond_global, odd_one_out; never in our training) × 100 = 300, keys ("metatrain_fresh", i). De-duplicated against `metatrain` and all of the above. This is an **unfamiliar-rule** secondary.
- Generation runs the determinism check first (regenerating `base_val` episodes).

## Evaluation (Mac; q-weighted vote at loop 2; views `augmentations(N, seed_of("v2-eval-views", uid))`)
- **Candidates:**
  - A4 at 24 views, with controls at 8 views (shuffled-output memory and mismatched-task memory, prefix unchanged);
  - A5 at 35 views (so any matched count up to 35 is available);
  - A5b at 24;
  - A5eq at 24;
  - metatrain_fresh: A4 at 24, A5 at 35, A5b at 24.
- **Reported for every arm and set:**
  - **single-view accuracy** (view 0, loop 2);
  - **q-weighted-vote accuracy;**
  - the **oracle** (some view correct);
  - the **selection gap** (oracle − vote);
  - **per family.**

## The primary comparison (fixed now)
- **A4 at 24 views against A5 at the matched view count, q-weighted vote, `base_fresh2`, exact accuracy.** Exact two-sided McNemar.
- **Success:** **≥ +2.0 points, p < 0.05**, and no family below −3 net.

## Secondary comparisons (Holm–Bonferroni over these 9, family-wise α = 0.05)
1. A4 at 24 against A5b at 24 (demonstration content against added capacity).
2. Oracle, A4 at 24 against A5 matched (generation ceiling).
3. Single view, A4 against A5.
4. The **previously missing families** (below 0.20 in experiment 1: cond_recolor, repeat_k, geom, select_crop, seq2, panel_mirror), A4 at 24 against A5 matched.
5. **Unfamiliar rules** (`metatrain_fresh`), A4 at 24 against A5 matched.
6. **Equal exposure,** A4 at 24 against A5eq at 24.
7. **Memory use:** A4 at 8 normal against shuffled-output memory.
8. **Memory use:** A4 at 8 normal against mismatched-task memory.
9. A5b against A5 matched (the effect of the added capacity alone).

- **Also reported:** per-family gains and regressions, and the passes reached by each arm.
- **H4-use reading:** supported if secondaries 7 and 8 both show A4 normal better (Holm p < 0.05).

## Order, costs and stops
- **Mac:** the tests, then the gate cross-validation (separate 600 s cap), then the fresh data.
- **GPU session,** stopped automatically at the end or at 2.85 h of instance time (about $1.27):
  - instance tests;
  - arm 4, then arm 5 (with the A5eq snapshot), then arm 5b, at 2,400 s each.
- **Mac after the session:** timing, then the dry run (30 training tasks), then candidates, then freeze, then the single evaluation.
- Every stage is ledger-guarded; no stage exceeds its cap; each is resumable.
