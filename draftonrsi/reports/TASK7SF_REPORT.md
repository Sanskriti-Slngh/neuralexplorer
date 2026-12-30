# Task 7S full run: speculative generator–verifier with trainable per-hypothesis decoders

Branch `design/speculative-gv`. Approved hard caps: 32 GPU-min (1,920 s) and 5 CPU-min (300 s). **Used: GPU 1,733.4 s (28.9 min), CPU 26.0 s** (`runs7sf/gpu_ledger.json`, `runs7sf/cpu_ledger.json`). All GPU stages ran on AC power (`runs7sf/power_log.jsonl`).

Scope:
- H1 was frozen and is bit-identical after training (`train.json`: `H1_unchanged: true`).
- Flood fill only. No other environment, no extended training, no recursive modification, no sealed or test data.
- Validation outcomes trained nothing.

## 1. Summary

1. **On their original definitions, G1–G4 all pass** (§4). The verifier is the most useful part of the system:
   - Within-episode Spearman over c1–c7 (no-update excluded) is 0.68 [0.60, 0.74] (median 0.75).
   - Top-2 verification (3 checks) **beats exhaustive checking of all 8** by 0.055 W [0.023, 0.088]. It also beats random-2 (+0.092), Taylor-2 (+0.119) and one-instance-2 (+0.086); all CIs are above 0.
2. **The learned hypotheses help over H1, depend on the support, and did not collapse.**
   - Each hypothesis is better than H1: mean W 2.14–2.31 against 2.33.
   - The oracle best-of-8 improves on H1 by 0.293 [0.264, 0.323].
   - Three hypotheses each win 28–31% of validation episodes. Pairwise edit cosine is 0.97, against ≥ 0.998 for H1 across supports in 7H-C.
   - Giving a hypothesis another family's support worsens it by 0.03–0.08 W (every CI > 0). H1 changes by −0.007 [−0.016, 0.001].
3. **C1 alone beats everything.** C1 is a fixed edit with no support pass and no adaptation compute.
   - C1's W is 1.963, against 2.099 for verifier-2, 2.154 for exhaustive and 2.034 for the *oracle* best of the 8 candidates.
   - Verifier-2 minus C1 is −0.136 [−0.177, −0.096] W.
   - C1 was not in the candidate set, and G1–G4 do not compare with it. Passing G1–G4 therefore does **not** show a deployment advantage over the simplest learned edit.
4. **No depth or compute advantage over H1 or C1.** Deployment depth T_dep (chosen on the selection half, reported on the held-out half) is **5 for every edit policy**: H1, C1, every selection policy and the oracle. No-update needs 8.
   - Against H1 or C1, no policy saves depth, so **no break-even exists**.
   - Against no-update, verifier-2 breaks even per episode at about 475 queries. It amortises its one-time training (about 1.1 PFLOP) after about 11,000 episodes at 1,000 queries each, and never at 64 queries per episode (§5).
5. **Verifier beyond a slot prior** (controls defined after the main analysis, so post hoc). The verifier sees which hypothesis slot each candidate is in, so part of its value could be a learned prior. It still beats three slot-only alternatives:
   - a slot-prior top-2 policy: +0.043 W [0.018, 0.071];
   - always using the best hypothesis on training outcomes (h5, no checks): +0.046 [0.017, 0.075];
   - the same verifier retrained without slot identity: +0.049 [0.021, 0.080].
   So it uses per-episode information, but most of its gain over H1 (0.228) is also available from a slot prior (0.185).

## 2. What was run

**Architecture** (`srsi_meta/speculative.py: HypDecoders`):
- c0 = no-update; c1 = H1 (frozen); c2–c7 = six hypotheses.
- Each hypothesis has its **own decoder**: a copy of H1's pre-heads, heads, s_A, s_B and A-biases, initialised from H1. That is 1.59 M parameters per decoder.
- Each also has a **lightweight conditioning path** on features the existing support pass already produces; no extra support pass:
  - **inputs:** the symlog support context, plus for each matrix a fixed random 8×8 sketch of G_l/‖G_l‖ and log‖G_l‖, giving an 816-dimensional vector;
  - **FiLM on H1's latents:** a per-hypothesis MLP (816→128→2,048) shifts and scales Z;
  - **gradient path:** a learned per-matrix step η along ∂L/∂B = G_l A^T, initialised at 0.
- Total trainable: 11.75 M parameters. With the FiLM output zeroed and η = 0, every hypothesis equals H1 exactly (tested).

**Correctness tests** (charged, 6.4 CPU-s; `runs7sf/tests.json`): 13 pass. The 9 from 7S-B, plus:
- identity to H1 at zero conditioning;
- H1 parameters unchanged after an optimiser step, and receiving no gradient;
- support-dependence of the gradient path;
- hypothesis subsetting and distinct initialisation.

**Reprofile and plan** (`runs7sf/profile.json`, `plan.json`):
- A GPU smoke of 4 real WTA steps on a throwaway copy gave finite losses.
- Measured: WTA step 2.27 s; outcome episode 0.371 s; evaluation episodes 0.41 s (selection half) and 0.75 s (held-out half, with the shuffled support).
- **Evaluation (157 s with a 1.3× factor) and the outcome minimum (97 s) were reserved before training**, with a 120 s margin. The remainder fitted the full 500 steps.

**Training** (`runs7sf/train.json`):
- **Objective:** relaxed WTA (ε = 0.05, 1% winner dropout) on the unchanged 7-PoC outer objective, over 4 of the 6 hypotheses per episode.
- **Setup:** meta-batch 4, 500 steps, AdamW lr 1e-3 (cosine schedule, 25-step warm-up, floor 0.1). Data: the 7-PoC generator-training cache (index 300,000+, 20% family B). The adaptation support was the first 12 instances.
- **Run:** 1,186.7 s, completed, no non-finite steps.
- **Training wins per hypothesis:** 362, 285, 300, 186, 467, 400.
- **Monitor (4 fixed training-stream probes):** hypothesis objectives 0.076–0.116 against H1's 0.0865 (lower is better). Pairwise edit cosine fell from 1.0 to 0.97 by step 150 and then stayed flat.
- **No geometric diversity term was used.**

**Evaluation** (`runs7sf/eval.json`, 100.9 s):
- **Episodes:** all 128 val_in episodes.
  - Selection half (episodes 0–15 per family): used only to choose T_dep.
  - Held-out half (16–31): every reported number.
- **Measured per episode:** every candidate and C1, on the 4 check instances, the 16-instance training-distribution retention probe, and the 64 fresh queries.
- **Shuffled support:** each held-out episode received the support of the held-out episode 16 positions later, which is always a different family.
- **val_ret** (512 instances): every candidate and C1, on 16 held-out episodes (4 per family).

**Verifier** (`runs7sf/verifier_train.json`, `outcomes.json`):
- **Outcomes:** 1,000 fresh training-stream episodes (index 400,000+; families R/SH/RM/DN). 75% used the final generator and 25% the step-250 checkpoint (replay).
- **Labels:** fresh-query I and dA (32 queries), and dR (a separate 32-instance base-distribution set).
- **Loss:** Gaussian NLL + within-episode ranking + 0.5 × cross-entropy on the best candidate, as in the design.
- **Features:** the 7S-B features plus a one-hot **slot identity**. The slot identity was not in the design; it is disclosed here, and §1.5 controls for it.
- **Early stopping:** on 200 held-out training episodes, best at iteration 350.

## 3. Results (held-out half, 64 episodes, 64 fresh queries each; episode bootstrap, one seed, so seed variance is unmeasured)

| policy | full checks | total gain over no-update [CI] | incremental gain over H1 [CI] | W | Δacc8 vs no-update | T_dep (sel → hold acc) | regret vs oracle |
|---|---|---|---|---|---|---|---|
| no-update | 0 | 0 | −2.236 | 4.563 | 0 | 8 (0.905) | 2.529 |
| H1 alone | 0 | 2.236 [2.178, 2.292] | 0 | 2.327 | +0.087 | 5 (0.940) | 0.293 |
| **C1 alone** | 0 (no support pass) | **2.600 [2.549, 2.650]** | **+0.364 [0.334, 0.394]** | **1.963** | +0.091 | 5 (0.965) | −0.072 |
| exhaustive | 8 | 2.409 [2.349, 2.465] | +0.173 [0.138, 0.208] | 2.154 | +0.085 | 5 (0.952) | 0.120 |
| random-2 | 3 | 2.372 [2.312, 2.430] | +0.136 [0.097, 0.175] | 2.191 | +0.086 | 5 (0.948) | 0.157 |
| Taylor-2 | 3 | 2.345 [2.284, 2.402] | +0.109 [0.071, 0.148] | 2.218 | +0.085 | 5 (0.946) | 0.184 |
| one-instance-2 | 3 (+8 one-instance) | 2.378 [2.323, 2.433] | +0.142 [0.108, 0.178] | 2.185 | +0.086 | 5 (0.948) | 0.150 |
| **verifier-2** | 3 | **2.464 [2.412, 2.515]** | **+0.228 [0.194, 0.261]** | 2.099 | +0.084 | 5 (0.954) | 0.065 |
| verifier-only | 0 | 2.329 [2.157, 2.470] | +0.093 [−0.071, 0.223] | 2.234 | +0.082 | 5 (0.936) | 0.200 |
| *oracle best-of-8 (upper bound, not a policy)* | n/a | 2.529 [2.480, 2.576] | +0.293 [0.264, 0.323] | 2.034 | +0.088 | 5 (0.960) | 0 |

**Fallback:** the fallback rate (no candidate accepted) is 0 for every checked policy, and 6.3% for verifier-only (its uncertainty bound).

**Picks** (64 episodes):

| policy | picks |
|---|---|
| verifier-2 | h5 30, h1 21, h6 11, h3 1, h4 1 |
| exhaustive | spread over all candidates, H1 9 |
| Taylor-2 | H1 26, h3 20 |
| oracle | h5 20, h1 18, h6 18, others 8 |

**Paired W reductions** (row minus column; positive = row better):

| comparison | Δ W [95% CI] |
|---|---|
| verifier-2 − random-2 | +0.092 [0.054, 0.131] |
| verifier-2 − Taylor-2 | +0.119 [0.077, 0.159] |
| verifier-2 − one-instance-2 | +0.086 [0.053, 0.119] |
| verifier-2 − exhaustive | +0.055 [0.023, 0.088] |
| verifier-2 − H1 | +0.228 [0.194, 0.261] |
| **verifier-2 − C1** | **−0.136 [−0.177, −0.096]** |
| exhaustive − C1 | −0.192 [−0.234, −0.150] |
| H1 − C1 | −0.364 [−0.394, −0.334] |
| Taylor-2 − random-2 | −0.027 [−0.073, 0.019] |

**Why exhaustive loses to verifier-2:** exhaustive picks the best of 8 on a 4-instance check, which is noisy, so it over-selects lucky candidates (a winner's curse). The verifier's prior, learned from fresh-query outcomes, ranks better than the check does: Spearman 0.68 against 0.37 for the check alone.

**Ranking metrics** (held-out half, no-update excluded unless stated):

| score | Spearman c1–c7: median; mean [CI] | Spearman incl. no-update (original G2) | pairwise order acc. (|ΔI| ≥ 0.25; 354 pairs) | AUC beats H1 | top-1 = oracle |
|---|---|---|---|---|---|
| verifier | 0.75; 0.68 [0.60, 0.74] | 0.83 | 0.93 | 0.72 | 0.64 |
| Taylor | −0.25; −0.17 [−0.28, −0.06] | 0.17 | 0.46 | 0.42 | 0.09 |
| one-instance | 0.30; 0.25 [0.15, 0.34] | 0.54 | 0.33 | 0.53 | 0.22 |
| 4-instance check (actual) | 0.46; 0.37 [0.27, 0.46] | 0.64 | 0.64 | 0.60 | 0.36 |

Taylor ranking is anti-correlated with the outcome among the learned candidates. All of them sit at the trust-region boundary, so the first-order term no longer predicts the finite-step effect. In 7S-B, with the 7H-C specialists, it was positively correlated.

**Retention (val_ret, 16 episodes):** every policy is above no-update.
- Verifier-2: +0.020 acc8 (CI lo +0.017).
- C1: +0.025.
- Per-candidate acc8 ranges from 0.989 (h2/h3/h5) to 0.995 (h4); no-update is 0.969.

## 4. G1–G4, original definitions and verdicts

| id | original criterion | measured | verdict |
|---|---|---|---|
| G1 | oracle best-of-N gain over H1 ≥ 0.15 W with CI > 0, **and** ≥ 3 learned hypotheses each win ≥ 5% of validation episodes | 0.293 [0.264, 0.323]; oracle win shares h1 0.28, h2 0.03, h3 0.05, h4 0.03, h5 0.31, h6 0.28, so 3 hypotheses at ≥ 5% (h3 at 0.047 is just under) | **pass** |
| G2 | median within-episode Spearman ≥ 0.5 (all 8 candidates); verifier-2 regret ≤ 0.5 × random-2 regret | 0.83; regret ratio 0.065 / 0.157 = 0.41 | **pass** |
| G3 | verifier-2 (3 checks) realises ≥ 80% of exhaustive's (8 checks) fresh-query gain, and beats random-2 at equal checks (CI > 0) | 102% of the gain over no-update (132% of the incremental gain over H1); +0.092 [0.054, 0.131] | **pass** |
| G4 | accepted edits no worse than no-update: acc8 CI lo ≥ −0.01, retention CI lo ≥ −0.02; report fallback | acc8 lo +0.069; retention lo +0.017; fallback 0 | **pass** |

**Caveats on these verdicts:**
- They are one-seed, validation-only results.
- G1's win-share condition rests on h1, h5 and h6 (0.28–0.31 each); h3, at 0.047, falls just short.
- The criteria contain no comparison with C1, which beats every policy (§1.3).

## 5. Cost, deployment depth and break-even (`analysis.json: cost_and_break_even`)

Per-episode adaptation (FLOPs counted on CPU with `torch.utils.flop_counter`; latency is the MPS median). F_loop = 0.063 GFLOP per query per loop.

| policy | GFLOPs per episode | latency (s) | T_dep | break-even vs no-update (queries/episode) | vs H1 | vs C1 |
|---|---|---|---|---|---|---|
| C1 alone | 0 | 0 | 5 | 0 | no depth saving | n/a |
| H1 alone | 59.3 | 0.084 | 5 | 314 | n/a | none (same T_dep, +59 GFLOPs) |
| verifier-only | 59.4 | 0.114 | 5 | 315 | none | none |
| random-2, Taylor-2, verifier-2 | 89.7 | 0.173–0.181 | 5 | 475 | none (+30 GFLOPs) | none (+90 GFLOPs) |
| one-instance-2 | 93.7 | 0.245 | 5 | 496 | none | none |
| exhaustive | 140.1 | 0.285 | 5 | 742 | none (+81 GFLOPs) | none (+140 GFLOPs) |

**Lifetime cost:**
- **One-time training:** about 1.10 × 10⁶ GFLOPs (500 WTA steps and 1,000 outcome episodes), which took 1,587 GPU-s. Verifier training on CPU is negligible.
- **Excluded:** the earlier training costs of H1 (7H-B) and C1 (7-PoC), which every edit policy here relies on.
- **Amortisation against no-update:** verifier-2 recovers its one-time training after about 11,000 episodes at 1,000 queries per episode. It never does at 64 queries per episode, because the per-episode adaptation cost exceeds the depth saving.
- **Against H1 or C1:** T_dep is identical, so no break-even exists. The gain over them appears only in wrong-loop area and accuracy, and not in the integer deployment depth at α₀ = 0.8953.

## 6. Shuffled-support diagnostic (held-out half)

Each held-out episode's candidates are rebuilt from another family's support and scored on the original queries.

| candidate | W(shuffled) − W(true) [CI] | edit cosine, true vs shuffled |
|---|---|---|
| H1 | −0.007 [−0.016, 0.001] | 0.9998 |
| h1 | +0.058 [0.037, 0.081] | 0.9988 |
| h2 | +0.053 [0.023, 0.086] | 0.9983 |
| h3 | +0.077 [0.049, 0.107] | 0.9971 |
| h4 | +0.030 [0.008, 0.053] | 0.9975 |
| h5 | +0.082 [0.046, 0.120] | 0.9977 |
| h6 | +0.031 [0.010, 0.051] | 0.9979 |
| exhaustive with shuffled candidates | +0.052 [0.014, 0.094] | n/a |
| best learned hypothesis (oracle), shuffled | +0.039 [0.022, 0.056] | n/a |

**Reading:**
- The learned candidates do use support information, unlike H1. The effect is small: about 0.03–0.08 W, from edits that change by only 0.1–0.3% in direction.
- The conditioning path removes part of H1's support-independence, but not enough to approach C1.

## 7. Candidate collapse

- **Directional:** not collapsed. Mean pairwise cosine 0.970 (min 0.957), cosine to H1 0.969; every edit binds the trust region (norm = τ).
- **Functional:** not collapsed. No dead hypotheses (all ≥ 2% oracle wins).
  - Per-episode spread of W across hypotheses: 0.14.
  - Mean held-out W per hypothesis: h5 2.145, h1 2.187, h6 2.196, h2 2.213, h3 2.278, h4 2.311 (H1 2.327).
- **Concentration:** wins concentrate in h1, h5 and h6. h2–h4 win 3–5% each.

## 8. Incidents, deviations and uncharged compute

**Incidents (all charged):**
- The first `profile` attempt failed after 22.3 GPU-s: the support-pass timing was inside a `no_grad` block, which is the same error as in 7S-B. It was fixed and re-run.
- The first `analyze` run failed after 0.1 CPU-s: `target_depth` expects a dict keyed by loop. Fixed.

**Deviations from the design or the approval:**
- **Slot identity:** the verifier receives a one-hot slot identity. This was not in the design; it is disclosed here and controlled for (§1.5).
- **Post-hoc controls:** `runs7sf/controls.json` (slot prior, best single hypothesis, verifier without slot identity) was defined after seeing the main analysis.
- **Learning rate:** lr 1e-3 was chosen without a pilot.
- **Retention evaluation:** retention used 16 of the 64 held-out episodes.
- **One seed** throughout.

**Uncharged:** one development pytest run of the new tests (about 5 CPU-s) and short JSON summaries (a few CPU-s). The mid-training checkpoint (`runs7sf/ckpt/hyp_mid.pt`, 45 MB) is kept locally and not committed.

## 9. Interpretation (for review)

- **Architectural progression.** The speculative mechanism works as an architecture:
  - trainable decoders produce useful, support-dependent, non-collapsed candidates;
  - the learned verifier selects among them better than exhaustive checking, at 3 of 8 checks, and better than Taylor, one-instance and random selection;
  - acceptance never degraded correctness or retention against no-update.
- **Practical value.** Under the tested conditions it is **not demonstrated**: a constant edit (C1) is better than every policy and the oracle, at zero adaptation cost, with the same deployment depth.
- **What a next step would need.** A candidate set that includes, or is initialised from, C1 rather than only H1. Any such proposal is for your decision.

## 10. Files

- `srsi_meta/speculative.py`: HypDecoders, candidate_set_dec
- `scripts/task7sf.py`: stages tests, profile, train, eval, outcomes, verifier, analyze, controls
- `tests/test_task7sf.py`
- `runs7sf/`: profile.json, plan.json, train.json, eval.json, outcomes.json, verifier.pt, verifier_train.json, analysis.json, controls.json, tests.json, ledgers, power log, ckpt/hyp_final.pt
