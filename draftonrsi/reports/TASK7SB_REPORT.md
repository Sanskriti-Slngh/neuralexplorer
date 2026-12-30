# Task 7S-B: speculative generator–verifier, implementation, preliminary diagnostics and profiling

Branch `design/speculative-gv`. Preliminary budget (my choice, within the instruction "small preliminary compute budget"): GPU ≤ 300 s, CPU ≤ 300 s, AC power. **Used: GPU 225.8 s, CPU 197.6 s** (ledgers `runs7s/gpu_ledger.json`, `runs7s/cpu_ledger.json`; every GPU stage ran on AC, `runs7s/power_log.jsonl`). The proposed 35-minute run was **not** launched.

Preserved unchanged: H1 (`runs7hb/ckpt_slim/e2e_H1.pt`, loaded frozen), S0, the flood-fill environment, all earlier results and code. No other reasoning environment, no recursive self-modification, no ARC data, no sealed data, no test splits.

## 1. Summary

1. **Latent offsets do not automatically become distinct weight edits (Diagnostic A).**
   - **Random offsets.** Random latent offsets through H1's frozen pre-heads and heads leave the dense edit collinear with H1. Pairwise cosine is ≥ 0.997 for offsets up to 1× the latent RMS, and still 0.93 at 3×.
   - **Distinct directions at full magnitude exist.** Six jointly optimised offsets reach mean pairwise cosine 0.34 at 0.96 τ. They need offsets of 1.4–1.8 × ‖Z‖, and every such edit performs worse than H1: W 3.33–4.16 against 2.33.
   - **Specialist-quality edits were not reached.** The best regression toward any 7H-C specialist through the frozen heads has relative error 0.78 and W ≈ 2.91; the specialists themselves have W 1.85–2.15. The fit is identical across targets, so the family-specific part is lost.
   - **The limit is in the heads.** Free rank-4 LoRA reaches the same targets with cosine 0.9995.
   - **Function-targeted fit was inconclusive.** A constant offset trained directly on the flood objective did not improve on H1 in 85 steps (W 2.340 against 2.320).
   - **Conclusion:** functional diversity through H1's frozen heads was **not demonstrated under the tested conditions**. §3 gives the evidence; it does not show such diversity is impossible.
2. **Verifier functionality (Diagnostic B).** The candidate set was the 7H-C specialist edits; verifier labels came only from fresh training-stream episodes.
   - **It ranks candidates at the level of Taylor ranking:** Spearman over c1–c7 is 0.49 [0.44, 0.54], Taylor 0.50.
   - **It separates good from harmful specialists better than Taylor:** AUC for beating H1 is 0.67 (Taylor 0.59); AUC for beating C1 is 0.69 (Taylor 0.66).
   - **It rarely identifies the episode's matched specialist:** ranked first 0.34 of episodes, against 0.56 for Taylor and 0.25 for chance. It mostly falls back on the on-average-best generic edits (C1, C1mix).
   - **No harmful candidate relative to no-update existed:** every candidate improves on no-update in every validation episode. The planned beneficial-vs-harmful AUC is therefore undefined; the replacement metrics above were defined after seeing that (§4.3).
3. **Selection (fresh validation queries, 64 held-out episodes).**
   - Gain over H1 alone: exhaustive (8 checks) +0.438; Taylor-2 +0.425; verifier-2 +0.404; one-instance-2 +0.382; random-2 +0.333; verifier-only (0 checks) +0.342.
   - The oracle best-of-8 upper bound is +0.602.
   - Verifier-2 is not distinguishable from Taylor-2 (−0.021 [−0.048, 0.005]) or exhaustive (−0.035 [−0.082, 0.014]).
   - Its advantage over random-2 is not established: +0.071 [−0.010, 0.182].
4. **Cost (§5).**
   - **Where the work goes:** total adaptation compute is dominated by the shared support pass and the trunk (59.3 GFLOPs). One full check costs 10.1 GFLOPs, of which the 16-instance retention probe is 8.1.
   - **Exhaustive:** 140.1 GFLOPs and 0.28 s.
   - **Verifier-2 / Taylor-2 / random-2:** about 89.6 GFLOPs and 0.17–0.18 s.
   - **Verifier-only:** 59.4 GFLOPs and 0.11 s.
   - **H1 alone:** 59.3 GFLOPs and 0.084 s.
5. **Measured full-run budget (§6):** about 27.8 GPU-min (excluding verifier training on CPU, checkpointing and monitoring). My recommendation is a cap of 32 GPU-min plus 5 CPU-min, which needs your approval. Given point 1, I recommend a decoder change before that run (§7).

## 2. Conventions (implemented in `srsi_meta/speculative.py`; tested)

- **Candidates.** N = 8 in total: c0 = no-update (ΔW = 0), c1 = H1's own edit, c2–c7 = six hypotheses. In Diagnostic B those six are the fixed 7H-C edits C1, C1mix, E_R, E_SH, E_RM, E_DN.
- **Check counts.** Exhaustive evaluation = **8 checks** (c0 included). Top-m = m + 1 checks (c0 + m). The c0 check is counted once per episode.
- **Improvement.** I(c) = W_no-update − W_c: wrong-loop area over loops 1–8, larger is better, I(c0) = 0. The verifier predicts I, dA = acc8(c) − acc8(c0) and dR = retention acc8(c) − retention acc8(c0), each with a log-variance.
- **Acceptance (actual measurements only)** of a selected k ≠ c0:
  - **(a) efficiency:** W_check(c0) − W_check(k) ≥ δ = 0.25. The check set is the episode's last 4 support instances (support positions 12–15), loops 1–8. These instances never enter the trunk pass, which uses support positions 0–11.
  - **(b) correctness:** the number of check instances exactly correct at loop 8 under k is ≥ that under c0.
  - **(c) retention:** on a 16-instance retention probe drawn from the base (5D-R) distribution of the training stream, the exact-correct count at loop 8 under k is ≥ c0's − 1. The probe is never validation data.
  - **Choice:** among the checked candidates that pass (a)–(c), the largest measured check-set improvement is accepted; if none passes, c0.
- **Oracle and policy are kept apart.** The oracle (best candidate by fresh-query outcome) is reported only as an upper bound and is never a policy. Every policy result below is the fresh-query outcome of the candidate the policy actually selected.

**Data roles (separate):**

| role | data |
|---|---|
| generator training (future WTA run) | 7-PoC stream, index 300,000+ (the cache); used here only by the 85-step offset fit and the WTA step profile |
| verifier training (labels) | fresh training stream, `train_episode(f, 400,000 + i)`, 40 episodes per family = 160. Labels: fresh-query I and dA (32 queries), dR (a separate 32-instance base-distribution retention-label set). Early stopping on 32 held-out **training-stream** episodes. |
| acceptance | each episode's 4 check instances + its 16-instance training-distribution retention probe (different random stream from the retention labels) |
| reporting | val_in held-out half (episodes 16–31 of each family, 64 episodes, 64 queries each), val_ret. Validation outcomes are never verifier labels. |

**Tests** (`tests/test_task7s.py`, 9 pass):
- h1_trunk + h1_decode reproduces H1.forward bit-exactly (float64);
- the candidate set has 8 members with c0 = None and c1 = H1, zero offsets reproduce H1, and 7 external edits are rejected;
- gradients reach only the offset parameters (H1 is not part of the trainable module);
- the Taylor term matches a central finite difference;
- feature dimension 35, with the no-update flag;
- the verifier is permutation-equivariant over candidates;
- the acceptance rule (efficiency, correctness, retention) on a synthetic case;
- policy check counts (exhaustive 8, top-2 3, one-instance 8 + 3);
- data-role separation.

## 3. Diagnostic A: do latent offsets give distinct dense edits through H1's frozen heads?

Setup: Z = H1 trunk latents [8 matrices × 4 latents × 128] from one training-stream support (H1 is support-independent, 7H-B/C). Latent RMS is 230. Edits are compared as the concatenation of the eight matrices' ΔW_l / ‖W_l‖ after projection to τ = 0.1 (`runs7s/inspect.json`). Functional results are on the validation hold queries, 1,024 per family (`runs7s/functional.json`, `runs7s/offset_fit.json`).

| probe | geometry | mean W (R, SH, RM, DN) |
|---|---|---|
| no-update | none | 4.563 |
| H1 (same Z) | none | 2.320 |
| C1 / specialists E_R … E_DN (targets) | pairwise cos ≥ 0.976; cos to H1 ≈ 0.49 | 1.848–2.152 |
| random offsets, scale 0.03 / 0.3 / 1 / 3 × RMS | pairwise cos 1.000 / 0.9998 / 0.998 / 0.93 | not evaluated |
| offset maximising cosine to each target (500 Adam steps, lr 0.05 × RMS) | cos 0.735–0.741 (from 0.49); **norm collapses to 0.017 τ** | 4.50 (≈ no-update) |
| free pre-head unit vectors through the frozen heads (upper bound of the heads) | cos 0.738–0.747 | not evaluated |
| free rank-4 LoRA (control) | cos 0.9992–0.9999 | not evaluated |
| offset regressing the dense target (direction and magnitude) | rel err 0.78 (H1: 1.01), cos 0.62–0.63, norm 0.57 τ | 2.90–2.93, identical across targets |
| family residuals (reached − reached_C1 vs target − C1) | matched cos 0.33–0.46 > cross −0.01–0.25 | n/a |
| 6 offsets maximising diversity, no magnitude control | pairwise cos −0.18; most norms 0.02–0.26 τ | 4.19–4.59 |
| 6 offsets maximising diversity with norm ≥ 0.9 τ | **pairwise cos 0.34 (max 0.51)**, norm 0.96 τ, cos to H1 0.51–0.64, offsets 1.4–1.8 × ‖Z‖ | **3.33–4.16** |
| constant offset trained on the flood objective (85 steps, 40 s, 7-PoC stream) | offset 0.15 × ‖Z‖ | 2.340 (H1 2.320) |

**Reading:**
- **The heads are the bottleneck.** The frozen heads cap the reachable direction toward any specialist at cosine ≈ 0.74. Free LoRA reaches 0.9995, so the cap comes from H1's frozen pre-heads and heads, not from the rank-4 edit space.
- **Edit magnitude depends on direction.** The heads produce a large B only in some directions. Since the projection never scales an edit up, the cosine-optimal edits are about 1.7% of τ and functionally inert.
- **Geometric diversity is not functional diversity.** Distinct directions at full magnitude are reachable, but the ones found are functionally worse than H1. The regression fits keep part of each family's residual geometrically (matched > cross), yet lose it functionally: W is identical across targets.
- **Weak evidence on the function-targeted fit.** The fit is short (85 steps), and its objective stayed flat and noisy. This is weak evidence that H1's own edit is a local optimum within the frozen-head family.
- **Scope of the conclusion.** All of this is under the tested optimisers and step counts. It establishes that *latent variation through H1's frozen heads did not translate into useful weight variation here*. It does not establish that candidate diversity is impossible.

## 4. Diagnostic B: can the verifier tell beneficial from harmful modifications?

Setup:
- **Candidates:** {no-update, H1, C1, C1mix, E_R, E_SH, E_RM, E_DN}. On validation, the matched specialist is the oracle best in 75% of episodes, so useful family-specific choice exists.
- **Verifier:** trained on the 160 fresh training-stream episodes only (128 train / 32 early-stop, best at iteration 150). Loss is Gaussian NLL on (I, dA, dR) plus within-episode pairwise ranking on I.
- **Verifier inputs:** pooled trunk latents, the support context, and per-candidate Taylor, geometry and weight-statistics features (35-dim). No query targets, family labels or validation outcomes enter.

### 4.1 Selection policies (validation hold, 64 episodes; fresh queries; episode bootstrap, one seed)

| policy | full checks | one-inst. checks | realised I [95% CI] | gain over H1 | regret vs oracle | Δacc8 vs no-update (CI lo) | fallback rate |
|---|---|---|---|---|---|---|---|
| no-update | 0 | 0 | 0 | −2.236 | 2.838 | 0 | 1.00 |
| H1 alone | 0 | 0 | 2.236 [2.178, 2.292] | 0 | 0.602 | +0.087 (0.072) | 0 |
| exhaustive | 8 | 0 | 2.675 [2.595, 2.748] | +0.438 | 0.164 | +0.090 (0.075) | 0 |
| random-2 | 3 | 0 | 2.569 [2.452, 2.663] | +0.333 | 0.269 | +0.088 (0.073) | 0.016 |
| Taylor-2 | 3 | 0 | 2.661 [2.596, 2.722] | +0.425 | 0.177 | +0.092 (0.077) | 0 |
| one-instance-2 | 3 | 8 | 2.618 [2.541, 2.692] | +0.382 | 0.221 | +0.091 (0.076) | 0 |
| **verifier-2 (LCB)** | 3 | 0 | 2.640 [2.585, 2.693] | +0.404 | 0.198 | +0.092 (0.076) | 0 |
| verifier-only | 0 | 0 | 2.578 [2.467, 2.664] | +0.342 | 0.261 | +0.089 (0.073) | 0.016 |
| *oracle best-of-8 (upper bound, not a policy)* | n/a | n/a | 2.838 [2.791, 2.884] | +0.602 | 0 | +0.093 | n/a |

**Paired differences (realised I):**
- verifier-2 − random-2: +0.071 [−0.010, 0.182]
- verifier-2 − Taylor-2: −0.021 [−0.048, 0.005]
- verifier-2 − one-instance-2: +0.022 [−0.030, 0.076]
- verifier-2 − exhaustive: −0.035 [−0.082, 0.014]
- exhaustive − H1: +0.438 [0.380, 0.495]

**What each policy picked** (counts over 64 episodes):
- Verifier-2: C1 44, C1mix 16, E_RM 4; no other specialist.
- Exhaustive and Taylor-2 spread their picks across the specialists.
- Oracle: E_R 25, E_SH 15, E_RM 14, E_DN 7, C1mix 3.

### 4.2 Retention (val_ret, 512 instances, edits from one support)

acc8:
- no-update 0.969
- H1 0.992
- C1, C1mix, E_R 0.994
- E_RM 0.992
- E_SH 0.990
- E_DN 0.996

Three-sided grids: every edit scores ≥ 0.993, against 1.000 for no-update. That is at most one fewer of 149 correct. Every candidate is above no-update on overall retention, so no policy can lose retention against no-update here.

### 4.3 Discrimination

The planned "beneficial vs harmful relative to no-update" AUC is **undefined**. Every one of the 7 edits improves on no-update in all 64 validation episodes, and in all 160 training episodes. The rows below were **added after observing this** and are labelled as such in `runs7s/eval.json` (`discrimination_post_hoc`).

| score | Spearman over c1–c7, median (mean [CI]) | AUC: beats H1 (base rate 0.93) | AUC: beats C1 (base rate 0.51) | matched specialist ranked first (chance 0.25) | pairwise order acc. (|ΔI| ≥ 0.25, c0 excluded; 648 pairs) |
|---|---|---|---|---|---|
| verifier μ | 0.46 (0.49 [0.44, 0.54]) | 0.67 | 0.69 | 0.34 | 0.83 |
| Taylor −Σ⟨G, ΔW⟩ | 0.50 (0.50 [0.44, 0.56]) | 0.59 | 0.66 | **0.56** | 0.83 |
| one-instance gain | 0.36 (0.34 [0.25, 0.43]) | 0.63 | 0.54 | 0.39 | 0.41 |
| 4-instance check (actual measurement) | 0.61 (0.53 [0.46, 0.60]) | 0.72 | 0.69 | 0.48 | 0.72 |

**Reading:**
- **What it does well.** The verifier does distinguish beneficial from harmful modifications above chance when "harmful" means worse than the default edits. Mismatched specialists, such as E_SH on RM (W 2.63 against C1's 2.02), are the clear harmful cases. On beats-H1 and beats-C1 it is as good as or better than Taylor and one-instance.
- **What it does not do.** It does not use the support to identify the family: matched-first 0.34. Instead it learned the on-average ordering, generic edits over specialists. Taylor, which reads the support gradient directly, identifies the matched specialist far more often (0.56).
- **Inflated ρ.** The planned median Spearman including c0 (0.64) is inflated, because every score trivially ranks no-update last. The c1–c7 figure (0.46) is the informative one.

### 4.4 G1–G4 readings on this diagnostic (not the prospective test)

The G1–G4 criteria are preserved unchanged for the full run; this is only a reading on fixed 7H-C candidates.
- **G1:** oracle best-of-N over H1 is +0.602 [0.565, 0.640]. The win-rate part does not apply (no learned hypotheses).
- **G2:** median ρ 0.64 including c0 (0.46 excluding it). The regret ratio of verifier-2 to random-2 is 0.74, above the 0.5 bound: **not met**.
- **G3:** verifier-2 realises 98.7% of exhaustive's gain over no-update and 92% of its gain over H1. The advantage over random-2 is not established (CI includes 0): **not met**.
- **G4:** all accepted edits improve acc8 over no-update (CI lower bounds ≥ +0.072). Fallback rate is 0–1.6%.

Per your instruction, candidate-diversity failure in Diagnostic A did not block testing the verifier.

## 5. Profile: total adaptation FLOPs and latency per episode

`runs7s/profile.json`. FLOPs: `torch.utils.flop_counter` on CPU. Latency: MPS medians (support 12, check 4, probe 16, loops 1–8).

| component | GFLOPs | latency (s) |
|---|---|---|
| support pass (forward + backward, 12 instances) | 46.66 | 0.070 |
| H1 trunk | 12.65 | 0.011 |
| decode one candidate (pre-heads + heads + projection) | 0.013 | 0.0034 |
| 6 hypothesis offsets + decode | ≈ 0.09 (estimated, not counted) | 0.019 |
| Taylor terms, 8 candidates | < 0.01 (estimated) | 0.0013 |
| candidate features, 8 | < 0.1 (estimated) | 0.0076 |
| verifier forward, 8 candidates | 0.0006 | 0.0005 |
| one check = check set (4) + retention probe (16) | 2.02 + 8.06 | 0.010 + 0.013 |
| one-instance check | 0.50 | 0.010 |

| policy (total adaptation per episode) | GFLOPs | latency (s) |
|---|---|---|
| no-update | 0 | 0 |
| H1 alone | 59.3 | 0.084 |
| exhaustive (8 checks) | 140.1 | 0.281 |
| random-2 / Taylor-2 (3 checks) | 89.6 | 0.170 / 0.171 |
| one-instance-2 (8 one-instance + 3 checks) | 93.7 | 0.243 |
| verifier-2 (3 checks) | 89.6 | 0.178 |
| verifier-only (0 checks) | 59.4 | 0.111 |

**Notes:**
- **Checks are not the dominant cost.** The shared support pass and trunk are 59 GFLOPs, so cutting from 8 to 3 checks saves 36% of FLOPs and 37% of latency, not 5/8.
- **The retention probe dominates each check:** 8.1 of 10.1 GFLOPs. With a fixed probe, c0's probe result could be cached across episodes. That is a possible saving; it was not used here.
- **What is not included:** episode generation and Python overhead.
- **Training-time costs:** one WTA meta-step (meta-batch 4, 4 candidates through the outer objective with backward) takes 2.02 s. One verifier outcome episode (8 candidates on check, probe, 32 queries and 32 retention labels) takes 0.376 s. Peak MPS driver allocation is 2.7 GB.

## 6. Measured budget of the proposed full run (not launched)

| stage | measured |
|---|---|
| WTA training, 500 steps × 2.02 s | 16.8 GPU-min |
| verifier outcomes, 1,500 episodes × 0.376 s | 9.4 GPU-min |
| evaluation, 128 validation episodes × 2 passes × 0.376 s | 1.6 GPU-min |
| **total** | **27.8 GPU-min** (design estimate: 35) |
| verifier training | CPU, under 1 min at 1,500 episodes (3.4 s here for 160) |

**Recommended cap if approved: 32 GPU-min + 5 CPU-min,** about 15% above the measured figure for monitoring and checkpoints. This needs your approval; I will not extend it automatically.

## 7. Recommendation before the full run (for review)

Diagnostic A indicates that the design's candidate mechanism (latent offsets through H1's frozen heads) is likely to produce little functional diversity. G1 would then most likely fail for a mechanical reason, not an informative one. Options, with H1 itself kept frozen as c1:

1. **Trainable hypothesis decoders (recommended).** Each hypothesis gets its own pre-head and heads, initialised from H1's copies. H1 is untouched. The free-LoRA control shows the rank-4 edit space itself reaches the specialist directions. Cost: +6 × 1.59 M parameters (pre-heads + heads + A biases per copy) at the same FLOPs per decode (≈ 0.013 GFLOPs), so the measured budget is essentially unchanged; optimiser state adds about 115 MB.
2. **Additive low-rank residual per hypothesis.** ΔB_k = f_k(Z) is added after H1's heads. This is smaller, but needs a magnitude-aware projection.
3. **Keep the design as is.** Run it as approved, and treat a G1 failure as expected from Diagnostic A.

On the verifier side, the result suggests adding support-dependent features: Taylor terms are already included, but the verifier did not exploit them for family identity. One option is a per-candidate *support-loss change* measured on the 12 adaptation instances. That is an actual measurement on adaptation data, so its cost must be counted like a check. It is untested.

## 8. Incidents and uncharged compute

- **Verifier overfitting.** The first verifier run trained 1,500 iterations without early stopping; held-out training-episode loss rose after about iteration 300. I re-ran it with early stopping on held-out **training** episodes (before any validation evaluation of the verifier). Both runs are charged; the early-stopped model is used.
- **Inspection reruns (all charged).** Diagnostic A was re-run four times as its scope grew:
  - the first cosine reach used too small a step (lr 0.05 against latent RMS 230);
  - I then added the residual analysis, then magnitude-aware probes after finding the norm collapse, and moved Z's support from a validation to a training-stream support.
- **Earlier functional numbers.** The first functional numbers (cosine-reached and unconstrained-diverse edits) were computed inside `measure` and are kept in `runs7s/measure.json`. They are superseded by `runs7s/functional.json`, which contains the same edits plus the magnitude-aware ones.
- **Failed offset-fit attempt.** The first `offset_fit` attempt failed immediately, after 0.3 GPU-s: `support_features` was called under `no_grad`. It was fixed and re-run.
- **Uncharged:** pytest runs (4 runs, ≈ 15 CPU-s in total) and small CPU summaries (JSON tables; one edit-norm check, ≈ 3 CPU-s).

## 9. Files

- `srsi_meta/speculative.py`: trunk/decode split, CandidateHeads, candidate set, Taylor, features, Verifier, loss, acceptance, policies
- `scripts/task7s.py`: stages inspect, measure, functional, offset_fit, verifier, evaluate, profile
- `tests/test_task7s.py`
- `runs7s/`: inspect.json, measure.json, functional.json, offset_fit.json, verifier_train.json, verifier.pt, eval.json, profile.json, ckpt/inspect_edits.pt, ledgers, power log
- `reports/TASK7S_DESIGN.md`: accounting corrected (8 checks; I = W_no-update − W_candidate)
