# Task 7-PoC-D report: supervised diagnostic of the generator's failure to produce efficient reasoning edits

**Protocol:** TASK7POCD_AUDIT_PLAN.md (§3) with its pre-execution amendment (§5), unchanged:
- four arms, 150 supervised steps each, meta-batch 2, AdamW 1e-2;
- the same thresholds;
- validation data only: val_in, 8 episodes per family, and val_ret. **No sealed data was used** (no new entry in the sealed access log).

**Not autonomous learning and not RSI:** C1's dense edit is given as the supervised target. The question is only whether the generator machinery *can* produce it in K = 4 updates from (A₀, 0), and which restriction prevents it.

**Preserved:** Task 7-PoC's failed verdict (`8521079`). Nothing was redesigned, and no meta-training was run afterwards.

**Power:** the four GPU arms and the CPU probes ran on battery, under your one-time approval, with an explicit `--battery-approved` flag. Battery stayed at 100%, Low Power Mode was off (`runs7pocd/power_log.jsonl`), and every check passed. The earlier CPU smoke run (71 CPU-s, toy size) ran on battery *before* that approval, because I hadn't noticed the Mac was unplugged.

## 1. Results (validation, 32 episodes; α₀ = 0.8953)

| arm | residual source / scale | dense rel. error vs ΔW\* (95% CI) | dense cosine | W | acc(8) | T_dep | retention acc(8) (three-sided) | W predicted from the dose-response curve | categorical verdict |
|---|---|---|---|---|---|---|---|---|---|
| S0 (no edit) | – | 1 | – | 4.50 | 0.905 | 8 | 0.969 | – | – |
| C1 (the target itself) | – | 0 | 1 | 1.97 | 0.998 | 4 | 0.996 | – | – |
| **D-N1** | G1 network, σ₀ = 1 | 0.969 [0.966, 0.972] | 0.245 | 3.90 | 0.878 | **none** (fails to reach α₀) | 0.935 (0.957) | 4.41 | did not reproduce within the diagnostic budget |
| **D-N4** | G1 network, σ₀ = 4 | 0.979 [0.977, 0.982] | 0.203 | 3.88 | 0.931 | 7 | 0.962 (0.977) | 4.44 | partial (T_dep ≤ 7) |
| **D-T1** | free table, σ₀ = 1 | 0.626 [0.618, 0.635] | 0.782 | 3.30 | 0.901 | 8 | 0.939 (0.957) | 3.36 | partial (error ≤ 0.75) |
| **D-T4** | free table, σ₀ = 4 | **0.309** [0.296, 0.323] | **0.951** | **2.79** | 0.936 | **6** | 0.959 (0.970) | 2.60 | **reaches** |

**Exact by loop (loops 1, 2, 3, 4, 5, 6, 7, 8, 12, 16):**

| arm | exact |
|---|---|
| D-N1 | 0, .029, .229, .540, .733, .827, .864, .878, .851, .749 |
| D-N4 | 0, .007, .185, .484, .743, .859, .907, .931, .910, .831 |
| D-T1 | 0, .106, .438, .680, .812, .873, .894, .901, .898, .864 |
| D-T4 | .012, .240, .549, .771, .868, .907, .926, .936, .927, .877 |

**Per-matrix dense cosine** (qkv₀, proj₀, ff1₀, ff2₀, qkv₁, proj₁, ff1₁, ff2₁):

| arm | cosines |
|---|---|
| D-N1 | .31 .42 .31 .20 .16 .22 .19 .12 |
| D-N4 | .29 .30 .22 .16 .16 .17 .18 .13 |
| D-T1 | .81 .84 .79 .81 .72 .79 .79 .75 |
| D-T4 | .95 .96 .96 .95 .93 .96 .96 .95 |

**Edit relative norms** (cap τ = 0.1):
- D-N1: 0.013–0.042;
- D-N4: 0.013–0.031;
- D-T1: 0.073–0.089;
- D-T4: 0.092–0.100, at the trust region (projection binding in 50% of matrix-steps).

### 1.1 Training trajectories and gradients (`runs7pocd/arm_*.json → log`)

- **Network arms (N1, N4):** the dense error falls from 1.036 to about 0.97 within 25 steps, then **plateaus** (N1 0.975 and N4 0.987 at step 150). The cosine stays at 0.16–0.27.
  - **Gradients are not the problem:** they are healthy and substantial in every group at the end. Coordinate network 0.2–1.0; context pathway (`enc_summary`, `ctx1`, `ctx2`, `slot_emb`) 9e-3 to 0.1; FiLM 0.08.
  - **Outputs are not saturated:** output saturation is about 0, and FiLM gain saturation is 0.55 (N1) and 0.15 (N4).
  - **The edits stay small** even at σ₀ = 4: the network does not use the larger residual range.
  - **Health:** R1 and R2 pass.
- **Table arms:**
  - D-T1's error falls steadily to 0.636 by step 125 and then flattens, with edits below the trust region (≤ 0.089). α·σ grows to 3.41.
  - D-T4's falls to 0.327 by step 150 (still slowly decreasing at the end), with edits at the trust region.
  - **Health:** R1 passes; R2 does not apply, since the table arms have no trained network.

### 1.2 Probes (CPU; `runs7pocd/probes.json`)

- **P1, task-conditioning signal** (300 training-stream episodes, 5 families, chance 0.20; 5-fold CV linear softmax):
  - the family is decodable at **0.98** from the generator's context *inputs* (support-representation mean and std, plus task statistics);
  - and at **0.86** from the trained 7-PoC G1's FiLM outputs at inner step 1.
  - The signal is present in what the generator receives, and is largely carried through its conditioning. This is a linear probe, not an upper bound.
- **P2, coordinate expressiveness:** from the generator's 12 per-coordinate features at inner step 1 (40 training episodes, 10 held-out) to the least-movement C1 target (c = 2). Held-out R²:
  - A deltas: linear 0.008, MLP 0.025;
  - B values: linear 0.030, MLP 0.037.
  - The step-1 features (7–8 non-constant columns) carry **almost no information about the target's per-coordinate values**. This excludes the FiLM/slot context and later inner steps, and neither fit is an upper bound.

## 2. Interpretation (indicative only; the corrected rules of §5 of the plan)

**Pattern:** D-T1 partial, D-T4 reaches, D-N1 does not reproduce, D-N4 partial (T_dep 7, error 0.98). It matches the preregistered row "D-T1 fails, D-T4 reaches", which **suggests the update scale is binding** for the free table.
- **The scale restriction is binding for the table:** with unlimited per-coordinate capacity and free direction, the actual lr₀-coupled residual scale reached only error 0.63 (cosine 0.78). Raising it 4× (σ₀ = 4, an existing argument) reached 0.31 (cosine 0.95), with T_dep 6 and W 2.79, for C1-like depth gains.
- **The combination D-T4 reaches with D-N4 not reproducing** is *not* a row of the preregistered table. It is reported as observed, without reinterpretation: with the scale relaxed, a table reaches the target but the generator's network does not get close (error 0.98, cosine 0.20), despite healthy gradients and no saturation.
  - **Consistent with:** a limitation of the coordinate-wise network under this budget. P2 supports this: its per-coordinate features at step 1 carry very little information about the target's values.
  - **Representation or optimisation?** Not separated. 150 steps with a plateau from step 25 suggest the function class or its features, rather than a slow optimiser. Per the amendment, this does **not** prove representational impossibility.
- **Task conditioning is not the bottleneck shown here.** The family is linearly decodable from the generator's inputs (0.98), and the target is a constant edit anyway.
- **The dose-response curve is predictive for the table arms** (predicted vs actual W: 3.36 vs 3.30 for T1; 2.60 vs 2.79 for T4). The dense error is a reasonable proxy for depth gains there.
  - **Network arms:** they achieve better W than their dense error predicts (about 3.9 vs 4.4). Their edits are not C1-like; their gains are of the conventional kind (≈ LoRA-Adam in 7-PoC).
- **Accuracy at loop 8:** D-T4's final-loop accuracy (0.936) is well below C1's (0.998), even at error 0.31. It reaches the depth target but not C1's full correctness, so approximating C1 transfers the early-loop gains better than the final-loop ones.

**What this does and does not imply for the 7-PoC failure** (hypotheses for review, not conclusions):
- **(a) Update scale:** a residual scale tied to lr₀ = 0.01 is a demonstrated restriction *in the supervised setting with free per-coordinate outputs*.
- **(b) The network itself:** even with the scale relaxed and a direct supervised target, the coordinate-wise network did not produce the coordinated C1 pattern in this budget. So relaxing the scale alone would probably not make G1 find C1-like edits.
- **(c) Bilevel optimisation:** the supervised N arms failed too, so G1's 7-PoC failure is not explained by the bilevel/first-order objective alone.

## 3. Compute

| ledger | cap | used |
|---|---|---|
| GPU `runs7pocd/gpu_ledger.json` | 600 s | **340.9 s** (D-N1 87.0, D-N4 86.0, D-T1 84.0, D-T4 84.0) |
| CPU `runs7pocd/cpu_ledger.json` | 300 s | **246.9 s**: smoke 71.0; probes 86.3 (failed: a singular float32 ridge solve in P2 after P1 completed; P1 was recomputed) + probes 89.6 |
| CPU audit ledgers (before approval) | – | reachability 0.1 s; dose-response 111.9 s |

The fix for the P2 failure: standardised, non-constant feature columns and a float64 solve; P1 results are now written before P2 starts.

**Tests:** `tests/test_task7pocd.py`, 3 passed:
- at initialisation, the table rule is bitwise LoRA-Adam;
- the dense loss is invariant to (BG, G⁻¹A);
- gradients reach the table and every network group.

## 4. Artefacts

| path | contents |
|---|---|
| `runs7pocd/arm_D-*.json` | per arm: validation metrics, per-episode W, per-matrix error/cosine/norm, health, full training log with gradient norms and monitor |
| `runs7pocd/ckpt/` | checkpoints of the four arms |
| `runs7pocd/interpretation.json` | categorical verdicts and the continuous summary |
| `runs7pocd/probes.json` | P1 and P2 |
| `runs7pocd/reachability.json`, `runs7pocd/dose_response_validation.json` | the audit |
| `runs7pocd/power_log.jsonl`, `runs7pocd/arms_stdout.log` | power log and run log |
| `runs7pocd/smoke/` | the smoke run |
| `scripts/task7pocd.py` | the diagnostic code |

No redesign and no further meta-training follow from this report; stopping for review.
