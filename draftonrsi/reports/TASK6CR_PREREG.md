# Task 6C-R preregistration: repairing generator optimisation stability

Frozen before any Phase 4 run. Continues from `2f12ccc`.

**Already run:** only the Phase 1 reproduction (the original Task 6C configuration, which saturates), used to diagnose the cause. The stabilised configuration has not been trained.

**Scope:** optimisation stability and basic learning capability only. It shows no inference acceleration and no recursive self-improvement. Adaptation speed against Adam is secondary.

## 1. Phase 1: reproduction and characterisation (already run; `runs6cr/phase1_reproduce.json`)

**Setup:** the identical Task 6C overfit configuration (G1 original, seed 0, task train/0, lr₀ 1e-2, meta-learning rate 1e-2, K = 8, 200 meta-steps), monitored at **every** meta-step. It cost 3.04 CPU-s on the training ledger.

**Reproducible:** the final normalised residual is **0.41946372949903116**, bit-identical to the Task 6C report.

**Initial cause vs downstream consequences:**

| meta-step | FiLM gain range (1 + γ) | coordinate hidden RMS | median \|o₁\| / \|o₂\| | share of o₂ saturated | network meta-gradient | context-output RMS |
|---|---|---|---|---|---|---|
| 1 | 1.00 to 1.00 | 0.39 | 0.007 / 0.003 | 0 | 0.185 | 0.52 |
| 4 | 0.82 to 1.30 | 1.04 | 0.21 / 0.06 | 0 | 0.31 | 0.70 |
| 6 | 0.45 to 2.00 | 3.8 | 1.6 / 0.36 | 0 | 0.85 | 1.12 |
| 8 | −1.48 to 4.69 | 18.8 | 12.5 / 2.2 | 0.13 | 2.19 | 2.23 |
| 9 | −3.1 to 6.9 | 35.8 | 28.5 / 4.7 | 0.88 | 6.42 | 2.92 |
| 12 | −11 to 18 | 139 | 181 / 43 | 0.94 | 2.74 | 4.7 |
| 19 | −30 to 52 | 599 | 705 / 401 | 1.00 | 7.4e−7 | 7.0 |
| ≥ 25 | −60 to 106 (frozen) | about 4,600 | about 4,700 / 6,000 | 1.00 | **0** | 9.3 |

**Raw context at step 1:**
- Task statistics up to 8.5 (mean ‖y‖² = 8.49, mean ‖x‖² = 7.40).
- A previous-update feature at −27.6: log RMS of the identically zero first-step gradient of A gives log(1e−12).
- Features up to 10.

**The causal chain:**
1. **Initial cause:** the FiLM weights start at zero. Under Adam at meta-learning rate 1e-2 they move every step, so the **unbounded multiplicative gains** grow and soon go negative. The context-network output grows too (RMS 0.52 → 9.3), amplifying them, and the unnormalised raw inputs (up to 27.6) feed that growth.
2. **Compounding:** the two FiLM-modulated layers multiply, so the coordinate hidden RMS grows roughly geometrically (0.39 → 139 by step 12).
3. **Downstream consequence 1, saturation:** the tanh-bounded outputs saturate (88% of o₂ by step 9, 100% by step 19).
4. **Downstream consequence 2, gradient death:** every network meta-gradient falls to zero by step 25.
5. **Downstream consequence 3, frozen generator:** the network is frozen with a constant sign-pattern residual. Only the learned step sizes keep improving (final α multipliers 2.87 and 2.09), and the residual levels off at 0.42.

## 2. Phase 2: stabilised configuration (`UpdateGenerator(..., stabilized=True)`; the original is unchanged)

| cause | change | identity at initialisation |
|---|---|---|
| unnormalised raw context (up to 27.6) | symlog = sign(x)·log1p(\|x\|) on raw task statistics, previous-update statistics and the residual-summary input. This is monotone, so magnitude information is preserved. | – (inputs only) |
| growing learned context | LayerNorm after the encoder-summary projection, after `ctx1` (before GELU) and after `ctx2` (+384 parameters) | the output layer and FiLM are zero, so updates are unaffected |
| unbounded multiplicative FiLM | gain = 1 + 0.5·tanh(raw), in [0.5, 1.5]; bias = tanh(raw), in [−1, 1] | raw = 0 gives gain exactly 1 and bias exactly 0 |
| tanh output bounds (derivative decays as e^{−2\|o\|}) | softsign(o) = o/(1 + \|o\|) for both the modulation (1 + softsign o₁) and the residual softsign o₂; derivative (1 + \|o\|)^{−2} | softsign(0) = 0 exactly |
| unbounded step-size and residual multipliers | exp(L·tanh(raw/L)) with L = ln 10, so in [0.1, 10] | raw = 0 gives exactly 1 |

**Preserved:**
- gradient-informed features, coordinate-wise processing and shared weights;
- conventional update plus learned correction;
- the low-rank edits and trust-region projection;
- first-order and second-order modes;
- the attribution controls (metasgd, conv_blind, G0).

**Matched initialisation:** with `torch.manual_seed(0)` every shared parameter is identical to the original's (the LayerNorms use no randomness; tested).

**Monitor:** `probe_generator` and `health_summary` run on every meta-training run with a `monitor_task`. Every 10 meta-steps (plus steps 1 and the last) they record:
- raw context feature magnitudes;
- context and coordinate activation norms;
- FiLM gains and biases;
- pre-bound output magnitudes;
- output-derivative statistics;
- saturation shares;
- per-group meta-gradient and weight norms;
- the α and σ multipliers;
- conventional and learned component norms and their cosine;
- trust-region saturation;
- finiteness.

A non-finite objective or gradient stops training and is recorded.

## 3. Phase 3: verification (complete; 144 tests pass)

**New tests** (`tests/test_task6cr.py`, 7):
- the stabilised G1, metasgd and conv_blind at initialisation equal LoRA-Adam **bit-for-bit** on the linear model; the stabilised G1 also equals it on the grid model; G0 makes no edit;
- shared initialisation is identical to the original's;
- meta-gradients are finite and nonzero in every group, including the LayerNorms;
- finite differences agree with first-order and second-order gradients at K = 1, and with second-order at K = 2;
- isolation, and the monitor not changing any update;
- the context is **scale-invariant** under 1,000× inputs. The original's context grows by more than 1,000×, and its FiLM gain exceeds 10 with far-from-init weights.
- with extreme parameters the multipliers stay ≤ 10, updates stay finite, and the trust region binds;
- exact resume with the monitor on.

**Original path unchanged:** the original path is bit-identical to Task 6C (pinned fingerprint test, and the Phase 1 reproduction).

**Profiling** (check ledger): K = 8 adaptation takes 3.38 ms (stabilised) vs 2.96 ms (original); the monitor probe takes 4.6 ms.

## 4. Phase 4: controlled overfit comparison (to run after review)

**Identical across configurations:**
- the environment, task train/0, support and evaluation data;
- the objective (eval MSE(8)/frozen + 0.25·eval MSE(1)/frozen + 0.1·magnitude + 0.01·smoothness);
- K = 8, lr₀ = 1e-2, meta-batch 1;
- seed-0 initialisation;
- **one shared schedule:** AdamW, 5% warm-up (50 steps), then cosine over **1,000** steps to 5%, clip 1.0. The first report is at **step 200**; an extension resumes the same schedule to 1,000.

| config | generator | meta-learning rate |
|---|---|---|
| A | original | 1e-2 |
| B | original | 1e-3 |
| C | stabilised | 1e-2 |
| D | stabilised | 1e-3 |
| E (reference) | metasgd (learned step sizes only) | 1e-2 |
| F (reference) | metasgd | 1e-3 |

**Saturation and health definitions** (computed by `scripts/task6cr.py::health` from the monitor, every 10 meta-steps):
- **Saturated output:** the derivative of its bound < **0.01**. That is |o| > 2.993 for tanh (original) and |o| > 9 for softsign (stabilised). Shares are taken over all coordinates and inner steps of the probe adaptation, as the maximum over inner steps.
- **Widespread:** the saturated share of o₁ or o₂ is > **0.5**.
- **Persistent:** in ≥ **3 consecutive** monitor checks from step 10 on.
- **Network meta-gradient:** the sum of the L2 gradient norms of every group except `log_alpha` and `log_sigma`.

**Health criteria:**

| id | criterion |
|---|---|
| H1 finite | no non-finite objective or gradient; all generator parameters and monitored activations finite at every check |
| H2 no persistent internal meta-gradient collapse | not (network meta-gradient < **1e-6** while the task residual is ≥ 0.01) in ≥ 3 consecutive checks |
| H3 no widespread persistent output saturation | no persistent widespread saturation, **and** a final-check saturated share ≤ 0.5 |
| H4 learned correction remains trainable (G1 only) | at the final check, the `coord_out` and `coord1` gradient norms are > 1e-6 (or the residual is < 0.01), **and** the learned-component norm varies across inner steps (coefficient of variation > **0.01**). The original's dead residual had a constant norm (coefficient of variation 0). |

**Extension rule:** a configuration is resumed to 1,000 total meta-steps iff, at step 200, all three hold:
- it is healthy (H1–H3, plus H4 for G1);
- it is still improving: the residual at step 200 is ≤ **0.95 ×** the residual at step 150;
- it has not yet passed (residual ≥ 0.05).

A reference (E for A and C; F for B and D) is extended iff a matched G1 configuration was extended. Both the 200-step and the extended results are reported.

**Overfit success** (for each G1 configuration, at its reported step count):
1. the normalised eval residual is **< 0.05** (the original threshold);
2. H1–H4 all pass;
3. **N (the network contributes beyond step sizes):** the residual is ≤ **0.9 ×** that of the matched metasgd reference at the same step count.

Learned step-size improvement alone is never counted as evidence that the internal network functions.

## 5. Phase 5: conditional diagnosis

- **If C or D passes:** stop and prepare to resume the original Task 6C protocol. Broad meta-training does not resume until it is approved.
- **If C or D is healthy but fails to recover the modification,** investigate (forward probes and checkpoints first, then at most one small exact second-order diagnostic if the evidence points to the first-order approximation):
  - **feature discriminability:** do the gradient features and sketches separate the required update directions? (The cosine of the sketches with ΔW*'s factors; feature variance across coordinates.)
  - **conventional dominance:** the learned/conventional component-norm ratio and their cosine.
  - **bounds:** the trust-region saturation rate, softsign output saturation, and multiplier saturation at 0.1 or 10.
  - **the first-order approximation:** the meta-gradient cosine and relative error between first and second order at the stalled checkpoint (`compare_meta_gradients`). If that discrepancy is large, run a ≤ 200-step second-order run of the same configuration.
  - **coordinate-wise capacity:** does the learned correction track ΔW* coordinates beyond a per-slot scaling (correlation of the residual with the true-edit factor coordinates)?
- **No structured generator** is implemented until the failure mechanism is documented and independently reviewed.

## 6. Compute (CPU only; GPU 0)

- **Training ledger:** `runs6cr/cpu_ledger.json`, cap **120 CPU-s**. Phase 1 used 3.04 s.
- **Check ledger:** `runs6cr/cpu_ledger_checks.json` (tests not included; smoke test and profiling 1.3 s).

| item | estimate |
|---|---|
| 6 runs × 200 meta-steps (about 6–21 ms per meta-step + monitor) | ≤ 20 s |
| extensions (≤ 6 × 800 meta-steps) | ≤ 70 s worst case; realistically only C, D, E and F |
| Phase 5 | the remainder |

**Order:** A, B, C, D, E, F (200 steps); then extensions in the order C, D, E, F, A, B as the rule allows; then Phase 5. The budget is not extended. If the cap would be reached, stop after the highest-priority completed item and report what remains.
