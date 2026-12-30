# Task 9F: expanded recursive self-modification interface — implementation, tests, profiling and preregistration

**Branch and status.** Branch `impl/task9f`, from `ef5e9d0`. This is implementation, tests, profiling and tiny smoke runs only: 15.3 of 180 CPU-s (`runs9f/cpu_ledger.json`).
- **Not done:** no substantive experiment, no ARC, no multi-generation training, no new verifier.
- **Gating:** the substantive stages are implemented but **gated** (experiment ledger cap 0 until approval).

**Stopped for independent source-code review.**

**Hypothesis under test** (one at a time). Granting the generator editable access to `coord2`, the network part 9E found most influential, increases its ability to modify itself.

## 1. Architecture (`srsi_meta/gen_lora.py`)

**The adapter.** G1's architecture and pretrained weights are preserved. `coord2` (nn.Linear(32, 32) in the coordinate MLP, h₂ = GELU(G₂ · coord2(h₁) + B₂)) is wrapped by `LoRACoord2`. It keeps the original layer unchanged as `.base` and adds

    coord2(h) = W₂ h + b₂ + B (A h),     A ∈ R^{r×32}, B ∈ R^{32×r}

- **A:** seeded uniform(±1/√32), the solver edit-space convention.
- **B:** zero, so at initialisation the generator is **exactly** G1.
- **Merged equivalent:** W₂ + B A.

FiLM, the conventional update equation, the generator objective and the verifier are unchanged.

| interface | editable parameters | count |
|---|---|---|
| **I0** | log α (2), log σ (2), coord_out.weight (2 × 32), coord_out.bias (2) | 70 |
| **I1** | I0 + coord2.lora_A (2 × 32) + coord2.lora_B (32 × 2) | 198 |
| **I2** | I0 + coord2.lora_A (4 × 32) + coord2.lora_B (32 × 4) | 326 |

**Self-gradient feature mapping for the new LoRA factors.** This extends the 9D adapter table; everything else is unchanged:

| input to `UpdateGenerator.step` | lora_A | lora_B |
|---|---|---|
| tensor presented | self-edit Δ_A (r × 32) | self-edit Δ_B (32 × r) |
| slot / factor type | slot 1, "B" (single-slot mapping kept, as for I0) | slot 1, "B" |
| gradient | ∂J/∂A = Bᵀ (∂J/∂W₂): **exactly 0 while B = 0**; it flows once B ≠ 0 | ∂J/∂B = (∂J/∂W₂) Aᵀ: nonzero from initialisation |
| sketch | = gradient (identity) | = gradient |
| activation statistic | neutral ones | neutral ones |
| reference norm for `rel` | ‖A‖ (its own norm) | **‖coord2.base.weight‖** (B is 0 at initialisation; the matrix its edit modifies) |
| detached | all features (first-order; updater under no_grad) | same |

**Consequence of the zero gradient.** At generation 0 a learned proposal moves A only through the rule's learned residual term o₂: the conventional term is zero for a zero gradient. Gradient-driven change of A starts after a B change has been accepted. This is disclosed and is the standard LoRA behaviour.

**Code changes:**
- **`srsi_meta/selfmod.py`:**
  - every function takes an `iface` argument, defaulting to the original 70-parameter interface, so 9D and 9E behaviour is unchanged (the 9D tests pass unchanged);
  - `GenConfig.iface` and `gd_lrs`;
  - an arm "G" (calibrated GD);
  - task namespace prefixes.
- **`scripts/task9f.py`:** the 9F driver.

## 2. Verification (`tests/test_task9f.py`: 9 pass; the 9D suite, 9 tests, also re-passes)

| requirement | test |
|---|---|
| correct initialisation | `test_lora_initialisation_is_exactly_g1`: the LoRA generator's adaptation is bitwise equal to G1's; B = 0; base weight identical; I0 self-proposals bitwise unchanged |
| exact merged-edit equivalence | `test_merged_edit_equivalence`: LoRA output = linear with W₂ + B A (atol 1e−12); the whole adaptation equals a plain generator whose coord2 weight is merged (atol 1e−11) |
| nonzero gradient flow | `test_lora_gradient_flow`: ∂J/∂B ≠ 0 and finite at initialisation; ∂J/∂A = 0 while B = 0; ∂J/∂A ≠ 0 once B ≠ 0 |
| only authorised parameters change | `test_only_interface_parameters_change`: self-proposal and external meta-training (asserted inside) |
| every intermediate checkpoint retained; exact round-trip | `test_roundtrip_store_and_versions_retained`: each generation saves every version (`.pt` plus hash index); reload is exact |
| reference norm | `test_reference_norm_for_lora_B` |
| I0 unchanged | `test_I0_unchanged_defaults` |
| GD calibration rule; substantive stages gated | `test_gd_calibration_rule_and_gating` |
| matched functional norm | `test_functional_norm_matching` |

## 3. Profile (`runs9f/profile.json`; CPU, 1 thread)

| interface | parameters | performance gradient (16 tasks) | 2-step learned proposal | K-curve evaluation per task | external meta-step (batch 8) |
|---|---|---|---|---|---|
| I0 | 70 | 0.103 s | 0.206 s | 0.021 s | 0.055 s (first call 0.168 includes warm-up) |
| I1 | 198 | 0.109 s | 0.219 s | 0.021 s | 0.055 s |
| I2 | 326 | 0.108 s | 0.220 s | 0.021 s | 0.055 s |

**The interface size barely changes costs.** One 9D-style generation costs about 8.5 CPU-s for every interface.

**Smoke** (`runs9f/smoke.json`; tiny data; **not findings**):
- every arm (B, C, D, G) on every interface runs end to end;
- the tiny GD calibration and the sensitivity calls run.
- **Early signal:** in the tiny sensitivity call, a coord2-LoRA perturbation of matched functional size changed the I1 self-proposal by about 6%, against 2–3% for each I0 group, with cosine 0.998 to the unperturbed proposal. If this holds at full size, the expanded interface **raises proposal sensitivity about twofold but leaves the direction largely unchanged**. This is a risk the substantive experiment is designed to measure.

## 4. Preregistered substantive protocol (for approval; nothing has run)

**Common settings:**
- **Fresh namespaces:** every task namespace begins `9f_`: construction, selection, acceptance, retention, reporting, calibration, headroom and final, with new held-out subspaces H9F0–H9F3.
- **Frozen 9D configuration:** K_self = 2; scales {0.01, 0.03, 0.1}; post-trajectory scaling; 2 construction batches × 16; selection 24; acceptance 64; retention 32; reporting 48 + 24. Only `iface` changes.
- **Acceptance:** provisional; certification reported separately; verifier unchanged.

**S1. GD calibration** (per interface; repairs 9E's overshoot).
- **Setup:** plain 2-step GD on the performance gradient, learning rate from {1e−3, 3e−3, 1e−2, 3e−2}, on 3 calibration batches (16 construction / 64 held-out).
- **Rule:** among learning rates whose two steps never reverse (cos(step₂, step₁) > 0 on every batch), pick the largest mean held-out AULC gain.
- **Arm G** uses {lr/3, lr, 3·lr}.

**S2. External headroom** (per interface I0, I1, I2; 3 seeds).
- **Training:** external AdamW meta-training of the interface's parameters on fresh mixed tasks, with the 9C C-arm experience budget (240 steps × 8 tasks).
- **Meta-learning rate:** from a 100-step pilot over {1e−3, 3e−3}, scored on validation.
- **Reference:** the trained versions are evaluated on the 9F final sets. **The external improvement over G1 is reported separately for every interface.**

**S3. Sensitivity** (I0 against I1 against I2).
- **(a) Perturbation sensitivity:** relative change, cosine and norm ratio of the self-proposal under matched-relative perturbations of each I0 group (5%) and of the coord2 LoRA (‖BA‖ = 5% ‖W₂‖). Updaters: G1 and the S2-trained version of each interface.
- **(b) Updater × object matrix** (9E design, identical cached starting gradients):
  - **updaters:** G1 and the S2 versions per interface;
  - **objects:** G1 and the S2 versions;
  - **measured:** direction (pairwise cosine), magnitude, immediate AULC / K8 / K16 / retention gain at **matched functional edit norm**, and subsequent proposal ability (the 9E C measure).
- **Matched functional norm:** proposals are rescaled so the solver edits they induce change by the same relative amount on fixed probe tasks (`functional_norm`, `match_functional`). This makes edits comparable across interfaces whose parameter spaces differ. Diversity is not rewarded: only improvement is scored.

**S4. Recursive experiment** (9D design).
- **Interfaces:** **I0 and I1 first**; I2 only if the budget remains.
- **Arms:** A (frozen G1), B (external AdamW), C (frozen learned updater), D (recursive learned updater), G (calibrated GD).
- **Seeds and generations:** 3 seeds × 6 generations, with C and D in lockstep and exact sharing until the first acceptance.
- **Data:** independently generated tasks for every role.
- **Retention of versions:** every intermediate accepted (and rejected) version is saved on disk.

**S5. Primary metrics** (competitive superiority is secondary):
- autonomous improvement over G1 (final 9F sets; AULC, K8, K16; retention);
- **fraction of externally achievable improvement recovered**, per interface: (G1 − X) / (G1 − S2 external of the same interface);
- number of **independently replicated** improvements (an acceptance whose fresh reporting-task gain has the same sign);
- proposal sensitivity and quality (S3);
- **recursive contribution D − C** within each interface;
- total compute: proposal, selection, verification, reporting, and external training.

**Distinguishing parameter capacity from recursive feedback:**
- **capacity:** S2 external headroom per interface, and **C(I1) − C(I0)**, the same frozen updater given more editable capacity;
- **recursive feedback:** **D(I1) − C(I1)**, the same capacity with the updater modified by its own accepted changes.

**The interface hypothesis is supported only if** D(I1) − C(I1) > D(I0) − C(I0), and the accepted LoRA changes measurably alter later proposals (S3 sensitivity on D's accepted versions).

**Interpretation rules (from the reviewer):**
- Not outperforming external supervised learning is **not** a failure.
- Reaching external performance is **not** by itself evidence that recursion caused it.
- All results are exploratory, with no certification claim.

**Estimated cost:**

| item | CPU-s |
|---|---|
| S1: 3 interfaces × about 25 s | about 75 |
| S2: 3 interfaces × 3 seeds × about 24 s | about 220 |
| S3: sensitivity and matrix | about 120 |
| S4, per interface: 4 proposing arms × 3 seeds × 6 generations × about 8.5 s | about 610 |
| final evaluations: about 35 versions × 11 s | about 380 |
| **total for I0 + I1** | **about 2,000** |
| additional for I2 | about +700 |

**Options to reduce cost, for the reviewer:**
- drop arm G from S4 and keep it in S3 (saves about 25% of S4);
- use 2 seeds for I2;
- smaller final sets.

## 5. Files

- `srsi_meta/gen_lora.py`
- `srsi_meta/selfmod.py` (interface threading, arm G, namespace prefix)
- `scripts/task9f.py`
- `tests/test_task9f.py`
- `runs9f/`: `profile.json`, `smoke.json`, `tests.txt`, `cpu_ledger.json`, `process_time.log`, `log_*.txt`, `smoke_versions/`
