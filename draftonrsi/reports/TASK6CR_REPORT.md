# Task 6C-R report: repairing generator optimisation stability

Preregistration: `reports/TASK6CR_PREREG.md` (`faa49d4`). The diagnostic-only monitor additions you requested (α × σ; FiLM and multiplier bound saturation) were pushed before Phase 4 (`276e699`). There was no change to updates, architecture or criteria.

CPU only; GPU 0.

## Summary

- **Phase 1:** the original saturation is reproducible bit-for-bit, and its initial cause is identified: unbounded multiplicative FiLM gains under Adam, amplified by an unnormalised, growing context.
- **Phase 4:** all six preregistered configurations were run to step 200 (shared 1,000-step schedule).

| config | generator | meta-learning rate | residual at step 200 (threshold 0.05) | H1 finite | H2 no gradient collapse | H3 no persistent widespread saturation | H4 correction trainable | N (≤ 0.9 × reference) | **overfit success** |
|---|---|---|---|---|---|---|---|---|---|
| A | original | 1e-2 | 0.189 | ✓ | ✗ | ✗ | ✗ | ✓ (vs E 0.491) | **no** |
| B | original | 1e-3 | 0.433 | ✓ | ✓ | ✗ | ✓ | ✓ (vs F 0.883) | **no** |
| **C** | **stabilised** | **1e-2** | **0.018** | ✓ | ✓ | **✗** | ✓ | ✓ (vs E 0.491) | **no (H3 only)** |
| D | stabilised | 1e-3 | 0.453 | ✓ | ✓ | ✗ | ✓ | ✓ (vs F 0.883) | **no** |
| E (reference) | learned step sizes only | 1e-2 | 0.491 | ✓ | (n/a)¹ | ✓ | – | – | – |
| F (reference) | learned step sizes only | 1e-3 | 0.883 | ✓ | (n/a)¹ | ✓ | – | – | – |

¹ The metasgd references never use the generator network, so its gradient is identically zero. H2 as coded therefore reports "collapse" for E and F. This is a definitional artefact: H2 is meaningful only for G1. It does not affect any verdict, because the references are judged only as comparison points.

**Verdict under the frozen criteria: no configuration passes.**
- **C:** the stabilised generator at meta-lr 1e-2 meets the original threshold (0.018 < 0.05) and every criterion except **H3**. Its outputs and FiLM gains sit persistently at their bounds.
- **Extensions:** none was run. The rule requires health, and C had already passed the residual threshold in any case.
- **Phase 5:** not triggered. It is preregistered for a *healthy* configuration that fails; none was healthy.
- **Budget:** 11.03 of 120 training CPU-s were used.

**What the data show, beyond the verdict** (§3): C is a qualitatively different regime from the original's failure. Its internal meta-gradients stay healthy throughout, it recovers the true edit direction (cos 0.992, recovery error 0.133), and a forward-only ablation shows **the internal network supplies almost all of its improvement**. Without the learned residual, C's residual is 0.511; with learned step sizes alone, 0.769. C saturates its bounds the way a gate does, not the way a dead network does. Whether the preregistered H3 threshold should treat this regime as failure is a question for review (§5).

## 1. Phase 1: reproduction and cause (`runs6cr/phase1_reproduce.json`)

**Reproduction:** the original Task 6C configuration (200-step schedule, meta-lr 1e-2) reproduces 0.41946372949903116 exactly.

**Monitoring every meta-step:**
- **Starting state:** FiLM gains start at exactly 1.
- **Initial cause, FiLM gain growth:** under Adam the gains grow every step: to 0.45–2.0 at step 6, −1.5–4.7 at step 8, and −60 to 106 after step 25.
- **Amplification:** the context output grows (RMS 0.52 → 9.3), driven by unnormalised raw inputs (task statistics up to 8.5; a log(1e−12) = −27.6 feature from a zero first-step gradient).
- **Compounding:** the coordinate hidden RMS goes 0.39 → 139 by step 12.
- **Consequences:**
  - tanh saturation: 88% of o₂ by step 9, 100% by 19;
  - network meta-gradient 7e−7 by step 19 and 0 from step 25;
  - a frozen sign-pattern residual, with only the learned step sizes still improving.

## 2. Phase 4 details (`runs6cr/P4_{A..F}.json`, checkpoints `runs6cr/ckpt/P4_*.pt`)

**Common setup:** task train/0, K = 8, lr₀ = 1e-2, seed-0 initialisation (shared parameters identical), the 1,000-step schedule (50 warm-up steps), first report at step 200. The monitor ran every 10 steps, using the probe adaptation on the task's support set.

**Final state at step 200:**

| config | recovery error | cos(ΔW, ΔW*) | edit ‖ΔW‖/‖W₀‖ | α (A, B slot) | σ | max α × σ | first check with widespread saturation |
|---|---|---|---|---|---|---|---|
| A | 0.473 | 0.890 | 0.183 | 4.03, 1.64 | 0.80, 1.25 | 3.22 | step 20 |
| B | 0.690 | 0.747 | 0.134 | 1.19, 1.19 | 1.15, 1.19 | 1.42 | step 50 |
| **C** | **0.133** | **0.992** | 0.245 | 2.04, 2.17 | 2.65, 1.69 | **5.40** | step 40 |
| D | 0.700 | 0.754 | 0.122 | 1.20, 1.20 | 1.17, 1.20 | 1.44 | step 170 |
| E | 0.723 | 0.693 | 0.152 | 6.02, 2.90 | – | 6.02 | – |
| F | 0.939 | 0.404 | 0.046 | 1.19, 1.19 | – | 1.19 | – |

**Other observations:**
- **Trust region:** saturation is 0% in every run, so the trust region never binds.
- **Multiplier bounds** (stabilised): saturation share 0. α and σ stay well inside [0.1, 10], and the largest combined α × σ is 5.4 (C).

**Learning curves** (fixed-task normalised residual):

| step | 1 | 30 | 60 | 90 | 120 | 150 | 180 | 200 |
|---|---|---|---|---|---|---|---|---|
| A | 0.904 | 0.602 | 0.705 | 0.558 | 0.380 | 0.302 | 0.186 | 0.189 |
| B | 0.904 | 0.872 | 0.606 | 0.536 | 0.502 | 0.474 | 0.449 | 0.433 |
| **C** | 0.904 | 0.616 | 0.275 | **0.067** | **0.030** | 0.033 | 0.041 | **0.018** |
| D | 0.904 | 0.874 | 0.747 | 0.644 | 0.586 | 0.533 | 0.491 | 0.453 |
| E | 0.904 | 0.894 | 0.854 | 0.786 | 0.690 | 0.572 | 0.506 | 0.491 |
| F | 0.904 | 0.903 | 0.900 | 0.897 | 0.893 | 0.890 | 0.886 | 0.883 |

C reached about 0.03 by step 120 and fluctuated at 0.018–0.04 afterwards, with the 1e-2 meta-learning rate still near its peak. B, D, E and F were still improving at step 200 (the 150→200 condition was met for every configuration except F), but none was eligible for extension, because all were unhealthy or are references.

**Internal health and activations** (monitor checks; full trajectories in `log.monitor`):

| config | network meta-gradient (step 40 / 120 / 200) | output layer and first coordinate layer gradient at 200 | median \|o₁\|, \|o₂\| at 200 | FiLM gain range at 200 | FiLM bound saturation at 200 | coordinate hidden RMS at 200 | context RMS at 200 |
|---|---|---|---|---|---|---|---|
| A | 1.96 / **0** / 1.6e−6 | 4.9e−7, 6.5e−7 | 4,724, 7,366 | −102 to 370 | (unbounded) | 17,426 | 16.3 |
| B | 1.08 / 0.86 / 0.53 | 0.31, 0.075 | 123, 20 | −10 to 26.5 | (unbounded) | 186 | 6.3 |
| **C** | 0.81 / 0.31 / 0.17 | 0.054, 0.081 | 45, 44 | 0.50 to 1.50 | 100% | 10.3 | 1.37 |
| D | 0.52 / 0.13 / 0.17 | 0.050, 0.035 | 10.6, 6.7 | 0.50 to 1.50 | 66% | 6.1 | 1.17 |

**What the stabilisation fixed:**
- **Activations** stay small: hidden RMS about 6–10 (original 186–17,000) and context RMS about 1.2–1.4 (original 6–16).
- **Gradients** never collapse.

**What it did not prevent:** the network drives o₁, o₂ and the FiLM pre-activations far into the flat region of their bounds. Softsign at |o| = 45 has derivative about 5e−4, below the preregistered 0.01, but gradient still flows, so H2 and H4 pass. The original at |o| ≈ 5,000 has a tanh derivative of exactly 0 in floating point, hence the zero gradients.

**Update components** (probe at step 200; per-step norms of the conventional and learned parts):

| config | learned / conventional norm | cos(learned, conventional) | coefficient of variation of the learned norm across inner steps |
|---|---|---|---|
| A | 0.075 / 0.112 | 0.06 | 0.22 |
| B | 0.038 / 0.056 | 0.26 | 0.05 |
| **C** | **0.116 / 0.094** | −0.18 | 0.23 |
| D | 0.031 / 0.052 | 0.40 | 0.13 |

In C the learned part is larger than the conventional part and largely orthogonal to it. It adds new directions rather than rescaling the conventional step.

## 3. Step sizes vs the internal network (forward-only ablation; `runs6cr/ablation.json`)

Each trained checkpoint was re-run on the task with the network's outputs zeroed, using the same learned α and σ. Values are the normalised residual at K = 8:

| config | full | without the learned residual (o₂ = 0) | without the step modulation (o₁ = 0) | learned step sizes only (o₁ = o₂ = 0) | meta-trained step-size-only reference |
|---|---|---|---|---|---|
| A | 0.189 | 0.375 | 0.466 | 0.707 | E: 0.491 |
| B | 0.433 | 0.732 | 0.641 | 0.883 | F: 0.883 |
| **C** | **0.018** | **0.511** | 0.033 | **0.769** | E: 0.491 |
| D | 0.453 | 0.741 | 0.647 | 0.882 | F: 0.883 |

**How to read this:**
- **C:** the learned step sizes alone account for 0.904 → 0.769, and the internal network for 0.769 → 0.018. The learned residual (o₂) is the essential output: without it the residual is 0.511.
- **The reference does better on step sizes alone:** the dedicated metasgd reference E, meta-trained for step sizes only, reaches 0.491. Even so, C is 27× better.
- **The improvement is the network's, not the step sizes'.** That holds for every G1 configuration, including the saturated original A. Its frozen sign pattern is still useful on this single task, but not trainable.

## 4. What this establishes, and what it does not

- **Established** (single task, single seed): with the stabilised configuration at meta-learning rate 1e-2, the gradient-informed generator's **internal network learns a correction** that recovers a known low-rank modification. That means cos 0.992 to the true edit and a 98% error reduction, far beyond what learned step sizes achieve. Its gradients stay healthy, and its activations stay bounded.
- **Not established:**
  - **Health criteria:** H3 is not met under the preregistered definition.
  - **Meta-learning rate:** at 1e-3 neither configuration gets close in 200 steps.
  - **Generalisation:** nothing was tested across tasks (this is a single-task overfit check).
  - **Comparison:** nothing was compared with tuned conventional optimisers.
  - **Second order:** no second-order comparison was run (Phase 5 not triggered).
  - **Long-term objectives:** inference-compute reduction and recursive self-improvement are untouched.

## 5. Questions for review (nothing below was run)

1. **H3 and bounded saturation:** H3 classifies C as unhealthy because its bounded outputs sit at |o| > 9 (softsign derivative < 0.01). Gradients flow, though, and the network keeps learning. You could:
   - accept C's regime, with a revised definition that keys on vanishing gradient rather than position on the bound (this would be a new preregistration, not a re-scoring of this run);
   - add a mild output-magnitude regulariser (for example λ·mean o²), so the network uses the interior of its bounds;
   - treat H3 as binding and require a configuration that learns without saturating.

   **C is not reclassified here.**
2. **Next step if C's regime is accepted:** resume the original Task 6C protocol (baseline tuning, meta-training of the four variants, held-out evaluation, first- vs second-order comparison) with `stabilized=True`. The 1e-3 runs suggest the main meta-learning rate may need to be 1e-2, which would need preregistering.
3. **The H2 artefact for references:** H2 should be restricted to G1 in any future preregistration.

## 6. Compute (CPU only; GPU 0)

| ledger | cap | used | items |
|---|---|---|---|
| training (`runs6cr/cpu_ledger.json`) | 120 CPU-s | **11.03** | Phase 1 reproduction 3.04; overfit A 1.52, B 1.53, C 1.72, D 1.73, E 0.75, F 0.74 |
| checks (`runs6cr/cpu_ledger_checks.json`) | 300 CPU-s | 2.04 | smoke tests (×2), profile, the forward-only ablation |
| unit tests | – | about 60 s per full suite | 144 pass |

**Overhead and remaining budget:**
- **Monitor overhead:** about 4.6 ms per probe, every 10 steps.
- **Stabilised cost:** a K = 8 adaptation takes 3.38 ms, against 2.96 ms for the original.
- **Unused:** 109 CPU-s of the training cap, because the protocol's conditions for extension and Phase 5 were not met.

## 7. Artefacts

- **Phase 1:** `runs6cr/phase1_reproduce.json` (per-step monitor and raw inner-step probes) and `runs6cr/ckpt/phase1_original_lr1e-2.pt`.
- **Phase 4:** `runs6cr/P4_{A,B,C,D,E,F}.json` (learning curves, per-group meta-gradient trajectories, health checks, activations, saturation, multipliers including α × σ, FiLM and multiplier bound saturation, update components, weight recovery) and `runs6cr/ckpt/P4_*.pt` (resumable).
- **Ablation:** `runs6cr/ablation.json`.
- **Profiling and smoke tests:** `runs6cr/profile.json` and `runs6cr/smoke/` (not findings).
- **Code:** `srsi_meta/generator.py` (`stabilized`, monitor), `srsi_meta/linear.py` (`probe_generator`, `health_summary`), `scripts/task6cr.py`, `scripts/task6cr_ablation.py`, `tests/test_task6cr.py`.
