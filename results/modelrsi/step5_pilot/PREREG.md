# Step 5 integrated pilot: preregistration

**Written 2026-12-31, before any pilot run, and before the Step 5 components are trained** (their pass/fail rules are fixed in `scripts/step5.py` and below).
- **Approved cap:** 12,000 GPU-s (`gpu_ledger.jsonl`, hard). It is never raised by the implementer.
- **Purpose:** establish variance, statistical power and effect sizes, and fix the design of the 30,000 GPU-s main run, which needs a separate approval.
- **It is a pilot:** no claim of superiority is made from it.

## Question
Does combining pretrained reasoning with learned numerical intelligence produce a better self-improvement mechanism? Better means more verified gain at equal total compute than either component alone and than strong conventional search.

## Arms
Same operator library (level 1 only; procedural construction and recursion disabled), same learners, units and prices.

| Arm | Generator | Role |
|---|---|---|
| B-rand | `RandomSearch` (random legal level-1 changes, incl. weight operators) | search floor |
| B-hpo | Successive halving: `RandomSearch` pools; short-run probes of 8; full checks of the best 2 | strong conventional search |
| B-default | `FixedBundle` (replay 0.5, 64 kept, arithmetic checker) | constant-edit baseline (7SF C1) |
| G1 | Legacy menu generator (`generator.ModelGenerator`, Qwen3-1.7B, no thinking), via `LegacyAdapter` | where we started |
| R-only | `UnifiedGenerator(rank="model")`: language-model reasoning on text evidence; no value model, no memory, no bridge | **reasoning-only control** |
| N-only | `NumericOnly`: no language model; registry and gradient-informed weight operators, ranked by a Bayesian value model on numeric and descriptor features (prior from D2) | **numerical-only control** (ARC lineage) |
| G2 | `UnifiedGenerator` as implemented (value model on features, no hidden states, no bridge) | intermediate architecture |
| G2-8 | G2 with the generator in 8 bits | quantisation: speed, proposal quality and diversity |
| G3 | G2 + trained bridge (soft tokens) + hidden-state value model (projection and prior from D2) | **combined, numeric integration** |
| G4 | G3 + trained adapter φ + `weights.residual_step` available | **combined, learned adaptation** |

**Gates** (decided by the Step 5 training reports, before the pilot; an arm that fails its gate is not run and is reported as failed):
- **G3:** the bridge passes B1. On held-out learners, per predictive question, it beats majority, shuffled numbers, the same numbers as text, and logistic regression (`t_bridge.json` `passes`).
- **G4 (adapter):** held-out preference accuracy is above the base model's (`t_adapter.json`).
- **G4 (weight edits):** `weights.residual_step` is offered only if the head's held-out relative error is below the constant edit's (`t_residual.json` `passes`).

## Learners, data roles, procedure

**Learners and data roles:**
- **Learners:** 2 held-out learners never used in Step 5 training or selection: zoo learners 100 (from BASE) and 101 (from the healthy learner).
- **Practice:** pool `gen_pilot`, one unit per learner; the generators see only this.
- **Sealed evaluation:** pools `gen_sealed` (familiar rules) and `gen_unfamiliar` (rules from the held-out selection split). Experimenter side only; never shown to any generator or used for training.

**Procedure:** `improve.improve_budget`.
- **Budget:** 400 evaluator-units of total compute per arm and learner, counting generator tokens, probes and practice evaluations at the evaluator's fixed prices, charged even when cached. That is about two full practice checks.
- **Checks:** at most 2 full checks per round.
- **Acceptance:** a change is kept if its practice gain is above 0.
- **Final system:** evaluated once on 1 sealed familiar unit and 1 unfamiliar unit (paired across arms: same units).

**Offline training cost:** reported separately; it is not part of the per-arm budget. Amortised figures are reported as offline cost divided by the number of learners and the number it would serve.

**Order** (most informative comparisons first): G2, R-only, N-only, G3, B-hpo, B-rand, G1, B-default, G2-8, G4. The driver stops at the cap and reports what did not run.

## Measured, all reported per arm and learner, raw
- **Primary:** sealed familiar utility gain of the final system over the starting system (`improve.utility` = mean of performance, transfer, retention).
- **Secondary:**
  - unfamiliar-rule utility gain;
  - retention and transfer separately;
  - practice gain;
  - compute spent;
  - number of full checks;
  - proposals per round;
  - functional diversity (distinct candidates);
  - refusals;
  - generator seconds.
- **Verification efficiency:** sealed gain per full practice check.

## What the pilot decides (fixed now)
1. **Variance:**
   - the per-arm SD of sealed gains across learners;
   - the SD of paired differences between arms;
   - the D2 SD of single-candidate practice outcomes, as a second estimate.
2. **Power:** for the main run, the MDE at 80% power, two-sided α 0.05, with Holm over the contrasts:
   - G3 − R-only;
   - G3 − N-only;
   - G3 − B-hpo;
   - G4 − G3;
   - G2 − G1.
3. **Main-run design:** the number of learners needed for an MDE of 0.03 in sealed utility; whether G2-8 replaces G2; which arms to drop.
4. **No claim from the pilot:** every difference is reported as an effect-size estimate with its uncertainty.

## Records
- raw jsonl per round and per arm;
- seeds;
- system digests;
- generator version digests (model, quantisation, code commit, registry descriptor hashes, bridge, adapter and head sha256);
- GPU ledger;
- negative results kept.

## Amendment 1 (2026-12-31): prospective, before any pilot run or any Step 5 training
**Why:** a code review found the issues listed below. The user approved moving D2, training and the pilot to a rented RTX 4090 (MLX CUDA backend; `results/modelrsi/cuda_bench/README.md`). Nothing of the pilot has run.

1. **Backend.**
   - Every paired comparison runs on one machine. D2, training and the whole pilot (all arms, the ablation and the sealed evaluations) run on CUDA, under `results/modelrsi/step5_cuda` and this directory.
   - The Mac zoo (D1, `results/modelrsi/step5`) is reused **only as training data** and is preserved separately.
   - Measured CUDA vs Mac differences: utility +0.031 ± 0.033 over 5 learners. That is why results from the two machines are never paired.
   - D2 baselines are re-trained on CUDA (`d2-base`).
2. **Gates use held-out CUDA learners.** The bridge and the weight head are trained on Mac `gen_zoo` learners and early-stopped on Mac `gen_select` learners at even positions. They are reported on the Mac `gen_select` learners at odd positions **and** on 6 held-out learners run on CUDA (`heldout`: zoo learners 40–45, pool `gen_select`).
   - **G3 gate:** the bridge beats majority, shuffled, text and logistic regression on every predictive question **on the CUDA held-out learners**. Numerical agreement alone is not taken as transfer.
   - **G4 weight-head gate:** the head's CUDA held-out relative error is below the constant edit's.
   - Early stopping never uses the data that decides the gate.
3. **Value model.** In its leave-one-learner-out validation, the hidden-state projection (principal components) is fitted inside each fold, without the held-out learner. The deployed projection is fitted on all D2 learners, none of which is a pilot learner.
4. **All generator computation is charged** in the evaluator's units:
   - decoded tokens at the decode price;
   - prefill tokens actually computed, plus every hidden-state embedding token, at a forward price (1.05/3 ms per token, a third of the training price);
   - the legacy generator by its prompt and replies, estimated from characters (flagged in its records).
5. **Stronger conventional baseline B-tpe:** a tree-structured Parzen estimator (TPE) over the same level-1 operator space, with no learned priors and no language model (`gen.policies.TPE`). B-hpo is renamed **B-sh** (successive halving with short-run probes).
   - **Order:** G2, R-only, N-only, G3, B-tpe, B-sh, B-rand, G1, B-default, G2-8, G4.
   - **Contrasts:** G3 − B-hpo becomes **G3 − B-tpe** and **G3 − B-sh**.
6. **Speculative-verification ablation** (`scripts/step5_ablation.py`, charged to this cap):
   - **States:** 3 learners (zoo 100, 101, 102) on practice units 10–12.
   - **Candidates:** one set per state, from the gated generator (G3 if it passes, else G2) plus 2 random and 2 weight-operator candidates. Every candidate is scored by the same value model, probed and **fully checked**.
   - **Rankers on identical sets:** learned (value lower bound), random (mean of 200 orders), generator order, probe score, exhaustive.
   - **Reported:** best verified gain against total verification cost (checks plus the ranker's own scoring cost), for every budget of 1..n checks. This replaces "top-1 vs top-2".
7. **Matched budgets vs safety caps.**
   - The experimental budget per arm and learner (400 evaluator units) is matched across arms and does not depend on hardware.
   - The wall-clock safety cap (12,000 GPU-s, ledger) is checked only between whole arm-learner runs, so no arm is ever cut short.
   - An arm that cannot start within the cap is reported as not run.
