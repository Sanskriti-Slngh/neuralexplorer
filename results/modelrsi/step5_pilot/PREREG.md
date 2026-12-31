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
