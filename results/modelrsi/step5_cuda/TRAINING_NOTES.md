# Step 5 training on CUDA: run notes (2026-12-31)

## First training run (`first_training_run/`, kept unchanged)

| Component | Result | Gate |
|---|---|---|
| Weight head | CUDA held-out relative error 0.597 vs "constant" 0.421 | fail |
| Bridge | identical accuracy to the shuffled and text controls; loss **NaN** from step 250; trained weights all NaN | fail |
| Adapter | held-out preference accuracy 0.75 vs base 0.80 (20 held-out pairs, 2 learners) | fail |
| Value model (no gate) | leave-one-learner-out Spearman: features 0.40, hidden states 0.30 (25 fully checked rows, 10 learners; several learners have fewer than 3 rows, so their correlation is undefined) | — |

## Bugs found by investigating the failures (the user's instruction: investigate implementation bugs, do not weaken gates)

1. **Bridge NaN.**
   - **Symptom:** at initialisation the loss was finite (0.51), but every gradient was non-finite, including the output scale's (`dbg_bridge.py`). So the NaN came from backpropagating through the frozen model into the soft tokens.
   - **Cause:** two kinds of exactly-zero input vector: the zero-initialised soft tokens (scale 0) and the zero padding. The CUDA backend's backward pass through the model's normalisation turns them into NaN. The same test passed on the Mac.
   - **Fix:** a soft token = the embedding of a fixed token ("\n") + the bridge output, so it is exactly that token at initialisation, never zero. Padding is the eos embedding.
   - **Effect:** gradients are finite afterwards. The design is unchanged: the bridge's contribution still starts at zero.
2. **Weight-head gate baseline leaked the evaluation data.** The "constant edit" baseline was the mean coefficients of the *evaluated* items, so it was fitted on the test learners. The preregistered constant edit is a learned constant (7SF's C1 analogue), i.e. the training mean, the head's own `c_const`. The gate now uses the training mean, and the eval-fitted constant is reported as an oracle only. The gate rule itself is unchanged.

**Adapter:** no implementation bug found. The reference log-probabilities are taken with the adapter off, the policy starts at the reference, and the loss falls (0.20). With 111 training pairs and 20 held-out pairs, its failure is reported as is and it is not retrained.

## Rerun
`t2_pipeline.log`: weight head, bridge (smoke, then full) and value model, under the same caps and gates.
