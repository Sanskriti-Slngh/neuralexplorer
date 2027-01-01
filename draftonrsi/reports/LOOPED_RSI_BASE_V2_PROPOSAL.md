# Base learner v2: a proposal to fix the looped base while keeping the RSI architecture (2027-01-01, for review; nothing built)

**Evidence:** `reports/LOOPED_RSI_S1_DIAG_REPORT.md`, with S1 (Gate B) in `reports/LOOPED_RSI_S1_PLAN.md` §9.

**Fixed constraints:**
- D1 is unchanged: no development or confirmation data in training;
- no GPU spend, training or S2 without approval;
- the separate-process verifier comes before S2.

## What has to be fixed (evidence → cause)

| finding (measured) | what it implies |
|---|---|
| The backbone solves 1.7% of *familiar* ARC-AGI-1 examples with their own embeddings, and 7.8% of familiar ARC-Mini examples (halting step). | The base never became a working solver. Gate B failed upstream of adaptation. |
| Each ARC-AGI-1 (task, augmentation) row was drawn about 3 times; 58% of ARC-Mini rows were never updated. Own rows barely beat the averaged row on most tasks. | The per-(task, augmentation) lookup table spreads the conditioning signal too thin. The trunk cannot learn to *use* task codes that are barely trained. |
| The table has no rows for unseen tasks, so Gate B had to start from the mean row (A0 0/200). | Under D1, a lookup table cannot condition on a new task at all. Deployment relies wholly on 100-step test-time adaptation from a meaningless start. |
| Exact accuracy is flat from loop 2 to 16; loss rises at every loop; the Q-head halts early on wrong answers. | The recursion does not refine. Likely cause (hypothesis): in training, the prefix row is updated at every supervision step on the same example, so the trunk learned dynamics that assume a changing prefix. This directly undermines the RSI hypothesis, which needs informative per-loop trajectories. |
| Training loss 0.32 vs evaluation 0.6–1.25 on the same examples. | Same hypothesis: the training loss is measured with a row fitted to the example mid-draw. Training metrics did not measure capability. |
| Gate B's adaptation (16 positions, one shared vector, different augmentations) is never the best condition. First-position vectors with matched augmentations lower held-out loss by about 30% (1.70 → 1.15). Per-augmentation vectors fit demonstrations exactly (8 of 80) but with 0 held-out exact. | The mismatch is real but secondary. Test-time adaptation can fit examples but cannot make the trunk generalise. |
| All grids are padded to 31×31 (961 tokens). ARC-Mini is at most 10×10 and was half of training. | Most of the compute on the easier half of the data was spent on padding. |

## The proposal: keep the architecture, replace task conditioning and the training signal

**Kept unchanged:**
- the TRM-lite looped trunk: weight-shared block, H/L cycles, deep supervision, ACT carry, EMA, stablemax loss;
- the prefix as the task-conditioning interface, which stays the object the improvement head edits and the verifier keeps or reverts;
- the improvement head and its inputs (demonstrations, per-loop states, predictions, past edits);
- the held-out-demonstration verifier with V/E roles, built as a separate process before S2;
- the discrete feedback whitelist, Gate B (≥ 8% pass@2, A1 > A0) and its protocol.

**Changes to the base learner:**

1. **An amortised demonstration encoder replaces the per-(task, augmentation) table.**
   - The prefix becomes phi0 + Enc(visible demonstrations) at position 0, the first-vector format, which did best in the adaptation comparison.
   - Enc is a small shared network: 2 blocks of the trunk's block type over each (input, output) pair at its real size, mean-pooled over pairs.
   - Every training draw trains the same encoder, instead of one of 224,000 rows. It conditions on *new* tasks by construction, which D1 requires.
   - There is no 230 MB table, and checkpoints become small.
   - Nearest prior work: the Latent Program Network (an encoder to a task latent, refined at test time by gradient steps on that latent; Bonnet & Macfarlane, 2024). I would read the paper before building and cite only what it shows.
2. **The training objective is the deployment protocol: leave one pair out.**
   - For a sampled task and augmentation, one pair is the target and the others are encoded; the loss falls on the target.
   - This is the same split Gate B and the S2 verifier use, so training measures the capability we deploy. It is D1-compliant, using only ARC-AGI-1 training tasks and ARC-Mini base.
3. **The prefix is fixed within an example during training.**
   - Training and evaluation then run identical dynamics. This removes the cause hypothesised for the loop drift and the train/eval gap.
   - Success criterion, measured not assumed: exact accuracy at loop 16 ≥ at loop 2 on the probe sets.
4. **Test-time refinement, aligned with what won:** starting from Enc's vector, refine first-position vectors, optionally one per augmentation, on the visible demonstrations, using the *same* augmentations for adaptation and voting. This is A1 in Gate B and the fast-weight layer under the RSI loop; the persistent edits remain on the trunk and encoder.
5. **Size-bucketed sequences, on-the-fly augmentation:**
   - Sides 11/16/21/31, with 2-D (row, column) positions so that one model serves every bucket.
   - Augmentation ids are no longer needed, so augmentations are unlimited and free.
   - This is the main cost lever for the easier half of the data.
6. **Halting:** report and gate on the deployable halting step. The Q-head target stays TRM's ("exact at this step"); calibration (exact at halt vs at loop 16) is logged as a probe.
7. **Capability probes during training, with kill rules:**
   - Every N steps, on small fixed probe sets:
     - (i) leave-one-pair-out exact on 32 ARC-AGI-1 training tasks;
     - (ii) exact on ARC-Mini held-out instances;
     - (iii) the per-loop exact and loss curve;
     - (iv) halting calibration.
   - Training stops on its own if the probes stall (thresholds set in the preregistration), so a long run can't repeat the S1 failure unnoticed.
   - For (ii), ARC-Mini v3 `base_val` is the candidate. It holds held-out instances, probably of the base generator families, so it tests new instances of familiar rule types, not unfamiliar rules. Using it needs your decision.

**Not proposed:**
- **Keeping the table and training longer:** closest to TRM, but it still cannot condition on unseen tasks under D1.
- **TRM's protocol of pretraining on development demonstrations:** it changes D1.
- **Bigger models, or other optimizers:** not supported by the evidence and outside the constraints.

**Honest expectation:**
- TRM's strong ARC-AGI-1 numbers rely on training with the evaluation tasks' demonstrations, which D1 forbids.
- Encoder-based methods without that have, as far as I know, reported much lower ARC-AGI-1 scores. I'll check the numbers from the papers before the stage gates are set.
- Gate B's 8% floor may be hard under D1. The stages below find that out cheaply first.

## Stages (each needs your approval; gates and thresholds to be preregistered)

| stage | what | compute | gate (proposed; your call) |
|---|---|---|---|
| V0 | Build on the Mac: encoder, leave-one-pair-out sampler, bucketing with 2-D positions, the fixed-prefix training path, probes, tests, a synthetic end-to-end run. No real training. | ~0.5 h Mac | Tests pass; the synthetic run trains, resumes and evaluates |
| V1 | **Functional-learner check on the Mac:** ARC-Mini base only, side-11 bucket, d = 256. | 1–2 h Mac (estimate; a side-11 step is ~7× cheaper than side 31) | Held-out ARC-Mini instances (probe ii) ≥ 0.3 exact at the halting step; loop-16 exact ≥ loop 2; Q-head calibrated |
| V2 | GPU: 10-minute profile, then ARC-AGI-1 training + ARC-Mini base, bucketed, with probe-based kill rules. | ~3–8 4090-h, ~$1.5–4 (wide until profiled) | Gate A (familiar): leave-one-pair-out exact on ARC-AGI-1 training probes ≥ 0.3; then **Gate B unchanged** on the 200 development tasks |
| V3 | Separate-process verifier service (already designed), then S2 as planned. | per the S2 budget | as in the RSI plan |

**Why this order:** V1 tests on the Mac, in 1–2 hours, whether the redesigned learner can learn puzzles and generalise to held-out instances with loops that help. That is the property S1 lacked. Only then is GPU money spent, and the S2–S4 re-budget is redone with V2's measured costs.

## Decisions needed from you

1. Approve the direction: encoder plus leave-one-pair-out plus a fixed prefix within an example, with the trunk and RSI components unchanged.
2. Approve V0 (Mac build, no training).
3. Decide whether ARC-Mini v3 `base_val` may be used as the held-out probe in V1.
4. Set the V1 and Gate A thresholds (proposed: 0.3).
