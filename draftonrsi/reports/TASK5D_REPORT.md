# Task 5D: conditional execution with an explicit operation token

Implementation and preregistered criteria were pushed before training (`7a531d9`; criteria in `configs/task5d_prereg.json`). Outputs are in `runs5d/`.

## Summary: success on all preregistered criteria (final checkpoint, no selection)

One shared backbone learned COPY, FLIPH, FLIPV and ROT90, with the operation chosen by a learned conditioning token.

| criterion | target | final (step 40,000) | mean of last 3 evaluations | result |
|---|---|---|---|---|
| exact per operation | ≥ 0.90 each | COPY 1.000, FLIPH 1.000, FLIPV 1.000, ROT90 0.953 | 1.000 / 1.000 / 0.997 / 0.984 | **pass** |
| complete-group accuracy on identical grids | ≥ 0.80 | 0.953 | 0.982 | **pass** |
| token change: follows the new token, given the original was correct | mean ≥ 0.90, minimum pair ≥ 0.80 | mean 0.988, minimum 0.953 | – | **pass** |
| token change: output changes, given the original was correct | mean ≥ 0.95 | 1.000 | – | **pass** |

The final checkpoint, `runs5d/ckpt/step040000.pt` (model and optimizer state), is the candidate starting point for demonstration-based rule induction.

**Caveats** (§6): ROT90 is the weakest and least stable operation. The model is accurate only at its trained loop, loop 2. With the token removed, it falls back to FLIPH.

## 1. Setup

- **Model:** the unchanged looped Transformer, using the original recurrence and the original positional encoding, plus `ModelConfig(n_ops=4)`.
  - The addition is **one extra input token** per sample. Its whole embedding is a learned vector `op_embed[op]`, with no position, colour, role or pair term.
  - **Parameters:** 409,030 → 409,542 (+512).
  - **Initialisation:** the token is built in a forked RNG, so the shared initial weights equal the seed-0 original model (asserted at the start of training).
  - **No transformation is implemented in the architecture.**
- **Code base:** built on `5a46147`. The Task 5D-R commits there only add opt-in recurrence variants; the default, used here, is identical to `edf137c`.
- **Data:**
  - **Grids:** sides H and W each drawn from 2–6; background 0; density 0.3–0.8; 1–3 colours.
  - **Acceptance:** a grid is accepted only if its four outputs are pairwise different.
  - **Op-independence:** grids are drawn **first and without reference to an operation**. Operations are then assigned to batch slots in rotation, 8 of each per batch of 32, so the input distribution is identical for every operation.
  - **Freshness:** new grids every step, and no demonstrations.
- **Training:**
  - 40,000 steps on a 6×6 canvas, with the loss read at **loop 2 only**.
  - AdamW (0.9, 0.95) at lr 1e-3, with 20 warm-up steps and then a constant rate; no weight decay; clip 1.0.
  - The existing per-example loss.
  - Apple M5 GPU.
- **Evaluation:**
  - **Held-out set:** 128 grids, excluded from training, each run under all four tokens.
  - **Frequency:** every 2,000 steps.
  - **Conditions:** the correct token, all 12 ordered token changes, and the token removed.
- **Tests:** `tests/test_task5d.py`, 5 tests; the full suite has 88, all passing. They check:
  - shared initialisation and the parameter difference;
  - the token layout: one token, never counted as canvas or size, with an embedding equal to the op vector;
  - the removed-token path;
  - that grids don't depend on the operation, all four outputs differ, there are no demonstrations, and held-out grids are excluded from training;
  - that targets don't leak into the input;
  - end-to-end conditional training and evaluation.

## 2. Final per-operation execution (held-out grids, loop 2)

| op | exact | exact with true dims | dims | cell | fg precision | fg recall |
|---|---|---|---|---|---|---|
| COPY | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 |
| FLIPH | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 |
| FLIPV | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 |
| ROT90 | 0.953 | 0.953 | 1.000 | 0.998 | 0.999 | 0.995 |

**Confusion of outputs by token:** every token's outputs match its own operation. The only errors are 4.7% of ROT90 outputs, which match *no* operation: near-misses on a cell or two, not a different operation. **No operation was executed in place of another.**

## 3. Changing and removing the token

**Changed token, over the 12 ordered pairs:**
- Given that the original token was answered exactly, the new token is answered exactly in 1.000 of cases for 9 of the 12 pairs, and in 0.953 for the three pairs whose new token is ROT90.
- The prediction changed in 100% of these cases.
- **Note:** by construction, "change the token on grid g" gives the same input as evaluating operation b on g. The informative quantities are the conditional follow rate and the change rate, which show the output depends on the token.

**Removed token:** the model outputs FLIPH's result on 100% of grids, and nothing else.
- Exact against the assigned operation is therefore 0.25 on average: 0 for COPY, FLIPV and ROT90, and 1 for FLIPH.
- That is the best any operation-blind policy can score, which is consistent with the operation not being inferable from the input.
- The no-token default emerged after about 6,000 steps (0.79, then 0.96–1.00 by step 8,000). Before that, removed-token outputs matched no operation.

## 4. Learning curves (held-out exact at loop 2)

| step | COPY | FLIPH | FLIPV | ROT90 | complete group | follows new token |
|---|---|---|---|---|---|---|
| 2,000 | 0.97 | 0.93 | 0.81 | 0.90 | 0.71 | 0.92 |
| 4,000 | 1.00 | 0.99 | 1.00 | 0.88 | 0.88 | 0.97 |
| 6,000 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 |
| 8,000 | 0.98 | 1.00 | 0.92 | 0.84 | 0.77 | 0.94 |
| 12,000 | 1.00 | 0.87 | 0.93 | 0.86 | 0.76 | 0.93 |
| 18,000–36,000 | 1.00 | 1.00 | 0.99–1.00 | 1.00 | 0.99–1.00 | 1.00 |
| 38,000 | 1.00 | 1.00 | 0.99 | 1.00 | 0.99 | 1.00 |
| 40,000 (final) | 1.00 | 1.00 | 1.00 | 0.95 | 0.95 | 0.99 |

- **Criteria first met:** at step 6,000, after 75 s of training.
- **Early dips:** before step 15,000 there were transient drops at steps 8,000, 12,000 and 14,000, mostly in ROT90 (0.84–0.86) and FLIPV.
- **After step 18,000:** stable at or near ceiling.
- **Final evaluation:** a small ROT90 dip (0.95), the same instability at a constant lr of 1e-3 seen in earlier tasks.
- **Not still improving:** the curves are at ceiling.
- **Gradient norms** (pre-clip, mean per interval): block-0 attention was 1.94 at step 2,000, the largest of any group, and fell to 0.009 by the end. The op embedding was 0.053, then 0.0003. Height and width heads were about 0 at the end.

## 5. Interference

**No persistent interference.** All four operations reached ≥ 0.90 together by step 4,000, apart from ROT90 at 0.88, and stayed there apart from transient dips.

- **The dips are fluctuations, not substitutions.** When ROT90 or FLIPV dropped, the errors were near-miss outputs (the confusion matrix's "none" column), not another operation's output.
- **ROT90 is the hardest operation.** It is the slowest to stabilise, the most often in the dips, and the only one below 1.0 at the end.
- **ROT90's extra burden** is plausible: it is the only operation that changes the output shape (W×H), so it must also redirect the size prediction.

## 6. Limits that matter for using this checkpoint as an initialisation

- **Loop dependence:** the final model is exact only at its trained loop.

  | loop | COPY | FLIPH | FLIPV | ROT90 |
  |---|---|---|---|---|
  | 1 | 0.00 | 0.00 | 0.00 | 0.00 |
  | 2 (trained) | 1.00 | 1.00 | 1.00 | 0.95 |
  | 4 | 0.70 | 0.53 | 0.62 | 0.47 |

  The same pattern as Task 5D-R: computation fitted to the supervised loop does not carry over to other loops.
- **No-token default:** with the token removed, the model executes FLIPH. A demonstration-conditioned stage that drops the token will start from a model biased towards FLIPH.
- **The token's parameters:** the checkpoint contains `op_embed`, so it loads strictly only with `n_ops=4`. It can be dropped for a token-free model, which then gets the default above.
- **Scope:** grids up to 6×6, canvas 6 and one seed. Task 5B used sides up to 8, canvas 10 and demonstrations, all of which differ.

## 7. Budget

| ledger | cap | used |
|---|---|---|
| profile (`runs5d/gpu_ledger_profile.json`) | 120 s | 1.8 s |
| training (`runs5d/gpu_ledger_train.json`): 500.5 s of training steps, plus 21 evaluations and 10 checkpoint saves | 900 s (15 GPU-min) | **512.5 s** |

- **GPU vs CPU:** training used the GPU option. The host CPU used for batch generation (about 3 ms per batch) falls inside the GPU-timed run.
- **Not in the ledgers:** unit tests on CPU, about 50 s per full suite, run twice, plus the 5-test file once (about 1 s).

## 8. Artefacts

- **Results:** `runs5d/train.json` (full curves, with per-operation execution metrics, confusion, token-changed and token-removed results, and gradient norms) and `runs5d/train_stdout.log`.
- **Checkpoints:** `runs5d/ckpt/step004000.pt` through `step040000.pt`, every 10%, each with model and optimizer state (47 MB).
- **Profile:** `runs5d/profile.json`.
- **Data use:** synthetic grids only, with no ARC data, no dev or sealed-eval scoring, no demonstrations, no generator, no verifier, and no recurrence changes.
