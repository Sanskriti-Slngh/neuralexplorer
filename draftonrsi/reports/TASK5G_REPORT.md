# Task 5G: discovery of unfamiliar compositional rules

Continued from `8773c75`, using the Task 5F Phase B encoder and the unchanged Task 5D backbone. The implementation and preregistered criteria were pushed before any 5G run (`5313ad9`; `configs/task5g_prereg.json`). Outputs are in `runs5g/`.

All previous checkpoints are untouched. The 5D checkpoint's SHA-256 and the 5F encoder's hash prefix were checked at every model build.

## Summary: unsuccessful

The model cannot discover the four unfamiliar rules zero-shot, and none of the three adaptation arms learned them within 32 updates.

| | zero-shot | encoder only (frozen backbone) | encoder + rank-4 LoRA | full fine-tuning (ceiling) |
|---|---|---|---|---|
| unfamiliar exact after 32 updates (mean of 3 seeds) | 0.000 | 0.001 | 0.000 | 0.000 |
| familiar exact after 32 updates (initial 0.965) | 0.965 | 0.126 | 0.022 | 0.348 |
| criterion: unfamiliar ≥ 0.70 | – | fail | fail | fail |
| criterion: ≥ 20-point gain over zero-shot | – | fail | fail | fail |
| criterion: familiar retention within 5 points | – | fail | fail | fail |

**Every rule fails in every arm.** After 32 updates, the per-rule exact for ROT180, ROT270, TRANSPOSE and ANTITRANSPOSE is between 0.000 and 0.004 in all arms and all seeds.

## 1. Setup

- **Unfamiliar rules:**
  - ROT180;
  - ROT270 (counter-clockwise);
  - TRANSPOSE, O[r, c] = G[c, r];
  - ANTITRANSPOSE, O[r, c] = G[H−1−c, W−1−r].

  Each is a composition of the familiar primitives, for example TRANSPOSE = FLIPH∘ROT90 (tested). They are given only as demonstrations and query inputs: no IDs, target embeddings or programs.
- **Semantic uniqueness:** every unfamiliar-rule grid (demonstration inputs and query) has **8 pairwise-different D4 images**. So a single demonstration identifies its rule among all 8 D4 symmetries, familiar or new, and the 8 possible answers differ. Ambiguous grids are excluded.
- **Fresh, mutually disjoint sets**, excluding every earlier evaluation grid (5,944 excluded hashes in total):
  - **unfamiliar final** (316 episodes): 32 square and 32 rectangular counterfactual groups over the 4 new rules, plus 60 verified pairing-dependent episodes covering all 6 new pairs;
  - **familiar final** (228): the Task 5F generator;
  - **ADAPT-VAL** sets, used only for choosing learning rates.
- **Adaptation arms** (every run starts from the identical Phase B weights, verified by identical outputs at update 0, and uses query loss only):

  | arm | what trains | trainable parameters |
  |---|---|---|
  | enc | encoder only, backbone frozen | 76,736 |
  | lora | encoder + rank-4 LoRA on every backbone linear (B = 0 at start); the base weights were verified unchanged | 93,120 |
  | full | encoder + all backbone weights | 486,278 |

- **Adaptation batch** (32, fresh grids, identical across arms for a seed): 24 unfamiliar-rule episodes (6 per rule; square and rectangular; 1 or 3–4 demonstrations) plus 8 familiar replay episodes.
- **Optimiser:** AdamW with a constant rate, no weight decay, clip 1.0.
- **Measurement:** after 0, 1, 2, 4, 8, 16 and 32 updates, on 3 seeds (different adaptation streams).

## 2. Phase A: zero-shot (fresh unfamiliar final set, loop 2)

| rule | exact | cell (true dims) | dims | fg precision / recall | the prediction equals… |
|---|---|---|---|---|---|
| ROT180 | 0.000 | 0.409 | 0.578 | 0.31 / 0.32 | ROT90's answer 0.86, FLIPV's 0.10, FLIPH's 0.04 |
| ROT270 | 0.000 | 0.415 | 0.974 | 0.33 / 0.33 | ROT90's 0.87, FLIPV's 0.08 |
| TRANSPOSE | 0.000 | 0.440 | 0.987 | 0.35 / 0.35 | ROT90's 0.93 |
| ANTITRANSPOSE | 0.000 | 0.452 | 0.987 | 0.35 / 0.35 | ROT90's 0.90 |
| **all** | **0.000** | 0.429 | 0.877 | 0.33 / 0.34 | – |

**Other subsets:**
- Square and rectangular groups: 0.000 each.
- Pairing-dependent: 0.000, against an unordered baseline of 0.458.
- Loops 1, 2 and 4: 0.000 each.
- The familiar final set scores 0.965 with the same model.

**Dimensions are partly right but meaningless.** On rectangular grids, ROT180's dims are only 0.17 right: the model swaps H and W as ROT90 would. The other rules happen to share ROT90's shape change (dims ≥ 0.95).

**Latent representations:**
- **Norms:** 12.5 for unfamiliar episodes and 11.1 for familiar ones.
- **Every unfamiliar rule's vectors sit next to the ROT90 embedding:** 2.7–4.0 from it, against 15–19 from COPY, FLIPH and FLIPV. ROT90 is the nearest embedding for 87–96% of episodes.
- **The four new rules are not separated from each other:** their mean vectors are 0.4–1.7 apart. For comparison, the familiar rules' mean vectors are 12.1–17.4 apart, and each familiar rule's within-rule spread is 0.8–3.1.

**What this shows:** the encoder recognises "some rotation or reflection that is not a flip along one axis" and maps it to the only such element it knows, ROT90. It has no distinct representation for the new relationships, and the backbone has no execution for them.

## 3. Phase B: adaptation

**Learning-rate selection** (ADAPT-VAL; preregistered grid; seed 0, 32 updates):

| arm | lr | unfamiliar validation exact | familiar validation exact |
|---|---|---|---|
| enc | **1e-3**, 3e-3, 1e-2 | 0, 0, 0 | 0.066, 0.026, 0.000 |
| lora | **1e-3**, 3e-3, 1e-2 | 0, 0, 0 | 0.013, 0, 0 |
| full | **1e-4**, 3e-4, 1e-3 | 0, 0, 0 | 0.425, 0.206, 0.000 |

Unfamiliar accuracy was 0 everywhere, so the preregistered tie-break (higher familiar accuracy) chose the bolded rates.

**Main runs** (final sets; mean of 3 seeds):

| updates | 0 | 1 | 2 | 4 | 8 | 16 | 32 |
|---|---|---|---|---|---|---|---|
| enc: unfamiliar exact | 0 | 0 | 0 | 0 | 0 | 0 | 0.001 |
| enc: familiar exact | 0.965 | 0.273 | 0.421 | 0.327 | 0.197 | 0.135 | 0.126 |
| lora: unfamiliar exact | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| lora: familiar exact | 0.965 | 0.273 | 0.421 | 0.323 | 0.181 | 0.073 | 0.022 |
| full: unfamiliar exact | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| full: familiar exact | 0.965 | 0.851 | 0.681 | 0.692 | 0.645 | 0.577 | 0.348 |

**Unfamiliar cell accuracy** (true dimensions, mean of 3 seeds):

| arm | update 0 | update 1 | update 4 | update 16 | update 32 |
|---|---|---|---|---|---|
| enc | 0.429 | 0.421 | 0.424 | 0.430 | 0.436 |
| lora | 0.429 | 0.421 | 0.423 | 0.421 | 0.438 |
| full | 0.429 | 0.429 | 0.428 | 0.424 | 0.424 |

It is flat: there is **no learning signal even at the cell level**.

**Memorisation control:** exact on the most recent adaptation episodes the models had trained on was 0.000 (enc), 0.000 (LoRA) and 0.003 (full). The models neither learned the rules nor fitted their own adaptation examples.

**What adaptation did instead:**
- Unfamiliar-rule outputs moved from "ROT90's answer" to matching no transformation: "none" was 0.84–0.92 for enc, 0.96–0.99 for LoRA and 0.78–0.87 for full (seed 0).
- Familiar outputs were damaged. For enc and LoRA, every familiar rule except ROT90 fell to 0, and ROT90 fell to 0.07–0.19.
- Full fine-tuning at its smaller rate kept the most (COPY 0.56, FLIPH 0.74, FLIPV 0.27, ROT90 0.07 at seed 0).

**Why familiar accuracy collapsed after one update:**
- A constant-rate AdamW step moves every trainable weight by about the learning rate in its first step, regardless of the gradient's size, and the preregistered protocol had no warm-up.
- For the encoder at 1e-3, that one step shifts the rule vectors enough to break exact execution.

## 4. Interpretation

- **No zero-shot discovery.** The learned relationship representation recognises the familiar relationships (Task 5F) but **does not extend to their compositions**. All four new rules collapse onto the nearest familiar element, ROT90.
- **Few-step adaptation fails in every arm, including the full-weight ceiling.**
  - The backbone has never executed ROT180, ROT270 or the diagonal reflections.
  - Learning a new execution took thousands of steps in Task 5D: its criteria were first met at step 6,000.
  - 32 updates of 24 unfamiliar episodes (768 in total) is two orders of magnitude less. Even the full-weight ceiling shows no change in unfamiliar cell accuracy.
- **Familiar-rule retention also fails.** With the selected constant rates and no warm-up, the very first update damages the familiar rules despite the 25% replay.
- **The failure is the same for every rule and shape.** It is not one weak case.
- **Not tested** (outside this protocol):
  - more updates;
  - warm-up or smaller encoder and LoRA rates (the preregistered grid's lowest encoder/LoRA rate was 1e-3);
  - adaptation episodes that pair each new rule with its familiar decomposition;
  - any mechanism that composes familiar rule vectors.

## 5. Budget

| ledger | cap | used |
|---|---|---|
| profile (`runs5g/gpu_ledger_profile.json`) | 120 s | 3.1 s |
| zero-shot evaluation (`runs5g/gpu_ledger_eval.json`) | 300 s | 1.8 s |
| training (`runs5g/gpu_ledger_train.json`): learning-rate selection (9 runs × 32 updates) + main (9 runs × 32 updates), including their in-process evaluations | 900 s (15 GPU-min) | **77.0 s** |

- **Actual adaptation compute** (update steps only): about 0.024–0.027 s per update in every arm, or about 0.8–0.9 s per 32-update run.

  | arm | trainable parameters |
  |---|---|
  | enc | 76,736 |
  | lora | 93,120 |
  | full | 486,278 |

- **Not in the ledgers (CPU):** unit tests (104 in the suite, about 51 s, once, plus the 5G file, 1.4 s) and timing the set construction (about 1 s).

## 6. Artefacts

- **Phase A:** `runs5g/zeroshot.json` (per rule, D4 output confusion, loops, latents) and `runs5g/profile.json`.
- **Phase B selection:** `runs5g/select.json`.
- **Phase B main:** `runs5g/adapt.json` (9 runs with curves at every update count, per rule, compute, memorisation control, and a summary with criteria).
- **Checkpoints:** `runs5g/ckpt/{enc,lora,full}_seed{0,1,2}.pt`, each after 32 updates, with encoder, LoRA factors or full backbone, and optimizer state (23 MB).
- **Data use:** synthetic grids only, with no ARC data, no recurrence changes, no learned update generator, no verifier, and no new operation embeddings or representation targets.
