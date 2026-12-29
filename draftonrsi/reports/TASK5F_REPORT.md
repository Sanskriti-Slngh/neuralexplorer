# Task 5F: scaffolded relationship learning

Continued from `3ee2cf9`. The implementation, gates and preregistered criteria were pushed before training (`403d4fd`; `configs/task5f_prereg.json`). Outputs are in `runs5f/`.

All previous checkpoints are untouched. The Task 5D checkpoint's SHA-256 (`852a0e42…`) was checked before and after every stage, and the frozen backbone's state hash was identical before and after both phases.

## Summary: success on all preregistered criteria, in both phases

The **unchanged Task 5E encoder**, the same 76,736-parameter architecture that failed under query-loss training in Task 5E, learned the input–output relationships when supervised directly towards the pretrained operation embeddings (Phase A). The query accuracy then **survived removal of that supervision** (Phase B).

**Final fresh set** (760 episodes, scored once after all training, loop 2, frozen 5D backbone):

| criterion | target | Phase A | Phase B (the last 40% of steps had no representation loss) |
|---|---|---|---|
| nearest-embedding accuracy | ≥ 0.90 | **0.980** | 0.983 (reported, not required) |
| query exact through the frozen backbone | ≥ 0.85 | **0.949** | **0.964** |
| pairing-dependent exact | ≥ 0.80 | **0.925** | **0.950** |
| correct response to re-pairing, given the original was correct | ≥ 0.80 | **0.919** | **0.939** |
| square-only query exact | ≥ 0.85 | **0.957** | **0.961** |
| retention: query exact ≥ max(0.85, Phase A − 0.05) | ≥ 0.899 | – | **0.964** |

**References:** the explicit operation token on the same final set scores 0.992 (1.000 square-only). With no demonstrations, or with shuffled demonstrations, every phase scores 0.25: one constant answer per group, the chance level for matched groups.

## 1. Setup

- **Encoder:** the Task 5E DemoEncoder, unchanged, freshly initialised.
  - **Input:** demonstration pairs only.
  - **Architecture:** 2 pre-norm blocks at d = 64.
  - **Output:** a continuous 128-d rule vector, with no classifier and no selection.
  - **No size increase.**
- **Backbone:** the frozen Task 5D checkpoint, with the original recurrence and positional encoding. It receives the query plus one conditioning token whose embedding is the rule vector.
- **Phase A target:** the frozen 5D operation embedding E[op]. The operation ID is used **only to look up the target**, never as an encoder input (tested).
  - **Loss:** normalised MSE, ‖r − E[op]‖² / ‖E[op]‖².
  - **Optimiser:** AdamW at lr 1e-3, 5% warm-up, then cosine decay to 5% of the peak.
- **Phase B:** continues from the Phase A encoder, on **unseen** stream episodes (stream steps 1,000,001–1,010,000).
  - **Loss:** the 5B query loss + λ·nMSE.
  - **Schedule:** λ falls linearly from 1 to 0 over the first 6,000 steps and is **0 for the last 4,000**; lr 3e-4, warm-up plus cosine.
  - **Constraints:** the backbone stays frozen and the rule vector stays unconstrained.
- **Data:**
  - COPY, FLIPH, FLIPV and ROT90; sides 2–6; canvas 6.
  - Every demonstration input and query has four pairwise-different outputs.
  - **Training batches** (32):
    - 4 counterfactual groups (16 episodes);
    - 12 singles (3 per operation);
    - 4 verified pairing-dependent episodes.
  - **Per group or single:** square-only with probability 0.5 (every grid H = W, so ROT90 keeps the shape and there is no dimension shortcut), and 1 demonstration with probability 1/3 (otherwise 3–4).
- **Evaluation sets:** fresh monitor (196 episodes) and final (760 episodes) sets. Both exclude all **2,517 grids of every earlier evaluation set** (5B review, 5D-R, 5D, 5E) and each other; training excludes all of them (tested).

  Final set:

  | subset | episodes |
  |---|---|
  | mixed-shape counterfactual groups (64 groups) | 256 |
  | square-only counterfactual groups (64 groups) | 256 |
  | single-demonstration episodes | 128 |
  | verified pairing-dependent episodes | 120 |

- **Exposure:**

  | stage | presentations | unique episodes |
  |---|---|---|
  | overfit check | 64 episodes × 150 full-batch steps | 64 |
  | Phase A | 384,000 | 384,000 |
  | Phase B | 320,000 | 320,000, none seen in Phase A |

## 2. Gate 0: overfitting a small balanced set

The check used 64 episodes (16 per operation; half square-only; 1 or 3 demonstrations), representation loss only, full batch.

**Passed at step 150:** nearest-embedding accuracy 1.000, nMSE 0.0014, cosine 0.999. At step 100 it was 0.984 / 0.036. The encoder can represent these relationships, so the architecture investigation path was not needed.

## 3. Learning curves (monitor set, loop 2)

**Phase A:**

| step | nearest | nMSE | query exact | square-only | pairing | re-pairing \| correct | COPY / FLIPH / FLIPV / ROT90 |
|---|---|---|---|---|---|---|---|
| 1,200 | 0.33 | 0.66 | 0.17 | 0.00 | 0.22 | 0.25 | 0.31 / 0.00 / 0.04 / 0.33 |
| 3,600 | 0.76 | 0.31 | 0.59 | 0.50 | 0.50 | 0.44 | 1.00 / 0.55 / 0.31 / 0.49 |
| 6,000 | 0.80 | 0.27 | 0.71 | 0.61 | 0.67 | 0.71 | 0.63 / 0.71 / 0.65 / 0.86 |
| 8,400 | 0.91 | 0.16 | 0.83 | 0.78 | 0.81 | 0.76 | 0.98 / 0.96 / 0.49 / 0.90 |
| 10,800 | 0.98 | 0.035 | 0.95 | 0.95 | 0.89 | 0.94 | 1.00 / 0.96 / 0.94 / 0.92 |
| 12,000 | 0.98 | 0.040 | 0.94 | 0.95 | 0.89 | 0.94 | 1.00 / 0.96 / 0.90 / 0.92 |

Progress was not monotonic: there were dips at steps 6,000 and 8,400, and FLIPV fell to 0.49 at step 8,400. The curve had flattened by the end, and the preregistered A→B gate was met on the monitor set.

**Phase B:**

| step | λ | nearest | nMSE | query exact | square-only | pairing | re-pairing \| correct |
|---|---|---|---|---|---|---|---|
| 1,000 | 0.83 | 0.97 | 0.085 | 0.93 | 0.92 | 0.89 | 0.88 |
| 3,000 | 0.50 | 0.96 | 0.105 | 0.93 | 0.95 | 0.86 | 0.94 |
| 6,000 | 0.00 | 0.96 | 0.148 | 0.93 | 0.94 | 0.83 | 0.90 |
| 7,000 | 0 | 0.90 | 0.272 | **0.80** | 0.80 | 0.78 | 0.89 |
| 8,000 | 0 | 0.97 | 0.173 | 0.96 | 0.95 | 0.89 | 0.94 |
| 10,000 | 0 | 0.985 | 0.182 | 0.96 | 0.97 | 0.89 | 0.94 |

**Behaviour once the supervision is removed:**
- There is one transient drop, at step 7,000 (1,000 steps after λ reached 0): COPY 0.67, FLIPV 0.61.
- It recovered by step 8,000 and held for the final 2,000 steps of pure query-loss training.
- The rule vectors **drift away from the embeddings** (nMSE 0.04 → 0.18) while query accuracy rises slightly. With supervision removed, the backbone accepts nearby but different vectors.

## 4. Final set in detail (loop 2)

**Per operation, all 760 episodes:**

| | COPY | FLIPH | FLIPV | ROT90 |
|---|---|---|---|---|
| Phase A exact | 1.000 | 0.995 | 0.874 | 0.925 |
| Phase B exact | 0.989 | 0.990 | 0.953 | 0.925 |
| Phase A fg precision / recall | 1.00 / 1.00 | 1.00 / 1.00 | 0.96 / 0.97 | 0.98 / 0.98 |
| Phase B fg precision / recall | 1.00 / 1.00 | 1.00 / 1.00 | 0.99 / 0.99 | 0.97 / 0.97 |

**By subset** (query exact; nearest-embedding accuracy in brackets):

| subset | Phase A | Phase B |
|---|---|---|
| mixed-shape groups | 0.961 (0.980) | 0.969 (0.992) |
| square-only groups | 0.957 (0.984) | 0.961 (0.980) |
| single demonstration | 0.930 (0.984) | 0.977 (0.984) |
| pairing-dependent | 0.925 (0.967) | 0.950 (0.967) |

**Counterfactual groups** (all 128 groups):

| | Phase A | Phase B |
|---|---|---|
| complete-group accuracy | 0.844 | 0.867 |
| changed rule: member j correct, given member i correct | 0.959 | 0.965 |
| output changes when the rule changes, given correct | 0.996 | 0.997 |

**Pairing-dependent episodes:**
- **Unordered baseline:** every episode is consistent with exactly 2 operations when the pairing is ignored, so the best pairing-ignorant policy scores 0.500. Phase A scores 0.925 and Phase B 0.950.
- **Re-pairing** the same inputs and outputs (which demonstrates the other operation of the pair):

  | | Phase A | Phase B |
  |---|---|---|
  | prediction changes | 1.000 | 1.000 |
  | follows the other operation | 0.917 | 0.933 |
  | follows the other operation, given the original was correct | 0.919 | 0.939 |
  | re-paired rule vector's nearest embedding is the other operation | 0.975 | 0.975 |

- **By operation pair** (original exact): Phase A 0.85–0.95; Phase B 1.00 for COPY/FLIPH, COPY/FLIPV and FLIPH/FLIPV, 0.95 for FLIPH/ROT90, 0.90 for FLIPV/ROT90, and 0.85 for COPY/ROT90.

**Loops 1 and 4** (diagnostic only; the backbone was trained at loop 2):

| phase | loop 1 | loop 2 | loop 4 |
|---|---|---|---|
| A | 0 | 0.949 | 0.50 |
| B | 0 | 0.964 | 0.40 |

## 5. Latent vectors and representation distances

Pretrained embedding norms are 12.0, 12.7, 10.7 and 12.7, with mean pairwise distance 16.7.

**Rule-vector norm:** 11.7 in Phase A and 11.0 in Phase B. Task 5E's collapsed encoder reached about 20.

**Mean distance to each embedding, by the episode's true operation:**

| true op | Phase A [COPY, FLIPH, FLIPV, ROT90] | Phase B [COPY, FLIPH, FLIPV, ROT90] |
|---|---|---|
| COPY | **0.8**, 17.5, 14.4, 16.3 | **4.8**, 16.1, 13.8, 15.9 |
| FLIPH | 17.6, **0.8**, 16.7, 18.9 | 17.2, **4.9**, 15.9, 17.8 |
| FLIPV | 14.1, 16.7, **1.6**, 14.3 | 14.0, 15.3, **6.2**, 12.7 |
| ROT90 | 16.1, 19.1, 14.6, **1.3** | 16.3, 19.1, 15.6, **2.9** |

**Cosine to the target:** 0.981 in Phase A and 0.898 in Phase B.

So in Phase B the vectors moved about 3–5 units from the embeddings, still far closer to their own operation than to any other. **They are not restricted to the embeddings.**

## 6. Gradient flow (encoder, pre-clip L2 norms by component)

| stage | step | embeddings (colour / role / pair) | block-0 attention | block-1 attention | output projection | losses |
|---|---|---|---|---|---|---|
| A | 20 | 0.03 / 0.03 / 0.03 | 0.16 | 0.16 | 0.71 | – |
| A | 6,020 | 0.41 / 1.41 / 0.33 | **5.27** | 0.91 | 0.05 | – |
| A | 12,000 | 0.23 / 0.52 / 0.21 | 2.17 | 0.45 | 0.05 | – |
| B | 5,020 (λ = 0.16) | 0.10 / 0.83 / 0.10 | 3.38 | 0.24 | 0.36 | query 0.48, representation 0.14 |
| B | 10,000 (λ = 0) | – | 0.17 | – | – | query ≈ 0 |

- **Phase A:** gradient moves from the output projection to the encoder's first attention block, the cell-level comparison, as learning proceeds.
- **Phase B:** at step 10,000 (λ = 0) all gradients are small, because the query loss is about 0.
- **Backbone:** no parameter received gradient in either phase, and its hash is unchanged.

## 7. Interpretation

- **The 5E failure was the training signal, not the encoder's capacity.** The same architecture failed under indirect query-loss training (Task 5E: 0.213) and succeeds with direct supervision of the relationship (0.949).
- **Once learned, the relationship survived the switch to pure query-loss training.** That is the condition the indirect approach in 5E could not reach from scratch.
- **The dimension shortcut is controlled:** square-only groups score as well as mixed-shape ones (0.957 / 0.961).
- **Pairing is used:**
  - pairing-dependent accuracy (0.93–0.95) far exceeds the 0.50 unordered baseline;
  - re-pairing the same inputs and outputs switches the answer correctly 92–94% of the time;
  - shuffled demonstrations give 0.25.
- **Limits:**
  - one seed;
  - curves are not monotonic (Phase A dips; a transient Phase B drop right after λ reached 0);
  - complete-group accuracy is 0.84–0.87; it is not a 5F criterion, but it is above Task 5E's 0.75 threshold;
  - FLIPV and ROT90 are the weakest operations (0.87–0.95);
  - the model is accurate only at loop 2;
  - the four operations are known to the backbone, so no new rules are tested.

## 8. Budget

| ledger | cap | used |
|---|---|---|
| profile (`runs5f/gpu_ledger_profile.json`) | 120 s | 2.6 s |
| training (`runs5f/gpu_ledger_train.json`): overfit gate (3.9 s) + Phase A 12,000 steps (165.1 s of training steps) + Phase B 10,000 steps (238.8 s), including monitor evaluations and checkpoints | 900 s (15 GPU-min) | **427.9 s** |
| final evaluation (`runs5f/gpu_ledger_eval.json`) | 300 s | 13.2 s |

- **Not in the ledgers (CPU):** unit tests (100 in the suite, about 51 s, once, plus the 5F file once, 1.4 s) and timing the set construction (about 1 s).

## 9. Artefacts

- **Gate:** `runs5f/overfit.json`.
- **Training logs:** `runs5f/phaseA.json` and `runs5f/phaseB.json` (curves, gradient flow, monitor results and criteria, backbone check), plus `*_stdout.log`.
- **Final evaluation:** `runs5f/final_eval.json`.
- **Checkpoints:** in `runs5f/ckpt/` (8.2 MB; encoder and optimizer state; the backbone is the unchanged 5D checkpoint):
  - `overfit.pt`;
  - `phaseA_step{03000,06000,09000}.pt` and `phaseA_final.pt`;
  - `phaseB_step{02500,05000,07500}.pt` and `phaseB_final.pt`.
- **Data use:** synthetic grids only, with no new operations, no ARC data, no generator, no verifier and no recursive updates.
