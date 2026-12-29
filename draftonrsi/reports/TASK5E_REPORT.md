# Task 5E: demonstration-conditioned rule induction

Continued from `8578e03`. The implementation and preregistered criteria were pushed before training (`8b5cf31`; criteria in `configs/task5e_prereg.json`). Outputs are in `runs5e/`.

The Task 5D checkpoint `runs5d/ckpt/step040000.pt` is preserved. Its SHA-256 (`852a0e42…f7f3`) was checked before and after every stage and is unchanged.

## Summary: unsuccessful in every arm

No arm learned to infer the operation from demonstrations.

**Final fresh set** (128 counterfactual groups = 512 episodes, plus 120 pairing-dependent episodes; scored once, after all training; loop 2):

| arm / reference | overall exact | COPY | FLIPH | FLIPV | ROT90 | complete group | changed rule, given correct | no demonstrations |
|---|---|---|---|---|---|---|---|---|
| criterion | ≥ 0.90 | ≥ 0.80 | ≥ 0.80 | ≥ 0.80 | ≥ 0.80 | ≥ 0.75 | ≥ 0.85 | ≤ 0.25 |
| explicit operation token (5D backbone; reference) | 0.986 | 1.000 | 1.000 | 0.977 | 0.969 | 0.945 | 0.986 | – |
| no token, no demonstrations (reference) | 0.250 (always outputs FLIPH) | 0 | 1.000 | 0 | 0 | 0 | – | 0.250 |
| **frozen backbone + encoder (primary)** | **0.213** | 0.000 | 0.008 | 0.000 | 0.844 | 0.000 | 0.006 | 0.027 |
| joint fine-tuning (preregistered: run because frozen failed on the monitor set) | 0.209 | 0.000 | 0.000 | 0.000 | 0.836 | 0.000 | 0.000 | 0.014 |
| scratch (same episodes and steps as frozen) | 0.010 | 0.008 | 0.008 | 0.016 | 0.008 | 0.000 | 0.000 | 0.010 |

- **Criteria:** every arm fails four of the five. They pass only "no demonstrations ≤ 0.25", trivially.
- **Frozen and joint:** both collapsed to one rule. They recognise ROT90 and nothing else.
- **Scratch:** it learned neither rule selection nor execution.
- **Learning curves had flattened:** frozen was flat at 0.227–0.234 from step 5,400; joint at 0.23–0.24 throughout; scratch at 0–0.02.

## 1. What was built

- **DemoEncoder** (`srsi_model/rule_encoder.py`, 76,736 parameters):
  - **Input:** the demonstration pairs **only**. Each cell is a token carrying colour, role (input or output), pair index and a fixed 2D sinusoid.
  - **Architecture:** a learned [RULE] token, then 2 pre-norm blocks at width d = 64 (the backbone's Block class).
  - **Output:** an unconstrained linear projection to a 128-d **continuous** rule vector, with no classifier and no selection among existing embeddings. The output bias starts at the mean of the four 5D operation embeddings.
- **Backbone input:** the query, the canvas, the size token and **one conditioning token whose embedding is the rule vector**. This is the slot the 5D operation token used.
- **Isolation:** neither part receives an operation ID, the query target or metadata (tested).
- **Equivalence check:** putting `op_embed[a]` into the rule slot reproduces the explicit-token outputs exactly (tested).
- **Frozen arm:** the backbone hash was identical before and after training. Backbone parameters received no gradient, while gradient reached the rule vector and every encoder parameter:

  | | step 20 | middle | final |
  |---|---|---|---|
  | rule-vector gradient norm | 1.40 | 0.16 | 0.11 |

- **Training:** AdamW (0.9, 0.95), with 5% warm-up then cosine decay to 5% of the peak; no weight decay; clip 1.0; the 5B per-example loss at loop 2.

  | arm | encoder lr | backbone lr |
  |---|---|---|
  | frozen | 1e-3 | – (frozen) |
  | joint | 3e-4 | 1e-4 |
  | scratch | 1e-3 | 1e-3 |

## 2. Data

**General:** COPY, FLIPH, FLIPV and ROT90; sides 2–6; canvas 6; 3–4 demonstrations.

**Uniqueness:** every demonstration input and query has four pairwise-different outputs. So one demonstration identifies the operation, and the four possible query answers differ.

**Counterfactual groups:** identical demonstration inputs and query, with demonstration outputs from each of the four operations.

**Pairing-dependent episodes:**
- **Construction:** for an operation pair (a, b), the four demonstration inputs form orbits of h = a⁻¹∘b (two 2-orbits, or one 4-orbit of square grids for COPY/ROT90).
- **Effect:** the *unordered* inputs and outputs are consistent with both a and b; only the pairing identifies the operation.
- **Verification:** every such episode is checked by brute force, with all six operation pairs covered.

**Training batches** (32, fresh every step):
- 4 counterfactual groups (16 episodes);
- 12 singles (3 per operation);
- 4 pairing-dependent episodes.

Monitor and final grids are excluded from training (tested).

**Exposure** (`runs5e/exposure.json`):

| arm | stream steps | presentations | unique episodes |
|---|---|---|---|
| frozen | 1–9,000 | 288,000 | 288,000 (on 180,000 unique input sets; a group's 4 members share inputs) |
| joint | 1–5,000 (the deterministic stream restarted) | 160,000 | **0 new**: all are repeats of frozen's first 5,000 steps |
| scratch | 1–9,000 | 288,000 | the identical episodes to frozen (matched exposure) |

## 3. Demonstration-use diagnostics (final set, loop 2)

| condition | frozen | joint | scratch |
|---|---|---|---|
| demonstrations removed | 0.027 | 0.014 | 0.010 |
| demonstrations shuffled (pairing deranged) | 0.154 | 0.135 | 0.010 |
| mismatched demonstrations (another group, op + 1): answers the demonstrated op | 0.211 | 0.213 | 0.010 |
| mismatched: answers the original op | 0.000 | 0.004 | 0.010 |
| changed rule within group: output changes, given correct | 0.991 | 1.000 | – |
| changed rule within group: new answer correct, given correct | 0.006 | 0.000 | – |

**Reading the frozen and joint arms:**
- The outputs do depend on the demonstrations: they change when the rule changes, and they follow mismatched demonstrations about as often as ROT90 is the demonstrated op.
- But the only distinction drawn is ROT90 vs not-ROT90.
- "Given correct" is almost always a ROT90 member, and changing away from ROT90 gives a wrong answer.

**Loops 1 and 4** (diagnostic only):

| arm | loop 1 | loop 2 | loop 4 |
|---|---|---|---|
| frozen | 0 | 0.213 | 0.123 |
| joint | 0 | 0.209 | 0.189 |
| scratch | 0 | 0.010 | 0 |
| explicit token | 0 | 0.986 | 0.537 |

**Foreground precision / recall** at loop 2:

| op | frozen | joint |
|---|---|---|
| COPY | 0.56 / 0.55 | 0.82 / 0.62 |
| FLIPH | 0.35 / 0.37 | 0.43 / 0.39 |
| FLIPV | 0.42 / 0.43 | 0.55 / 0.47 |
| ROT90 | 0.90 / 0.91 | 0.92 / 0.89 |

The non-ROT90 outputs are wrong grids, not another operation executed cleanly.

## 4. Pairing-dependent episodes (reported separately)

**Unordered baseline:** every final pairing episode is consistent with exactly 2 operations when the pairing is ignored. So the best policy that ignores the pairing, but can execute the operations, scores an expected **0.500**.

| | frozen | joint | scratch | explicit token |
|---|---|---|---|---|
| exact | 0.167 | 0.192 | 0.000 | 0.992 |
| advantage over the 0.500 unordered baseline | −0.333 | −0.308 | −0.500 | – |
| by pair: COPY/FLIPH, COPY/FLIPV, COPY/ROT90, FLIPH/FLIPV | 0 for all four | 0.05, 0.05, 0, 0 | 0 | – |
| by pair: FLIPH/ROT90, FLIPV/ROT90 | 0.45, 0.55 | 0.45, 0.60 | 0 | – |
| re-pairing the same inputs and outputs: prediction changes | 0.433 | 0.392 | 0.000 | – |
| re-paired: follows the other op | 0.117 | 0.142 | 0.017 | – |
| re-paired: follows the other op, given the original was correct | 0.000 (n = 20) | 0.000 (n = 23) | – | – |

**Re-pairing does not reliably change the inferred rule in any arm.** The ROT90-pair successes (about 0.5) are the collapsed "answer ROT90" policy being right when the true op is ROT90.

## 5. Rule-vector diagnostics (diagnostic only; not constrained)

Pretrained 5D operation embeddings: norms 12.0, 12.7, 10.7 and 12.7; mean pairwise distance 16.7.

| arm | mean rule-vector norm | distance between per-op mean vectors | within-op spread | nearest embedding is the true op |
|---|---|---|---|---|
| frozen | 19.8 | 9.4 | 4.5 | 0.46 |
| joint | 20.4 | 10.7 | 5.3 | 0.46 |
| scratch | 29.7 | **0.0** (the vector is constant) | 0.07 | 0.25 |

**Mean distance to the [COPY, FLIPH, FLIPV, ROT90] embeddings, frozen arm:**
- true COPY, FLIPH and FLIPV episodes: [20.5, 25.1, 20.8, 21.5], **identical to one decimal** for all three;
- true ROT90 episodes: [19.2, 21.5, 19.8, **15.8**].

The joint arm is the same.

**What this shows:**
- The encoder maps all COPY, FLIPH and FLIPV demonstrations to the **same** vector, and ROT90 demonstrations to a different one.
- ROT90 is the only operation that changes the output shape (for non-square inputs), and that difference is visible without comparing cell contents.
- The encoder learned that cue and **no cell-level input–output correspondence**.
- Its vectors lie about 1.6 times farther from the origin than the operation embeddings, outside the region where the frozen backbone was trained.
- **Scratch arm:** its rule vector is constant, and the gradient reaching it was about 0 throughout. That backbone never came to rely on the conditioning token.

## 6. Why it failed (evidence, and what was not tested)

**Evidence:**
1. The encoder separated only the shape cue. Distinguishing COPY, FLIPH and FLIPV needs, for each pair, an aligned comparison of input and output cells (for example out[r, c] vs in[r, W−1−c]). The 2-block, d = 64 encoder did not learn it in 9,000 steps.
2. Through a frozen backbone, the rule vector's only training signal is the query loss. The backbone was trained only at four discrete points of its conditioning space.
   - At initialisation (the mean of the four), the loss was 15.6.
   - The optimiser found the ROT90 basin and stayed there.
   - The rule vectors drifted to about 20 in norm, away from all four points.
3. **Joint fine-tuning** reduced the training loss (0.6–0.9) without changing the monitor accuracy. It replayed already-seen episodes (§2), started from the collapsed encoder, and adapted the backbone around the collapsed rule rather than escaping it.
4. **Scratch** learned neither execution nor selection in matched exposure, so the 5D pretraining is not the obstacle. Without it, nothing was learned at all.

**Not tested** (budget, and the instruction not to add arms):
- a larger or differently structured encoder (for example, explicit per-pair input–output cross-attention);
- an auxiliary or contrastive objective on the rule vector;
- a curriculum from the explicit token to the rule vector;
- longer training.

None of these is concluded here.

## 7. Budget

| ledger | cap | used |
|---|---|---|
| profile (`runs5e/gpu_ledger_profile.json`) | 120 s | 2.4 s |
| training (`runs5e/gpu_ledger_train.json`): frozen 9,000 steps (197 s of training steps), joint 5,000 (121 s), scratch 9,000 (217 s), including monitoring and checkpoints | 900 s (15 GPU-min) | **542.7 s** |
| final evaluation (`runs5e/gpu_ledger_eval.json`) | 300 s | 11.2 s |

- **Not in the ledgers (CPU):** unit tests (95 in the suite, about 50 s, run once with the full suite plus once for the new file); the rule-vector diagnostic on the monitor set (a few seconds); and the exposure count (22.1 CPU-s).
- **Joint arm tracking:** it was started as a detached shell job instead of a tracked background task; its GPU time is in the training ledger as usual.

## 8. Artefacts

- **Training logs:** `runs5e/train_{frozen,joint,scratch}.json` (monitor curves, gradient-flow samples, backbone hashes, monitor criteria) and `*_stdout.log`.
- **Final evaluation:** `runs5e/final_eval.json` (all arms and references).
- **Exposure:** `runs5e/exposure.json`.
- **Checkpoints:** `runs5e/ckpt/{arm}_step*.pt` and `{arm}_final.pt`, each with encoder, backbone and optimizer state (12 files, 55 MB).
- **Data use:** synthetic grids only, with no ARC data, no new operations, no recurrence changes, no generator, no verifier and no recursive updates.
