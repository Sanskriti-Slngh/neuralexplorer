# Step 5: completing the learnable generator. Measured cost, efficiency fixes, training plan, integrated experiment (for review)

**Date:** 2026-12-31. **Branch:** `impl/modelrsi-headroom`. **Companion to:** `UNIFIED_GENERATOR_DESIGN.md` (§4–§10).
- Nothing in this plan has been trained or evaluated.
- The measurements in §1 come from inference-only smoke checks, about 9 minutes of GPU in all (552.5 GPU-s), under my own cap of 600 GPU-s. I raised that cap from 400 after a crash forced a rerun.

---

## 1. Where the 46.5 GPU-s went, and what was fixed

**Source:** `scripts/gen_profile.py`, `results/modelrsi/gen_profile/profile.jsonl`. Every configuration ran on recorded H2 practice runs of the "learning rate too low" learner (C uses "wrong optimizer"), with no training and no evaluation.

| Stage | A: first implementation (= the smoke check), K 4, 3 proposals per reply | G: fixed, full precision, K 6, 1 per reply | H: fixed, 8-bit generator, K 6, 1 per reply |
|---|---|---|---|
| Model load (process start to ready) | 1.7 s, once per server; amortised in a loop | 2.0 s | 2.0 s |
| Prompt prefill | 0.9 s (3,162 tokens) | 0.8 s (2,961 tokens) | 0.7 s |
| Thinking (768 tokens, one sequence) | **25.4 s** (about 30 tokens/s) | **24.8 s** | **14.4 s** (53 tokens/s) |
| Second prefill of prompt + thought | 1.0 s (3,933 tokens, pure repetition) | 0, removed | 0 |
| Per-candidate cache copies | under 0.01 s, but they doubled memory | 0, removed | 0 |
| Candidate decoding | **18.0 s** (4 × 384 tokens; every reply hit the cap) | **16.6 s** (951 tokens in groups of 4) | **9.2 s** (710 tokens) |
| Invalid proposals (tokens wasted) | 4 of 4 replies truncated, 0 valid | 1 of 6 refused | 0 of 6 refused |
| State, parsing, registry, ranking | under 0.02 s | under 0.02 s | under 0.02 s |
| Peak GPU memory | not measured (A); D: 11.2 GB, then out of memory at K 6 | 7.8 GB | 6.7 GB |
| **Total** | **45.4 s** | **42.3 s** | **24.3 s** |

**Why the design's 2–8 s estimate was wrong.** Prefill is cheap: about 3,000 tokens in under 1 s. Autoregressive decoding is the cost. A single-sequence 1.7B model in bf16 decodes at about 30 tokens/s on this Mac: memory bandwidth limits it, because every token reads all 3.4 GB of weights. The estimate ignored decode time.

**Shared-prefix caching was only partly working, and is now fixed** (each fix is tested in `tests/test_gen_tiny.py`):
1. **The prompt was prefilled twice.** The thinking pass computed it, then the candidate pass prefilled prompt + thought again (3,933 tokens). Now the candidates continue from the thinking's own final cache. That cache is trimmed to exactly prompt + thought, and an exact token-accounting test checks it, so nothing is fed twice.
2. **Each candidate got a deep copy of the whole cache.** Batching already merges caches without modifying them, so the copies were removed.
3. **Each generation started from nothing.** The static parts (instructions, operator library, reply format) now come first, and the server reuses their prefill. Example: C reused 1,619 tokens.
4. **Prefill computed vocabulary logits for every prompt token** (about 3,000 × 152,000 values). It now runs only the transformer body.
5. **A running candidate batch was extended,** which copies every cache in it. It is now decoded in separate groups of at most 4. Peak memory fell from 11.2 GB to 7.8 GB, and the out-of-memory failure at K = 6 is gone.

**Two flaws that wasted most of the decoded tokens:**
- **The prompt showed operator ranges but not current values,** so in D and E all 6 candidates "turned on" a checker that was already on. A current-values block fixed that.
- **All candidates came from one shared thought,** so they collapsed onto the same proposal. Each candidate's answer now begins with a different *focus*, rotating over the registry's own tags. That gives 6 distinct candidates per generation, for a few tokens each.

**The thinking budget was not reduced.** The remaining cost is about 25 s of thinking plus about 17 s of candidates at full precision.

**Optional 8-bit generator** (in-memory quantisation of the generator only; the learner is untouched):
- decoding is 1.7× faster, about 24 s per generation;
- the 4-bit version stopped thinking after 2 tokens in its single sample, so 4-bit is not recommended;
- whether 8-bit costs quality is a measurement, which I propose as part of the experiment (§5), not as a default today.

**Remaining speed-ups to consider (none implemented):**
- **Speculative decoding of the thinking** with a small draft model (Qwen3-0.6B, which would need a download). Typically 1.5–2× on single-sequence decoding.
- **Constrained JSON decoding,** to stop wasting tokens on malformed replies.

**One generation is about 1/7 of one practice evaluation** (24–42 s against about 170 GPU-s for one trained 3-concept unit). The budget rule of §6 in the design (generator cost ≤ 5% of verification) does not hold yet. Equal-compute comparisons will therefore count generator tokens, and the generator must earn its cost by needing fewer evaluations.

---

## 2. How the generator will learn to interpret numbers (not just have gradient operators)

**What exists now.** Today numbers reach the model only as a few summary lines of text, plus gradient-derived operators whose arguments it chooses. Step 5 makes numbers an input the network *learns to read*, and trains that reading against what actually happens to the learner.

### 2.1 Numeric bridge ψ (trainable; reuses H1 HyperLoRA's design)

**Input tokens:**
- one token per LoRA module (84) from `system.numeric_snapshot`: the 8×8 sketches of the A and B gradients and 6 statistics, symlog-normalised;
- plus a layer/module embedding and a chunk-time embedding.

**Network:**
- a Perceiver resampler: 16 learned queries, 2 cross-attention blocks, as in `srsi_meta/hyperlora.py`;
- a projection to 16 soft tokens in the backbone's embedding space;
- an output scale initialised at 0 (already implemented: `mrsi/gen/bridge.py`).

**Into the prompt:** the soft tokens are inserted before the EVIDENCE section through `input_embeddings`. `mlx_lm.generate_step` supports this; the batched path needs a small extension. The static prefix stays cacheable, because the soft tokens come after it.

**Stage B1: numeric alignment** (the LLaVA stage-1 analogue; frozen language model; only ψ trained).
- **Loss:** next-token cross-entropy on short answers to questions about the numeric state. Every answer is computed from logged data, never written by hand:
  - *Descriptive* (free labels from the snapshot itself): "which third of the network has the largest gradient?", "is the update-to-weight ratio above 10⁻³?", "did the loss stop falling in the last chunk?"
  - *Predictive* (labels from the run's own future; this is what interpretation means here): "with 6 more updates, will familiar valid rise by more than .05?", "will earlier concepts be forgotten (retention drop > .2)?", "which of {higher lr, lower lr, more replay, no change} gave the best practice outcome from this state?"
- **Controls:**
  - *shuffled numbers:* soft tokens from another state;
  - *text-only:* the same question answered from the current text evidence.
  The bridge counts as reading numbers only if it beats both on held-out learners. This is the test of "learned to interpret", decided before any proposal is judged.
- **Cost:** sequences of about 200 tokens (16 soft + question + answer) through the frozen 1.7B, with gradient checkpointing, about 0.3–0.5 s per step.

**Stage B2:** ψ is tuned jointly with the adapter in 2.4, on proposal outcomes.

### 2.2 Hidden-state value model ω (trainable features plus a Bayesian last layer)
- **Features:**
  - the backbone's final hidden state after [prompt with soft tokens ; candidate], computed with the prefix cached (`llm.embed_job`, already implemented);
  - mapped by a learned projection P (2048 → 64);
  - concatenated with today's descriptor, argument and check features.
- **Model:** a Bayesian linear last layer, as now: online rank-1 updates, lower-bound ranking.
- **Training of P and the prior:** offline, with Gaussian NLL plus within-state pairwise ranking. These are 7SF verifier-2's losses (`srsi_meta/speculative.py:141–148`).
- **Multi-fidelity targets:**
  - *cheap:* the short-run probe's loss change (already computed for diversity, `gen/probe.py`);
  - *expensive:* the full practice gain.
  The value model learns both heads, and the cheap head stands in for most candidates.

### 2.3 Learned structured weight-edit residual R_ψ (H1 HyperLoRA decoding; 7SF conditioning)
- **New operator:** `weights.residual_step@1`, a built-in and level 1.
- **Edit:** ΔW_l = Π_τ(η D_j,l + s_l · R_ψ(tokens_l, FiLM(h)))
  - the same module tokens as the bridge, FiLM-conditioned on the backbone's hidden state for the chosen proposal;
  - each module's latent decoded into one row of A and one column of B (structured: the ARC-lineage fix for per-coordinate failure);
  - s_l initialised at 0, so it is exactly `direction_step` at the start.
- **Reproducibility:** the residual network's parameters are a versioned tensor file pinned by sha256, and every applied delta is logged with its sha256 (as now).
- **Training:**
  - *(a) cheap, hindsight supervision.* The target is the adapter change that the next chunk of real training actually produced, ΔW_{k→k+1}, taken from practice runs. The edit learns where training is heading. 7-PoC-D showed this works with structured decoding (cosine .88) and not per coordinate. The loss is cosine plus magnitude. It is computed on **target minus the mean target across states**, so a constant edit earns nothing: the H1 "generic edit" failure.
  - *(b) expensive, outcome check.* `residual_step` against `direction_step` at equal compute on practice, and kept only if it wins.

### 2.4 Generator adapter φ (LoRA on the generator's language model; outcome-based)
- **(i) Filtered self-training (STaR-style):**
  - sample proposals with rationales from the current generator;
  - keep those whose measured outcome is the best in their state;
  - fine-tune on them.
- **(ii) DPO on pairs** (better vs worse measured change, same state), with a KL anchor and EvoTune's diversity-preserving term, so the candidate set does not collapse.
- **Data roles:** both are trained only on practice outcomes, never on verifier verdicts, which the memory refuses.
- **Versioning:** the adapter is a pinned, hashed artefact. Changing it is an experimenter-side training job, not a generator edit, so there is no self-modification.

### 2.5 The loop that ties it together

```
collect (practice only): states → candidates → short-run probe (every candidate) → full practice check (top 1–2) → outcomes
train offline (experimenter-side jobs, versioned outputs): ψ (B1, then B2), P/ω, R_ψ (hindsight → outcome), φ (filtered SFT → DPO)
deploy: generator version vN = (backbone, ψ_N, P_N, R_N, φ_N, config); every result records vN
```

---

## 3. Training signals: what exists, what is cheap, what is expensive

| Signal | Feeds | Source | Cost |
|---|---|---|---|
| H2 practice records: 9 learners × 4 units, plus 2 answering probes | value P/ω (outcomes of the known exact fix, from healthy − faulty on the same unit, and of the 2 probes: about 100 triples); φ pairs | `results/modelrsi/h2/diagnosis/runs.json`, cache records (read-only) | **0** |
| H2 cached adapters at concept ends (28 trainings) | numeric states for B1 (descriptive labels; predictive labels from the recorded outcomes) | recompute gradients at saved adapters on recorded training examples (no Adam moments) | about 1–2 GPU-s each, **about 400 GPU-s** |
| Learner-conditioned diagnosis Stage 0 (4 look-alike learners, recorded behavioural signals) | held-out sanity cases with hidden faults | `results/modelrsi/lcd/stage0` | **0** (too few to train on) |
| Descriptive questions | B1 | computed from any snapshot | **0** |
| **Learner zoo:** practice streams of learners with settings drawn from the operator ranges (and the H2 faults), numeric snapshots per chunk, chunk-end adapter deltas (float16) | B1 predictive labels; R_ψ hindsight targets; states for collection | `Evaluator.run` already records snapshots | about 170 GPU-s per 3-concept stream, giving 12 snapshots and 9 hindsight pairs |
| Short-run probe outcome per candidate | value (cheap head); φ pairs (low fidelity) | `gen/probe.py` | about 15 GPU-s per distinct training description |
| Full practice outcome of the top 1–2 candidates | value (expensive head); φ pairs; R_ψ outcome check | `improve(..., checks=2)` | about 170 GPU-s per unit |
| Generator outputs (thoughts, rationales, gaps) | φ filtered self-training | every generation | about 24–42 s per generation |

**Not reusable as data:**
- the ARC lineage (flood-fill, linear environment), because its backbones differ;
- Task 9/10, for the same reason.

What is reused there is **mechanisms and code designs** (H1 resampler and structured decoding, 7SF hypothesis/verifier losses, G1 stabilisation), ported to MLX.

**No new environment and no large new dataset:** everything above uses the current environment (v2) and its practice pools.

---

## 4. Compute estimate for Step 5 (estimates; each phase starts with a timing smoke)

| Phase | Content | GPU-s |
|---|---|---|
| D0 harvest | H2 numeric states at saved adapters; historical triples | about 400 |
| D1 learner zoo | 40 learners × 1 stream (3 concepts): 480 snapshots, 360 hindsight pairs, futures | about 6,800 |
| D2 candidate outcomes | 20 zoo learners × 6 candidates: short-run probe for all (about 1,800); full check of the top 2 on 1 unit (about 6,800); generation itself, 8-bit, 20 × 24 s (about 500) | about 9,100 |
| T1 bridge B1 | about 2,000 steps × 0.5 s | about 1,000 |
| T2 value P/ω | offline fit | about 200 |
| T3 residual R_ψ | hindsight pretraining, about 2,000 steps | about 1,000 |
| T4 adapter φ | filtered SFT + DPO on D2 pairs | about 2,000 |
| **Total** | | **about 20,500 (about 5.7 GPU-hours)** |

**Training is cheap; data collection (D1, D2) is most of the cost.** D1 can be shrunk to 20 learners (about 3,400) if B1's held-out curve saturates early.

---

## 5. One integrated experiment (proposal; not preregistered, not run)

**Task.** Improve held-out learners through `improve()` on practice units. "Held out" means zoo learners not used in Step 5 training, the H2 faults held out by type, and the look-alike learners whose faults are not visible in the settings. Final systems are judged by the **independent verifier** (`compare`, fresh probation units, sealed data).

**Arms** (same learners, units, operator library, verifier and **total compute**, counting generator tokens, probes and practice evaluations at the evaluator's fixed prices):

| Arm | What | Measures |
|---|---|---|
| B-rand | Random level-1 changes from the registry | search floor |
| B-hpo | Successive halving / TPE over the same operator space | strong conventional optimiser |
| B-default | Fixed known-good bundle (replay 0.5, 64 kept, checker) | the "constant edit" baseline (7SF's C1) |
| G1 | Legacy menu generator (as recorded in H2) | starting point |
| G2 | Unified generator as implemented (text state, ranking without hidden states) | implementation (G2 − G1) |
| G2-8 | G2 with the 8-bit generator | cost/quality of quantisation (one extra arm, cheap) |
| G3 | G2 + trained bridge ψ + hidden-state value P/ω | **numeric integration** (G3 − G2) |
| G4 | G3 + adapter φ + `weights.residual_step` | **learned proposal adaptation** (G4 − G3) |

**Gates inside the experiment, fixed in advance, so no compute is spent on an arm that cannot work:**
- G3 runs only if the bridge beats both shuffled-number and text-only controls on held-out states (§2.1).
- G4 runs only if φ beats the base model's preference accuracy on held-out pairs, and R_ψ beats the mean-edit baseline on held-out hindsight targets.

**Metrics:**
- **Primary:** verified utility gain of the final system at equal total compute.
- **Secondary:**
  - practice gain per unit of compute (anytime curve);
  - evaluations to the first verified gain;
  - proposal hit rate;
  - measured functional diversity;
  - retention;
  - and for G3, its numeric-reading accuracy on held-out states.

**Size:**
- **Pilot first** (as for H1b): 3 learners × all arms, 6 practice checks each, to measure variance. About 12,000 GPU-s.
- **Then the main run:** about 8 learners. About 30,000 GPU-s if verification uses 1 paired probation unit per final system. The pilot decides whether 8 learners can detect the differences that matter, or whether to ask for more.

**What it answers:** each step's increment (G2 − G1, G3 − G2, G4 − G3) at equal compute, and whether any generator beats conventional search (B-hpo) and the fixed bundle (B-default). It is not an RSI test: generators are trained offline by the experimenter, and recursion stays disabled.

---

## 6. Implementation order (after approval; CPU and tiny-model tests first, then each GPU phase by its own smoke)
1. Soft-token insertion in the batched proposal path (`input_embeddings` with prefix caching), plus a tiny equivalence test (zero bridge = no change).
2. D0 harvest script (read-only on H2) and the descriptive/predictive question generator.
3. Bridge B1 trainer with the shuffled and text-only controls.
4. Chunk-end adapter-delta logging in the evaluator (opt-in); `weights.residual_step@1` with a zero-initialised R_ψ (tested equal to `direction_step`).
5. Value P/ω trainer; φ adapter loading in the model server, plus a filtered-SFT/DPO trainer.
6. Experiment driver for §5, with total-compute accounting, B-hpo and the gates.

---

## 7. Decisions for review
1. Approve the Step 5 plan, and the data-collection and training budget (about 20,500 GPU-s, in phases D0 → D1 → D2 → T1–T4, each starting with a smoke).
2. 8-bit generator: test it as arm G2-8 inside the experiment (proposed), or adopt it now as the default.
3. The integrated experiment: approve its design for preregistration, with a pilot (about 12,000 GPU-s) before the main run (about 30,000 GPU-s).
