# Persistent HyperLoRA as the learner's optimizer: minimal design (for review, nothing built or run)

Date: 2026-12-31. Replaces the search-first architecture (UNIFIED_GENERATOR_DESIGN.md, STEP5_LEARNED_GENERATOR.md). Those results stay as recorded.
Recurrent learned optimizers already exist (Andrychowicz et al. 2016; Metz et al., VeLO). This run lays the foundation for the speculative and recursive steps that follow; it isn't meant to show novelty on its own.

## 0. What is reused

| Existing piece | Where | Use here |
|---|---|---|
| HyperLoRA core: per-matrix latents, Perceiver cross-attention, one self-attention over all latents, per-matrix residual-MLP pre-head, heads that map each latent to one A row and one B column, `s_B = 0` at init, `const` mode | `draftonrsi/srsi_meta/hyperlora.py` (PyTorch, 7H-B) | ported to MLX (about 150 lines) so the learner and the generator share one framework and one graph |
| 7H-B tests: exact zero first edit, every parameter group gets gradient after one meta-step, `const` never reads its input | `draftonrsi/tests/test_task7hb.py` | ported |
| Learner: Qwen3-1.7B-Base + rank-8 LoRA (q, v, down; 28 layers; 84 matrices; 3.44M parameters); `reasoner.grads`, `adapter`, `set_adapter`, `accuracy` | `mrsi/model.py` | unchanged |
| Stream: concepts, 4 chunks × 16 examples, 6 updates per chunk, batch 8; example selection; scoring (24 iid + 24 ood per concept); retention | `mrsi/lifetime.py`, `mrsi/evaluate.py` pools | unchanged; the generator enters through `learner.update_weights` plus one new optional hook |
| AdamW baseline (b1 .9, b2 .99, clip 1, warmup 4) | `mrsi/learner.py BASELINE` | the conventional control |

Not used: the learner zoo, surrogates, the language-model adviser, operator search.

7H-B's lessons built in:
- The trust region is a safety cap only, set well above normal step sizes, and its binding rate is reported. In 7H-B it bound 100% of the time, which may have suppressed input dependence.
- The objective is end-to-end future loss, never reconstruction of a target edit. T2L's reconstruction-trained hypernetwork did not generalise.

## 1. Architecture (one generator, persistent state)

**Unit of time.** A *pass* is one forward and backward over the current batch: the point where AdamW would take a step. The generator replaces that step, producing one edit per pass for the whole training run.

**State.** Z ∈ R^{84 × 8 × 128}: one latent per (matrix, rank component), 86k numbers. It is carried across every pass of the learner's entire training, across concepts and chunks, and is never reset except in the control.

**Inputs at pass t** (all detached numbers from the learner):
- **Per matrix l, per rank component j: 2 tokens.**
  - A-side token: [Â_j, ĝA_j, Δ̂A_j^{t−1}], each RMS-normalised, with log-RMS kept as scalars.
  - B-side token: [B̂_:,j, ĝB_:,j, Δ̂B_:,j^{t−1}].
  - Each is projected by per-module-type projections (q, v, down), plus layer and matrix embeddings.
- **One global context token** (signed log1p), shared by all matrices. It includes the consequence of the last edit:
  - lookahead loss now, its change since the previous pass, and train-batch loss;
  - per-type gradient norm, parameter norm and previous-edit norm;
  - cosine(previous edit, current gradient) per type;
  - new-chunk and new-concept flags, pass index within the concept.

**Recurrent update** (latents become state):
```
m_l  = XAttn×2( Z_{t−1,l} + E_l ,  tokens_{t,l} ∪ {ctx_t} )            # HyperLoRA cross-attention, reused
g    = σ(W_g [Z_{t−1,l}; m_l] + b_g)                                   # b_g init: g ≈ 0.1 (state persists)
Z_t,l = (1 − g) ⊙ Z_{t−1,l} + g ⊙ tanh(W_m m_l)
Z_t  = Z_t + SelfAttn(all 672 latents)                                 # coordination across matrices and ranks
h_l,j = L2norm(ResMLP×2(Z_t,l,j))
```

**Edit** (per matrix l, rank j, one A row and one B column, as in HyperLoRA):
```
ΔA_l[j]   = σ_l · ( Σ_k α_jk(h) · v_k^A   +   s_A · h_l,j H_type^A )
ΔB_l[:,j] = σ_l · ( Σ_k β_jk(h) · v_k^B   +   s_B · h_l,j H_type^B )
```
- The v_k are the learner's own vectors at this pass: the 8 normalised gradient rows, the 8 parameter rows and the 8 previous-edit rows. That makes 24 per side, so mixing *across* rank components is allowed.
- σ_l = exp(readout(mean_j Z_t,l)) is a state-dependent per-matrix step scale. A schedule needs memory, and this is where persistence can show.

**Why mixing heads plus HyperLoRA's free heads:**
- **The free head alone is too narrow.** It confines every A row to a fixed 128-dimensional subspace of R^2048 to R^6144.
- **The mixing term widens it.** It lets edits lie in the span of the learner's current gradient, parameter and previous-edit rows.
- **No Adam equation is encoded.** SGD and momentum are special cases of the coefficients, and the coefficients are learned and depend on the state.

**Initialisation:**
- **Mixing:** the coefficient on −ĝ starts at a small positive value, roughly normalised-gradient descent at the baseline lr of 1e-3. All other mixing coefficients start at 0.
- **Free head:** s_A = 1 and s_B = 0, as in HyperLoRA.

**Safety cap:** per matrix, ‖Δ‖ ≤ 10 × the median AdamW per-step norm, measured once on the AdamW run. The binding rate is logged; if it binds on more than 20% of passes, that is reported as a problem.

**Size:**
- about 8.5M parameters: input projections 5.9M, free heads 2.0M, attention and gates 0.6M;
- for comparison, the LoRA itself is 3.44M and AdamW's state is 6.9M.

## 2. Arms (one seed; identical concept stream, batches and evaluation items for every arm)

| Arm | What differs |
|---|---|
| **P**: persistent HyperLoRA | as above |
| **R**: state-reset | the same network, inputs and meta-training; Z_{t−1} := Z_0 (learned) at every pass. It keeps the one-step memory its inputs carry (previous edit, loss change), so this is a strict test of the *internal* state. |
| **C**: constant edit | `const` mode: no inputs, no state; one learned (ΔA, ΔB) applied every pass, meta-trained the same way |
| **AdamW** | the evaluator baseline. lr from {3e-4, 1e-3, 3e-3}, chosen on a short `gen_select` stream before the run. |
| AdamW-2× (optional, one line in the budget) | 12 updates per chunk instead of 6. This roughly matches P's extra meta-training compute in the training phase. |

## 3. Training loop (one transformer, one generator, one long stream)

**Phase 1: training stream** (online co-training):
- 16 units from `gen_zoo` (train split), 48 concepts × 24 passes = **1,152 passes**.
- The LoRA persists across concepts, as in `run_lifetime`.

At each pass:
1. `per, g = reasoner.grads(batch)` gives the features. Separately, `L_look, g_look = reasoner.grads(lookahead_batch)`.
   - The lookahead batch comes from the concept's **held-out training examples**, `train[64:96]` from `make_data(c, seed, 96, …)`.
   - These are never in the learner's pool and are disjoint from iid/ood evaluation by construction (`exclude=held`).
   - A test asserts the first 64 are unchanged and the 32 are disjoint.
2. Update Z, emit Δ, apply it (`set_adapter`). Store the detached features, Z_{t−1} and g_look.

Every K = 8 passes (truncated back-propagation through time over the edit chain and the state):
- **Meta-loss** = (1/K) Σ_k L_look(θ_{t+k}), the next-pass loss on unseen examples, which is the consequence of the edits.
- The features are stop-gradient (first-order, as in Andrychowicz et al. 2016). Since θ_{t+k} = θ_t + Σ_{j<k} Δ_j(φ), the exact first-order meta-gradient is ∇_φ Σ_j ⟨c_j, Δ_j(φ)⟩, with c_j = (1/K) Σ_{k>j} g_look(θ_k).
  - The generator is re-run over the window from the stored Z_t, and only it is differentiated, never the learner. So meta-training costs **one extra learner forward and backward per pass** (the lookahead), plus generator compute.
  - A test checks this against full MLX autodiff with stop-gradient features on the tiny model, to 1e-6.
  - One CPU diagnostic on the tiny model reports the cosine to the full second-order meta-gradient, the size of the approximation's bias.
- Adam on φ: lr 1e-4, clip 1. Z is detached at window boundaries but **carried forward**.
- Task accuracy is scored once at the end of each concept, as the training curve, at about 2.5 s each.

**Phase 2: evaluation stream:**
- **The same learner and generator, continuing.** φ is frozen and Z keeps persisting.
- **Units:** 4 from `gen_sealed` and 2 from `gen_unfamiliar`; unit numbers ≥ 200, never touched by the pilot. That is 18 concepts.
- **Scoring:** the standard scoring after every chunk (accuracy curves, AULC iid/ood), losses on every pass, and retention of the phase-2 concepts at the end.

**Reported per arm:**
- train and lookahead loss per pass;
- per-concept accuracy curves, AULC, final accuracy and retention;
- edit norms, cap-binding rate and a state-use probe (‖Z_t − Z_{t−1}‖, gate values);
- **compute split** into learner passes, lookahead passes, generator forward, meta-backward and scoring, plus loss and accuracy against cumulative GPU-s.

## 4. Preregistered readings (to be fixed before launch)

**Comparisons.** Paired bootstrap over the 18 phase-2 concepts, on AULC (iid+ood mean) and on the mean lookahead loss:
- **P vs R:** does persistent state matter?
- **P vs C:** does conditioning on the learner matter?
- **P vs AdamW:** does it replace the optimizer, at equal passes and also per GPU-s?
- **Reading negatives:** any negative is reported as "not demonstrated under the tested conditions". One seed, so this is a foundation run, not a confirmation.

**Alert and stop** (per the standing instruction):
- **Order:** AdamW runs first, then P. After phase-1 unit 8 of P, compare its lookahead-loss reduction per concept with AdamW's on the same concepts.
- **Stop:** if it is below 25% of AdamW's, if the loss is non-finite, or if the cap binds on more than 50% of passes, stop. Then alert with the measured cause before spending on R and C.

## 5. Cost (RTX 4090, measured basis)

**Measured basis:**
- 85k training tokens per unit over 72 updates, so about 1,180 tokens per pass;
- Mac 1.05 ms per training token; the 4090 is about 2.3× faster, so **about 0.52 s per learner forward and backward**;
- scoring about 37 s per unit.

**Estimated per pass:**
- training phase about 1.25 s (two learner passes plus the generator);
- evaluation phase about 0.65 s.

| Item | Minutes |
|---|---|
| port + smoke on CUDA (compile, a 2-concept stream, timing) | 15 |
| AdamW lr sweep (3 × 6 concepts on `gen_select`) | 6 |
| AdamW full stream (1,152 + 432 passes, scoring) | 20 |
| P, R, C: each 1,152 × 1.25 s + phase 2 about 9 min ≈ 33 | 99 |
| **Total, sequential** | **about 140 min, about 8,400 GPU-s, about $1.05** |
| P, R and C as three concurrent processes (pilot GPU utilisation was about 30%; 49 GB is ample at about 7 GB each) | about 90–100 min, about $0.70–0.75 |

**Proposed caps:** 9,000 GPU-s and $1.20 rental for this experiment. The AdamW-2× arm adds about 15 minutes if wanted.

**Fallback:** if the instance can't be restarted, the same run on the Mac takes about 5 hours at no rental cost.

## 6. Stage 2 notes after Stage 1 and the 07e70e1 review (2026-12-31)

**Meta-windows are non-overlapping (stride = window = 8).**
- Overlapping windows would replay observations and lookahead gradients produced under older generator parameters. That is a stale-trajectory approximation on top of the first-order one, and it is not validated.
- The runner refuses `--stride < --window` unless `--allow-overlap` is passed.
- Consequence: with 8-pass windows, N training passes give only N / 8 meta-updates. 1,152 passes give 144, against Stage 1's 288 from 288 passes.

**The persistent arm's Z0 stays effectively untrained.**
- It is used only in the first window, and truncated BPTT detaches the carried state at every later window.
- In that first window every edit is still exactly zero (zero-initialised output heads), so Z0 receives no gradient.
- The state-reset arm uses Z0 at every pass and trains it.

**Arms that separate previous-update information from learned internal memory:**
- **persist:** previous-edit input plus carried state.
- **reset:** previous-edit input, with the state reset every pass. Same network, inputs and 8-pass objective.
- **The memory probes in the evaluation phase:** at each chunk, the edit is recomputed (a) with the previous-edit input zeroed and (b) for persist, with the state reset. The loss after each is compared with the loss after the actual edit.

**Mixing-span probe** (`scripts/hyperlora_span_probe.py`):
- **What it measures:** the share of an AdamW update that lies in the row span the *mixing head* can combine.
- **What it excludes:**
  - the learned free head;
  - any previous-update rows other than AdamW's *own* previous update. A generator only has those rows if it already produces AdamW-like updates.
- **What it is not:** a measure of full generator capacity.
- **Method:** rank detection uses SVD. The first, unpivoted-QR version is reported alongside on the same data.
