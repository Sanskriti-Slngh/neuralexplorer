# Task 7H-A design: a structured, gradient-and-representation-conditioned LoRA hypernetwork

**Scope:** design only. Nothing implemented, no datasets generated, nothing trained.

**Archived:** Task 8A (`reports/TASK8A_DESIGN.md`). Task 8B was not started.

**Unchanged:** the flood-fill backbone S0 (`runs5dr/ckpt/flood_original_step5000.pt`), the environment and data (`runs7b/data`), the rank-4 edit space (8 block matrices, τ = 0.1), all checkpoints, and the evaluation framework (`srsi_meta/flood_adapt.py`, `scripts/task7b.py`, `scripts/task7poc.py`).

**Not the aim here:** computational abstraction or RSI. The goal is a **strong generator**, to support speculative verification and recursive improvement later.

## 0. Why the generator should change (evidence, `ef68c4a`)

The evidence that the coordinate-wise generator G1 struggles with coordinated weight modifications:
- **7-PoC:** G1 performed like LoRA-Adam (W 3.84 vs 3.85). A constant rank-4 edit C1, trained on the same experience, reached W 1.94 at T_dep 4.
- **7-PoC-D:** under direct supervision toward C1's dense edit, G1's network plateaued at relative error about 0.97 (cosine 0.20–0.25) at both σ₀ = 1 and σ₀ = 4. A free per-coordinate table reached 0.31 (cosine 0.95) at σ₀ = 4.
- **Probe P2:** the generator's per-coordinate features explain < 4% of the variance in C1's target values.

**The structural reason:**
- **G1:** produces each LoRA coordinate independently, from that coordinate's own features, inside an Adam-like update rule.
- **C1-like edits:** need *whole rows of A and columns of B* chosen jointly, i.e. rank-component directions, coordinated across matrices.

## 1. Literature and code inspected (verified on the paper, the repository, or both)

| method | inputs | how the LoRA / edit is formed | objective | code (license) | relevance |
|---|---|---|---|---|---|
| **Doc-to-LoRA (D2L)**: Sakana AI (author list not verified here), arXiv:2602.15902; ICML 2026 per the authors' README | the **frozen LLM's per-layer token activations** Z_{l−1} of the context | a **Perceiver** aggregator: *r learnable latent queries* cross-attend over the tokens. Per-layer heads map **each latent to a row of A_l and a column of B_l**: W′ = W + α_l B_l A_l, with a learnable per-layer scalar. In code (`hypernet.py`): `EinMix` "bs n_layers n_modules r d_latent → … r d_lora", L2-normalised latents, `scaler_A` = 1 and **`scaler_B` = 0 at initialisation**, a bias-HyperInit-style head init. The main model has 88 cross-attention blocks, no self-attention, rank 8, and targets MLP down-projections. | **context distillation**: KL(p(y \| x, c) ‖ p_{θ+H(c)}(y \| x)); NTP was worse in its ablation | github.com/SakanaAI/doc-to-lora (MIT) | **the closest template**: an activation-conditioned set encoder emitting coordinated rank components, released code |
| **Text-to-LoRA (T2L)**: Charakorn, Cetin, Tang, Lange, ICML 2025 (PMLR 267), arXiv:2506.06105 | a task-description embedding plus **learnable module, layer (and A/B, rank) embeddings** | an MLP backbone with residual blocks and three heads: **L** (A and B jointly), **M** (a shared head selecting A or B by embedding), **S** (one rank at a time). 55M / 34M / 5M parameters for rank 8 on q and v of Mistral-7B. Bias-HyperInit, zero head weights (appendix summary). | **reconstruction** (L1 to pretrained LoRAs) vs **SFT** through the frozen LLM. "A T2L trained via reconstruction fails to generalize to unseen tasks"; SFT generalises. | github.com/SakanaAI/text-to-lora (Apache-2.0) | head designs, embedding conditioning, init, and **the reconstruction-vs-end-to-end lesson** |
| **MEND**: Mitchell, Lin, Bosselut, Finn, Manning, ICLR 2022, arXiv:2110.11309 | **gradient factors**: for a linear layer, ∇W = Σ_i δ_i u_iᵀ (rank 1 per token), so the editor sees (u_i, δ_i), 2d numbers per token instead of d² | low-rank residual MLP editors g(u, δ) → (ũ, δ̃), shared per weight shape with **layer-specific scale and offset (FiLM-like)**, identity init. Edit W̃ = W − α Σ δ̃ ũᵀ, with a learned per-layer step size. | edit loss + locality KL; no higher-order gradients | github.com/eric-mitchell/mend (MIT) | **the gradient-conditioning template**: input decomposition and normalisation |
| **MALMEN**: Tan, Zhang, Fu, arXiv:2311.04661 | as MEND | the same editor; aggregates per-token shifts by **least squares** (S\* = D Uᵀ(UUᵀ + λI)⁻¹), not by summing | as MEND, with staged back-propagation | (not inspected) | a coordinated aggregation alternative |
| **KnowledgeEditor**: De Cao, Aziz, Titov, EMNLP 2021, arXiv:2104.08164 | the edit text (BiLSTM) **plus the gradient** | ΔW = σ(η)(α̂ ⊙ ∇W + β̂), a rank-1 gated gradient plus a rank-1 bias | constrained (KL) Lagrangian | (in the MEND repo) | the gradient-gating precedent; "without gradients … converges far too slowly" |
| **HyperTuning**: Phang, Mao, He, Chen, arXiv:2211.12485 (ICML 2023 per citing papers) | few-shot examples | a T5 hypermodel generating prefixes or LoRA | hyper-pretraining + multitask | – | few-shot-to-LoRA precedent |
| **HyperNetworks**: Ha, Dai, Le, arXiv:1609.09106 (ICLR 2017 per citing papers) | – | one network generating another's weights | – | – | origin |
| **Neural functionals**: Zhou et al., NeurIPS 2023, arXiv:2302.14040; **DWSNets**: Navon et al., ICML 2023, arXiv:2301.12780; Graph Metanetworks: Lim et al., arXiv:2312.04501 (verified via citing papers only) | **weights** of other networks | permutation-equivariant layers over neuron symmetries | various | NFN: github.com/AllanYangZhou/nfn | structured weight-space processing. Our generator reads activations and gradients of **one fixed** backbone, so neuron-permutation equivariance is unnecessary. The relevant symmetry is LoRA's GL(r) factor symmetry. |
| **Distributional:** G.pt: Peebles et al., arXiv:2209.12892; p-diff: Wang et al., arXiv:2402.13144; Bayesian Hypernetworks: Krueger et al., arXiv:1710.04759 | G.pt: parameters + current and **prompted** loss. p-diff: noise (latent diffusion). BHN: noise. | diffusion transformer over parameter tokens (G.pt); an autoencoder plus latent diffusion (p-diff); an invertible noise-to-weights map (BHN) | DDPM / variational | github.com/wpeebles/G.pt; NUS-HPC-AI-Lab/Neural-Network-Diffusion | later work: **sampling multiple candidate edits** for speculative verification (§7) |

**Verification:**
- **Fetched:** arXiv records and HTML for T2L, D2L and MEND, read by fetch agents; READMEs of the T2L, D2L and MEND repositories; `doc-to-lora/src/ctx_to_lora/modeling/hypernet.py` and `mend/nn.py`.
- **Not read:** T2L's hypernetwork code (`src/hyper_llm_modulator/`), MEND's `editable_model.py`, D2L's `train.py`.
- **Appendix-only details:** some appendix details (T2L init, D2L layer counts) come from page summaries and are marked as such where used.
- **Perceiver** (Jaegle et al., arXiv:2103.03206): identified through consistent citing references only.

## 2. Which architecture to replicate

**Choice: Doc-to-LoRA's HyperLoRA structure, with MEND's gradient-factor inputs added:**
- a Perceiver aggregator: r learned latents per edited matrix, cross-attending over a set of token features;
- a per-matrix residual-MLP pre-head;
- per-(matrix, rank) heads emitting a full A row and B column;
- `scaler_B` = 0 at initialisation.

**Why:**
1. **It emits coordinated rank components by construction.** Each latent produces an entire A row and B column, which is the capability G1 lacked (§0).
2. **Its conditioning set already matches our inputs.** D2L conditions on the frozen model's token activations. Our `srsi_meta.adapt.Capture` already records, for every editable matrix and every (instance, token, loop), the input activation u and the output gradient δ: exactly MEND's decomposition, ∇W = Σ δ uᵀ.
3. **It shrinks to our scale and has a readable MIT implementation** (`hypernet.py`, about 900 lines, of which the core HyperLoRA is about 200). We port the structure into our code base rather than depend on the LLM-oriented stack (Hugging Face, PEFT).
4. **The alternatives fit less well:**
   - T2L conditions on text, which we don't have. Its head variants, embeddings and init are reused.
   - MEND emits per-token pseudo-gradients summed into a full-rank edit. That doesn't produce rank-4 factors directly, but its input decomposition and normalisation are reused.

## 3. Proposed generator H1: architecture

**Notation.** For each editable matrix l ∈ {1…8} (blocks.{0,1}.{qkv, proj, ff1, ff2}; d_in(l) ∈ {128, 512}, d_out(l) ∈ {128, 384, 512}), one support forward and backward pass (the multi-depth support loss of 7B/7-PoC, at the current edit, initially zero) yields:

- the token set 𝒯_l = {(u_i, δ_i, t_i)}, i over support instances × tokens × loops (≈ 16 × 67 × 8 ≈ 8,600);
- u_i ∈ R^{d_in}, the layer input; δ_i ∈ R^{d_out}, the gradient at the layer output; t_i, the loop index;
- the gradient of the matrix is ∇W_l = Σ_i δ_i u_iᵀ.

All inputs are **detached features**, so no meta-gradient flows through them.

**Steps:**

1. **Input normalisation** (MEND-style; per matrix):
   - û = (u − μ_u) / σ_u, with running statistics frozen after warm-up;
   - δ̂ = δ / RMS_l(δ), with s_l = log RMS_l(δ) kept as a scalar feature, because gradient magnitudes span orders of magnitude.
2. **Token embedding:** e_i = P_u^l û_i + P_δ^l δ̂_i + E_loop[t_i] + E_mat[l] + w_s s_l, in R^{d_h}, with d_h = 128.
3. **Global context token** per episode: an MLP of the 7B support representation (per-loop support losses, exact rates, pooled final state; mean and std over the support) plus the 8 task statistics. This token is appended to every 𝒯_l.
4. **Perceiver** (D2L): for each l, r = 4 learned latent queries Q_l ∈ R^{4×d_h}, plus the matrix embedding.
   - X_cross cross-attention blocks: latents attend to {e_i}_l ∪ {context}, 4 heads, pre-LayerNorm, MLP.
   - **One self-attention block over all 8 × 4 = 32 latents.** This is the only departure from D2L's main configuration. It allows coordination *across matrices* and ranks; an ablation without it is included.
   - X_cross = 2 (small).
5. **Per-matrix pre-head:** 2 residual MLP blocks (as D2L's `num_pre_head_layers`), then L2-normalised latents h_{l,j}.
6. **Heads** (D2L/T2L-L style): [a_{l,j}; b_{l,j}] = H_l h_{l,j} ∈ R^{d_in + d_out}, with no bias.
   - A_l = s_A^l ⊙ [a_{l,·}] + β_A^l and B_l = s_B^l ⊙ [b_{l,·}];
   - **s_B^l = 0 at initialisation**, so ΔW = 0 and the initial model is exactly S0;
   - head init N(0, 0.5 / √(d_h + (d_in + d_out) r)), as in D2L's bias-HyperInit.
7. **Edit:** ΔW_l = α_l B_l A_l, with a learned per-matrix α_l. Then the **unchanged trust-region projection** ‖ΔW_l‖ ≤ τ‖W_l‖, τ = 0.1, which preserves the edit space.
   - **Merged at inference** (0 overhead).
   - **No Adam-like update equation, and no lr₀ coupling:** the output scale is learned (α_l, s_B) and bounded only by τ.
8. **Optional refinement, H1-K2** (variant, not primary): recompute 𝒯 at the generated edit and run H1 again, adding its output to the latents.

**Size:**
- input projections Σ_l (d_in + d_out)·d_h ≈ 0.52M;
- heads ≈ 0.52M;
- Perceiver and context ≈ 0.4M;
- **total ≈ 1.5M parameters** (G1: 40k; S0: 409k).

**Compute per episode:**
- one support forward and backward (as one LoRA-Adam step, ≈ 24 GFLOPs);
- token projections ≈ 9 GFLOPs;
- attention < 1 GFLOP.
- **Cheaper than G1's 4-step adaptation.**

**Variants for attribution** (same architecture, inputs ablated):
- **H1-grad**: δ and u features, without the context token;
- **H1-act**: u only, with δ zeroed (D2L-like activations);
- **H1-const**: all inputs zeroed, so the latents and heads alone learn **a constant edit** (capacity control: should approach C1);
- **H1-noSA**: no latent self-attention.

**Tests to implement later:**
- zero edit at initialisation;
- factorisation-invariant losses;
- meta-gradient reaches every group;
- no metadata in inputs;
- no query-target leakage (the Held lock);
- merged equals unmerged;
- exact resume;
- MPS vs CPU agreement;
- smoke run.

## 4. Training objectives

| objective | definition | role |
|---|---|---|
| **O-SUP** (supervised C1 reproduction) | Σ_l ‖ΔW_l(φ; S) − ΔW\*_l‖²_F / ‖ΔW\*_l‖²_F, where ΔW\* is C1's **dense** edit. It is factorisation-invariant: GL(r) non-uniqueness does not matter. | **capacity and representation diagnostic only** (it repeats the 7-PoC-D arms). Per T2L, reconstruction-trained hypernetworks generalise poorly, so this is not the generator's training objective. |
| **O-E2E** (end-to-end reasoning efficiency) | the unchanged 7-PoC outer objective on held query and retention sets: ℓ̄_8(Q) + (1/8)Σ_t ℓ̄_t(Q) + max(0, ℓ̄_8(R; edit) − ℓ̄_8(R) − 0.01) + 0.1·mag | **the training objective** (the analogue of T2L-SFT and D2L context distillation). H1 is one-shot from detached features, so this gives the **exact gradient with respect to φ** given the features: no first-order truncation (cf. 7-PoC-D §1.2). |
| **O-KD** (optional diagnostic) | per-loop KL(p_{C1}(·\| x, t) ‖ p_{H1}(·\| x, t)) on queries | the functional, D2L-style reproduction of C1 (it matches behaviour, not weights) |

## 5. The smallest meaningful replication and comparison (Task 7H-B, after review)

**Data:**
- the existing **7-PoC training stream** (`runs7poc/cache`, five families);
- validation `runs7b/data` val_in (8 per family for supervision, as in 7-PoC-D; all 128 for end-to-end), val_out, val_hard, val_ret.
- **No sealed data is used.** A final confirmation on a **newly built** sealed split is deferred to a later task (7H-C); the 7B sealed splits have already been unsealed once by 7-PoC.

### B1. Supervised C1 reproduction (direct comparison with 7-PoC-D)

- **Arms:** H1, H1-grad, H1-act, H1-const and H1-noSA. Each gets 150 steps × meta-batch 2 (the 7-PoC-D budget), plus a 600-step continuation of H1 to separate optimisation from capacity. AdamW 1e-3 (D2L/T2L-scale learning rate for hypernetworks), warm-up, cosine.
- **Same metrics as 7-PoC-D:**
  - dense relative error and cosine (pooled and per matrix), with episode CIs;
  - W, acc(1–16), T_dep for α₀ = 0.8953, retention;
  - gradient norms per group; full trajectories.
- **References (preserved, not rerun):** 7-PoC-D G1 arms N1/N4 (error 0.97/0.98) and tables T1/T4 (0.63/0.31). The same "reaches" threshold (error ≤ 0.45, W ≤ 3.0, T_dep ≤ 6).

### B2. End-to-end reasoning efficiency

- **H1 training:** O-E2E from S0 on the identical 7-PoC stream: 1,000 steps × 4 episodes, the same episode order as G1. AdamW, with lr chosen by a 3-candidate validation pilot {3e-4, 1e-3, 3e-3}, the first 150 steps of the schedule, as in 7-PoC.
- **Comparators:**
  - **G1** (the 7-PoC main checkpoint, same stream and steps; evaluated on validation);
  - LoRA-Adam and Adam_dense at the 7-PoC tuned rates (K = 4, same support);
  - **C1** (a constant edit, same experience);
  - **H1-const** (H1's own capacity as a constant edit);
  - S0, and S1 (reference).
- **Controls:**
  - H1 with **shuffled-family support**;
  - a cross-family matrix (support family × query family);
  - H1-grad / H1-act trained end-to-end, if the budget allows (lower priority).

### Prospective criteria (validation; episode-paired 95% CIs; one seed, stated)

| id | criterion |
|---|---|
| S1 (capacity) | H1 "reaches" C1 (error ≤ 0.45, W ≤ 3.0, T_dep ≤ 6) within 150 or 600 steps |
| E1 (beyond G1) | W_G1 − W_H1 ≥ 0.5 with CI lower bound > 0 on val_in, and T_dep(H1) ≤ T_dep(G1) − 1 |
| E2 (correctness and retention) | acc(8) and val_ret acc(8) under H1 edits ≥ S0's − 0.02 (CI lower bound) |
| E3 (beyond conventional) | W_AdamDense − W_H1, CI lower bound > 0 |
| E4 (uses the support) | W_H1-shuffled − W_H1 ≥ 0.25 (CI > 0), **and** W_H1-const − W_H1, CI > 0 |

**Reporting:**
- **"A stronger generator than G1"** requires E1 and E2.
- **"Task-conditioned"** additionally requires E4.
- E3, and the comparison with C1 (whose W was 1.97 on validation), are reported as well. Matching or beating C1 is **not required**.

**Interpretation is indicative, with the corrected 7-PoC-D rules:**
- **Failing S1 within budget** is not proof of representational impossibility.
- **H1-const vs H1:** separates the edit capacity of the latents and heads from support conditioning.
- **H1-act vs H1-grad:** separates the value of gradients from the value of representations.

### Gates and stopping

- **Pre-run:** MPS integration check (initialisation, finite meta-gradient, CPU agreement) before any training. The monitor runs on MPS.
- **Halt:** on a non-finite loss or gradient, no AC power, or a budget overrun. No relaxation of criteria after results.
- **B2 runs only after B1's** H1 arm shows finite training and a decreasing O-SUP loss. B2 runs regardless of whether S1 passes: S1 is a diagnostic, not a gate. **The reviewer may make it a gate.**

### Compute estimates (MPS; from 7B/7-PoC profiles)

| stage | estimate |
|---|---|
| B1: 5 arms × 150 steps × 2 episodes × about 0.12 s (one support forward/backward plus H1) | about 3 GPU-min |
| B1: H1 600-step continuation | about 2 GPU-min |
| B1: evaluation | about 2 GPU-min |
| B2: pilot, 3 × 150 steps × 4 episodes × about 0.12 s, plus outer passes (about 0.1 s per episode) | about 4 GPU-min |
| B2: main, 850 more steps | about 8 GPU-min |
| B2: controls and evaluation (all comparators, 128 val_in episodes plus other validation splits, shuffled and cross-family) | about 6 GPU-min |
| **total** | **about 25 GPU-min** (cap request 35 GPU-min); CPU about 5 min (smoke, tests) |

## 6. Known limitations

- **One support forward/backward of features (one-shot).** If H1 needs feedback from its own edit, the K2 refinement variant is the next step. It is not proposed as primary.
- **Size gap:** H1 has about 40× more parameters than G1. B1/B2 compare **generators**, not equal-parameter architectures. H1-const separates capacity from conditioning.
- **Token-set size:** about 8.6k tokens per matrix per episode. If memory or latency binds, tokens are subsampled uniformly per loop (preregistered as a fallback, reported).
- **Scale:** D2L and T2L are LLM-scale. Their reported generalisation does not transfer automatically to our 409k-parameter backbone and 16-instance supports.
- **Single seed;** validation-only development; final confirmation needs a new sealed split (7H-C).

## 7. Towards the eventual speculative architecture (not in 7H-B)

- **Latent bottleneck:** H1's 32 latent vectors (8 matrices × 4 ranks × 128) are a natural place for stochasticity.
- **Option 1:** a noise input to the latents (Bayesian-hypernetwork style, Krueger et al.).
- **Option 2:** latent diffusion over the latents, conditioned on the support token set (p-diff style). This could be **prompted by a target efficiency** (G.pt-style conditioning on a desired loss or W).
- **Use:** either option would let a verifier choose among sampled candidate edits on held-out support data.
- **What 7H-B establishes first:** whether a deterministic H1 can represent and learn coordinated depth-reducing edits at all.

## 8. References (checked 2026-12-29)

**Hypernetworks for LoRA:**
- Charakorn, Cetin, Tang, Lange. *Text-to-LoRA: Instant Transformer Adaption*. ICML 2025 (PMLR 267). arXiv:2506.06105. Code github.com/SakanaAI/text-to-lora (Apache-2.0).
- *Doc-to-LoRA: Learning to Instantly Internalize Contexts* (Sakana AI). arXiv:2602.15902; ICML 2026 per the authors' README. Code github.com/SakanaAI/doc-to-lora (MIT).
- Phang, Mao, He, Chen. *HyperTuning*. arXiv:2211.12485.
- Ha, Dai, Le. *HyperNetworks*. arXiv:1609.09106.

**Gradient-conditioned editors:**
- Mitchell, Lin, Bosselut, Finn, Manning. *Fast Model Editing at Scale* (MEND). ICLR 2022. arXiv:2110.11309. Code github.com/eric-mitchell/mend (MIT).
- Tan, Zhang, Fu. *Massive Editing for Large Language Models via Meta Learning* (MALMEN). arXiv:2311.04661.
- De Cao, Aziz, Titov. *Editing Factual Knowledge in Language Models*. EMNLP 2021. arXiv:2104.08164.

**Weight-space architectures:**
- Zhou et al. *Permutation Equivariant Neural Functionals*. NeurIPS 2023. arXiv:2302.14040.
- Navon et al. *Equivariant Architectures for Learning in Deep Weight Spaces*. ICML 2023. arXiv:2301.12780.
- Lim et al. *Graph Metanetworks for Processing Diverse Neural Architectures*. arXiv:2312.04501 (via citing papers).

**Distributional weight generation:**
- Peebles et al. *Learning to Learn with Generative Models of Neural Network Checkpoints* (G.pt). arXiv:2209.12892.
- Wang et al. *Neural Network Diffusion* (p-diff). arXiv:2402.13144.
- Krueger et al. *Bayesian Hypernetworks*. arXiv:1710.04759.

**Attention backbone:** Jaegle et al. *Perceiver: General Perception with Iterative Attention*. arXiv:2103.03206 (via citing papers).
