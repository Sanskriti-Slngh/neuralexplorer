# Task 7S design: a speculative generator–verifier architecture on top of H1

**Status:**
- Design only, on branch `design/speculative-gv`.
- No GPU use, training or dataset generation. No existing experiment file was modified.
- Unchanged: H1 (Task 7H-B) as the generator foundation, the flood-fill environment, S0, the rank-4 edit space (τ = 0.1) and the evaluation framework.
- Task 7H-C is diagnostic and not a prerequisite. Its findings inform §6 and §8.
- ARC-AGI-1 and ARC-AGI-2 remain the later stages: autonomous improvement and independent transfer.

## 0. Idea in one paragraph

**The analogy with speculative decoding:**
- **Speculative decoding** (Leviathan et al.; EAGLE) has a cheap drafter, reusing the target model's own internal features, propose several continuations. The expensive model then *verifies* them, and its acceptance rule guarantees the target's output distribution.
- **Here:**
  - one support forward/backward pass feeds H1's trunk;
  - several **candidate LoRA edits**, plus a **no-update** candidate, are drafted from that one pass;
  - a **lightweight learned verifier** reuses the same trunk features to *predict* each candidate's effect on reasoning efficiency, correctness and retention;
  - only the top-ranked candidates are **actually checked** on held-out support instances before acceptance.

**The acceptance rule:**
- accept a candidate only if its *measured* check-set improvement over no-update exceeds a margin;
- otherwise keep the unmodified network.

That rule guarantees that an accepted edit is never worse than no-update **on the check set**. The verifier decides only *which* candidates are worth paying to check. Its value is therefore measurable as compute saved against exhaustive checking, at matched realised gain (§5).

## 1. Literature and code inspected (claims as read on the pages; [S] = from an appendix summary)

| work | what we take |
|---|---|
| **EAGLE** (arXiv:2401.15077) | the draft head consumes the target's **"second-to-top-layer" features (the hidden state before the LM head)**, concatenated with the embedding of the token advanced by one step. An FC layer then feeds **one decoder layer**, and **"The Embedding layer and LM Head employ the parameters of the target LLM"** (not trained). Trainable draft sizes are 0.24B for 7B and 0.99B for 70B. **L = L_reg (Smooth-L1 on the next feature) + 0.1 · L_cls**, with U(−0.1, 0.1) noise added to features during training. Verification is one target forward pass with tree attention, accepting with probability min(1, p/p̂) and resampling the residual otherwise; this provably preserves the target distribution. 2.1×–3.8× speedups. |
| **EAGLE-2** (arXiv:2406.16858) | **"the confidence scores from the draft model approximate acceptance rates with small errors"**: confidence < 0.05 corresponds to about 0.04 acceptance, and > 0.95 to about 0.98. A dynamic draft tree expands the top-k nodes by **value = product of confidences**, then **reranks** all nodes and keeps the top m (removing reranking costs 3.62× → 3.48×). |
| **EAGLE-3** (arXiv:2503.01840) | **removes the feature-regression constraint** ("feature prediction can be seen as an additional constraint, which limits the expressiveness"). **"Training-time test"** simulates test-time steps during training. **Fuses low, mid and high layer features** into a 3k vector, reduced to k by an FC layer. Up to 6.5×. Code: github.com/SafeAILab/EAGLE (Apache-2.0 badge; the main branch is EAGLE-3/EAGLE-2; draft model in `eagle/model/cnets.py`, entry `ea_model.py`; code not read). |
| **Speculative decoding** (Leviathan, Kalman, Matias, ICML 2023, arXiv:2211.17192); **Medusa** (Cai et al., arXiv:2401.10774) | draft-then-verify with an exact acceptance rule (2–3×); multiple parallel heads with tree verification |
| **sMCL** (Lee et al., arXiv:1606.07839) | an oracle (winner-takes-all) loss: "the gradient … is backpropagated only to the lowest error predictor". Diversity emerges; there is no explicit anti-collapse term, but members that never win starve. |
| **Multiple-hypothesis prediction** (Rupprecht et al., ICCV 2017, arXiv:1612.00197) | a **relaxed WTA**: the winner is weighted 1 − ε, the others ε/(M − 1), with **ε = 0.05**, plus about 1% random dropout of predictions. Needed because poorly initialised hypotheses otherwise never win (**dead hypotheses**). |
| **Trained verifiers** (Cobbe et al., arXiv:2110.14168) | labels come **solely from actual final-answer correctness** of sampled solutions (100 per problem). There is a **separate generator and verifier** ("to limit the generator's training and prevent overfitting"); the verifier is initialised from the generator [S], with an auxiliary LM loss. Best-of-N improves to about 400 samples and then degrades (verifier-fooling). **Generator diversity "begins to collapse"** with longer fine-tuning. |
| **Process vs outcome reward** (Lightman et al., arXiv:2305.20050) | PRM 78.2% vs ORM 72.4% at best-of-1860. Process labels are better but cost labels. We use outcome supervision, which our evaluator provides for free. |
| **Accuracy from weights** (Unterthiner et al., arXiv:2002.11448) | layer-wise weight *statistics* predict accuracy (R² ≈ 0.98, gradient-boosted trees) without any forward pass, but they are not permutation-invariant. Supports cheap weight-statistic features for the verifier. |
| **Stochastic weight generation:** HyperGAN (Ratzlaff, Fuxin, ICML 2019, arXiv:1901.11058); Bayesian Hypernetworks (Krueger et al., arXiv:1710.04759); G.pt (Peebles et al., arXiv:2209.12892); p-diff (arXiv:2402.13144) | noise mapped to correlated per-layer latents, then to weights. G.pt conditions generation on a *prompted* loss (later: prompt by a target efficiency). |
| **Self-modification:** SRWM (Irie et al., ICML 2022, arXiv:2202.05780); FME (Kirsch, Schmidhuber, arXiv:2212.14392); **Darwin Gödel Machine** (Zhang et al., arXiv:2505.22954) | SRWM applies delta-rule self-updates **with no gate**. FME never discards a solution but executes worse ones less often; its related **success-story algorithm reverts self-modifications when reward drops**. DGM admits a self-modified agent only if it **compiles, can still edit, and passes staged benchmark evaluations** (10 tasks, then 50/200), and keeps an **archive**. Caveat: selection and reporting share a benchmark. |
| H1's own lineage (TASK7HA_DESIGN.md) | Doc-to-LoRA's Perceiver latents → rank components; MEND's (u, δ) gradient factors |

## 2. Architecture

### 2.1 Shared trunk (computed once per episode; H1, unchanged)

- **Input:** one support forward/backward pass at the unedited network gives per-matrix token sets {(u_i, δ_i)}, the exact dense support gradients G_l, and the support context (`srsi_meta/hyperlora.support_features`).
- **Output:** H1's Perceiver produces the **shared latent state** Z ∈ R^{8×4×128}. A pooled summary z̄ = mean(Z) ⊕ context is also kept.
- **The EAGLE-style reuse:**
  - the drafters (candidate heads) and the verifier both consume Z and the captured backbone features;
  - the backbone's own parameters (S0) are used, never retrained;
  - like EAGLE's reuse of the target's LM head and embeddings, the candidate heads reuse **H1's per-matrix output heads** (row of A, column of B per latent).

### 2.2 Candidate generator: N candidates from one trunk pass

The candidate set 𝒞 = {c₀, c₁, …, c_{N−1}}, with N = 8:

| candidate | definition |
|---|---|
| **c₀: no-update** | ΔW = 0. It is always present and is the acceptance fallback. |
| **c₁: H1** | H1's edit exactly (heads and latents unchanged). By construction, the best of the set is never worse than H1. |
| **c₂ … c_{N−1}: learned hypotheses** | Z_k = Z + Δ_k(Z, ε_k), with **hypothesis-specific latent offsets** Δ_k: a small MLP per hypothesis on Z, plus an optional noise ε_k ~ N(0, I) (HyperGAN/BHN style; off in the first proof of concept). They pass through the **shared** pre-heads and output heads, then the τ-projection. |

**Cost:** the trunk (the support pass and cross-attention) runs once. Each extra candidate costs only its offset MLP and the heads: about 2 GFLOPs, against 62 GFLOPs for the support pass (7H-B profile).

**Design notes:**
- The candidate offsets act on **latents**. The 7H-C inspection found that H1's per-support variation is lost between the latents and the edit directions. Offsets operate after that point, so distinct candidates are possible regardless.
- H1 itself is not modified.

### 2.3 Lightweight verifier V (reads the shared trunk; predicts outcomes)

For each candidate k, the verifier receives:

| feature group | contents | cost |
|---|---|---|
| shared | z̄ (detached trunk summary); the support loss by loop and exact rates (context) | 0 (already computed) |
| candidate latent | pooled Z_k − Z | ~0 |
| **first-order (Taylor) features** | g_{k,l} = ⟨G_l, ΔW_{k,l}⟩ per matrix: the exact first-order predicted change of the support multi-depth loss, from the captured gradient | 8 inner products |
| candidate geometry | ΔW_k relative norms per matrix; cosine to H1's edit; projection binding | ~0 |
| weight statistics (Unterthiner-style) | per-matrix percentiles of ΔW_k | ~0 |

**Network:** an MLP over [shared ⊕ candidate], about 0.1M parameters, with candidate-set self-attention so candidates are scored relative to each other (EAGLE-2-style reranking). It outputs, for each candidate:

| prediction | target |
|---|---|
| Ŵ_k | change in the wrong-loop area on fresh queries, relative to no-update |
| âcc_k | change in loop-8 accuracy |
| r̂_k | change in retention |
| σ̂_k | predictive uncertainty (Gaussian negative log-likelihood) |
| p̂_k(best) | the probability that the candidate is the episode's best |

**Sharing vs isolation:**
- the verifier reads trunk features **detached**: its loss does not shape the generator's trunk;
- generator and verifier are trained separately, following Cobbe et al. This avoids a generator learning to fool its verifier.

### 2.4 Speculative selection and acceptance (per episode at deployment)

1. **Draft:** run the trunk, the N candidate heads and V. The ranking is a lower-confidence-bound score s_k = Ŵ_k − β σ̂_k, with correctness and retention constraints (âcc_k ≥ −0.01, r̂_k ≥ −0.02).
2. **Check:** *actually* evaluate the top-m candidates (m = 2), together with **c₀**, on a **check set** held out from the support. The support is split into 12 instances for the trunk pass and 4 for checking, at **loops 1–8 only**. **The verifier never replaces this measurement.**
3. **Accept:** choose argmin_k measured W_check among the checked candidates, provided its improvement over c₀ is ≥ δ (= 0.25 loops) and its correctness and retention-proxy checks pass. **Otherwise use c₀ (no update).**
4. **Merge:** the accepted edit is merged, at zero inference overhead.

**Safety property** (by construction, the analogue of the exact acceptance rule): an accepted edit is never worse than no-update **on the check set**. It is not guaranteed on fresh queries; that is measured (§5).

## 3. Training

### 3.1 Candidate generation without collapse (performance-driven diversity, never rewarded for its own sake)

**Relaxed winner-takes-all on the end-to-end objective** (sMCL + MHP):
- **For each episode,** compute each learned candidate's outer objective L_k: the unchanged 7-PoC objective on held query and retention sets.
- **The loss:** L_gen = (1 − ε) L_{k\*} + ε/(N_h − 1) Σ_{k ≠ k\*} L_k, with k\* = argmin_k L_k, **ε = 0.05** (Rupprecht et al.), plus 1% random dropout of the winner.
- **Exclusions:** c₀ and c₁ are excluded from the gradient; they are fixed references.
- **Cost control:** each step evaluates a random subset of 4 learned candidates per episode.

**Why this does not force diversity:**
- **No diversity term** is added.
- **Different hypotheses specialise only if** different episodes are better served by different edits, i.e. only if specialisation improves the objective.
- **If one edit is best everywhere,** the hypotheses collapse towards it, which is the correct outcome. That would be detected, not prevented.
- 7H-C found modest family-specific headroom (SH 0.33, RM 0.22, R 0.14, DN 0.06 loops; matched > mismatched in 3 of 4 families), so some specialisation is expected but not guaranteed.

**Initialisation:** Δ_k small and random, so that hypotheses start distinct but close to H1. Warm start from the 7H-B H1 weights; H1's trunk is frozen in the proof of concept.

**Collapse monitors** (reported, never optimised):
- pairwise cosine of the candidate edits;
- each hypothesis's **win rate** (a dead hypothesis is one under 2% of episodes);
- **oracle best-of-N gain** over H1 on validation.

### 3.2 Verifier supervised by actual outcomes (Cobbe et al.)

- **Outcome data:** for training episodes, every candidate, including c₀, is applied and **actually evaluated** on fresh query and retention batches (inference only, loops 1–8). This gives true (ΔW, Δacc, Δret) targets.
- **Losses:** Gaussian NLL on each target, a pairwise ranking loss within an episode, and a cross-entropy on the best candidate.
- **On- and off-policy data:** outcomes come from the current generator **and** from replayed earlier generator checkpoints (a replay buffer), so the verifier stays calibrated when the generator changes. This is essential for §4.
- **Calibration:** calibration curves of predicted vs measured gain are reported, following EAGLE-2's confidence-vs-acceptance analysis.
- **Baselines the verifier must beat:**
  - the **Taylor-only score** (Σ_l g_{k,l});
  - a **"one-check-instance" score** (actual evaluation on 1 instance).

### 3.3 Schedule

1. Train the candidate heads (relaxed WTA).
2. Collect verifier outcome data with the frozen heads.
3. Train the verifier.
4. Optionally, one more generator round with the verifier frozen; the verifier is then refreshed on new outcomes.

The verifier is never trained on validation or test episodes.

## 4. Supporting the eventual recursive modification of the learning mechanism (interfaces only; not built)

**Target of modification:** the generator's own parameters φ (H1 heads, offsets, trunk), wrapped in the same LoRA-hook interface as the backbone. The same candidate machinery could then propose ΔΦ.

**Gate** (Darwin Gödel Machine and success-story style; never SRWM-style ungated):
- **(i)** the verifier predicts the benefit;
- **(ii)** a staged **actual** evaluation of the modified generator on held-out meta-validation episodes: a small subset first, then the full set;
- **(iii)** acceptance only if the measured improvement beats the current version with a CI > 0;
- **(iv)** a versioned **archive** with rollback.

**Separation of roles:**
- the verifier never judges a change to itself;
- acceptance always rests on actual outcomes from a frozen evaluator;
- distinct episode pools are used for verifier training, acceptance and reporting. This avoids DGM's shared-benchmark caveat.

**What this enables:** "improvement of the learning mechanism" becomes measurable as the accepted generator version's performance on **fresh** episodes and tasks over successive versions. That is the later ARC stage.

## 5. Establishing a computational advantage of learned verification

**Costs:**
- **C_trunk:** one support pass + H1 (about 81 GFLOPs; 0.10 s on MPS, measured in 7H-B);
- **C_cand:** about 2 GFLOPs per candidate;
- **C_V:** negligible;
- **C_check:** check-set evaluation per candidate (4 instances × 8 loops forward, about 2 GFLOPs);
- **C_eval:** fresh-query evaluation (for supervision and reporting only).

**Selection policies, compared on the same episodes:**

| policy | checks paid | role |
|---|---|---|
| **Exhaustive-N** | N (all candidates + c₀) | reference: the best realisable with checking |
| **Speculative top-m** (V ranks, check m + c₀) | m + 1 | proposed |
| **Random-m** (check m random candidates + c₀) | m + 1 | isolates the verifier's ranking value |
| **Taylor top-m** | m + 1 | isolates learned vs analytic ranking |
| **V-only** (accept V's top-1 without checking, subject to its uncertainty bound) | 0 | the cheapest mode; tests the verifier alone |
| H1 alone / no-update | 0 | references |

**Metrics:**
- **realised fresh-query gain** over no-update (W, acc(8), retention, T_dep at the common target);
- **regret** against the oracle best-of-N on fresh queries;
- checks used and total FLOPs;
- verifier Spearman ρ within an episode;
- top-1 agreement with Exhaustive-N.

**Learned verification has an advantage when,** at matched realised gain, it needs fewer actual checks than exhaustive evaluation. At matched checks, it gives more gain than random or Taylor selection. The amortised verifier-training cost is included over a stated number of future episodes.

## 6. Initial proof of concept (flood fill; Task 7S-B; for approval later)

**Setup:**
- **Models:** S0; H1 (7H-B) frozen as the trunk.
- **Candidates:** N = 8: no-update, H1, and 6 learned hypotheses.
- **Data:** the 7-PoC training cache for generation and verifier-outcome episodes; validation for selection and reporting.
- **Confirmation:** a newly sealed split later. The 7B sealed sets are spent.

**Prospective criteria (validation; episode-paired CIs; one seed):**

| id | criterion |
|---|---|
| G1 (non-collapse, performance-based) | the oracle best-of-N gain over H1 on fresh queries is ≥ 0.15 W with CI > 0; **and** at least 3 learned hypotheses each win ≥ 5% of validation episodes |
| G2 (verifier quality) | median within-episode Spearman ρ(predicted I, actual I), I = W_no-update − W_candidate, ≥ 0.5; Speculative top-2 regret ≤ 0.5 × Random-2 regret |
| G3 (computational advantage) | Speculative top-2 (3 checks: c₀ + 2) realises ≥ 80% of Exhaustive-8's (8 checks: all candidates, c₀ included) fresh-query gain, and beats Random-2 at equal checks (CI > 0) |
| G4 (safety) | on fresh queries, accepted edits are no worse than no-update: acc(8) ≥ −0.01 and retention ≥ −0.02 (CI lower bounds), and the no-update fallback rate is reported |

**Reading the outcomes:**
- **G1 failure** means candidate diversity has no performance value in this environment. That is consistent with 7H-C's modest headroom, and is reported, not engineered around.
- **G2 and G3 are tested** even if G1 fails, using the H1 and no-update set plus whatever diversity exists.

**Compute estimate (MPS; from 7H-B profiles):**

| stage | estimate |
|---|---|
| WTA training: 500 steps × 4 episodes × (trunk 0.1 s + 4 candidate outer passes at about 0.15 s) | about 25 GPU-min |
| verifier outcomes: 1,500 episodes × 8 candidates × fresh-query forward (loops 1–8, 32 queries, about 0.01 s) + trunk | about 5 GPU-min |
| verifier training | CPU, minutes |
| evaluation of all policies on 128 validation episodes | about 4 GPU-min |
| **total** | **about 35 GPU-min** (to be profiled before approval) |

> **7S-B correction (accounting).** N = 8 candidates in total, including no-update. Exhaustive evaluation is 8 checks, not 9. Predicted improvement is I = W_no-update − W_candidate (larger is better). The precise acceptance checks are in `srsi_meta/speculative.py` and `reports/TASK7SB_REPORT.md` §2.

## 7. Limitations and risks

- **Little to choose from:** 7H-B/C found H1 support-independent and only modest family-specific headroom. The candidate set may have little performance-relevant diversity (G1).
- **The guarantee is local:** acceptance is safe on the 4-instance check set only, and small check sets are noisy (DGM's caveat). The margin δ and fresh-query reporting address this.
- **Verifier exploitation:** a verifier trained on one generator may be exploited by later versions (Cobbe: degradation beyond about 400 samples). Replay, separate training and actual checks mitigate this.
- **The analogy is partial:** a token-level acceptance rule preserves a *distribution* exactly. Here the guarantee is a measured improvement on a finite check set. No distributional exactness is claimed.

## 8. Relation to the running diagnostics

- **7H-C:** its family-specific headroom (SH 0.33, RM 0.22 loops beyond the equal-compute control; matched > mismatched in 3 of 4 families) sets realistic expectations for G1.
- **7H-B / 7H-C:** H1's directional collapse (cos ≥ 0.998) is why candidates diverge in latent space rather than relying on H1's support dependence.
