# A unified generator for ModelRSI, built on the ARC-project generator lineage (design for review)

**Status:** design only, 2026-12-30. Nothing implemented, run or changed. No preregistration touched.

**Basis:** code-level traces of:
- the ARC-project generators: Task 4A LoRA, G1 (Tasks 6A–6C-T and 7-PoC), H1 HyperLoRA (7H), the speculative generator–verifier (7S/7SF) and PSV persistence (8), in `draftonrsi/srsi_meta`, `srsi_persist`;
- Task 9 self-modification and Task 10's editors, selector and parallel generation (`draftonrsi_9g`, `draftonrsi_t10/srsi_gsm`);
- the current ModelRSI generator (`modelrsi/mrsi/generator.py`, `llm.py`, `improve.py`, `model.py`).

Paths are relative to `experiments/exp2/`.

**Shape of the design.** It keeps the **7S shape** from the ARC project:

```
generator proposes a set of hypotheses  →  a learned ranker orders them  →  a few cheap checks  →  the independent verifier
```

It replaces the parts that failed there with a pretrained language model, plus learning from outcomes.

---

## 1. Code-level comparison of the earlier generators

| | Task 4A LoRA-Adam | G1 learned update rule (6C-T, 7-PoC) | H1 HyperLoRA (7H) | 7S/7SF speculative generator–verifier | Task 10 editors + selector | ModelRSI today |
|---|---|---|---|---|---|---|
| **Input** | Loss over loops on support | 12 features per coordinate (gradient, dense-gradient sketch ΨᵀG, 3 EMAs, normalised gradient, sign agreement, parameter, A0, previous update, activation statistic, A/B flag) + 107-d context (`srsi_meta/generator.py:36,98–135,203`) | Exact gradient factors as MEND-style (u, δ) tokens, about 8.7k per matrix, reconstruct ΣδuᵀB to 1e-9; 296-d support context (`hyperlora.py:36–75`) | H1 latents + 8×8 sketches of G_l/‖G_l‖ (816-d); the verifier also sees 35 candidate features including the Taylor term ⟨G, ΔW⟩ (`speculative.py:91–112,232`) | 17 or 55 diagnosis features: loss-trace ratios, one-change probes, configuration (`srsi_gsm/diagnose.py:20–107`) | Text: 5 stream-average scores as whole percentages, 8 signals averaged over all concepts, optional history lines (`mrsi/generator.py:56–96`) |
| **Processing** | Adam | Per-coordinate MLP 12→32→32→2 with FiLM; 22–40k parameters | 4 latents per matrix, 2 Perceiver cross-attention blocks, global self-attention, ResMLP heads; 2.6M parameters | 6 hypothesis decoders (FiLM on latents, learned step η along G_lAᵀ); verifier MLP with self-attention over the candidate set | Bayesian ridge per strategy + Thompson sampling; editors sample 1–2 settings | Qwen3-1.7B (post-trained), **thinking off, 160 tokens**, separate process (`mrsi/llm.py:11,68`) |
| **Output** | ΔW = BA over 16 steps | Per-coordinate A/B updates: conventional Adam term ×(1+o₁) + residual σ·o₂; identical to LoRA-Adam at start (`generator.py:9–12,243–255`) | One-shot rank-4 BA, latent → one row of A and one column of B, zero at start (`hyperlora.py:135,176–181`) | 8 candidates: no-change, H1, 6 hypotheses; verifier returns mean and log-variance of the gains | Typed `Modification` (parented, scope-checked, exactly invertible) | **One (setting, value) out of 65**, one-line JSON |
| **Trained** | A, B | φ by backpropagation through the full unroll, first order, with magnitude and smoothness penalties | End to end on the task objective | Decoders: relaxed winner-takes-all. Verifier: offline outcome regression on 1,000 episodes | Ridge statistics online; editors by reward-weighted ridge on about 12 observations | **Nothing** |
| **Gradients used as** | The update | Features, plus the Adam term inside the update | Exact factors as input tokens | Learned η-scaled gradient step + Taylor ranking feature | Only through the weight editor (9D meta-gradient) | **Not at all** |
| **Learns from outcomes** | — | No (frozen after meta-training) | No | Verifier offline only | Yes, online within a lifetime | No (history off by default; `notes` cannot be written) |
| **Verifier interaction** | None | Trust region only | Trust region only | Ranked candidates, 3 measured checks instead of 140 exhaustive, then acceptance | Selection gain → one sealed decision | `improve()` evaluates one proposal per round |
| **Cost** | 0.38 s per step | 6.4× Adam per step; about 10× worse at equal compute (TASK6CT:21) | 0.10 s per episode | 3 checks instead of 140 | Proposals 2% of lifetime compute; evaluation + verification 81% (TASK10_PG:86–90) | 0.47 s per reply; one unit of evaluation is 135–200 GPU-s |
| **Worked** | +18.7 points cell accuracy | Linear: residual 0.037 vs SGD 0.156; the learned residual is essential (0.46 without it) | Edits 0.88 cosine to the best constant edit, vs G1's 0.20 (structured decoding fixes coordination) | **Verifier-2 beats exhaustive by 0.055 with 3 checks** (TASK7SF:14) | B1′ 68% best editor | Avoids harmful options (6% vs 20% for random) |
| **Failed** | Exact +4.4 only | Coordinates cannot coordinate (features explain under 4% of the target, TASK7POCD:67); iterative rule too costly; saturation before stabilisation | **Edit is generic**: H1 = constant = C1 ("uses the support: FAIL", TASK7HB:37) | **Fixed edit C1 beats every policy** (TASK7SF:20); collinear hypotheses through frozen heads | Learned editors no better than frozen; selector picks only levers it has seen succeed | Right category .274 vs random .260 (H2) |

**Lost in the move to ModelRSI:**
- the gradient pathway (G1, H1, 7S);
- weight edits;
- a candidate set ranked by a learned outcome model (7S, Task 10);
- the Taylor check;
- learning from outcomes (Task 10);
- compute accounting that includes generation (Task 10's compute views; equal-compute matching now exists only on the headroom branch);
- typed, parented, invertible modification records were rebuilt as `spec.Edit`/`Registry`. That part was kept.

---

## 2. Diagnosis of the current ModelRSI generator

The failures come from how the generator was implemented, not from using a pretrained model.

1. **It throws away the model's intelligence.**
   - Thinking is disabled. The 160-token limit and one-line JSON leave no room to reason.
   - It produces `candidates` drafts and takes their *mode*. That is self-consistency without any check, so it costs k generations and adds no information.
   - It loads a separate process per batch.
2. **The input is lossy where an LLM is strong, and empty where numbers matter.**
   - `report()` averages over every concept and stream and rounds to whole percentages. The structure by kind and by concept is lost, and so is the learning curve: only start and end loss survive (`generator.py:56–96`).
   - The model **never sees a failed answer next to its target.** That is the evidence a language model reads best, and `grade` already locates the first wrong line.
   - It never sees the update statistics the recorder already stores: per-update losses, gradient norm, learning rate.
   - It never sees any gradient, even though `Reasoner.grads` computes LoRA gradients on every update (`model.py:85`).
3. **The output caps it at selection.**
   - One discrete value from 65: no magnitudes between grid points, no combination of changes, no abstaining, no confidence.
   - **No weight edits:** the "weights" family is only optimiser hyperparameters.
   - Three-quarters of the unusable replies "changed" a setting to its current value.
4. **It cannot learn.**
   - No component is trainable. `history` defaults to 0 and shows only "setting = value: ±points".
   - There is no outcome model, and nothing carries across lifetimes. `evolve` was never run on the real model, and the verifier refuses generator edits.
5. **It spends compute in the wrong place.**
   - A proposal costs about 0.5 s, but an evaluation costs minutes, and every proposal is evaluated.
   - Generation is not the cost. Unranked evaluation is. Task 10 measured the same split: proposals 2%, evaluation and verification 81%.
6. **Complexity that adds nothing:**
   - draft voting;
   - menu shuffling;
   - category-picking heuristics (`pick_category`);
   - an 800-word menu in the prompt (63% of picks come from its first quarter).

---

## 3. Mechanisms to reuse

| Mechanism | From | Use in the unified generator |
|---|---|---|
| Identity at initialisation: conventional step + learned residual with zero-initialised output scale | G1 `generator.py:9–12,243`; H1 `hyperlora.py:135` | The weight-edit head starts as "continue Adam". A learned residual is added only when trained, so day-one behaviour is safe and testable bit for bit |
| Exact gradient factors / sketches as input (not text) | H1 (u, δ) tokens; 7SF 8×8 sketches; ΨᵀG | Gradient tokens into the numeric bridge (§4.2) |
| Structured latent → row/column low-rank decoding | H1 `hyperlora.py:176–181` | Weight-edit head (§4.4). Avoids G1's per-coordinate failure |
| Learned η-scaled gradient path | 7SF `speculative.py:201–259` | Weight hypotheses = scaled, projected gradient directions |
| Candidate set always containing no-change and the strong fixed default | 7SF (C1 beat every policy) | Every proposal set includes them, so a learned proposal wins only where it adapts to the situation |
| Learned verifier / ranker with uncertainty and Taylor features; few measured checks; ranking by lower confidence bound; checks on held-out instances | 7SF verifier-2 (`speculative.py:115–186`); Task 10 Bayesian ridge + Thompson (`selector.py:66–115`) | Value model V (§4.5) |
| Typed, parented, invertible modifications; scope checks; verifier-named commit | Task 10 `modification.py`; ModelRSI `spec.Edit`/`Registry` | Output grammar compiles to `spec.Edit` (unchanged verifier) |
| Sealed data roles; version store; rollback; anytime-valid (PSV) acceptance | Task 10 `verify.py`; Task 8 `psv.py`; ModelRSI `verify/` | Unchanged. The generator still never sees verifier data |
| Compute views and a discovery-cost meter | Task 10 `compute.py`; HR `verify/compute.py` | Generation cost counted in total compute (§6) |
| Probes (one-change re-adaptation) | Task 10 `diagnose.py` | Cheap checks for non-weight candidates, run on cached adapters |
| Cumulative unverified exploration steps, separate from acceptance | Task 9G (93–96% of the external improvement) | Practice pool may chain candidates before a single verifier submission |
| Stabilisation: symlog, LayerNorm, bounded FiLM | G1 6C-R | Every trainable numeric path |

**Not to reuse:**
- iterative per-coordinate learned optimisers (too costly; cannot coordinate);
- fixed post-hoc scales {0.01, 0.03, 0.1};
- hypotheses diversified only through frozen heads;
- per-step acceptance with a K16 veto;
- reward-weighted ridge editors on about 12 observations;
- draft voting.

---

## 4. The unified generator

### 4.1 What it is
**One generator, G = (backbone, bridge, heads, memory, configuration).**
- **Backbone:** a frozen pretrained language model. Qwen3-1.7B (post-trained) now; swappable. It optionally carries a small trainable **generator adapter φ**. It is a **separate model** from the learner (Qwen3-1.7B-Base + LoRA). The two share an architecture, not weights.
- **Numeric bridge ψ:** turns gradients and numbers into **soft tokens**, which the backbone attends to.
- **Heads,** reading the backbone's hidden states:
  - **typed-edit head:** constrained decoding of typed changes;
  - **weight-edit head:** low-rank edits along gradient directions;
  - **value head ω:** predicted verified gain with uncertainty.
- **Experience memory:** past situations, proposals and outcomes.

These are one generator, not two generators side by side.
- **Not literally one forward pass.** The shared prompt (evidence, soft tokens, experience) is **prefilled once**. Each of the K candidates is then decoded, and scored by the value head, from that cached prefix. So the cost is one prefill plus K short cached decodes plus K short scoring passes.
- **Not the learner's weights.** The generator's backbone is a separate model from the learner (see the backbone note in §4.1 and §6).

### 4.2 Inputs
The state s_t = (E_t, N_t, σ_t, H_t):
- **E_t, evidence as text** (what an LLM reads well):
  - learning curves per kind and per concept;
  - for the worst concepts, 2–3 failed answers shown next to their targets with the first wrong line marked (from `grade`);
  - a retention table.
  No averages over everything.
- **N_t, numbers as tensors** (never rendered as text in the full design):
  - per LoRA module l (28 layers × {q, v, down}): gradient factors G_A,l ∈ ℝ^{r×d_in} and G_B,l ∈ ℝ^{d_out×r}, sketched to 8×8 with fixed random projections (as 7SF);
  - Adam moments m_l, v_l (sketched), ‖ΔW_l‖/‖W_l‖, per-update losses, gradient norm, learning rate;
  - the cosine between the gradients of current-concept and replayed examples, which is an interference signal;
  - per-example losses.

  Most of these already exist in `Reasoner.grads` and the recorder.
- **σ_t:** the typed system description.
- **H_t:** experience. The k most similar past (state, proposal, outcome) records, by bridge-embedding similarity.

### 4.3 Numeric bridge: deeper than text

Z_t = Resampler_ψ( {tok_l = MLP_ψ([sketch(G_A,l), sketch(G_B,l), sketch(m_l), symlog stats_l, emb(layer, module)])}_l ) ∈ ℝ^{L×d}

- **Construction:** a Perceiver resampler (H1's cross-attention design) with L ≈ 16 learned queries, mapping into the backbone's embedding space. The L tokens are placed in front of the text.
- **Stabilisation:** symlog and LayerNorm, as in G1 6C-R. About 1–3M parameters.
- **Effect:** the model attends to gradient structure the way a vision–language model attends to an image, instead of reading rounded numbers.
- **Untrained version 0 (§7, step 3):** the bridge is off, and numbers enter through the weight-edit head and the value model's checks (§4.4–4.5), *not* through the prompt.

### 4.4 Outputs: one typed language, generated from the operator registry
The output language is **compiled from the operator registry (§9)**, not written around five categories. Today's registry holds the initial library: every existing setting plus the weight-edit operators below. The five categories survive only as **tags** on operators.

The backbone thinks within a budget b (a generator setting), then emits a **proposal set** P_t = {m_1 … m_K} under grammar-constrained decoding. Each m is a list of up to 3 typed changes, or `none`.

**Settings** (memory/workspace, tools, execution, learning, weights' hyperparameters):
- `set(path, value)`, where value may be any legal value in the schema's range (`spec.SETTINGS` checks), not only grid points.
- Compiles to `spec.Edit` through the existing `Registry`. The verifier is unchanged.

**Weight edits**, for weights: `edit(scope S, direction j, scale level k)`.
- **Directions** are gradient-derived operators D_j computed from the learner's own state:
  - D_adam = −m̂/(√v̂+ε), i.e. "continue Adam";
  - D_grad = −g;
  - D_proj = −(g_new − ⟨g_new, ĝ_rep⟩ ĝ_rep), the current-concept gradient with its component along replayed examples removed (GEM/OGD-style, against forgetting);
  - D_rep = −g_rep, which consolidates earlier concepts.
- **The edit:**

  ΔW_l = Π_τ( η_k · D_j,l + s_l · R_ψ(h_t, q_i)_l ),   l ∈ S.

  Here η_k sits on a log grid; Π_τ is the trust region ‖ΔW_l‖ ≤ τ‖W_l‖; and R_ψ is the **learned residual**. R_ψ is decoded H1-style: latent query q_i → one row of A and one column of B per module, with s_l initialised to **0**.
- **At s = 0**, `D_adam` with η = lr is **exactly one Adam step**. That holds only if its moments are the learner's moments *after* folding in the current gradient: m_t, v_t, bias correction 1 − β^t at the current t, and the same per-step clipping (`learner.py:45`).
  - **Larger η is not "several Adam steps".** k real steps take k new gradients at k new points, update m and v each time, change the bias correction, clip at every step and follow the warm-up schedule. η·D_adam is one long step along frozen moments, so the two agree only to first order for small steps.
  - **"k Adam steps" is therefore its own candidate type,** produced by actually running k steps on practice data. The fixed default is one such real continuation, not a scaled direction.
  - **Optimiser state after an edit is part of the edit.** The edit says whether the moments are kept, reset, or updated as if the step had been taken. Otherwise the next Adam steps use moments that no longer match the weights.
- Weight edits are **applied to the LoRA adapter and verified like any other change.** They are recorded as a typed edit that **stores the actual delta**: ΔA, ΔB per module in the scope, at most about one adapter's size (14 MB), together with hashes of the parent adapter, the optimiser state and the gradient-input batch.
- Direction, scope, scale and seed alone do not reproduce an edit. The direction depends on the exact parent weights, the optimiser state (m, v, t) and the examples the gradient was taken on, and Metal floating-point reductions need not be bitwise repeatable across runs or library versions.
- The verifier, rollback and audit must apply *the tensor that was proposed*, not a recomputation of it.

**No-change and the fixed default** are always members of P_t. The default is the current system with one more Adam chunk. In 7SF a single constant edit (C1) beat every policy, including the oracle best-of-8 (TASK7SF:20), so:
- a learned proposal must beat the default to be worth anything;
- the default can later be a *learned constant* edit, C1's analogue, fitted across practice concepts.

**Diversity is structural, not sampled.** 7SF's six hypothesis decoders produced nearly collinear edits (cosine 0.97, all at τ, TASK7SF:191) because every hypothesis went through the same frozen heads. Here candidates differ in direction operator D_j, scope S and scale η_k. **That does not guarantee they behave differently:**
- D_adam and D_grad are nearly parallel when v is roughly uniform;
- different scopes can change outputs in the same way;
- scales inside the trust region can saturate to the same effect;
- setting changes can be inert.

So diversity is **measured, not assumed.** Each candidate's per-example loss change on a small probe batch (shared with the cheap checks) gives a behaviour vector. Candidates whose behaviour vectors correlate above a threshold with an earlier candidate are merged before any measured check, and the effective number of distinct candidates is logged per generation.

**Explicit learning-rate grid.** 7SF's learned gradient-step size stayed near zero (|η| ≈ 0.007 ‖W‖). The η grid is explicit and chosen by the model or the ranker, not learned from zero.

**Later, not now:** conditional rules (`if signal op threshold then … else …`) and procedures enter as new productions of the same grammar. The heads, value model and verifier do not change.

### 4.5 Value head and ranking (the 7S verifier, made Bayesian)
For each candidate m_i:

ŷ_i ~ N(ω_μᵀ φ_i, φ_iᵀ Σ_ω φ_i + ν²),   φ_i = [ h_t(m_i) ; c_i ]

- h_t(m_i) is the backbone's last hidden state after reading s_t and m_i. That costs one short forward pass per candidate, with the prefix cached.
- c_i are **cheap measured checks**:
  - weight edits: the Taylor term ⟨g_sel, ΔW_i⟩ on a small practice batch (one backward, about one training step), plus the trust-region ratio;
  - setting changes: a short probe on a cached adapter, an execution-only re-score (22–43 GPU-s instead of 135–200), or no probe;
  - cost features: declared training and inference cost.
- **Selection:**
  - Rank P_t by the **lower confidence bound** μ − σ, as 7SF's verifier-2 did (a Thompson sample only for exploration on the practice pool).
  - Only the top 1–2 get a measured practice check, on instances disjoint from those the proposal saw (7SF: 3 checks instead of 140).
  - Among the checked candidates, the one that passes with the best *lower bound* goes to the verifier, not the largest measured gain. Exhaustive measured choice showed a winner's curse in 7SF (TASK7SF:118).
- **Limits of the Taylor check** (7SF, TASK7SF:129): ⟨g, ΔW⟩ was *anti-correlated* with outcome among candidates that all sat on the trust-region boundary.
  - So Taylor terms are used only to compare candidates of the **same scale and scope**, or small steps (well inside τ).
  - They are always one feature of the value model, never the ranking by themselves.
  - The value model learns when to trust them.

### 4.6 Learning from experience
After each **practice** outcome y: the gain at equal compute measured on the generator's own practice pool.

**Sealed verifier verdicts are never a training signal.** They are logged for the experimenter only. Learning from them repeatedly would make the verifier's pools and statistics an optimisation target: the generator would learn what passes this verifier rather than what improves learning, which is adaptive overfitting to the holdout. Fresh units per call reduce this risk but do not remove it, because the acceptance rule and its noise are fixed. Practice and sealed roles stay separate, as in Task 10 (`verify.py:53–69`) and the ModelRSI verifier's pools.
1. **Online, every outcome:** a rank-1 Bayesian update of (ω_μ, Σ_ω), with Task 10's selector mathematics. It is cheap and calibrated, and it learns which kinds of proposal pay off in which states.
   - Learning online, from states along the whole trajectory, answers Task 8's failure: a proposer trained only at the starting weights passed 100% there and 0.5% after drift 0.05 (TASK8_REPORT:311).
2. **Retrieval:** (s_t, m_i, y_i) is appended to the experience memory. Similar past cases are shown in later prompts, which is in-context learning from outcomes.
3. **Periodically, offline on the practice pool, never on verifier data:**
   - **Value head and bridge:** train by regression on y, with Gaussian NLL plus ranking loss (7SF verifier).
   - **Generator adapter φ:** train by DPO on pairs (m⁺, m⁻) from the same state (EvoTune's idea). The target is better proposals, not imitation.
   - **Weight-head residual R_ψ:** train first-order towards the **hindsight edit**, i.e. the adapter change that extra practice training actually produced, and towards the best measured candidate. 7-PoC-D showed this supervision works with structured decoding (cosine .88) and not per-coordinate. A penalty on state-independent output addresses H1's "generic edit" failure: the loss includes the gain of R over the fixed default edit, not only over no-change.

### 4.7 How it uses the model's intelligence
- The model reads evidence (failed answers, curves, retention) and the numeric tokens.
- It **chooses where and how to act:** which family, which scope, which direction, a magnitude, combinations.
- The gradients **supply precise directions** that a language model cannot write.
- The value model **supplies calibration** that a language model lacks.

### 4.8 How it could improve itself later (not now)
Its own parameters become typed edits in the `generator` family, verified by imp@k on held-out practice learners against a frozen copy (Task 10 `mechanism.py` rule):
- configuration: K, thinking budget b, retrieval size, τ, value-model prior;
- φ, ψ, R_ψ.

This needs the verifier's generator-level test, which does not exist yet.

---

## 5. Information flow

```
 learner (Qwen3-1.7B-Base + LoRA)  ── training updates ──▶  recorder: losses, grad norms, lr, outputs, grades
        │  grads (already computed) ──▶ sketches G_A,G_B,m,v per module ─┐
        ▼                                                                 ▼
  evidence E_t (curves, failed answers vs targets, retention)    numeric bridge ψ ──▶ L soft tokens
        │                                                                 │
        └────────────▶  BACKBONE (frozen LM + optional adapter φ)  ◀──────┘   ◀── retrieved experience H_t
                               │ one shared prefix, thinking budget b
              ┌────────────────┼─────────────────────────────┐
        typed-edit head    weight-edit head               value head ω
   set(path, any legal     edit(scope, D_j, η)            ŷ ± uncertainty from
   value) × ≤3, none       + zero-init residual R_ψ       [h(m_i), Taylor/probe checks]
              └──────────── proposal set P_t (+ no-change, + fixed default) ──┘
                               │ Thompson rank → 1–2 measured practice checks
                               ▼
                 spec.Edit ─▶ VERIFIER (unchanged, own process, own data) ─▶ accept / reject / rollback
                               │ outcome y (practice) / verdict (verifier)
                               ▼
        experience memory  ─▶ online ω update; periodic offline training of φ, ψ, R_ψ (practice data only)
```

---

## 6. Keeping generation efficient

Let one generation cost C = C_prop + C_rank + C_check + C_verify. Today C_check + C_verify is nearly all of it, and every proposal pays it.

- **Proposals: one prefill, K short decodes.**
  - The prompt (evidence, soft tokens, experience) is shared, and its key–value cache is reused across the K candidates and the value head.
  - Thinking is spent once per state, not once per candidate.
  - Estimate: about 2–8 s per state for K = 8 at 1.7B (to be timed).
- **Ranking:** milliseconds. Bayesian linear on cached hidden states.
- **Checks:** at most 2 measured, and the cheap kinds first:
  - Taylor terms for weight edits, about one training step each;
  - execution-only re-scores on the cached adapter for answering changes, 22–43 GPU-s;
  - short practice runs only for training changes.
- **Verification:** at most one submission per generation, as now.
- **Model residency:** keep the generator's backbone resident, as a persistent server as in H2 or in the learner's process. That removes per-call loading. These are **two separate models**, Qwen3-1.7B-Base (learner) and Qwen3-1.7B post-trained (generator), about 7 GB in bf16 together, which fits in 16 GB.
- **Truly shared weights would be a different design.** The generator would run on the learner's own Base model with a separate generator adapter. That saves memory, lets the generator read the learner's activations directly, and would let the same learning machinery later improve the generator. It costs the post-trained model's instruction following, unless the generator adapter is trained first. This is not proposed for steps 1–4, and nothing in the design depends on sharing.
- **Gradient tokens:**
  - built from gradients already computed in training;
  - sketched once per chunk, 84 modules × 8×8;
  - the interference direction needs one extra backward on a replay half-batch per chunk.
- **Budget rule:**
  - C_prop + C_rank ≤ 5% of C_verify (Task 10 measured 2%);
  - the generator's tokens count in total compute, so every equal-compute comparison includes them.
- **Removed:** draft voting, menu shuffling, `pick_category`, the 800-word menu (the grammar replaces it), the per-call process.

---

## 7. Minimal implementation plan

The plan refactors ModelRSI; it does not create another system. Each step has tests and runs no experiment.

| Step | Content | Reuses | Trainable? |
|---|---|---|---|
| **0. Consolidate** | Merge `impl/modelrsi-headroom` into `impl/modelrsi`, coordinated with the other session, which owns that checkout. Move the generator into a package `mrsi/gen/`. Keep `ModelGenerator.propose(system, runs, log, seed)` so `improve`, `imp_at_k` and the verifier are unchanged. Keep the current generator as `gen/legacy.py` for comparison | everything | – |
| **1. State** | `gen/state.py`: curves per kind and per concept; failed answers next to targets with the first wrong line (from `grade`); retention; update statistics from the recorder; gradient sketches through a `lifetime` hook (the HR branch already has `observe`) | recorder, grade, Reasoner.grads | no |
| **2a. Operator registry v2** | `mrsi/ops/` (experimenter side, outside the generator's editable space): versioned, append-only descriptors (§9.2). One descriptor for each existing setting operator, `weights.delta@1` and `weights.adam_steps@1`. A wrapper so that `spec.Registry`, `spec.Edit` and the verifier keep working unchanged. System description v2 with a `components` list; every existing system maps to it one to one (§9.4) | spec.Registry, spec.SETTINGS checks | no |
| **2b. Typed output** | `gen/grammar.py`: proposal grammar **generated from the registry view** (§9.5). Level 1 (Apply) enabled. Level 2 (Compose) and Level 3 (Extend) are parsed and logged but **refused** (Extend refused unconditionally). Gap notes are logged. Constrained decoding, or parse plus one repair turn. Thinking budget b as a generator setting | registry v2 | no |
| **3. Proposal set + ranker** | `gen/propose.py`: K candidates from one cached prefix, plus no-change and the fixed default. `gen/value.py`: Bayesian ridge on [hidden state, check features] with Thompson sampling. `gen/memory.py`: append-only experience store with retrieval | Task 10 `selector.py` mathematics; 7SF candidate set | ω online only |
| **4. Gradient-direction weight edits** | `gen/weights.py`: directions D_adam, D_grad, D_proj, D_rep; scope; η grid; trust region; Taylor check. Applied to the LoRA adapter as a typed edit that stores the actual delta and the parent hashes. **No learned residual yet** (s = 0) | Adam state in `Learner`, `Reasoner.grads`; G1/7SF ideas | no |
| **5. Learned parts** (only after steps 1–4 have produced experience data) | Numeric bridge ψ; residual R_ψ (zero-initialised, structured decoding); generator adapter φ by DPO; offline value-head training | H1 resampler design; 7SF verifier losses; EvoTune | yes |
| **6. Self-modification** (later) | Generator family editable; verifier's generator-level test; imp@k against a frozen copy | Task 10 `mechanism.py` | – |

Steps 1–4 contain **no trained component except the online value model**. They fix the diagnosed limitations (input, output, learning, efficiency) and restore the gradient pathway and weight edits.

**Tests for each step:**
- stub language model and tiny model (as `tests/conftest.py`);
- grammar round-trips;
- `none` and fixed-default members are always present;
- `D_adam` at η = lr with post-update moments equals one real Adam step, bit for bit;
- the "k Adam steps" candidate equals k real `Learner.update_weights` calls;
- a stored delta re-applied to its parent adapter reproduces the candidate exactly;
- merging of functional duplicates works;
- no sealed verifier verdict reaches the value model's training data;
- `mrsi/gen/` contains no category names except through descriptor tags (a lint test);
- the grammar regenerates when an operator is added to a test registry;
- Compose and Extend proposals are refused with a logged reason;
- no descriptor may declare an output that touches the verifier, acceptance criteria, budgets, ledgers, data roles or the registry's status transitions;
- trust region respected;
- no verifier data reachable from `gen/` (import and data-role test).

**Later evaluation** (to be preregistered separately, not proposed now):
- the recorded H2 planted-fault prompts as a regression set;
- imp@k on practice learners, legacy against unified, at equal total compute.

---

## 8. Decisions for review
1. Accept the 7S-shaped single generator (backbone + bridge + three heads + memory), and the order of steps 0–4 before anything is trained.
2. Branch consolidation (step 0) touches the other session's checkout, so it needs your go-ahead and coordination with it.
3. Backbone: keep Qwen3-1.7B (post-trained) for steps 1–4, so that implementation is separated from capability. A larger local model can be swapped in later behind the same interface.
4. Extensible modification space (§9): accept the three capability levels, the descriptor and lifecycle design, and that only Level 1 is enabled in the first implementation. Level 2 needs a separate review. Level 3 stays refused until its sandbox and verification gate have been designed and reviewed.

---

## 9. An extensible modification space

**Principle.** The five categories are the **initial library**, not the definition of what can change. The generator never sees a category list. It sees an **operator registry**, and every proposal is expressed in a language compiled from it. New operators join the registry only through an independent gate, and the gate itself is outside the generator's reach.

**Why the current code cannot do this.** ModelRSI closes the space in two places:
- `Registry.add` refuses any operator whose family is not one of the five fixed `FAMILIES` (`modelrsi/mrsi/verify/spec.py:122`);
- `validate_system` refuses any system description with keys outside the fixed settings schema (`spec.py:63–71`).

So a new mechanism cannot even be represented today.

### 9.1 Three capability levels

| Level | What the generator does | Example | Meaning comes from | Status in the first implementation |
|---|---|---|---|---|
| **1. Select / parameterise** | Applies a registered operator with arguments | `memory.replay = 0.4`; `weights.delta(scope = layers 20–27 down_proj, direction = D_proj, η = 3e-4)` | The operator's own code | **Enabled** |
| **2. Compose** | Writes a program over registered operators: sequence, conditional on observable signals, schedule | "if replayed-example loss rose by > 0.1 since last seen, then replay 0.75, else 0.25"; "every chunk: 2 real Adam steps, then a D_proj edit on the top 4 layers" | Entirely the existing operators. No new code runs | Represented and parsed, **refused** until reviewed |
| **3. Create** | Proposes a new operator: a descriptor plus an implementation | A new loss weighting computed by a small network from per-example signals; a new learning rule for a subset of adapter matrices; a new numerical transform of gradients | New code or new neural parameters | Represented in the schema, **refused unconditionally**; gate designed later |

**How a verified composite enters the library.** A verified Level-2 program can be registered as a **macro operator** with its own descriptor, so the library grows without new primitives (the DreamCoder idea). Level 3 is the only level that adds new behaviour to the runtime.

### 9.2 Operator descriptors: what the generator reasons about

Every operator, built-in or created, is registered as an immutable, content-addressed descriptor:

```
name@version          e.g. weights.delta@1, memory.replay@1, macro.cond_replay@1
kind                  setting | weight_edit | composite | module | rule | transform
acts_on               hook points: select | loss_weights | update | lr | memory | answer | state slot (named)
reads (inputs)        typed observable signals, e.g. per_example_loss, grad_sketch[l], adam_moments, prompt_text,
                      replay_loss_rise. Never verifier data, never evaluation instances.
writes (outputs)      typed effects, e.g. system field, adapter delta (bounded), runtime component, answer procedure
parameters            typed schema with ranges, the source of the grammar for this operator
constraints           preconditions; invariants (deterministic given seed; trust region; no I/O; no access outside reads)
cost model            declared training / inference cost per application (FE or GPU-s; memory), checked by the runner
reversibility         exact inverse, or snapshot plus restore; the runner refuses operators without one
tests                 hashes of unit / property tests the implementation passed
provenance            author (human | generator), parent proposal, verification record, code / parameter hash
status                built_in | sandboxed | practice_passed | certified | retired     (append-only history)
tags                  weights | memory | tools | execution | learning | ...   (reporting only, not structure)
```

**Two descriptors per operator.** Descriptors are written for the generator (rendered compactly into its prompt and embedded for the value model) and for the runner (enforced). The generator's view is filtered to operators whose status is `built_in` or `certified`.

### 9.3 The registry: versioned, append-only, and outside the editable space

- **Content-addressed and immutable.** Entries are keyed by name@version and hash. An entry never changes; a change is a new version. Every system pins the versions it uses, so old results stay reproducible.
- **Lifecycle,** with every transition made by the **experimenter-side registrar**, never by the generator:

  ```
  proposed → sandboxed (static checks, tests, resource limits) → practice_passed (generator's practice pool)
           → certified (independent verifier, own process, sealed data) → available
           → retired (rollback or supersession; history kept)
  ```

- **Admission requirements for any operator:**
  - **independently evaluated:** certified by the verifier on its own data;
  - **resource-bounded:** the declared cost is enforced by the runner, and exceeding it aborts and rejects;
  - **reversible:** an exact inverse or a snapshot;
  - **isolated:** it reads only the declared observation fields, through a narrow interface object, with no file system, network, verifier handles or evaluation data.
- **Admission is a policy, not a person** (user clarification, 2026-12-30). The registrar applies an `AdmissionPolicy`: an immutable rule set loaded from an experimenter-side file pinned by hash. It is not part of any system description and is not readable or writable through the generator's interfaces.
  - **During initial development:** the policy is `HumanApproval`. Every transition to `certified` also needs a signed approval record from the experimenter.
  - **Later:** the policy can be replaced by `AutomaticAdmission`, under which the registrar admits or rejects new operators by externally fixed criteria: sandbox tests, resource bounds, reversibility, practice result, and certification by the independent verifier. No human is in the loop for each operator.
  - **Who can change the policy:** only the experimenter, by publishing a new policy version. The generator can neither change it nor choose which policy applies.
  - **Today:** Levels 2 and 3 stay disabled, so no generator-created operator reaches the admission step at all.
- **Outside the editable space, structurally:**
  - the verifier (code, pools, acceptance criteria, statistics);
  - compute budgets and ledgers;
  - data roles;
  - the registry's status transitions and the sandbox limits;
  - the admission policy.

  These are not fields of the system description. No descriptor may declare them as outputs, and the registrar rejects any such descriptor. The verifier's code hash is checked at each verification, extending H3's process boundary.

### 9.4 The system description becomes open

The system description changes from five fixed families to:

```
system = { base:       today's settings (state of the built-in setting operators, exactly as now),
           components: [ {op: name@version, args, position at its hook point} ... ],
           adapter:    pinned adapter + list of stored weight deltas (with parent hashes) }
```

- **Validation** goes through the registry: each component's arguments are checked against its descriptor's parameter schema.
- **Compatibility:** every existing system is `base` with no components. Old hashes, results and preregistrations are unaffected, because the new form is a superset that maps old systems one to one.
- **Runtime:** the learner, `answer` and `lifetime` gain **extension points** at the existing hooks: select, loss, update, lr, memory and answer, plus the `observe` signal hook. Components run there in declared order, through the isolation interface, under the runner's resource limits. Built-in behaviour is the empty component list, so it is unchanged.

### 9.5 Proposal representation: room for extensions to the space itself

```
Proposal := { rationale, changes: [Change] (≤ 3), expected_gain, declared_cost, gaps: [Gap] }
Change   := Apply(op@version, args)                        -- level 1
          | Compose(program over Apply, if(signal ⋈ θ), schedule) -- level 2
          | Extend(OperatorSpec)                            -- level 3
          | None
OperatorSpec := { descriptor (as 9.2, status = proposed),
                  implementation: macro(program)
                                | module(family from a vetted list, e.g. small MLP / attention over declared
                                  inputs, with parameter budget and init = identity / zero output)
                                | code(restricted DSL, later),
                  justification, tests }
Gap      := { observed failure signal, needed capability (hook, reads, writes), why no registered operator suffices }
```

- **The grammar is generated from the registry view.** Adding an operator adds productions automatically, with no change to the generator's code.
- **In the first implementation:** Apply is enabled. Compose and Extend are parsed, logged and refused with a reason. Gaps are logged.

### 9.6 Reasoning about missing capabilities

To find gaps, the generator receives, besides the descriptors:
- a **coverage map:** which hook points and signals the registered operators read and write;
- **unaddressed failure signals:** signals in the evidence that no operator declares as a target;
- **past failures** whose rationale named a missing capability.

It may emit `Gap` records, in any proposal or on its own.
- **While Level 3 is refused,** gaps are research output: precise, human-readable requests for new operators, which we can implement and register through the same gate.
- **Later,** gaps seed Level-3 proposals.
- **Gap reasoning can be measured without creating anything:** withhold a known operator from the registry (for example conditional replay) and check whether the generator names the missing capability. This is the "reach test" idea in the other session's report.

### 9.7 Consequences for the unified generator (§4)

- **Typed-edit head → operator-application head.** It decodes `Apply` (and later `Compose`/`Extend`) over descriptors, not over categories.
- **The weight-edit head is not special in the architecture.** Its outputs are arguments of the registered operators `weights.delta@1` and `weights.adam_steps@1`. A future generator-created learning rule is another operator at the `update` hook.
- **The value model includes descriptor features:** an embedding of each descriptor, plus its declared cost. A newly certified operator then gets a prior from similar operators instead of starting from nothing.
- **Experience memory and statistics** are keyed by name@version.
- **Generator self-modification (step 6)** becomes operators whose descriptors `act_on` the generator's own configuration and adapter. They pass through the same lifecycle and are judged against a frozen copy.

### 9.8 Not implemented, by your instruction
- **No unrestricted operator creation:** Extend is refused unconditionally.
- **No code execution of generator-written implementations.**
- **No new neural modules from the generator.**
- **Level 2 waits for its own review,** because conditional programs change runtime behaviour even though they add no new code.

---

## 10. Implementation status (2026-12-31, branch `impl/modelrsi-headroom`)

| Step | Status | Where |
|---|---|---|
| 0. Consolidate | `impl/modelrsi` (3d7c202) merged into `impl/modelrsi-headroom` (012dfe6), with no module changed on both sides. `impl/modelrsi` itself is **not moved**: the other session will ask the user before merging it | git |
| 1. State | Done: per-concept evidence, failed answers next to references, retention, execution signals, compute; numeric snapshots per chunk (observation only, tested) | `mrsi/gen/state.py`, `system.numeric_snapshot`, `evaluate.save_numeric` |
| 2a. Registry v2 | Done: descriptors (no category in structure; tags only); versioned, append-only; admission policies (`HumanApproval` now, `AutomaticAdmission` defined); protected outputs refused; level 1 only; open system description with `components`; verifier works unchanged with it | `mrsi/ops/` |
| 2b. Typed output | Done: grammar generated from the registry view; strict values (fixes the current-value flaw in the new path; the legacy parser is unchanged); Compose/Extend refused with reasons; gaps recorded | `mrsi/gen/grammar.py` |
| 3. Proposal set + ranker + memory | Done: think once, K candidates from one shared prefilled cache; no-change and data-driven default always present; registry-checked; lower-bound ranking with Thompson exploration; practice-only experience memory; `improve(..., checks=c)` measures the top c and learns from each outcome | `mrsi/gen/unified.py`, `value.py`, `memory.py`, `llm.py` (propose/embed modes), `improve.py` |
| Functional diversity | Done: optional short-run probe (losses after one chunk + answers); merge only when both agree; reported as unmeasured without a probe | `mrsi/gen/probe.py` |
| 4. Weight operators | Done: `weights.adam_steps@1` (real updates); `weights.direction_step@1` (adam / grad / proj, scope, step size, trust region, moments keep/advance; exact one-step Adam equivalence tested); `weights.init_from@1` (stored adapter by sha256 under artifact roots) | `mrsi/ops/builtin.py`, `lifetime.py` hooks |
| 5. Learned parts | **Interface only.** The numeric bridge exists with zero output and is off. The hidden-state value features exist and are off by default. The generator adapter (DPO) and residual weight head are not implemented | `mrsi/gen/bridge.py` |
| 6. Self-modification | Not started; generator-family edits are still refused by the verifier | — |

**Tests:** 217 pass (`tests/`), including the tiny-model tests.

**Real-model smoke check** (`scripts/gen_smoke.py`, `results/modelrsi/gen_smoke/`, 46.5 GPU-s):
- What ran: one generation on recorded H2 practice runs, with no training and no evaluation.
- The pipeline works end to end: 6 valid proposals; refusals of "already set" values; gap notes.
- Not evidence of quality: n = 1. On this case the proposal (more replay) does not address the planted fault (learning rate too low). The 768-token thinking budget was used up, and one gap note names an operator that exists.
