# Looped recursive self-improvement on ARC: design, revision 3 (revision 2 plus the S0-review corrections to §3.2 and §3.3)

Date: 2026-12-31. Branch `design/looped-rsi`. Revision 1 is commit e4afc37; this file is revision 2.

**Revision 2: the user's decisions and requested changes (review of revision 1)**

| item | decision or change | where |
|---|---|---|
| D1 | Option II: ARC-AGI-1 *training* split for base pretraining and head meta-training. ARC-AGI-1 *evaluation* split into 200 development and 200 untouched confirmation tasks; the exact split is recorded and confirmation leakage prevented | §12, §9 |
| D2 | Port TRM's MIT-licensed model behind our instrumentation; no checkpoint trained on evaluation demonstrations | §3.1, §8 |
| D3 | Gate B floor pass@2 ≥ 8% with A1 > A0, reported with uncertainty and breakdowns by task category | §9 |
| D4 | Approval stage by stage; no GPU spend beyond S0 without approval | §10 |
| D5 | Pseudo-labels disabled | §5 |
| R1 | Investigate the mismatch between meta-training (future test-output loss) and deployment (future held-out-demonstration loss), and show that the deployment signal predicts real improvement on unknown outputs: gate G-align | §4.1, §9 |
| R2 | Separate the data used for proposing, verifying, and evaluating or updating the head: roles P, V and E | §3.3, §4, §6 |
| R3 | Primary metrics are future-task accuracy and retention. Loops and confidence are secondary | §7 |
| R4 | Measure proposal diversity and support dependence (collapse to a universal edit), with a universal-edit control U | §7.1 |
| R5 | H-traj, H-notraj and H-final are required ablations | §3.2, §7 |
| S0 | The S0 implementation plan is `reports/LOOPED_RSI_S0_PLAN.md`: an end-to-end prototype on ARC-Mini, Mac only. Awaiting approval | §9 |

**Sources:**
- the user's research-direction reset of 2026-12-31;
- an audit of the repository;
- four reviews of the literature that read the papers themselves (arXiv full text, code repositories, model cards). The citations are given in §2.

**How claims are tagged in this document:**
- **[F]** an established fact from the literature, read in the source;
- **[E]** experimental evidence from our own runs, from a report or ledger;
- **[D]** an architectural or protocol decision proposed here;
- **[H]** an untested hypothesis.

---

## 0. Summary

**The proposal.** A **TRM-style looped reasoner** with a *slow* trunk θ and a *fast*, per-problem task state, plus three parts:
1. **Conventional test-time adaptation** of the fast state on each new problem's demonstrations. We don't try to beat this.
2. **An improvement head H_ψ.** It reads the model's own reasoning trajectories on the demonstrations (before and after adaptation) and on the test input (no output), and proposes a **persistent** edit Δθ to the trunk. The edit is chosen so that **future, different** problems become easier.
3. **A verifier.** It accepts the edit, keeps it on probation, or reverts it, using only held-out demonstrations of *other* problems assigned the verification role: a buffer of past ones, and probation on the next ones. It never sees a test output. It never uses the current problem's own demonstrations as evidence, because those were the head's input (R2).

**Learning that persists.** The persistent edits accumulate as the model meets unseen problems one at a time. The head is first trained with ground truth on training-split streams. At deployment it keeps training itself on the same objective. Test-answer losses are replaced by held-out demonstration losses of a *third*, disjoint set of problems (the head-evaluation role). That deployment-time self-update is the recursive step. It runs only if the demonstration signal is shown to predict real improvement on unknown outputs (gate G-align, §4.1).

**Primary metrics:** accuracy on each new problem before its own edit, and retention. Loops and confidence are secondary.

**Why this shape** (§1–2):
- On ARC, small looped models work through massive *per-task gradient adaptation on the demonstrations*, not through rule induction in context [F]. Our own in-context rule induction failed on unfamiliar rules [E].
- Test-time training on each problem is strong but resets after every problem [F]. No published work shows adaptation that persists across a stream of ARC problems. The one direct test, a shared adapter, *hurt* [F]. Our HyperLoRA Stage 1–2 showed the same interference [E].
- Batch multi-task training on demonstrations does transfer across tasks [F]: HRM scored 31% when trained only on the evaluation demonstrations and 41% with the training tasks added. So persistent cross-task learning has real headroom offline. The open question is whether it can be done online, under a verifier, without test answers.

**The claim that could be novel** (§2):
- **(N1)** Trajectory-conditioned persistent edits that improve *later unseen* problems beyond conventional consolidation, at matched compute.
- **(N2)** Online self-improvement of the improvement head from the verified outcomes of its own edits, beating a frozen head.

Everything else is known in some form.

**The shortest path** (§9):
- **S0** data, porting and profiling;
- **S1** a bounded base model with a hard gate;
- **S2** the persistence premise with conventional mechanisms, plus measuring which verifier signals can be trusted;
- **S3** the improvement head (trajectory vs no-trajectory), deployed frozen;
- **S4** recursion (self-updating head vs frozen).

Then a preregistered confirmation on held-out ARC-AGI-1 tasks and transfer to ARC-AGI-2.

**Compute (§10) is the binding constraint.** The full path is estimated at about 30–45 RTX 4090-hours, about $14–20 at $0.445/h. That is more than the remaining rental credit (about $1.33 of $5). The decisions this needs are in §12.

---

## 1. What is established

### 1.1 Looped and recursive models on ARC (literature) [F]

**TRM** ("Less is More: Recursive Reasoning with Tiny Networks", arXiv 2510.04871; code MIT):
- **Architecture:** one 2-layer network (d = 512, 7M parameters) alternates two updates: z ← f(x, y, z) six times, then the answer y ← f(y, z). This is repeated T = 3 times, with gradients through the last full recursion only. Deep supervision runs up to 16 steps, carrying (y, z) forward.
- **Input:** a 30×30 grid as 900 tokens, plus a **learned embedding per (task, augmentation) ID** (16 prefix tokens). There are **no demonstrations in context**.
- **Results:** ARC-AGI-1 44.6%, ARC-AGI-2 7.8%. Trained for about 3 days on 4×H100.
- **Training data:** the training includes the **evaluation tasks' demonstration pairs** (only their test outputs are withheld), plus 1,000 augmentations. Predictions are a vote over 1,000 augmentations.
- **Halting:** a Q-head trained by BCE on correctness. At evaluation the code always runs all 16 steps.

**HRM** (arXiv 2506.21734) uses the same pipeline at 27M parameters and scores 40.3% on ARC-AGI-1.

**The ARC Prize analysis of HRM** (arcprize.org/blog/hrm-analysis):
- The hierarchy contributes little.
- **Refinement during training** (deep supervision) is essential: it adds more than 15 pp even with one loop at inference.
- Training **only on the 400 evaluation tasks' demonstrations gives 31%**, against 41% for the full 960-task run. The blog calls HRM "fundamentally a zero-pretraining test-time training approach."
- The puzzle-ID design means it "can only be applied to puzzles it saw during training."

**Follow-up analyses:**
- **Puzzle IDs:** with a blank or random puzzle ID, TRM's accuracy is **0.00%** (arXiv 2512.11847).
- **Depth:** recursion step 1 already reaches 94% of final accuracy, so recursion on ARC is "effectively shallow" (same paper).
- **Adapting TRM to unseen tasks** (McGovern, arXiv 2511.02886):
  - Adapting only the embeddings gives about 0.
  - LoRA is weak; full fine-tuning is needed.
  - The halting signal is ineffective on evaluation data.

**Released checkpoints.** Every public TRM or HRM ARC checkpoint was trained on evaluation demonstrations. ARC-AGI-2's *training* set also contains some ARC-AGI-1 evaluation tasks. None of these can be reused under our leakage rules.

### 1.2 Adapting at test time, choosing answers without labels, and self-improvement on ARC [F]

**Test-time training (TTT)** (Akyürek et al., arXiv 2411.07279):
- Method: LoRA per task, trained on leave-one-out (LOO) tasks built from the demonstrations, with invertible augmentations. Answers are chosen by voting across augmentations.
- Results: 18.3% → 47.1% on the ARC-AGI-1 public evaluation, and 61.9% with program synthesis.
- **A single adapter shared across tasks scored 24% vs 29% for per-task adapters (7 fewer tasks).** Adaptations are temporary.

**ARChitects** (arXiv 2505.07859):
- Per-task TTT from a fixed fine-tune, reset for each task.
- Answers chosen by a **product of the model's own likelihoods under 16 augmentations**:
  - 71.6% on ARC-AGI-1 evaluation;
  - the product beats taking the most likely answer, 71.6 vs 63.5;
  - the correct answer is among the candidates in 76.0% of tasks.

**CompressARC** (arXiv 2512.06104): 76K parameters, trained from scratch on each puzzle in about 20 minutes. 20% on ARC-AGI-1 evaluation. No persistence; sharing weights across puzzles is left as future work.

**SOAR** (arXiv 2507.14172): an LLM searches for programs and is fine-tuned on traces relabelled in hindsight.
- At test time, without labels, it selects by accuracy on the demonstrations plus majority vote. Two test-time iterations add about 5%.
- It re-fine-tunes from the base model at every iteration.
- Copying-style shortcut programs corrupt the vote.

**ARC Prize reports** (arXiv 2412.04604; 2601.10904):
- Every top transduction entry uses TTT; no static method exceeds 11%.
- 2025 paper awards: TRM 1st, SOAR 2nd, CompressARC 3rd.

### 1.3 Self-improvement, learned optimizers, and the risks [F]

**What has been done:**

| work | what it does | limitation |
|---|---|---|
| SEAL (2506.10943) | RL-trained self-edits (on ARC: choosing augmentations and hyperparameters) | reward needs labelled queries; forgetting under sequential edits; ARC test on 8 hand-picked tasks |
| TTRL (2504.16084) | persistent test-time RL on majority-vote pseudo-labels | fails when prior knowledge is insufficient |
| Self-Improving Transformers (2502.01612) | label-free filtering of self-generated harder examples | "error avalanche" without filtering; not looped |
| Self-Referential Weight Matrix (2202.05780) | rewrites its own weights | reset each episode |
| Kirsch & Schmidhuber (2212.14392) | self-referential meta-learning | toy scale |
| Metz et al. 2021 (2101.07367) | learned optimizers that train themselves | 500K CPU cores; no held-out evaluation |
| VeLO (2211.09760) | learned optimizer | fails outside its training horizon and scale |
| MEND, Text-to-LoRA, Doc-to-LoRA | generate weights from gradients or activations | Doc-to-LoRA is trained label-free by self-distillation |
| STOP, Darwin Gödel Machine, Gödel Agent | self-improving scaffolds and code | foundation-model weights stay frozen |

**Documented risks:**
- Self-reward leads to sudden collapse (2505.21444).
- Training on generated data loses the distribution's tails; keeping some original data limits this (2305.17493).
- Continual test-time adaptation accumulates error and forgets. CoTTA's remedies are a weight-averaged teacher and stochastic restoration to the source weights (2203.13591).
- A theoretical argument that no terminating accept gate is both reliable and non-conservative (2610.21646; abstract only).

### 1.4 Our own evidence [E]

**Base models:**
- **The looped base model (409k parameters) is weak on ARC-like data.** ARC-Mini v2: 26.5% exact on familiar families at loop 16, 0.3% on unfamiliar families. It ignores input→output pairing.
- **Rule induction from demonstrations in context fails on unfamiliar rules:**
  - Task 5G/5H: 0.000 zero-shot and after up to 8,192 adaptation updates.
  - An explicit-token control learns the same rules.
  - 5F learned the familiar rules only when given representation supervision.
- **More loops than supervised don't help.** No recurrence variant gains past its supervised loop. Flood fill is genuinely iterative: 0 → 0.98 between loops 1 and 8.

**Learned generators:**
- **They never beat a constant edit or AdamW at equal compute** (G1, H1, 7SF, 9C–10).
- **H1's gain was support-independent** (7H-B): proposals collapse to one direction.
- **HyperLoRA Stage 1–2 on Qwen:**
  - one-shot edits were beneficial and input-dependent;
  - frozen, they failed to transfer, with accumulated edits impairing later learning;
  - the persistent generator developed momentum-like behaviour (coefficient 0.81 on the previous update), with a load-bearing state;
  - held-out accuracy still about 0, with interference.

**Persistence and recursion:**
- **Persistent verified edits plateau after 1–2 commits** (Task 8: one direction) and lost to resetting each episode.
- **Label-free confidence and stability scores are unsafe acceptance signals** (7V). Statistically rigorous certification needs far more units than one ARC stream provides (20 vs 173).
- **Recursion was never demonstrated** (9D–9G: D − C ≈ 0). Self-proposals don't depend on which updater proposes them.

---

## 2. Closest prior work: overlap and where novelty could be

| component of the proposal | already covered by | what is left |
|---|---|---|
| looped base exposing per-loop states, halting | TRM, HRM, Huginn [F] | nothing new; engineering |
| per-problem adaptation from demonstrations, no test answers | Akyürek TTT, ARChitects, CompressARC, TRM/HRM (TTT folded into training) [F] | nothing new; this is our conventional control |
| label-free answer selection | augmentation voting / product of experts, demonstration accuracy (SOAR), stability across steps (CompressARC) [F] | nothing new; reused |
| generator of edits from activations and gradients | MEND, Doc-to-LoRA, VeLO, our H1 [F] | conditioning on **the looped trajectory** is a new *input*, not a new mechanism. It counts only if an ablation shows trajectory > gradients/final state alone [H] |
| persistence across a stream, label-free gating | CoTTA, TTRL, SOAR (batch), SEAL (sequential, forgets) [F] | **on ARC, no work shows adaptation that persists and helps later unseen tasks.** The shared adapter hurt [F]. This is the empirical gap (N1) [H] |
| self-modification of the improver | Self-Referential Weight Matrix (resets each episode), Metz 2021 (offline, labels, huge compute), SEAL (labelled outer loop), STOP/DGM (code, frozen weights) [F] | **online, deployment-time self-update of a neural improvement head from the label-free verified outcomes of its own past edits, vs a frozen head, at matched compute** (N2) [H] |
| accounting for compute (reasoning + adaptation + verification) | rarely reported [F] | required by us; not novel on its own |

**Caveats:**
- **Recent papers read only at abstract level must be read in full before any novelty claim:** CLOVER (2612.21750), "Continual Self-Improvement for Personal Agents" (2612.46397), and "Learning to Predict Distributions over Weight Updates for Test-Time Adaptation" (2610.01934).
- **Not yet read** for this review: online meta-learning (Finn et al. 2019, FTML), Reptile (Nichol et al. 2018) and OML (Javed & White 2019). They are directly relevant to "persistent slow weights from task-local adaptation".

**Honest positioning:**
- N1 alone is close to "CoTTA/TTRL with a MEND-style generator on a TRM".
- N2 is the sharp claim, and the one most at risk:
  - it is RL against a self-generated signal, so it inherits the documented collapse modes;
  - our own recursion attempts showed D − C ≈ 0.

---

## 3. Architecture

### 3.1 Base: a TRM-style looped reasoner with slow and fast state [D]

- **Grid encoding** (TRM): a 30×30 padded grid, vocabulary of 12 symbols, an EOS row and column, and 2D RoPE or our factorised sinusoid.
- **State:**
  - **Slow trunk θ:** one weight-shared block of 2 layers, d = 256 (about 1.6M parameters) or d = 512 (about 6.3M). It is persistent and modified only through accepted edits.
  - **Fast task state φ_τ:** a task-embedding prefix e_τ ∈ ℝ^{16×d}, plus an optional low-rank trunk delta. It belongs to one problem τ.
    - At the start of a problem it is initialised from φ_0, a persistent learned initialisation that an accepted edit may also modify.
    - It is discarded after the problem.
- **Recursion** (TRM):

  z ← f_θ(x + e_τ, y, z) is applied n times, then y ← f_θ(y, z), repeated over T outer steps.
  - Deep supervision during pretraining.
  - At inference, variable depth up to 16 steps.
- **Exposed per loop t:**
  - the answer distribution p_t (per cell), with confidence c_t (max-probability and entropy maps);
  - the change in the answer between loops;
  - pooled z_t and y_t;
  - the halting logit q_t.
- **Halting:**
  - The Q-head is trained by BCE on correctness during pretraining only.
  - At deployment, depth is chosen by stability (the answer unchanged for 2 loops) with a cap.
  - q_t is logged and never used for acceptance. McGovern found halting ineffective on unseen tasks [F].

**Why the base is built this way:**
- **Fast task state instead of in-context demonstrations.** Per-task adaptation from demonstrations is the mechanism shown to work at this scale [F]. In-context rule induction failed for us [E].
- **The fast/slow split** makes "learning that persists beyond the problem" a precise, measurable quantity: the change in θ and φ_0.

### 3.2 Improvement head H_ψ [D]

- **Role:** proposes a **persistent** edit Δθ (a rank-r LoRA on each trunk matrix) and an update Δφ_0 to the fast-state initialisation. It does **not** replace task-local adaptation, which stays conventional (AdamW on the LOO demonstration loss).
  - Reason: every learned task-local generator we built lost to AdamW or a constant edit [E].
  - The user's objective is persistent improvement, not a better optimizer.
- **Inputs:** a set of tokens, each tagged by type.
  1. **Trajectory tokens.** For each demonstration i of the current task and each loop t, both before adaptation (θ, φ_0) and after it (θ, φ_τ):
     - the error map against the known demonstration output, pooled per region;
     - confidence statistics;
     - the change in the answer between loops;
     - pooled z_t and y_t;
     - the halting logit.

     Revision 2 drops LOO folds as head inputs: they would cost one extra adaptation per demonstration. Leave-one-out stays only where the verifier needs held-out evidence (§3.3).

     **1b. Test-input trajectory tokens:** the same per-loop statistics on the current test input, *without* an error map: predictions, confidence, the change in the answer between loops, and the halting logit. The output is unknown.
  2. **Gradient tokens:** MEND-style (u, δ) factors of the demonstration loss at the adapted state, for each trunk matrix (reusing `Capture`).
  3. **Adaptation-result tokens:** the achieved fast-state change φ_τ − φ_0 and the loss reduction.
  4. **History tokens:** a memory of the last M edit outcomes, as **discrete verifier decisions only** (§3.3, "Permitted feedback"):
     - the V1 decision (provisional / reject / no evidence / busy) and the V2 settlement (commit / revert) of the head's own proposals;
     - the proposal norm, which is learner-side;
     - the stream position.

     Revision 3 removes "probation gain": it is a score computed from reserved demonstrations.
- **Network:**
  - The H1/HyperLoRA trunk: a Perceiver with latents per (matrix, rank) and heads that emit A rows and B columns.
  - Plus the Stage-1 mixing head, which combines the edit from gradient rows, parameter rows and previous-edit rows. This addresses the 39%-span limit: an AdamW update is only 39% inside the span of gradient and parameter rows [E].
  - The output is initialised to zero, and edits are capped (a safety cap whose binding rate is logged).
  - About 1–3M parameters.
- **Required ablations (R5), all on the same network, meta-training and verifier:**
  - **H-traj:** all inputs.
  - **H-notraj:** token types 2–4 only, with no trajectory tokens of either kind.
  - **H-final:** the final-loop state only, instead of the whole trajectory.

  These test the central hypothesis directly.
- **Universal-edit control (R4):**
  - **U:** the same network in `const` mode, which reads no task input. It is meta-trained with the same objective J.
  - This repeats the lesson of C1 (7-PoC, 7SF), where a single constant edit beat every adaptive method [E].
  - If H-traj does not beat U, any gain is generic, not task-conditioned.

### 3.3 Verifier V [D]

The verifier starts **rule-based**: no learned verifier until we know which signals are reliable.

**Data roles (R2).** Every task in a stream gets one fixed role for *evidence*, by sha256(uid ‖ stream seed): **V** (verification) or **E** (head evaluation), in proportion 1:1. The assignment is recorded with the stream.

| data | used for | never used for |
|---|---|---|
| **P(τ)**: task τ's demonstrations and test input (no output) | proposing Δθ_τ (head inputs) and task τ's own adaptation | verifying Δθ_τ; evaluating or updating the head |
| **V**: held-out demonstrations of role-V tasks other than τ (a buffer of past V tasks, and probation on the next V tasks) | accepting, rejecting or reverting Δθ_τ | head inputs for Δθ_τ; the head's self-update J_dep |
| **E**: held-out demonstrations of role-E tasks | the head's self-update J_dep (S4) and head-level gating | accepting or rejecting individual edits |
| **test outputs** of every task | evaluator only: the primary metrics and the alignment analysis (§4.1) | anything the system computes |

**Held-out demonstration protocol** for a task used as V or E evidence:
- One fixed demonstration h(σ) is held out: the last one, recorded.
- The fast state is adapted on the other demonstrations, then demonstration h(σ) is scored: exact match and loss.
- This uses no test output, and the held-out demonstration is never shown to the head while proposing Δθ_σ.

Roles only decide which tasks may serve as *evidence* for which decision. Every task is still solved, submitted and used to propose.

**Signals.** All are computable without test outputs.

| id | signal | data | evidence | use |
|---|---|---|---|---|
| V1 | held-out demonstration score of a buffer of *past* V tasks, adapted with vs without Δθ_τ (paired); mean gain and the worst-task drop | V | CoTTA forgetting [F]; our 4A/8 forgetting [E] | necessary: retention not worse (margin δ_r), and gain > 0 |
| V2 | probation: paired held-out demonstration gain on the *next* k V tasks, with vs without Δθ_τ (shadow model); revert if negative | V | PSV probation [E] | provisional acceptance becomes permanent |
| V3 | agreement of the test answer across augmentations | P (test input only) | product of experts / voting [F] | answer selection only, **not** edit acceptance |
| V4 | loops to a stable correct held-out answer; compute cost of the edit | V | – | secondary efficiency criterion |
| (logged only) | current-task demonstration fit with vs without Δθ_τ | P | – | diagnostic only: it is proposal data, so never acceptance evidence (R2) |
| (logged only) | confidence, halting logit, stability | P | unsafe in 7V [E]; McGovern halting [F] | never used to accept |

**Acceptance rule:** accept provisionally if V1 shows retention not worse (margin δ_r) and mean gain > 0. Make it permanent after V2; otherwise revert exactly.

**Which signals to trust is measured, not assumed.** In S2 of the path (§9), every signal is logged on streams where the evaluator, and only the evaluator, holds test outputs. Its reliability is then measured: AUC for "the edit really helps later test accuracy" and for "the test answer is correct". Thresholds are frozen before the confirmation stream.

**Permitted feedback** (revision 3, after the S0 code review; implemented in `srsi_lrsi/feedback.py`):

| channel | what may pass | what may never pass |
|---|---|---|
| verification → learner **inputs** (the head's history tokens) | whitelisted discrete events about the head's own proposals: `v1:{provisional, reject, no_evidence, busy}`, `settle:{commit, revert}` | held-out losses, gains, exact flags, scores of any kind, cotangents or gradients, reserved inputs or targets, verifier unit records, free-text reasons, any tensor |
| head evaluation → head **parameters** (J_dep) | the first-order update of ψ from role-E held-out cotangents, gated at head level | anything from role-V or proposal data. Stage S4 only; off by default (`head_update`) |

**Why the discrete channel is kept:**
- It lets the head condition later proposals on whether its earlier ones were accepted, which N2 needs. For example, it can shrink edits after rejections, or avoid re-proposing a rejected direction.
- It reveals almost nothing new: an accepted or reverted edit changes the deployed weights, which the learner already observes through adaptation. The added information is at most a few bits per task.

**Enforcement:**
- `Feedback` and `history_row` reject anything outside the whitelist.
- Test 21 perturbs every raw verifier and head-evaluator score, with decisions replayed, and requires head inputs and proposals to be bitwise unchanged.
- Test 20 shows the permitted channel changes the head's output.

**No reward for premature halting.** Loops enter only through V4, and only *given* correctness on held-out demonstrations.

---

## 4. Mathematical formulation

**Notation:**
- Problem τ has demonstrations D_τ = {(x_i, y_i)}, i = 1…m_τ, and a test input x*_τ. **The test output y*_τ is never available to the system.**
- Slow state: (θ, φ_0). Head: ψ. Fast state for problem τ: φ_τ.

**Task-local adaptation** (conventional, K steps of AdamW):

  φ_τ = Adapt_K(θ, φ_0; D_τ),  minimising L^LOO_τ(θ, φ) = Σ_i ℓ(R_{θ,φ}(x_i | D_τ∖i), y_i)

  over augmented LOO samples.

**Prediction:** ŷ*_τ = Vote_aug(R_{θ,φ_τ}(x*_τ)), at a depth chosen by stability.

**Trajectory statistics:** Γ_τ = {stats(p_t, c_t, Δy_t, z_t, q_t; x_i, y_i)}, for i ≤ m_τ, t ≤ T, at φ_0 and at φ_τ.

**Persistent proposal:**

  (Δθ_τ, Δφ_{0,τ}) = H_ψ(Γ_τ, G_τ, φ_τ − φ_0, M_τ)

**Update with the verifier:**

  θ_{τ+1} = θ_τ + a_τ Δθ_τ,  a_τ = V(V1, V2) ∈ {0, 1}, computed on role-V data only

Probation can set a_τ back to 0 within k problems; the edits are recorded in the edit ledger.

**Meta-training objective for the head.** This runs on training-split streams, where y* is known:

  J(ψ) = E_stream Σ_τ [ Σ_{σ=τ+1}^{τ+k} (L*_σ(θ_τ + Δθ_τ) − L*_σ(θ_τ)) + λ_r (L_anc(θ_τ + Δθ_τ) − L_anc(θ_τ)) + λ_n ‖Δθ_τ‖² ]

where:
- L*_σ(θ) = ℓ(R_{θ, Adapt_K(θ, φ_0; D_σ)}(x*_σ), y*_σ) is the **post-adaptation test loss on a *future, different* problem**;
- L_anc is the same quantity on anchor problems seen earlier (retention).

An optional loop term rewards fewer loops to a correct answer, conditional on correctness. It is not a halting reward.

**Gradient of J.** First-order through Adapt_K, as in FOMAML:

  ∇_ψ J ≈ Σ ⟨c_τ, ∂Δθ_τ/∂ψ⟩,  c_τ = Σ_σ ∇_θ L*_σ evaluated at the adapted state

This is the cotangent method already implemented and tested in HyperLoRA Stage 1 (exact for one step on the tiny model, with cosine 0.996 to the exact two-step gradient) [E].

**Deployment objective: the recursive step.** This is the same J with every test loss L* replaced by the held-out demonstration loss L^hd of future **role-E** problems:

  J_dep(ψ) = Σ_τ Σ_{σ ∈ E, τ<σ≤τ+k} (L^hd_σ(θ_τ + Δθ_τ) − L^hd_σ(θ_τ)) + …

Here L^hd_σ is the loss on σ's fixed held-out demonstration h(σ), after adapting on σ's other demonstrations.
- It is computable at deployment once those role-E problems have arrived.
- ψ is updated online by first-order steps on J_dep, gated at the level of the head on the *next* window of role-E tasks.
- Role-V data, which accepts individual edits, never enters J_dep. Proposal data P never enters either (R2).
- This makes ψ's learning rule a target of evaluation, not of hand design. Whether the improvement mechanism improves is then the measurable question N2.

### 4.1 The objective mismatch, and how it is checked (R1)

**The mismatch.** The head is meta-trained on L* (test-output loss of future tasks) but must operate on L^hd (held-out demonstration loss). Three things can go wrong [H]:
1. **Different inputs:** test inputs in ARC are often larger or harder than the demonstrations.
2. **Noise:** one held-out demonstration per task is a noisy unit.
3. **Goodhart:** optimising L^hd, through acceptance and through J_dep, can raise it while L* falls. This is the failure "The Self-Improvement Problem" (2610.21646) argues is generic [F].

**Measurements.** Logged on every stream where the evaluator holds test outputs: ARC-Mini, the ARC-AGI-1 training split, and the 200 development tasks. Never on confirmation tasks.
- **M1, edit level.** For every proposed edit (accepted or not), against its matched shadow on the same future tasks:
  - the demonstration-based gain ΔL^hd and the exact-match gain on held-out demonstrations;
  - the evaluator-only true gain ΔL* and Δpass@2.
  - Report: Spearman ρ, sign agreement, and precision and recall of "V1/V2 accept" for "true gain > 0".
- **M2, head level.** The same comparison for head updates: J_dep vs J.
- **M3, optimisation pressure** (stage S4). Track J (test-output) while ψ is optimised on J_dep. A rising J_dep with a flat or falling J is a detected Goodhart failure.
- **M4, objective ablation** (stage S3; requires approval). One extra head meta-trained on J_dep (demonstrations only), compared with the head trained on J, both judged by test outputs. If they match, the mismatch is benign. If the J_dep head is worse, the gap is quantified.

**Gate G-align** (preregistered before stage S2 runs):
- On the development stream at stage S2 (conventional edits) and again at stage S3 (head edits):
  - ρ(ΔL^hd, ΔL*) ≥ 0.3;
  - the precision of acceptance for "true pass@2 gain ≥ 0" ≥ 0.7.
- **If it fails:**
  - the deployment-time self-update (stage S4, N2) is not run, because its only signal would not predict real improvement;
  - the verifier rule is reported as not validated, and we return for a decision.
- The thresholds are proposals for your review.

---

## 5. Training objectives, in order

1. **Pretraining the base** (θ, φ_0, Q-head):
   - TRM objective: per-cell cross-entropy with deep supervision over (y, z) steps, the halting BCE, augmentation, and an exponential moving average of the weights.
   - Data: as decided in §12 (D1), never the stream problems.
2. **Meta-training the head (ψ):**
   - The objective J on training-split streams, with ground-truth test outputs.
   - Truncated over windows of k future problems.
   - θ is frozen except through accepted edits within each meta-stream, so the head learns to make *accumulating* edits.
   - Each meta-stream restarts from the pretrained θ_0.
3. **Deployment (no test outputs):**
   - Task-local AdamW adaptation, then the head's persistent proposals under the verifier and probation.
   - Optionally, the ψ self-update on J_dep (Stage S4 only).
   - Optionally, pseudo-labels:
     - (x*_τ, ŷ*_τ) enters the replay buffer **only** if V3 agreement ≥ a threshold and the adapted model reproduces every held-out demonstration exactly;
     - it is weighted by agreement;
     - its precision is measured by the evaluator on the development stream and switched on only if precision ≥ a preregistered floor. It is off by default.

---

## 6. Deployment process (one lifetime)

```
for each new problem τ in the stream (order fixed per seed):
    1. solve:     φ_τ = Adapt_K(θ, φ_0; D_τ)          # conventional, task-local
                  ŷ*_τ = Vote_aug(R_θ,φ_τ(x*_τ))       # submitted to the evaluator (one submission per uid)
    2. observe:   Γ_τ, G_τ (trajectories and gradient factors on LOO demonstrations, before and after)
    3. propose:   Δθ_τ, Δφ0_τ = H_ψ(Γ_τ, G_τ, φ_τ−φ_0, M)
    4. verify:    V1 on the buffer of PAST role-V tasks (held-out demonstrations; retention and transfer), cost
                  → reject, or apply provisionally (θ ← θ+Δθ_τ) and open probation for the next k role-V tasks (V2, shadow without Δθ_τ)
                  (task τ's own demonstrations are proposal data: logged, never evidence)
    5. settle:    for open probations whose window has closed: make permanent if the paired gain is ≥ 0, otherwise revert exactly
    6. (stage S4 only) update ψ on J_dep from closed windows of role-E tasks; keep the update only if the next window's
                  role-E gains do not fall (head evidence never comes from role-V tasks or from P)
    7. log:       compute spent on reasoning, adaptation, verification and the head; versions; every signal
```

**Exact revert** uses `VersionStore`: W = W_0 + ΣBA rebuilt in float64, with SHA-256 checks [E].

**Problem τ's answer is submitted before any persistent edit from τ is applied.** So an improvement can only show up on later problems, never in the score of the problem that produced it.

---

## 7. Controls and measurements, mapped to the success criteria

**Arms.** All use the same base, stream order, per-task adaptation budget K, and accounted compute.

| arm | persistent update | tests |
|---|---|---|
| A0 frozen | none, no adaptation | floor |
| A1 reset-TTT | none (adaptation each task, then reset) | conventional test-time training |
| A2 continual-TTT | keep the task-local adaptation in the trunk, ungated | continual adaptation (expected to forget) |
| A3 consolidation + verifier | Reptile step ε(θ_adapted − θ), verifier-gated | conventional persistence with the same verifier |
| H-traj (frozen ψ) | head proposal, verifier-gated | N1 |
| H-notraj / H-final | as H-traj, inputs ablated (required, R5) | the trajectory hypothesis |
| U | the same network in `const` mode (no task input), same objective and verifier | universal-edit control (R4) |
| H-self | H-traj plus the ψ self-update on J_dep | N2 (recursion) |
| (reference) offline multi-task TTT | batch training on all stream demonstrations at equal total compute | the upper reference for cross-task transfer; not a deployable arm |

**Primary metrics (R3).** Measured by the evaluator from test outputs the system never sees.
- **P1, future-task accuracy.** pass@2 on each new problem τ, submitted *before* any edit derived from τ is applied:
  - reported per stream position, in windows of 25, and for the second half of the stream;
  - paired by task against A1 (reset-TTT) and A3 (conventional verified persistence);
  - broken down by task category. ARC-AGI-1 has no official families, so the proxies are same-size vs size-changing output, grid-size bin, and number of demonstrations. ARC-Mini uses its families and levels.
- **P2, retention.** Every 25 tasks, a fixed sample of earlier problems is re-solved with the current θ (fresh fast state). It is scored by the evaluator as *checkpoint receipts*: the system gets no feedback, and scores appear only in the final report. Retention = the score now minus the score when first solved.
- **Claim condition:** primary differences are reported with 95% paired-bootstrap intervals over tasks and 3 stream orders. They are claimed only at **equal total compute** (reasoning + adaptation + verification + head).

**Secondary metrics:**
- loops to a stable correct answer;
- confidence and calibration;
- demonstration-based gains;
- compute by component;
- the alignment measures M1–M4 (§4.1);
- the diversity measures (§7.1).

Loops and confidence are never claims on their own.

| criterion | measure |
|---|---|
| improves on unseen problems | P1 against stream position |
| persists | P1 relative to A1/A3, on problems after an accepted edit |
| no test answer used | by construction: the evaluator holds y*; the system sees receipts only (tests in S0) |
| retention | P2 |
| fewer loops | secondary: loops to a stable correct answer |
| the head improves itself | H-self − H-traj on P1 in later windows; quality of later edits (V2 gain distribution); M3 |
| compute | the claim condition above |

### 7.1 Proposal diversity and support dependence (R4)

Logged for every proposal, accepted or not:
- **Diversity:**
  - pairwise cosine between proposed Δθ across tasks, overall and per matrix (distribution, mean);
  - cosine between successive *accepted* edits;
  - participation ratio (effective rank) of the stacked proposals over windows of 25.
- **Support dependence (swap test).** At every role-V task, the head also produces Δθ' from an earlier task's inputs, which is mismatched. Both are scored on the same V1 buffer. Reported:
  - the own-minus-mismatched gain;
  - cos(Δθ, Δθ').
- **Universal-edit control:**
  - the U arm (§3.2);
  - a post-hoc "mean proposal" edit applied with the same verifier.
- **Collapse flag.** Raised if mean pairwise cosine > 0.95, participation ratio < 2, or own − mismatched gain ≤ 0 (CI includes 0). It is reported, not hidden. A collapsed head cannot support N1, whatever its P1.

**Statistics:** paired by problem, 3 seeds of stream order. Every report states "not demonstrated under the tested conditions" where a result is negative.

**Headroom caveat for "fewer loops":** TRM's recursion on ARC is shallow, with 94% at step 1 [F]. Loop reductions may be small on ARC-AGI-1. This is reported, not engineered around.

---

## 8. Reusable code (from the audit; paths under `draftonrsi/`)

| need | reuse | change |
|---|---|---|
| looped model, instrumentation | `srsi_model/model.py` `LoopedReasoner` and `AdaptableLinear` (delta hooks), `diagnostics.loop_trace`, `halting.loop_features`, `train.depth_weights` (deep supervision) | add TRM-style answer state y and latent z, the task-embedding prefix, augmentation and a Q-head; 30×30 grids. Or port TRM's model file (MIT) behind the same interfaces (decision D2) |
| gradient factors, edits | `srsi_meta/adapt.py` `Capture`, `edits.py` `EditSpace` (trust region) | as is |
| improvement head | `srsi_meta/hyperlora.py` (H1, PyTorch, tested), plus the mixing-head idea from `modelrsi/mrsi/gen/hyperlora.py` (MLX; port the idea, not the code) | trajectory and history token types |
| first-order meta-gradient | cotangent method (`window_meta_loss` / `cotangents`) from HyperLoRA Stage 1–2 | port to PyTorch (about 40 lines) |
| verifier, ledger, rollback | `srsi_persist/` `VersionStore`, `PSVWindow` / probation, `trust.py`, `compute.py` `ComputeLedger`, `evidence.py` (on branch `impl/persistent-psv`) | rule-based acceptance first; PSV e-processes are kept but are not the gate (too few units) |
| evaluation hygiene | `srsi_data/evaluator.py` (submit-only learner port, one submission per uid), `tests/test_separation.py` | an ARC-AGI-1/2 JSON loader into the same port |
| development data | ARC-Mini v3 (`draftonrsi_arc`, Gate 1 passed; 30 families with hidden programs) | used as the cheap development stream and in base pretraining (D1) |
| not reused | the in-context `DemoEncoder` path (fails on unfamiliar rules), G1 (per-coordinate, beaten by constant edits), the Qwen/MLX stack | – |

**Missing:**
- Official ARC-AGI-1/2 JSON. It is public on GitHub; only task-id lists are local.
- A competent base model.
- The trajectory featuriser.
- The stream runner.

---

## 9. The smallest end-to-end implementation, and the shortest experimental path

**The smallest coherent system:**
- the base from §3.1 at d = 256;
- A1/A3 adaptation;
- H-traj with the rule-based verifier.

It runs end to end on ARC-Mini v3 streams first, which are cheap, small and have programs hidden from the model. Then on ARC-AGI-1.

**Stages.** Each ends at a gate with a stop rule, and is fixed before it runs.

| stage | what | gate / stop rule | compute (§10) |
|---|---|---|---|
| **S0** end-to-end prototype | the full architecture working end to end on ARC-Mini, plus ARC-AGI-1 ingestion and the recorded development/confirmation split: `reports/LOOPED_RSI_S0_PLAN.md` | every S0 acceptance test passes (that plan, §5); measured Mac step times; no rental | Mac only; 0 rental |
| **S1** base | pretrain the base (§5.1) on the ARC-AGI-1 training split + ARC-Mini v3 base. ConceptARC only if separately approved; it is not part of D1 | **gate B (D3):** A1 (reset-TTT) on the 200 development tasks reaches pass@2 ≥ 8%, with A1 > A0 (paired, 95% bootstrap CI over tasks), reported with the category breakdown (§7). **If it fails: stop and report; no open-ended base work** | 8–12 GPU-h |
| **S2** persistence premise and signals | A1, A2 and A3 on the development stream, with every verifier signal and M1 logged | report: does verified conventional persistence (A3) beat A1 on P1/P2? **gate G-align** (§4.1) on conventional edits. Freeze the verifier rule | 6–8 GPU-h |
| **S3** improvement head | meta-train ψ (J) on ARC-AGI-1-training-split streams (disjoint meta-train and meta-validation streams); deploy frozen H-traj, H-notraj, H-final and U on the development stream; M4 if approved | **first scientific result:** N1 = H-traj − A3 on P1/P2 at equal compute (paired); trajectory ablations; U control; diversity and support dependence (§7.1); G-align on head edits | 8–12 GPU-h |
| **S4** recursion | H-self vs H-traj, same stream and compute; runs only if G-align passed | N2 = H-self − H-traj on P1/P2; M3 (Goodhart check) | 3–5 GPU-h |
| **confirmation** | preregistered: the best arm vs A1/A3 on the 200 sealed confirmation tasks (run once); ARC-AGI-2 public evaluation transfer (run once; downloaded only at this stage) | as preregistered | 4–6 GPU-h |

**The earliest result that settles anything is the end of S3.** S2 is required anyway: it supplies the conventional persistent control and the verifier, and it answers whether *any* persistence helps on ARC. Akyürek's shared adapter suggests it may not [F].

---

## 10. Compute estimate

These are estimates [H]; S0 replaces them with measurements.

**Basis:**
- TRM, 7M parameters, about 960 tasks × 1,000 augmentations: about 160–290 H100-h [F].
- The ARC Prize analysis: about 300 augmentations are near-lossless, and 30 are within 4% [F].
- Our measurements: M5 MPS steps 0.2–1.0 s for 16k-token batches at 409k parameters [E]; the 4090 was about 2.3× the M5 on Qwen, but much more on bf16 matmuls [E].

| item | estimate |
|---|---|
| base, d = 256, about 600 pretraining tasks (D1) × 100 augmentations, deep supervision | about 1/40 of TRM's FLOPs → about 4–7 H100-h → **8–12 RTX 4090-h**. On the M5 alone, about 1–2 weeks: impractical |
| per-task adaptation | K = 100 AdamW steps, batch 32 augmented demonstration samples of 900 tokens, n = 6, T = 3: about 0.3 s per step on the 4090 → about 30 s per problem. Verification (V1 on 4 buffer tasks × 20 steps, plus V2 probation shadows) adds about ×1.5 → **about 45 s per problem** |
| one 200-problem development stream per arm | about 2.5 h on the 4090 (the ARC-Mini stream is about 4× cheaper: grids of 15×15 or smaller) |
| S2 (3 arms), S3 (meta-training about 4 h + 3 arms), S4 (1–2 arms), confirmation (3 arms on 200 + ARC-AGI-2 120) | see §9; **about 30–45 RTX 4090-h in total, about $14–20** |

**Ways to halve it, at a cost in power:**
- a 100-problem development stream;
- K = 50;
- 2 seeds.

**The Mac (M5)** handles S0, all tests, the ARC-Mini development streams, and analysis. It cannot do S1 in reasonable time.

---

## 11. Risks and untested hypotheses

1. **Base capability under our leakage rule.** There is no published result for a TRM-style model trained without evaluation demonstrations and then adapted per task. ARC Prize's guess of about 21% is speculative [F]. Gate B guards against an indefinite detour [H].
2. **Persistence may hurt on ARC.** The shared adapter cost 5 points [F], and our HyperLoRA interference points the same way [E]. If A3 cannot beat A1 at S2, N1 has strong headwinds. That would be a publishable negative under the stated conditions, not a reason to change the objective.
3. **One held-out demonstration per task is a weak signal.** Many ARC tasks have 2–4 pairs. Each V/E task contributes one noisy unit, so evidence must pool over many tasks (V1 buffer, V2 probation). Gate G-align (§4.1) tests whether this signal tracks real improvement.
4. **The head may collapse to one direction,** as H1, Task 8 and 9E did [E]. Monitor: cosine between successive accepted edits, and support-dependence (a shuffled-task control).
5. **Recursion (N2)** inherits the collapse modes of self-reward [F]. It is gated at head level by later probation gains, and D − C has been ≈ 0 before [E].
6. **The test answer must never leak** through pseudo-labels or answer submission. Pseudo-labels stay off unless their measured precision passes.
7. **"Fewer loops" headroom is small on ARC** [F].

---

## 12. Decisions (recorded 2026-12-31) and open items

**Decided by the user:**
- **D1, Option II.** ARC-AGI-1 *training* split for base pretraining and head meta-training. ARC-AGI-1 *evaluation* split into 200 development and 200 untouched confirmation tasks:
  - The split is made at ingestion: sort the task ids, shuffle with a fixed seed, recorded with sha256 of every file.
  - Confirmation tasks are sealed, including their visible parts.
  - ARC-AGI-2 *training* is never used, because it contains ARC-AGI-1 evaluation tasks. ARC-AGI-2 public evaluation is used once, for transfer.
- **D2, Option A.** Port TRM's MIT-licensed model behind our instrumentation, keeping its licence notice. No checkpoint trained on evaluation demonstrations is reused.
- **D3.** Gate B: pass@2 ≥ 8% with A1 > A0, reported with uncertainty and the category breakdown.
- **D4.** Stage-by-stage approval; no GPU spending beyond S0 without approval.
- **D5.** Pseudo-labels disabled.

**Open items, to be decided when the relevant stage is proposed:**
- the G-align thresholds (§4.1);
- the M4 objective ablation (one extra meta-training run at S3);
- whether ConceptARC may be added to base pretraining.

The original option texts are in revision 1 (commit e4afc37).
