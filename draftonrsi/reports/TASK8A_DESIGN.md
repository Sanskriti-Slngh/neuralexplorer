# Task 8A design: a computational-abstraction environment

> **ARCHIVED (2026-12-29).** The reviewer decided not to proceed with Task 8B. This design is kept as a potential future computational-abstraction environment; nothing from it has been implemented, generated or trained. Current priority: Task 7H-A (`reports/TASK7HA_DESIGN.md`).

**Scope:** design and literature inspection only. No training, no dataset generation, no implementation.

**Task 7B is closed at `3399aa5`.**
- **Preserved:** its results, checkpoints, preregistration and the unattainable-Gate-O verdict.
- **Not done:** S1 is not retrained, no gate is relaxed, no specialists are run, and no generator is trained on flood fill.
- **Specialist headroom:** **empirically unmeasured.** It is not a failed experiment: the specialists were never run.

**Later flood-fill evidence that informs this design** (results preserved, not revisited):
- **7-PoC:** the learned generator saved 1 loop, which missed PC1.
- **7-PoC-D:** the update scale binds even a free per-coordinate table, and the coordinate-wise network did not reproduce a known efficient edit within that diagnostic's budget.

## 0. Summary

**The environment: Group-Program Execution (GPX).**
- **Instance:** a register state x ∈ Z_nᴸ and an explicit program P, a word over a small fixed alphabet of elementary invertible operations. The target is P(x).
- **One algebraic structure, many shortcuts:** the operations generate one finite group, G = Aff(Z_n) × Π_L. Every phenomenon listed in the task is a consequence of that group:
  - repeated addition becomes multiplication; repeated doubling becomes exponentiation;
  - inverse pairs cancel;
  - finite-order elements make transformations periodic;
  - value and position operations commute;
  - repeated blocks are reusable intermediate computations.
- **The executor has no shortcuts:** an interpreter that runs P op by op needs depth proportional to |P|.
- **Efficient strategies exist and their costs are known analytically:**
  - composing normal forms associatively takes O(log |P|) depth;
  - class-specific shortcuts take O(1): counting, free reduction, exponent reduction modulo the order, factor separation, block exponentiation.
  - Liu et al. (2023) prove such shortcuts exist for automata and groups, and find shallow Transformers learning them with standard training.
- **What varies is the computational structure:** which shortcut applies, and how much depth it can save, changes across programs and across episodes. It is not only the input distribution.
- **The design never supplies a shortcut:** it supplies elementary operations and outcome feedback only. Discovery is measured as a change in the **depth-scaling law** T_α(m) on unseen lengths, operands, compositions and representations. It is never measured by matching a provided simplification.

**Architecture:** reuse the looped Transformer (`srsi_model/model.py`) and the stabilised generator (`srsi_meta/generator.py`) unchanged.
- **Backbone:** a new backbone is trained for the new environment. Only configuration changes: canvas, `max_loops`.
- **Generator:** the 7-PoC-D limitations enter as **prospective gates**, not redesigns.

**Minimal experimental plan (Task 8B):** environment implementation and validity checks, the base executor S0′, strong external efficiency training S1′, and the headroom gates. About 75 GPU-min. Generator experiments are deferred to 8C, behind the gates.

## 1. Lessons from earlier environments

| earlier failure (report) | what happened | how GPX addresses it |
|---|---|---|
| demonstration-independent shortcuts (`TRAINING_AUDIT.md`; 5E) | 21 of 36 ARC-Mini generators were solvable from family identity plus the query; the 5E encoder learned only a shape cue | there is **no hidden rule to infer**: the program is explicit. Support examples are experience for adaptation, not the specification. Order-insensitive heuristics are scored and must fail (§4.5). |
| insufficiently diverse rules (5D, 5G) | 4–8 D4 operations collapse to 8 symmetries | 9 elementary operations generate \|G\| = n·φ(n)·\|Π_L\| distinct normal forms (for example 7·6·12 = 504 with D₆), with \|Σ\|ᵐ programs, 6 structure classes and several moduli and lengths |
| ambiguous demonstrations (5E–5H) | rules were under-determined by the demonstrations | semantics are fixed and explicit. The modulus is given as a token. Every target is exactly determined by (P, x, n). |
| shape and output-dimension shortcuts (5A: output dimensions 83–100% predictable) | the size head could be right without any computation | output size equals input size by construction, so dimensions are **excluded from success**. Success is exact cell match. "Copy input" is a scored baseline. |
| generic multi-depth training exhausting headroom (7B: S1 took W from 4.54 to 0.69) | ordinary efficiency training removed nearly all in-family depth headroom | **gate V4** measures the headroom *remaining after* strong external efficiency training (S1′), on **held-out lengths and classes**, where generic training on m ≤ m_train cannot directly supervise. If S1′ already shows sublinear scaling everywhere, the generator question reduces to learning efficiency (E7). |
| poor generalisation to unfamiliar rules (5G: 0.000; 5H: a rule-induction bottleneck) | new D4 rules collapsed onto a familiar embedding | "unfamiliar" means **new compositions, lengths, operands and representations of taught operations**, which are always executable by composition. New-operation induction is deferred (§8). |
| retention failure from missing coverage (7B: S1 never output side 3) | the training families lacked 3-sided grids | an explicit **coverage matrix** (operation × n × L × class × length band) is satisfied by every training stream, and retention covers the full matrix (§3.3) |
| overfit criterion mathematically unattainable (7B Gate O on S1) | W = 0.55 was below the 1.0-loop threshold | **gate rule V0:** every threshold is defined relative to the base's *measured* headroom, and checked for attainability before its stage runs |
| recurrence does not use more loops than trained (5D-R) | flat or harmful extra loops | supervision at a **length-proportional loop count** T(m) (as in Fan et al., 2025). The architecture already re-injects the input every loop, the "recall" of Bansal et al. (2022). Progressive multi-depth variants are tested as S1′. |
| generator limits (6C-T; 7-PoC-D) | 10× worse at equal compute (linear); update-scale cap; the coordinate-wise network did not reproduce a known edit | not redesigned. **Gates V5 and V6** (§6) replicate the 7-PoC-D reachability and supervised-reproduction checks in GPX before any meta-training. A σ₀ ∈ {1, 4} pilot uses an existing argument. |

## 2. Environment: Group-Program Execution

### 2.1 Objects

**State:**
- x = (x₁, …, x_L) ∈ Z_nᴸ, with modulus n ∈ N_mod and length L ∈ N_len;
- n ≤ 10, so values are the colours 0–9;
- training uses n ∈ {5, 7} and L ∈ {4, …, 8}; testing adds n = 9 and L ∈ {9, 10}.

**Elementary operations** Σ (each a bijection of Z_nᴸ; u is a fixed unit mod n given per episode, and u = 2 for odd n):

| symbol | action | type | order |
|---|---|---|---|
| INC | xᵢ ↦ xᵢ + 1 | value (affine) | n |
| DEC | xᵢ ↦ xᵢ − 1 | value | n |
| MUL | xᵢ ↦ u·xᵢ | value | ord_n(u) |
| DIV | xᵢ ↦ u⁻¹·xᵢ | value | ord_n(u) |
| NEG | xᵢ ↦ −xᵢ | value | 2 |
| ROL | (x₁, …, x_L) ↦ (x₂, …, x_L, x₁) | position | L |
| ROR | inverse of ROL | position | L |
| REV | (x₁, …, x_L) ↦ (x_L, …, x₁) | position | 2 |
| SWP | swaps x₁ and x₂ | position | 2 |

**Program:** P = g₁ g₂ ⋯ g_m ∈ Σᵐ, applied left to right: P(x) = g_m(⋯ g₁(x)).

**Group:**
- G = ⟨Σ⟩ = Aff(Z_n) × Π_L, because value operations act identically on every position and so commute with position operations.
- Π_L = D_L (⟨ROL, REV⟩) for the main classes, or S_L (⟨ROL, SWP⟩) for a control.

**Normal form** of any program: a triple (a, b, π) ∈ Z_n^× × Z_n × Π_L with P(x) = π(a·x + b·1). Composition rule:

(a, b, π) ∘ (a′, b′, π′) = (a·a′, a·b′ + b, π∘π′), applied right to left.

The normal form is **never given** to the model, nor is any intermediate state.

### 2.2 Structure classes (episode-level computational structure)

Each episode draws a class c, parameters θ_c, a modulus n, a unit u, a length L and a length band. Support and query programs come from the same (c, θ_c). The class determines **which efficient algorithm exists**:

| class | program generator | efficient strategy available (not given) | analytic depth (composition steps) |
|---|---|---|---|
| **C-POW**: powers | g^k, g ∈ Σ, k ∈ [2, k_max] | count k and apply g^k: repeated addition → +k·1, repeated MUL → ×uᵏ | O(1) given counting |
| **C-CAN**: cancellation | random walks with backtracking (each step undoes the previous with probability p_c) | free reduction; the result is the reduced word | depth of the reduced word |
| **C-PER**: periodicity | words mixing g^{k·ord(g)+r} with finite-order g (ROL, NEG, MUL) | reduce exponents modulo the order | O(1) per block |
| **C-FAC**: factor commutation | interleaved value and position operations | separate the factors: compute (a, b) and π independently | O(log m) for each factor |
| **C-BLK**: reusable block | Q^k, \|Q\| ∈ [2, 4], k ∈ [2, k_max] | compute Q's normal form once, then exponentiate (repeated squaring) | O(\|Q\| + log k) |
| **C-GEN**: generic (control) | uniform random words over Σ | associative composition only (parallel prefix) | ⌈log₂ m⌉ |
| **C-SYM**: non-solvable control | uniform words over ⟨ROL, SWP⟩ with L ≥ 5 (Π = S_L), plus value operations | no O(1) shortcut is believed to exist for non-solvable groups; log depth suffices | ⌈log₂ m⌉ |

C-SYM rests on Liu et al. (2023): O(log T)-depth solutions always exist and O(1)-depth simulators are common for solvable structure (Krohn–Rhodes, circuit complexity). The claim that non-solvable groups need more than constant depth is **conditional on standard circuit-complexity conjectures**, and is used here only as a control expectation.

**Genuine structure variation vs input variation:**
- **What is fixed:** the interpreter, i.e. the mapping (P, x, n) ↦ P(x).
- **What varies:** across classes, the **minimal-depth algorithm differs in kind** (counting, free reduction, exponent reduction, factor separation, block exponentiation, generic composition), and so does the depth it can save. This is the sense in which the computational structure varies. In flood fill (Task 7) every instance had the same algorithmic structure (BFS), and only its geometry varied.
- **Within an episode:** programs share a class, so support examples carry information about which shortcut will pay off on the queries.
- **What does not vary:** the meaning of operations never changes between episodes. Doing so would reintroduce rule induction (5G/5H).

### 2.3 Encoding for the existing backbone (configuration changes only)

**Tokens** (`srsi_model/data.tokens_for`, roles reused):
- the state as a 1 × L query grid (role QUERY_IN);
- the program as a 1 × m grid (role DEMO_IN, pair 0) whose colours encode the operation symbols 0–8;
- the modulus as a one-cell grid (role DEMO_OUT, pair 0, colour n − 1);
- the unit u as a second one-cell grid (role DEMO_OUT, pair 1, colour u);
- the output canvas, C × C with C = 10, of which the target occupies row 0. The size head is trivial and excluded from scoring.

**Size and limits:**
- Lengths: m_train ≤ 24, m_test ≤ 48, which is below MAX_POS = 64.
- About 125 tokens per instance, which is 1.7× flood fill's 73.
- `max_loops` is raised from 16 to 24 (configuration).

### 2.4 Splits

| split | content | purpose |
|---|---|---|
| train | all classes except the held-out ones; n ∈ {5, 7}; L ∈ 4–8; m ≤ 24; all operations in every class where they apply | base and efficiency training, meta-training |
| val_in / test_in | same classes and ranges, fresh programs and states | in-distribution |
| test_len | the same classes with m ∈ 25–48 | **length extrapolation** (abstraction vs memorisation) |
| test_operand | n = 9 (u = 2; note: not prime), L ∈ {9, 10} | **unfamiliar operands** |
| test_comp | programs containing operation **adjacencies never seen in training** (selected adjacent pairs are excluded from all training programs) | **unfamiliar compositions** |
| test_rep | equivalent rewritings of test programs: DEC ↔ INC^{n−1}, inserted cancelling pairs, NEG ↔ MUL^{ord/2} where valid | **representation invariance**: the same function should give the same accuracy at no greater depth beyond what the extra length justifies |
| test_class | one held-out structure class (C-BLK) | **unfamiliar structure** |

**Sealing:** sealed versions of every test split are built with hash exclusion (the Task 7B machinery), with manifests and single unsealing.

## 3. Training the backbone (S0′) and the controls

### 3.1 S0′: base executor (no shortcut supervision)

- **Loss:** cross-entropy on the **final state only**, read at loop T(m) = ⌈m/ρ⌉ + 1 with ρ = 4 operations per loop.
- **Inspiration:** the step-count supervision of Fan et al. (2025), which needs only input/output pairs and a step count.
- **Not given:** intermediate states, normal forms or simplified programs.
- **Curriculum:** single operations first, then lengths increasing to m_train.
- **Coverage:** the mixture satisfies the coverage matrix (every operation × n × L × class × length band ≥ 2% of batches).
- **A known risk:** S0′ may itself learn shortcuts. Standard training finds them, per Liu et al. (2023). Gate V3 measures this rather than assuming either way.

### 3.2 S1′: strong external efficiency training (the control that must be beaten or matched)

S0′ fine-tuned with the multi-depth objective. Its reasoning term, at the deployed depth T(m), is the main correctness constraint:

L_S1′ = ℓ_{T(m)} + (1/T(m)) Σ_{t ≤ T(m)} ℓ_t + λ_b · ℓ_{t_b(m)}

with a **depth-budget term** at t_b(m) = ⌈log₂ m⌉ + 1, the analytic composition depth. λ_b ∈ {0, 1} is preregistered, and both values are run.

- **Compute:** S1′ gets at least the compute of any generator run, and is trained on the same streams.
- **What the λ_b = 1 variant is:** ordinary external training *aimed at* log-depth computation. It is a strong, explicit competitor to any "discovery" by the generator.

### 3.3 Retention and coverage

- **Retention set:** every cell of the coverage matrix, including single operations at every n and L, and every class at training lengths. It is scored under every edit.
- **Report:** the coverage matrix of every training stream (as the 7B three-sided-grid lesson requires).

## 4. Definitions and evaluation

### 4.1 Accuracy and depth

- **Accuracy at depth t:** acc_s(t, m) = exact-match accuracy on split s at loop t, for programs of length m.
- **Target depth:** T_α(m) = min{t : acc(t, m) ≥ α}, with α fixed per split from **S1′ on validation** (the common-target rule of 7B amendment B).
- **Depth-scaling exponent:** β, from a least-squares fit of log T_α(m) on log m over m ∈ M_test. Also fit T_α(m) = c₀ + c₁·log₂ m (log fit) and report both:
  - β ≈ 1: step-by-step execution;
  - β ≪ 1 (or a good log fit): composition shortcuts.
- **Abstraction gain** on class c over a length range: AG_c = mean over m of [T_α^{ref}(m) − T_α^{model}(m)], with the reference S0′ or S1′. It is always reported with acc(T_max) non-inferiority and with **specificity**: the gain on classes where the analytic shortcut is shallower, against C-GEN and C-SYM.
- **Abstraction evidence** (each is required, and each can fail independently):
  1. AG > 0 on **test_len**, i.e. beyond training lengths;
  2. on **test_operand**;
  3. on **test_comp**;
  4. invariance on **test_rep**;
  5. class-specificity consistent with the analytic depths;
  6. a **mechanistic probe**: the hidden state at early loops linearly decodes the normal form (a, b, π) of program prefixes or blocks better than for S0′. This is a probe, not proof.
- **Memorisation:** gains confined to seen lengths, operands or adjacencies, or lost under equivalent rewriting.

### 4.2 The seven distinctions

| distinction | measurement |
|---|---|
| E1. correct execution of elementary operations | single-operation exact ≥ 0.99 for every (operation, n, L) |
| E2. generalisation to longer compositions | acc(T(m), m) on test_len at the length-proportional budget |
| E3. discovery of computational abstractions | AG and β on test_len, test_operand, test_comp, test_rep and test_class, with specificity and probes (§4.1) |
| E4. reduced inference computation at matched accuracy | deployment depth chosen on validation; FLOPs; measured latency with merged edits (the 7B/7-PoC definitions) |
| E5. ordinary external efficiency training | S1′ (λ_b = 0 and 1) against S0′ |
| E6. task-conditioned learned weight modifications | G1 vs conventional (dense, LoRA Adam/SGD), metasgd, a constant edit trained on the same experience, and C2 (the constant edit followed by LoRA-Adam). Support dependence: shuffled-class support and a cross-class matrix. |
| E7. improvement of the learning mechanism | a generator meta-trained on classes A, tested on held-out classes B: depth reduction per adaptation step and per support example against conventional optimisers (learning curves). **Not recursive self-improvement:** this shows only that a learned rule generalises. |

### 4.3 Baselines and controls

- **Models and adaptation:** S0′; S1′ (both λ_b); conventional task-local adaptation (with the same support, K, loss and edit scope); metasgd; G1; a constant rank-4 edit (same experience); C2; oracle class specialists (diagnostic, measured).
- **Analytic references** (for evaluation only, never model inputs): normal-form calculators for each class.

### 4.4 Costs

The 7-PoC separation is kept: inference acceleration, adaptation cost, total learning plus inference cost, and amortisation are reported separately.

### 4.5 Environment-validity heuristics (each must stay below 0.2 exact on test classes, gate V2)

- copy input;
- apply only the last operation;
- order-insensitive sum (treat every operation as commuting);
- value-only (ignore position operations);
- position-only (ignore value operations);
- count-only (apply the most frequent operation ⌊m/2⌋ times).

## 5. Learning objectives (task-local adaptation, Task 8C)

- **Inner (support) loss:** the multi-depth loss L_S = ℓ̄_{T(m)} + (1/T(m)) Σ_t ℓ̄_t on support programs of length m_s ≤ m_train.
- **Outer loss** (meta-training and C1): on **query programs from the same class at longer lengths**, m_q ∈ (m_train/2, m_train], with
  - the correctness term at T(m_q);
  - the multi-depth surrogate;
  - the depth-budget term at t_b(m_q);
  - the retention hinge (on the coverage-matrix retention set);
  - the magnitude penalty.

  This rewards strategies that transfer beyond the support's lengths, rather than fitting the support.
- **Evaluation stays strictly beyond** the meta-training lengths (test_len, m > m_train).
- **Surrogate vs metric:** cross-entropies in training; exact-match T_α, β, AG, FLOPs and latency in evaluation.

## 6. Prospective validity gates (meaningful even when the baselines are strong)

| gate | criterion | if it fails |
|---|---|---|
| **V0 attainability** | before any gated stage, every threshold is checked against the measured headroom of its reference model | the stage is reported as unattainable and not run |
| **V1 execution** | S0′: E1 ≥ 0.99 for every (operation, n, L); in-distribution compositions ≥ 0.95 at T(m) | stop: the environment is not learnable as configured |
| **V2 no trivial solution** | every heuristic in §4.5 ≤ 0.2 exact on every test class | stop and redesign the class generators |
| **V3 base headroom** | S0′: slope of T_α against m ≥ 0.5 loops per 4 operations on train lengths, and β(S0′) ≥ 0.6 on test_len | if S0′ already shows β < 0.6, **report base-model shortcut discovery** (a finding in itself) and move to E7 |
| **V4 residual headroom after external efficiency training** | on test_len and test_class, S1′ (the better λ_b) has β ≥ 0.4 on some class where the analytic depth is O(1) or O(log m); **and** an oracle class specialist from S1′ (measured, equal compute) reaches AG ≥ 1 loop beyond S1′ with a CI > 0 | S1′ already captures the abstraction: report it; task-conditioned self-improvement (E6) has no headroom here; only E7 remains testable |
| **V5 attainability in edit space** | a constant rank-4 edit on S1′ (the generator's edit space) reaches AG ≥ 0.5 of the specialist headroom; and the 7-PoC-D dose-response shows that edits within the 4-step update budget (σ₀ ∈ {1, 4}) retain ≥ 50% of that gain | stop before meta-training: the edit space or update budget cannot express the gain |
| **V6 generator machinery** | supervised reproduction (the 7-PoC-D design) of the V5 constant edit: the free table reaches dense error ≤ 0.45 at a σ₀ allowed by V5; the network arm is reported | if the table succeeds and the network fails, **stop for review**. Any architectural change, for example the rank-component pooling preregistered in 6C, needs reviewer approval and is not automatic. |

## 7. Minimal experimental plan

| task | stage | content | estimate |
|---|---|---|---|
| **8B** | implementation (CPU) | GPX environment, normal-form checker, heuristics (V2), streams, coverage matrix, sealed splits; tests | about 5 CPU-min |
| **8B** | S0′ (GPU) | about 25k steps × batch 32, length curriculum, about 110 ms per step (1.7× tokens, about 7 loops) | about 45 GPU-min |
| **8B** | V1–V3 evaluation | every split at loops 1–24 | about 3 GPU-min |
| **8B** | S1′ (λ_b = 0, 1) | 2 × 4k steps | about 15 GPU-min |
| **8B** | V4 | specialists for 2 classes with an O(1) shortcut (C-POW, C-PER), equal compute | about 10 GPU-min |
| **8B** | **total** | then **stop for review** | **about 75 GPU-min, 5 CPU-min** |
| 8C (later; separate approval) | V5, V6, then generator meta-training | pilots, then main | about 60–90 GPU-min |

**Throughout:** stop rules, ledgers, the power policy, sealing, and freezing selections before unsealing, all as in 7B/7-PoC.

## 8. Limitations

- **Synthetic, with known abstractions:** the abstractions are known to the designers. The model is never given them, but "discovery" means the measured depth-scaling and probe evidence of §4.1, not a claim of new mathematics.
- **The interpreter is fixed:** structure varies only through which algebraic regularities a program exhibits. Genuinely new operations (for example a macro defined only by examples) would reintroduce the rule-induction bottleneck of 5E–5H. They are deferred, to be added once E1–E7 are understood.
- **Shortcuts may be brittle, or appear at base level:** Liu et al. (2023) report that learned shortcuts can be brittle out of distribution. That is an opportunity for adaptation, but also a risk of spurious AG. S0′ may also discover shortcuts on its own, which V3 measures.
- **Modular arithmetic can need long training:** grokking (Power et al., 2022) suggests it may need long training and weight decay, so S0′ can overrun the estimate. V1 stops the programme rather than extending the budget.
- **A grid backbone used for sequences:** n ≤ 10 (the colours), m ≤ 48 (MAX_POS 64), and a size head that is trivial and unscored.
- **Generator limits from 7-PoC-D:** the update-scale and coordinate-wise limits may recur. V5 and V6 test them before any meta-training.
- **E7 is not RSI:** E7 tests whether a learned update rule generalises. Recursive self-improvement is not claimed or attempted.

## 9. Related work (each checked against the original arXiv record or the venue page, 2026-12-29)

**Adaptive computation:**
- Graves, *Adaptive Computation Time for Recurrent Neural Networks*, arXiv:1603.08983 (2016).
- Dehghani, Gouws, Vinyals, Uszkoreit, Kaiser, *Universal Transformers*, ICLR 2019, arXiv:1807.03819.
- Banino, Balaguer, Blundell, *PonderNet: Learning to Ponder*, ICML 2021 AutoML Workshop, arXiv:2107.05407.

**Recurrent and looped algorithmic extrapolation:**
- Schwarzschild, Borgnia, Gupta, Huang, Vishkin, Goldblum, Goldstein, *Can You Learn an Algorithm? Generalizing from Easy to Hard Problems with Recurrent Networks*, NeurIPS 2021, arXiv:2106.04537.
- Bansal, Schwarzschild, Borgnia, Emam, Huang, Goldblum, Goldstein, *End-to-end Algorithm Synthesis with Recurrent Networks: Logical Extrapolation Without Overthinking*, NeurIPS 2022 (venue per citing papers), arXiv:2202.05826.
- Giannou, Rajput, Sohn, Lee, Lee, Papailiopoulos, *Looped Transformers as Programmable Computers*, arXiv:2301.13196 (2023; venue not verified here).
- Yang, Lee, Nowak, Papailiopoulos, *Looped Transformers are Better at Learning Learning Algorithms*, ICLR 2024, arXiv:2311.12424.
- Fan, Du, Ramchandran, Lee, *Looped Transformers for Length Generalization*, ICLR 2025, arXiv:2409.15647.

**Shortcuts, compositional and length generalisation:**
- **Liu, Ash, Goel, Krishnamurthy, Zhang, *Transformers Learn Shortcuts to Automata*, ICLR 2023 (oral), arXiv:2210.10749.** Central to GPX: O(log T)-depth solutions always exist, O(1)-depth simulators are common, they are found by standard training, and they are brittle.
- Lake, Baroni, *Generalization without Systematicity: On the Compositional Skills of Sequence-to-Sequence Recurrent Networks*, ICML 2018, arXiv:1711.00350.
- Delétang et al., *Neural Networks and the Chomsky Hierarchy*, ICLR 2023, arXiv:2207.02098.
- Anil et al., *Exploring Length Generalization in Large Language Models*, NeurIPS 2022, arXiv:2207.04901.
- Zhou, Bradley, Littwin, Razin, Saremi, Susskind, Bengio, Nakkiran, *What Algorithms can Transformers Learn? A Study in Length Generalization*, arXiv:2310.16028 (2023; venue not verified here) (the RASP-L conjecture, described by its authors as phenomenological).
- Csordás, Irie, Schmidhuber, *The Neural Data Router: Adaptive Control Flow in Transformers Improves Systematic Generalization*, ICLR 2022, arXiv:2110.07732.
- Power, Burda, Edwards, Babuschkin, Misra, *Grokking: Generalization Beyond Overfitting on Small Algorithmic Datasets*, arXiv:2201.02177 (2022).

**Abstraction learning:**
- Ellis et al., *DreamCoder: Growing generalizable, interpretable knowledge with wake-sleep Bayesian program learning*, arXiv:2006.08381. The PLDI 2021 version is titled *DreamCoder: bootstrapping inductive program synthesis with wake-sleep library learning*; whether the two are identical was not verified, so the arXiv version is cited.

**Learned optimisers, meta-learning, weight generation:**
- Andrychowicz et al., *Learning to learn by gradient descent by gradient descent*, NIPS 2016, arXiv:1606.04474.
- Finn, Abbeel, Levine, *Model-Agnostic Meta-Learning for Fast Adaptation of Deep Networks*, ICML 2017, arXiv:1703.03400.
- Li, Zhou, Chen, **Li (Hang)**, *Meta-SGD: Learning to Learn Quickly for Few-Shot Learning*, arXiv:1707.09835 (2017).
- Metz et al., *VeLO: Training Versatile Learned Optimizers by Scaling Up*, arXiv:2211.09760 (2022). Later work reports limits on wider models and longer horizons.
- Kirsch, Schmidhuber, *Meta Learning Backpropagation And Improving It*, NeurIPS 2021, arXiv:2012.14905.
- Ha, Dai, Le, *HyperNetworks*, arXiv:1609.09106. The ICLR 2017 venue is taken from citing papers.

**How these shape the design:**
- Liu et al. supply the theory of composition shortcuts and the solvable/non-solvable control.
- Schwarzschild et al. / Bansal et al. / Fan et al. justify the recurrence-for-extrapolation training and the step-count supervision.
- SCAN, the Chomsky-hierarchy study, Anil et al. and RASP-L motivate the extrapolation splits and the expectation of failures.
- ACT and PonderNet are adaptive-halting references; halting stays secondary, per the 7B/Task 3 latency evidence.
- The learned-optimiser line (Andrychowicz, Meta-SGD, VeLO, VSML) frames E7. VeLO's reported limits on horizons and widths argue for testing E7 on held-out classes, not assuming it.
