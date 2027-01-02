# Persistent-learning headroom study (P0–P3): design for review

**Status:** design only, 2027-01-02, branch `impl/looped-rsi-v2`. Nothing here has been implemented, generated or run. Each stage below needs your approval.

**Sections:**
- §0 Decisions already made and the question
- §1 Review of earlier results and the failure modes this design addresses
- §2 Data: fresh streams and the separation of what the learner sees from what is scored
- §3 Learners P0–P3, references and controls
- §4 Mathematical objectives and metrics
- §5 Success criteria and verdicts
- §6 Distinguishing ordinary continual learning, learned optimisation and recursive self-improvement
- §7 Stages, kill rules, statistics and power
- §8 Compute estimates
- §9 Decisions needed

---

## 0. Decisions already made and the question

**Facts and decisions as of 2027-01-02:**
- **V2 backbone investigation:** closed (`reports/LOOPED_RSI_V2_EXP45_REPORT.md`, corrected).
- **Working backbone B\*:** `runs_lrsi/v2/exp45/arm_5/final.pt`. This is the plain V2 learner at 9.6 passes: TRM-lite trunk 1.71M parameters, demonstration encoder 1.90M, no memory module. sha256 `e92e41d5c5b647211be6b8b54e674189454e0a175c5468452e135a91e809f3e1`. **It is read-only.** The 5-pass checkpoint is also kept.
- **Measured B\* accuracy** (q-weighted vote, 2 loops):
  - familiar rules (`base_fresh2`, spent): single view 0.586, vote at 24 views 0.715, oracle 0.809;
  - the three unfamiliar metatrain families (`metatrain_fresh`, spent): vote 0.063, oracle 0.17. dilate_k scored 0 throughout.
- **Not in scope:** architecture and selector experiments, and the improvement head itself.
- **Constraints:** the lifetime, devval, test_only and ARC-AGI-2 partitions and the ARC-AGI-1 confirmation split stay sealed. D1 and D5 are unchanged.

**The question.** The original objective is persistent, beneficial weight modification that accumulates across problems. Before an improvement head is built to generate such modifications, we need to know how much a *conventional* persistent learner can achieve from the learner-visible signal alone, on this backbone:
- acquiring capabilities it lacks;
- keeping the ones it has;
- transferring to families it never saw;
- at what speed and compute.

The head's job is to beat that. If conventional persistence achieves nothing, the head has no demonstrated headroom to exploit, and we should know that before building it.

**Learner-visible signal.** Each task's demonstrations and its query input. Query answers are never seen by the learner: they are unknown in deployment.

This is the "headroom gate before the mechanism" that Tasks 7A, 7H-C and 8A asked for and that 7H-B showed was missing: "specialisation headroom was never measured" (TASK7HB_REPORT:86).

---

## 1. Review of earlier results and the failure modes this design addresses

### 1.1 What the earlier tasks found

Digests were taken from the reports (file:line citations are in the review notes of this session; the reports are in `draftonrsi_t10/.../reports` and `draftonrsi_9g/.../reports`).

**Task 4A: per-task LoRA headroom, frozen Task 2B backbone (409k parameters), ARC-Mini v2.**
- Rank-4 LoRA with AdamW, 16 steps, on 12 unfamiliar metatrain families: exact 0 → 4.4% (cell accuracy +18.7 points). On a changed colour rule: 0 for every method, and the old rule dropped from 83.9% to 13.7%.
- "AdamW adaptation erases the old rule … without acquiring the new one."
- Retention was measured *with adapters active*. Single seed.
- Verdict "partly viable", criterion 1 not met. Its lesson: establish a stronger gradient ceiling before any generator.

**Task 7 (7A, 7B, 7-PoC, 7-PoC-D, 7H-A/B/C, 7S/7S-B/7S-F, 7V): learned task-conditioned edits on flood fill.**
- **A constant edit won.** C1, trained on the same experience, beat every adaptive method (7-PoC, 7H-B, 7S-F: "C1 alone beats everything").
- **The generators ignored the support.** The learned generators produced "effectively the same edit for every episode" (7H-B: shuffled support −0.006). Specialisation headroom over C1 was not demonstrated (7H-C).
- **Comparator asymmetry.** C1 accumulated over 1,000 persistent AdamW steps, while G1 restarted with 4 steps each episode (7-PoC-D).
- **Unattainable thresholds.** Gates were set before headroom was measured (7B).
- **Under-training mistaken for a plateau** (7H-C).
- **Too little evidence.** Single seeds; 64-episode check sets; the winner's curse; post-hoc features and controls (7S-F, 7V).
- **Compute.** No break-even (7-PoC, 7S-F).

**Task 8: persistent improvement via a frozen generator plus PSV certification, flood fill, 3 seeds × {blocked, interleaved} × 800 experiences.**
- Persistence did not beat episodic resetting or the fixed C1. All commits came by experience 86, in one direction (cosine 0.993).
- The frozen proposer went invalid as the weights drifted: T1 pass rate 1.0 → 0 by drift 0.075.
- The only conventional persistent arm was *ungated dense Adam at one learning rate with no replay*. It forgot catastrophically: retention 0.935 → 0.591, worst 0.16 in blocked order.
- **Never run:** a persistent LoRA-Adam arm, a replay arm, and the knowledge-vs-algorithm 2×2 transplant.
- The report also notes there is no ARC base reasoner with non-zero signal.

**Task 9G: headroom, exploration and recursion in the linear environment.**
- External AdamW training of the generator found one functional direction, and "substantial" headroom was not met.
- Cumulative self-modification recovered 93% of the external gain, and a *frozen* updater recovered 96%. So the self-improved updater's advantage over the frozen one was ≈ 0 (−0.0006).
- "The learning improvement found by self-modification is equally available from the frozen updater, so it is not evidence of recursion."
- Two confounds: an AULC-versus-K16 trade-off, and headroom already used up by earlier steps, which makes later improvement look worse.

**Task 10: typed self-modification system.**
- The learned lever selector learned the pool's dominant lever. B1 failed; B1′ passed on held-out instances but not on genuinely new failure types.
- Discovery passed step-matched (+0.034) but failed compute-matched (−0.363).
- Random and frozen editors did as well as learned ones. The only gain that survived is in weight edits; "no useful compute-efficient non-weight modification exists".
- Eight amendments, several redirecting the study after results were seen. Unit costs were underestimated by about 30%.
- Rules carried forward:
  - learning selector weights or editor policies from data is learning, not recursion;
  - recursion needs F1 > F0 on unseen types at a matched budget.

**Looped-RSI track (S1, V2, experiments 1–5).**
- The S1 base could not fit familiar tasks.
- The V2 base is functional on familiar rules. Loops do not refine after loop 2. The selection gap is about 10 points, and the selector and gates did not close it.
- Exposure is the largest lever measured: 5 → 9.6 passes gave +9.3 points single-view and +12.9 on the vote.
- Unfamiliar-rule accuracy stays at 3–6%.

### 1.2 Failure modes and how this design addresses them

| # | failure mode (source) | how this design addresses it |
|---|---|---|
| 1 | Headroom not measured before building a mechanism (7H-B, 7H-C, 8A) | This whole study comes before the head is built. Its output is the empirical achievable headroom, **not an upper bound** (Task 9 ruling). |
| 2 | Thresholds set before the base was measured; unattainable gates, floor ties (7B, 4A, 8A V0) | Stage B measures attainability on *pilot* pools. Thresholds are frozen after Stage B and before any final probe is read (§7). |
| 3 | A constant edit trained on the same experience dominates (7-PoC, 7H-B, 7S-F, 8) | **R-joint**, a single LoRA trained i.i.d. on the same stream demonstrations for the same number of steps, runs in every rotation. A mismatched-demonstration probe (S5) tells demonstration-conditioned acquisition from a family constant. |
| 4 | The support or demonstrations are ignored (7H-B E4; experiment 4's memory) | **C-shuffle** runs the same update with each task's demonstration outputs deranged (outputs permuted among its own demonstrations). S5 adds a mismatched-demonstration probe at T. |
| 5 | Comparator asymmetry in steps or optimiser state (7-PoC-D) | P1, P2, P3, C-shuffle and R-joint all use **the same K steps per task, batch and update compute**. P1 at 4K is labelled compute-unmatched. |
| 6 | The conventional persistent arm was a straw man: ungated dense Adam, one lr, no replay (8) | P2 (persistent LoRA + AdamW) and P3 (+ replay) are exactly the arms Task 8 never ran, with the lr chosen on a pilot stream. |
| 7 | Retention measured with adapters active, or as a ratchet against the previous step (4A, 8 design) | Retention is measured on the **persistent state itself** and anchored absolutely to θ₀ = B\*. Best-so-far is also reported. |
| 8 | Old capability erased by an aggressive update (4A, 5G at lr 1e-3, no warm-up) | Pilot lr selection under a retention constraint, a warm-up, a replay arm, and a retention co-primary. |
| 9 | Exposure confound: extra training alone raises accuracy (experiment 4–5 lesson) | **C-familiar** applies the same update budget to a *familiar* stream. Familiar gains under replay are reported as exposure, not acquisition. |
| 10 | Under-training mistaken for a plateau (7H-C) | Monitor curves at 11 checkpoints, and the training-loss slope at T, are reported. The plateau/under-training call is preregistered (§5). |
| 11 | Blocked order: worst forgetting, learning front-loaded (8) | Blocked order is primary because it exposes forgetting and sequential transfer. An interleaved P3 run is a secondary. Learning speed is reported per block. |
| 12 | Single seed; CIs over episodes only (4A, 7*, 8) | 3 family rotations (independent trajectories) plus a second order seed for the primary arm. CIs use cluster bootstraps over probe tasks, with a sign-consistency check across rotations. |
| 13 | Power and certification infeasible at the intended margins (8, 10 A1–A2) | Probe sizes are set by the power analysis in §7.3 before preregistration. |
| 14 | Stream repetition, e.g. a restarted deterministic stream saw 0 new episodes (5E) | A uniqueness audit by **grid-content hash** across every stream, probe and earlier set. |
| 15 | Held-out sets reused or scored twice (training audit, 7H-C, 7H-A) | Monitor sets (repeated, no decisions) are separate from final sets, which are read only at preregistered time points with no selection. Earlier spent sets are excluded. |
| 16 | Winner's curse from best-of-N (7S-F, 10 Stage 4, 10 audit) | No choice is made on final probes. The lr comes from the pilot pool. Comparisons are frozen with checkpoint hashes, as in experiment 4–5. |
| 17 | Step-matched and compute-matched conclusions flip (10 discovery) | Both are reported. Compute-matched (measured GPU-s) is primary. Break-even is given (§4.5). |
| 18 | Metric trade-offs: early speed against final level (9G AULC vs K16) | Final accuracy, learning speed and adaptation speed are separate preregistered quantities. None stands in for another. |
| 19 | Proposer or updater invalid under drift (8) | Π₁ (temporary adaptation on top of θ_t) measures how per-task adaptation quality changes with persistent drift. This is the drift diagnostic a future head needs. |
| 20 | Dominant lever or family and coverage imbalance (10 G2, 7B) | Every unfamiliar family appears once first, once second and once held out (cyclic rotations). Familiar replay covers all 23 families. |
| 21 | Mid-study amendments after seeing data (8, 9G, 10) | Stage A measures unit costs before preregistration. A dry run on training data precedes any target. Deviations are reported as deviations and never replace a preregistered result. |
| 22 | Backbone with no signal (S1; "no ARC base reasoner", 8) | B\* is functional on familiar rules. The unfamiliar floor (3–6%) is a real risk, so Stage B carries an attainability gate and the R-label diagnostic. |
| 23 | Recursion claimed from headroom exhaustion or a frozen-equivalent updater (9G, 10) | §6 defines the ladder with matched-distance, fresh-family, frozen-updater and 2×2 transplant tests. This study builds the level-0 baseline they need. |

---

## 2. Data: fresh streams and the separation of what the learner sees from what is scored

### 2.1 Sources
Episodes come from the ARC-Mini v3 generator, imported read-only from `draftonrsi_arc` as `scripts/lrsi_v2_fresh_data.py` does. They are written to a new directory, `data/arcmini_v3_pl/{visible,privileged}`, with a manifest of sha256 hashes.

- **Unfamiliar families (𝒰):** the three metatrain families `cond_global`, `dilate_k` and `odd_one_out`. B\* is at 3–6% on them. They are the only unfamiliar families available without opening sealed partitions.
- **Familiar families (ℱ):** the 23 base families.
- **Never generated, opened or scored:** lifetime (11 stages), test_only, devval (unless you decide otherwise, §9), ARC-AGI-2, and the ARC-AGI-1 confirmation split.
- **Deduplication** is by grid-content hash against `base`, `base_val`, `base_fresh`, `base_fresh2`, `selector_train`, `metatrain` and `metatrain_fresh`, and across all new pools. The same exclusion keys are used as in the earlier fresh sets.

### 2.2 Pools (per unfamiliar family f; familiar pools cover all 23 families)

| pool | per unfamiliar family | familiar | role | who sees what |
|---|---|---|---|---|
| stream `S_f` | 400 | — | the learner's experience | demonstrations and query input visible; query output evaluator-only |
| familiar stream `S_F` | — | 805 (35 per family) | C-familiar's experience | as above |
| familiar replay `R_F` | — | 920 (40 per family) | P3's replay anchor | demonstrations only (outputs visible, as demonstrations are) |
| pilot stream `S_f^pil` | 100 | — | Stage B lr choice only | as stream |
| pilot probes `U_f^pil`, `F^pil` | 30 | 115 (5 per family) | Stage B only | evaluator-scored |
| monitor probes `U_f^mon`, `F^mon` | 40 | 115 (5 per family) | learning curves; **no decisions** | evaluator-scored, repeated |
| final probes `U_f^fin`, `F^fin` | 150 | 690 (30 per family) | all preregistered claims; read only at t ∈ {0, T/2, T} | evaluator-scored |

**Totals:** 720 new episodes per unfamiliar family (2,160) and 2,645 familiar (about 4,800 in all). Stage A checks that the generator yields 720 distinct episodes per metatrain family. If it does not, the preregistered fallback is to shrink the streams and keep the probe sizes, which are fixed by power.

### 2.3 Separation (the isolation contract)
- **The learner process** gets only the visible files: demonstrations, query inputs and uids. It writes predictions plus a hash of its persistent state.
- **A separate scorer process** reads the privileged answers. It runs after the learner, or reads a prediction log; it is never imported by learner code. This is stricter than S0's accepted in-process isolation.
- **Stream query outputs** are used only by the scorer, for prequential accuracy (§4.4). The single exception is R-label, a labelled, non-deployable reference.
- **Probe demonstrations** are used only *temporarily* under Π₁: adaptation on a deep copy that is then discarded. A test asserts the persistent-state hash is unchanged after each probe evaluation. Nothing from a probe enters a replay buffer.
- **Required tests:**
  - a planted-leak test in the style of S0 18b: swapping the privileged answers must leave every learner output bit-identical;
  - a content-hash disjointness test across all pools;
  - a stream-uniqueness test: no episode is seen twice within a run unless that run is specified to see it twice.
- **Single use:** final probes are scored only at the preregistered time points, and only after the plan file (checkpoint hashes, comparisons, thresholds) is frozen and committed. There is a marker file and a dry-run mode on training pools, as in experiment 4–5.

### 2.4 Rotations and order
The primary stream is blocked. Rotation r streams family A_r (400 tasks), then family B_r (400 tasks), so T = 800. Family C_r is held out.

| rotation | A (first) | B (second) | C (held out) |
|---|---|---|---|
| r1 | cond_global | dilate_k | odd_one_out |
| r2 | dilate_k | odd_one_out | cond_global |
| r3 | odd_one_out | cond_global | dilate_k |

Each family is first once, second once and held out once. This gives within-family comparisons of sequential transfer (learned second against learned first) and of zero-shot transfer (held out). The task order within a block is fixed by a seed. The second order seed (P3 only) reshuffles the order within each block.

---

## 3. Learners P0–P3, references and controls

**Shared settings.**
- **Adapter:** rank-8 LoRA on every Editable matrix of the trunk (qkv, o, gate_up, down × 2 blocks) and of the demonstration encoder (the same 8, plus `fuse` and `out`): 149,504 parameters, 4.1% of B\*.
- **Not adapted:** embeddings, lm_head and q_head.
- **Initialisation:** the LoRA B is zero-initialised, so Δ = 0 reproduces B\* exactly (tested).
- **Rank-32 fallback.** The encoder is included because 5G/5H localised the unfamiliar-rule failure to rule induction in the encoder. Rank 32 is the single preregistered fallback if Stage B's overfit check fails at rank 8. It is not a sweep.
- **Update objective:** the V2 hold-one-pair-out objective (§4.1), with the V2 augmentations, 2 supervised segments and bf16.
- **Optimiser:** AdamW, β = (0.9, 0.95), wd 0, with the lr chosen in Stage B from {1e-4, 3e-4, 1e-3} and a 20-step warm-up. There is **no EMA** on the LoRA.
- **Inference (Π₀):** the q-weighted vote over 8 views (nested views as before), 2 loops. Single view and oracle are also recorded. 8 views rather than 24 keeps probe cost low; because it is the same for all arms, comparisons are matched.
- **Update compute** per stream task: K = 8 steps at batch 32, for every updating arm.

| arm | state across tasks | update on task t | purpose |
|---|---|---|---|
| **P0** frozen | Δ ≡ 0 | none | floor; anchor for every Δ metric |
| **P1** temporary | Δ reset to 0 for every task | K steps on D_t; predict; **discard** | test-time training; is anything gained by *persisting*? |
| **P2** persistent | Δ_t and AdamW moments carried | K steps on D_t | plain continual fine-tuning (Task 8's missing LoRA-Adam arm) |
| **P3** persistent + replay | as P2, plus a reservoir of past stream tasks (cap 200) | K steps; each batch = 16 from D_t, 8 from the reservoir, 8 from R_F | continual learning with rehearsal (Task 8's missing replay arm) |

**References.** These are not deployable; they give empirical headroom, not bounds.
- **R-joint** (all 3 rotations): one LoRA trained i.i.d. on the union of the rotation's 800 stream tasks' demonstrations, with the same 6,400 steps and the same replay mix as P3. This is the "constant edit trained on the same experience" control (C1's role in Task 7/8) and the standard offline reference for continual learning. *P3 ≈ R-joint means order costs nothing; P3 ≪ R-joint means the online process is the bottleneck.*
- **R-label** (rotation r1): P3, plus, after each prediction is submitted, a supervised term on (x_t, y_t). It separates a *signal* limit (the demonstrations are not enough) from a *capacity* limit (this backbone plus LoRA cannot represent the rule). It uses stream answers, which deployment would not have.
- **P1 at 4K**, the compute-unmatched per-task ceiling: 32 steps, on U^fin subsamples only. Is "more steps per task" all that persistence buys?

**Controls.**
- **C-shuffle** (all 3 rotations): P3 exactly, but each stream task's demonstration outputs are deranged among its own demonstrations (`exp45.shuffled_outputs`). Same inputs, same output statistics, same compute, no input→output rule. It checks whether acquisition uses the rule content of demonstrations or only generic statistics.
- **C-familiar** (one run; rotation-independent): P3's update rule on an 800-task *familiar* stream S_F. It checks whether acquisition on 𝒰 is caused by seeing 𝒰 or just by more training, which was the experiment 4–5 lesson.
- **P3-interleaved** (rotation r1, secondary): the r1 content in interleaved order, a check on the order effect (Task 8 lesson).
- **Mismatched-demonstration probe** (diagnostic S5): at θ_T, U^fin probes are run with another same-family episode's demonstrations. If accuracy holds, the "capability" is a family-constant edit (the C1 phenomenon), not demonstration-conditioned rule use. ARC-Mini families have per-episode parameters (dilation radius, the condition, the odd attribute), so real acquisition must still read the demonstrations.
- **Not included** (out of the requested scope): gated or verified persistence, the improvement head, pseudo-labels (D5), and architecture changes.

---

## 4. Mathematical objectives and metrics

### 4.1 Update objective (learner-visible data only)
- A task is τ = (D, x\*, y\*), with D = {(x_j, y_j)}_{j=1..n} visible and y\* held by the evaluator.
- The parameters are θ = W + Δ, where W is B\* (frozen) and Δ = {B_ℓ A_ℓ} is the LoRA.
- G is the group of V2 augmentations (D8 × colour permutations fixing 0).

$$\mathcal L_D(\Delta; D) \;=\; \frac1n\sum_{j=1}^{n}\;\mathbb E_{g\sim G}\Big[\;\ell_{V2}\big(f_{W+\Delta}(g x_j \mid g D_{-j}),\, g y_j\big)\Big]$$

Here ℓ_V2 is the V2 training loss: per-cell cross-entropy over the 2 supervised segments plus the q-head exactness term. D_{−j} holds out pair j as the query. Let AdamW^K(Δ, m; L) denote K AdamW steps from parameters Δ and moments m.

- **P1:** Δ_t^tmp = AdamW^K(0, 0; L_D(·; D_t)); predict with W + Δ_t^tmp; discard it.
- **P2:** (Δ_t, m_t) = AdamW^K(Δ_{t−1}, m_{t−1}; L_D(·; D_t)).
- **P3:** (Δ_t, m_t) = AdamW^K(Δ_{t−1}, m_{t−1}; L^rep_t), where

$$\mathcal L^{rep}_t(\Delta)=\tfrac12\,\mathcal L_D(\Delta;D_t)+\tfrac14\,\mathbb E_{\tau'\sim\mathcal R_t}\mathcal L_D(\Delta;D_{\tau'})+\tfrac14\,\mathbb E_{\tau''\sim R_F}\mathcal L_D(\Delta;D_{\tau''})$$

  𝓡_t is the reservoir of past stream tasks. This is implemented as the 16/8/8 batch composition.
- **R-joint:** Δ = AdamW^{KT}(0, 0; ½ E_{t~U{1..T}} L_D(D_t) + ¼ E_{𝓡=all} L_D + ¼ E_{R_F} L_D).
- **R-label:** L^rep_t + λ L_Q(Δ; x_t, y_t), with λ = ½. The L_Q term is applied only after the prediction for x_t is logged.

**Mismatch.** What we care about is accuracy on *future unseen* tasks, the objective in §4.2, but no arm optimises it. This is requirement R1 of the original design: the deployment signal is held-out-demonstration loss. The gap between the two objectives is part of what this study measures.

### 4.2 Evaluation functional
For a probe pool 𝒫 and a policy Π:

$$A(\Delta;\mathcal P,\Pi)=\frac1{|\mathcal P|}\sum_{p\in\mathcal P}\mathbf 1\big[\Pi(W+\Delta, D_p, x_p)=y_p\big]$$

- **Π₀** is the q-weighted vote at 8 views, 2 loops.
- **Π₁^K** is Π₀ applied to W + Δ + AdamW^K(0, 0; L_D(D_p)), a temporary per-probe adaptation, discarded.
- Single-view and oracle versions, and the selection gap (oracle − vote), are always reported beside the vote.

### 4.3 Metrics
Let t ∈ {0, T/2, T} for final probes, and c ∈ the monitor checkpoints {0, 50, 100, 200, 300, 400, 450, 500, 600, 700, 800}.

**Acquisition** of a stream family f:

$$\mathrm{Acq}_f(t)=A(\Delta_t;U_f^{fin},\Pi_0)-A(0;U_f^{fin},\Pi_0)$$

The primary pools this over A_r and B_r at t = T.

**Familiar retention**, anchored absolutely to B\*:

$$\mathrm{Ret}(t)=A(\Delta_t;F^{fin},\Pi_0)-A(0;F^{fin},\Pi_0)$$

Best-so-far (max over monitor checkpoints) is also reported.

**Retention of the new capability** (family A after the B block):

$$\mathrm{NewRet}_A=A(\Delta_T;U_A^{fin})-A(\Delta_{T/2};U_A^{fin})$$

**Forward transfer:**
- zero-shot, to the held-out family C:

$$\mathrm{FT}_0=A(\Delta_T;U_C^{fin},\Pi_0)-A(0;U_C^{fin},\Pi_0)$$

- **adaptation transfer** (learning to learn at the θ level; does persistent learning make per-task adaptation better?):

$$\mathrm{FT}_1=A(\Delta_T;U_C^{fin},\Pi_1^K)-A(0;U_C^{fin},\Pi_1^K)$$

  and the same on stream families.
- sequential, for each family f:

$$\mathrm{SFT}_f=\mathrm{AULC}_f(\text{learned second})-\mathrm{AULC}_f(\text{learned first})$$

  taken across rotations.

**Learning speed:**
- AULC_f = mean of Acq_f(c) over the monitor checkpoints inside f's block (monitor probes; descriptive);
- t_½, the number of stream tasks to half of the final acquisition;
- the adaptation-speed gain FT₁.

### 4.4 Online (deployment) accuracy
The prequential stream accuracy is

$$\mathrm{OA}=\frac1T\sum_{t=1}^{T}\mathbf 1\big[\Pi_0(W+\Delta_t,D_t,x_t)=y_t\big]$$

For P2/P3, Δ_t already includes the update on D_t. That is legitimate, because the update uses only learner-visible demonstrations, and it spends the same per-task compute as P1, which adapts on D_t and then predicts. OA is what a deployed system earns. It is reported per block and is secondary.

### 4.5 Compute
- **Measured costs:** C_upd, the update GPU-seconds, and c_inf, the inference GPU-seconds per task. Both are taken from ledger timing, not estimated.
- **Efficiency:** η = Acq_pooled(T) / C_upd, in points per GPU-hour. It is compared with R-joint, and descriptively with ordinary base training: experiment 4–5 measured +12.9 points on the familiar vote per 4.6 passes ≈ 0.43 GPU-h.
- **Break-even against P1,** if A_P3 ≥ A_P1 on 𝒰:

$$N^\*=C_{upd}(P3)\,/\,\big(c_{P1}-c_{P0}\big)$$

  This is the number of future tasks after which persistent learning is cheaper than re-adapting every task. It is ∞ when A_P3 < A_P1.
- **Step-matched and compute-matched views** are both reported; compute-matched is primary (Task 10 lesson).

---

## 5. Success criteria and verdicts

**Proposed values.** They are final only after the Stage B attainability check (§7.1). Any change made there uses pilot pools only and is recorded before final probes exist in any scored form.

**Primary (P3, pooled over rotations, final probes, Π₀):**
- **S1, acquisition:** Acq_pooled(T) ≥ **+10 points**, with stratified McNemar p < 0.01 and Acq > 0 in each of the 3 rotations.
- **S2, familiar retention (co-primary):** the one-sided 95% lower bound of Ret(T) ≥ **−2 points**, and no familiar family below −10 points (−3 of 30 probes).

**Required for a headroom verdict (Holm over S3–S4):**
- **S3, rule content:** P3 − C-shuffle ≥ +5 points on the pooled stream-family probes, p_Holm < 0.05.
- **S4, not generic exposure:** P3 − C-familiar ≥ +5 points on the same probes, p_Holm < 0.05.

**Diagnostic (decides the interpretation, not pass/fail):**
- **S5, demonstration use:** under mismatched demonstrations at T, P3 loses ≥ half of its acquisition. Otherwise the acquisition is reported as *family-constant* (C1-like).

**Secondaries** (a Holm family of 9; each reported with effect, CI and p):
1. P2 acquisition
2. P2 retention (the forgetting test)
3. P3 vs P1 under Π₁ (θ_T vs θ₀): does persistence improve the per-task learner?
4. P3 vs R-joint (the online gap)
5. FT₀
6. FT₁
7. NewRet_A
8. SFT (pooled)
9. P3 second order seed vs first (replication)

**Descriptive:**
- learning curves;
- t_½ and OA;
- η and N\*;
- R-label, P1 at 4K, P3-interleaved;
- per-family gains and regressions;
- selection gap;
- the training-loss slope at T. Under-training is called if the loss over the last 10% of updates is still falling by > 2% relative *and* the monitor acquisition rose over the last two checkpoints; otherwise plateau.

**Verdicts** (one is reported, with all numbers):

| verdict | condition | meaning for the improvement head |
|---|---|---|
| **H+** headroom demonstrated | S1–S4 | A conventional persistent learner acquires rule-using capability without losing familiar ones. The head's first target: **beat P3 at matched data and compute on fresh families**. The gaps R-label − P3, R-joint − P3 and P1@4K − P3 are the empirical headroom (not bounds). |
| **H-c** family-constant | S1–S4, but S5 fails | Persistence learns a per-family edit that does not read demonstrations. A head is still worth building only if it is support-dependent; 7H-B's failure is the risk. |
| **H-r** acquisition without retention | S1, S3, S4, but S2 fails | The headroom is in interference control. The head's job would include retention. |
| **H0** no acquisition | S1 fails for P2, P3 and R-joint | Not demonstrated under the tested conditions. R-label then decides which: *signal* (R-label acquires) or *capacity/representation* (it does not). In both cases we stop and decide before building a head. |

---

## 6. Distinguishing ordinary continual learning, learned optimisation and recursive self-improvement

### 6.1 Formalism
- The system state at lifetime step t is (θ_t, φ_t). θ_t = W + Δ_t is the model; φ_t parameterises the update rule U_φ, the improvement head.
- The dynamics: θ_{t+1} = θ_t ⊕ U_{φ_t}(obs_t), and φ_{t+1} = M_ψ(φ_t, evidence_t).
- obs_t and evidence_t contain only learner-visible data and whitelisted discrete verifier decisions.
- **Gain of an update rule from a fixed start on a fresh stream** (families never seen by φ's training or by the lifetime):

$$\mathrm{Gain}(U;\theta,S^{new}) \;=\; A\big(\theta\oplus U^{*}(S^{new});\,\mathcal P^{new}\big)-A(\theta;\mathcal P^{new})$$

  It is always measured at **matched update and inference compute**, with the head's own cost included.

### 6.2 The ladder (each level must be shown separately; a higher level never upgrades a lower verdict, or the reverse)

**Level 0: ordinary continual learning.** φ is a fixed, hand-designed rule (AdamW, replay); M is absent.
- *Claim:* A(θ_T) > A(θ_0) on future tasks, with retention.
- *This study measures it* (P2, P3).
- Any forward transfer seen here (FT₁, SFT > 0) is **level-0 learning-to-learn at the θ level**. It is the null that every higher claim must exceed, since 9G showed gains "equally available from the frozen updater".

**Level 1: learned optimisation.** φ is meta-trained offline, on meta-training families, then **frozen** during deployment.
- *Claim:* Gain(U_{φ\*}; θ₀, S^new) > Gain(U_{P3}; θ₀, S^new), at matched compute including amortised meta-training, on families outside φ's training set.
- *Required controls:*
  - the best fixed rule, tuned on the same pilot budget;
  - an R-joint-style constant edit;
  - shuffled support: the gain must depend on matched demonstrations (7H-B E4);
  - proposals that stay valid at drifted θ (Task 8).
- Passing is *learned optimisation*, **not** self-improvement: the improver did not change.

**Level 2: self-improvement of the improver.** φ is updated *during* the lifetime by M from the system's own experience, with no external labels.
- *Claim, via the 2×2 transplant* (Task 8 design, never run there). Evaluate from fixed θ_ref ∈ {θ₀, θ_T} on fresh streams:

$$\underbrace{\mathrm{Gain}(U_{\varphi_T};\theta_{ref})-\mathrm{Gain}(U_{\varphi_0};\theta_{ref})}_{\text{algorithm effect}}>0\ \text{ for both }\theta_{ref},\qquad \underbrace{A(\theta_T)-A(\theta_0)}_{\text{knowledge effect}}\ \text{reported separately}$$

- *Required controls:*
  - a **frozen-updater lifetime** (φ ≡ φ₀ while θ evolves; 9G's B2-C). The algorithm effect must exceed it at **matched distance** (equal ‖θ_T − θ₀‖ or equal remaining headroom), so headroom exhaustion cannot fake or hide it (9G, Task 10 A7);
  - a **shuffled-evidence** M: φ updated from permuted outcomes;
  - **equal compute** for the M updates;
  - fresh families for every evaluation.
- Learning selector or editor weights from data is still learning, not recursion (Task 10 rule). Level 2 is "the system learned a better learning rule from its own experience".

**Level 3: recursive self-improvement.** The improvement produced by the system *feeds back into its capacity to produce further improvement*, and this compounds across generations.
- *Operational test:* successive generations g = 0, 1, 2, … of the improver (φ_g, and where the design allows, the mechanism M_ψ that produces φ, e.g. the S4 "H-self" head that edits itself).
- The **improvement increments** must not decay faster than under a frozen-meta-updater control at matched remaining headroom:

$$\Delta_{g}=\mathrm{Gain}(U_{\varphi_{g+1}})-\mathrm{Gain}(U_{\varphi_{g}}),\qquad \Delta_g^{self}>\Delta_g^{frozen\text{-}M}\ \text{for}\ \ge 2\ \text{successive certified generations}$$

- Each Δ_g must be verified on fresh families, replicated, and compute-matched, with the causal chain shown by transplant at each generation.
- Per Task 8's rule, recursion stays off until level 0 or 1 shows more than two certified persistent commits.
- A single large improvement is not evidence of successive headroom (9G ruling).
- Reported only as "recursive improvement of the update rule in this setting", never as general RSI.

### 6.3 What this study contributes to the ladder
- The level-0 curves and empirical headroom (§5).
- The size of **level-0 learning-to-learn** (FT₁, SFT), the null for levels 1–3.
- Infrastructure that levels 1–3 reuse:
  - θ snapshots at fixed points;
  - evaluation of an arbitrary update rule from a fixed θ_ref on a fresh stream;
  - matched-compute ledgers;
  - the isolation contract.
- What it cannot provide: the fresh families needed for levels 1–3. **Three unfamiliar families are too few for a meta-train/meta-test split at level 1 and above.** A later study would need more families, which would mean new approved generators or access decisions (§9, item 5). This limit is stated now, so it is not discovered later.

---

## 7. Stages, kill rules, statistics and power

### 7.1 Stages (each needs approval; results and code are pushed before the next)

**Stage A: build and checks** (Mac, then 10 minutes of GPU profiling at the start of the Stage C rental).
- Build the generation pools (§2.2), with the determinism check, content-hash dedup and a report of achievable counts.
- Build the LoRA wrapper over the Editable layers (Δ = 0 reproduces B\* bit-for-bit) and the P1/P2/P3/R/C runners, reusing `V2Trainer._loss_base`, `augmentations` and the ledger and budget guard.
- Build the scorer as a separate process.
- Tests:
  - isolation and planted leak;
  - persistent-state hash unchanged by probe evaluation;
  - stream uniqueness;
  - resume exactness;
  - replay composition;
  - C-shuffle is a derangement;
  - R-label's label term fires only after the prediction is logged.
- A dry run of the full pipeline on tiny pools of training-only data.
- Profiling of the per-step and per-solve cost. **Kill rule:** if the measured step cost is > 1.5× the §8 central estimate, stop and re-budget before Stage B.

**Stage B: pilot and attainability** (GPU; pilot pools only).
- **B1, overfit check.** For 10 pilot tasks (4, 3 and 3 per family), a rank-8 LoRA trained for 200 steps must reach hold-one-pair-out exact ≥ 0.9 on ≥ 8 of 10.
  - If it fails: rerun at rank 32.
  - If rank 32 also fails: **stop.** This is a capacity finding; report it.
- **B2, learning rate.** P3 on the pilot stream (100 tasks per family, 2 families) at each lr in {1e-4, 3e-4, 1e-3}.
  - Pick the lr with the largest pilot acquisition, subject to pilot familiar retention ≥ −3 points.
  - Tie-break (< 2 points apart): the lower lr.
  - If no lr satisfies the constraint, use 1e-4 and record it.
- **B3, attainability.** If the pilot acquisition at the chosen lr is < +3 points *and* the R-label pilot is also < +3 points, the study is predicted to be H0 with no diagnostic value from the main runs. **Stop and report before Stage C.**
  - If R-label ≥ +3 but P3 < +3, report the "signal-limited" prognosis and ask whether to proceed.
- **B4, freeze.** Freeze the thresholds (§5), lr, rank, K and the plan file: hashes of B\*, the pool manifests and every comparison. Commit before Stage C.

**Stage C: main runs** (GPU). Then scoring in the separate process, then the report. Final probes are scored once.

**Stage D (optional, not proposed now): the ARC-AGI-1 development stream.**
- The 200 development tasks, with the reserved-demonstration protocol (P0, P1, P3; one order), as the original objective's natural stream. The confirmation 200 stay sealed.
- These tasks are **not fresh**: S1's Gate B scored them.
- Only worth running if Stage C is H+ or H-r.

### 7.2 Statistics
- Every arm is scored on the **same probe tasks**, so all comparisons are paired.
- The primary test is McNemar stratified by rotation (Mantel–Haenszel on the discordant pairs). CIs come from a cluster bootstrap over probe tasks (10,000 resamples), with rotation as the stratum. The sign is also reported per rotation.
- Secondaries use Holm–Bonferroni over the family of 9 in §5. Descriptive quantities have no p-values.
- **Retention non-inferiority** uses the one-sided 95% bootstrap lower bound against the −2-point margin.
- The cells scored at preregistered time points are:
  - P0 at t = 0;
  - P3 and P2 at t = T/2 and T;
  - the others at T.
  Each cell is scored once, and nothing is chosen on final probes.

### 7.3 Power (pre-study)
- **Acquisition.** Pooled stream-family final probes number 300 per rotation: 900 paired observations over 450 distinct tasks. Each family's U^fin is a stream family in 2 rotations.
  - At baseline ≈ 0.05 and a true +10 points with 5% discordant losses, the expected discordant counts are about 135 gains and 45 losses. Power is > 0.99 at α = 0.01.
  - The minimum detectable effect at 80% power is about ±3.5 points.
- **Retention.** 690 F^fin probes per run. At a discordance of about 8%, the per-run SE is about 1.1 points; pooled over 3 rotations it is about 0.65 points. Under a true 0 the one-sided bound sits near −1.1, which clears the −2 margin. Power for non-inferiority is about 0.9 when the true change is 0, and falls to about 0.5 when the true change is −1.
- **Per-family results** (150 probes) detect about ±8 points. Family-level claims are descriptive.

---

## 8. Compute estimates

**Basis.**
- Measured V2 training: 0.198 s per step at batch 256, one segment, bf16, RTX 4090.
- Measured S1 adaptation: 0.476 s per step at batch 32 with 4 segments.
- Estimated for this study:
  - a LoRA update step (batch 32, 2 segments, backward through the whole network) ≈ **0.12 s central, 0.24 s pessimistic**;
  - a Π₀ solve at 8 views, batched across tasks ≈ **0.01 s per task**. Mac measurement: 0.12 s per task at 8 views.
- Stage A profiling replaces these before Stage B. The rental is $0.445/h.

**Per-run cost at T = 800 and K = 8** (6,400 update steps), central:
- updates 768 s;
- monitor and final probes about 60 s;
- Π₁ on 180 U^fin probes (60 per family) at t ∈ {T/2, T}: 2,880 steps, 346 s;
- prequential accuracy 8 s.
- Total ≈ **1,180 s for P2/P3**. Controls without Π₁ ≈ 830 s.

| item | runs | GPU-s (central) |
|---|---|---|
| Stage A profiling, setup, instance tests | — | 900 |
| Stage B: overfit check, 3-lr pilot, R-label pilot | — | 1,100 |
| P0 (probes, plus Π₁ at θ₀, which is also P1's probe score) | 1 | 200 |
| P1 (prequential over 1,200 stream tasks) + P1 at 4K | 1 | 1,840 |
| P2 | 3 rotations | 3,540 |
| P3 | 3 rotations × 2 order seeds | 7,080 |
| C-shuffle | 3 | 2,490 |
| C-familiar | 1 | 830 |
| R-joint | 3 | 3,000 |
| R-label | 1 | 1,180 |
| P3-interleaved | 1 | 1,180 |
| **total** | | **≈ 23,300 s ≈ 6.5 h** |
| with a 25% margin | | **≈ 8.1 h ≈ $3.60** (pessimistic step cost: ≈ 14 h ≈ $6.20) |

**Reduced plan** (it keeps every arm and control needed for a verdict):
- T = 400 (200 per family);
- P3 with one order seed;
- R-joint on one rotation;
- no P3-interleaved.

Total ≈ 11,400 s ≈ 3.2 h; **≈ 3.9 h ≈ $1.75 with margin** (pessimistic ≈ $3.20).
- The power for S1 and S2 is unchanged, since probe sizes are kept.
- The cost is weaker learning-curve resolution and no replication seed. Acquisition may also be smaller with 200 tasks per family.

**Mac:**
- pool generation, deduplication and the determinism check ≈ 300 s;
- implementation tests ≈ 900 s;
- the tiny end-to-end dry run ≈ 600 s;
- analysis ≈ 300 s.
- Total **≈ 2,100 Mac-s** (requested cap 2,400), on AC power unless you approve battery.

**Guards:** the cumulative ledger guard per stage (as in experiment 4–5); auto-stop of the instance at the end of the session or at the cap; the Stage A profiling kill rule; and the Stage B attainability stop, which can end the rental after about 30 minutes if there is no headroom.

---

## 9. Decisions needed
1. **Approve the design,** in particular:
   - the arms and controls of §3;
   - the thresholds of §5: +10 points acquisition, −2 points retention margin, +5 points for S3/S4;
   - the Stage B gates.
2. **Budget:** the full plan (≈ $3.60 central; cap suggestion $4.50) or the reduced plan (≈ $1.75; cap suggestion $2.50). Also the Mac cap of 2,400 s, and whether battery is allowed. Remaining GPU credit is not known to me.
3. **Start Stage A** (Mac build, pools and tests; no GPU) now, or only after review.
4. **devval:** should its one family be generated as an extra held-out transfer family? Default: no. It stays unopened, as a development-validation partition.
5. **Later, levels 1–3 (§6.3) need more unfamiliar families than the three metatrain families.** This is not needed now. It will be needed before any learned-optimisation or RSI claim can be tested.
6. **Stage D** (ARC-AGI-1 development stream): deferred unless Stage C is H+ or H-r.

Still not authorised, and not requested here: the improvement head, the verifier implementation, pseudo-labels, architecture or selector experiments, and any use of sealed data.

---

## Amendment 1 (2027-01-02, before any implementation ran)

**Approved:** the full plan and the §5 thresholds; **Stage A only** (Mac cap 2,400 s, AC power only). The GPU cap is $4.50, pending your review and a credit check. No GPU launch.

1. **Persistence against P1 at matched compute.**
   - On the stream, P1, P2 and P3 spend identical compute per task (K steps on D_t, then Π₀). So **OA(P3) − OA(P1)** over the same stream tasks is the total-compute-matched comparison. It is promoted to secondary #10, computed per block and on each block's second half.
   - On probes, the per-probe-compute-matched comparison is **Π₁ at θ_T (P3) against Π₁ at θ₀ (P1)**, already secondary #3. P3's stream cost is reported beside it.
   - P3 under Π₀ against P1 is reported only with both compute totals.
   - P1's lr is chosen in Stage B by the same rule as P3's, under Π₁ on pilot probes. P1 has no warm-up, because K = 8 is shorter than the 20-step warm-up.
2. **Zero-shot transfer separated from subsequent learning.**
   - For the second family B of each rotation: **ZS_B** = A(Δ_{T/2}; U_B) − A(0; U_B), measured before any B task, and **Learn_B** = A(Δ_T; U_B) − A(Δ_{T/2}; U_B).
   - For the held-out C: FT₀ (zero-shot, Π₀), and the **adaptation increment** [A(Δ_T; U_C, Π₁) − A(Δ_T; U_C, Π₀)] − [A(0; U_C, Π₁) − A(0; U_C, Π₀)].
   - These replace the single FT₁ number, and no gain is reported as a sum of the two.
3. **Retention outcomes have three states.** From the 95% CI of Ret (and of NewRet):
   - **retained** if the lower bound ≥ −2 points;
   - **forgetting demonstrated** if the upper bound < −2 points;
   - **inconclusive** otherwise. An inconclusive result is flagged "detectable loss" if the upper bound < 0.

   S2 passes only if the outcome is "retained". Verdict H-r needs "forgetting demonstrated"; an inconclusive retention gives the verdict "H+/H-r undetermined".
4. **Repeated probe identities.** The same probe task is scored in several runs: each U_f^fin in 2 rotations as a stream family and in 1 as held out; F^fin in every run. So the unit of analysis is the **probe identity**.
   - For each arm pair, d_p is the mean paired difference over the runs in which probe p appears.
   - Tests are sign-flip permutation tests over distinct identities (10,000 flips), with CIs from a bootstrap over identities. This replaces the stratified McNemar over pooled observations.
   - Rotation-level signs are still reported.
   - Power is recomputed on distinct identities: 450 unfamiliar and 690 familiar. The minimum detectable acquisition rises to about ±5 points (the +10 threshold is kept). The retention bound under a true 0 is about −1.4 points, which still clears the −2 margin.
5. **The overfit check is a diagnostic.** A B1 failure, at rank 8 or at rank 32, is reported as "did not overfit under the tested optimisation settings". It is not evidence of insufficient capacity, and it does not stop the study by itself. The B3 attainability gate alone decides whether Stage C runs.
6. **Saved for future RSI work** (every updating arm):
   - per update step: loss terms, lr, clip factor and, per adapted matrix, the gradient norm, update norm, ‖ΔW‖_F, and the Adam first-moment norm and second-moment mean;
   - per task: demonstration loss before and after, the exact change of the flat adapter vector as a 1,024-dimensional signed count-sketch (the seed is recorded), and its cosine with the previous task's change and with the running total;
   - the full adapter and AdamW state at every monitor checkpoint.

   This is the trajectory record that §6's level 1–3 tests and drift diagnostics will need.
