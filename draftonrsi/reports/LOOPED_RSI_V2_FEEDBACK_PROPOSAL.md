# Feedback-conditioned recursion (FCR): proposal (2027-01-01, for review; nothing implemented or trained)

**Constraints, as set by the user:**
- No implementation or training yet.
- The 5-pass checkpoint (`runs_lrsi/v2/v1/base_v2_c.pt`, `last.pt`) and all results are preserved.
- No large training run, no exact full-loop backpropagation, no GPU, no ARC-AGI-1, no S2.
- The objective stays RSI: a model that improves itself through verified, persistent weight changes proposed by a learned improvement head.

Evidence labels: [M] measured by us; [P] from a paper or its official page as found; [R] recalled and not verified in this session (to be checked before building); [H] hypothesis.

---

## 1. What the evidence says so far [M]
- **The recursion has no corrective dynamics.** On the 5-pass checkpoint (`runs_lrsi/v2/loop_analysis.json`):
  - states reach a fixed point by loop 3–4 (relative change of z_H: 0.19, 0.04, 0.016, … 0.003);
  - **0 of 128 items become right after loop 2**; 3 are lost by loop 16.
- **The model knows when it is wrong.** The Q-head's AUROC for exactness is 0.88–0.96. P(exact | q > 0) is 0.74–0.87, against 0.08–0.11 for q ≤ 0. Halting falls at loop 1 or never.
- **Changing the loss alone did not help.** In the loop pilot (`reports/LOOPED_RSI_V2_LOOP_PILOT_REPORT.md`):
  - two-loop credit (A1) gave 4 corrections and 4 regressions, against 3 and 2 for the control;
  - its cross-loop gradient was about 0.5% of the trunk gradient, and its states froze *faster*;
  - late weighting (A2) also failed, and violated the guard against A0.
- **The structural fact:** every loop receives the identical input. Only the carry changes, and the carry converges.

## 2. Earlier ARC and RSI work with overlapping mechanisms (reviewed from our reports)

| earlier work | mechanism that overlaps | result [M] | what it implies for this proposal |
|---|---|---|---|
| **Task 3** (`draftonrsi/reports/TASK3_REPORT.md`), ARC-Mini, frozen Task 2B looped model | choosing among intermediate loop predictions; learned halting; stability stopping | with per-loop correctness known (oracle), the best intermediate prediction gives 36.1% query exact, against 28.3% for the best fixed depth. Learned halting uses 1.87 loops. In *measured latency*, fixed 4 loops beat learned halting (the decision overhead cost more than it saved). That model also ignored input–output pairing (deranging it cost nothing) | an older looped model *did* produce different, sometimes better, intermediate answers; the v2 model does not. Per-loop decisions have real overhead, so compute must be counted in wall time too. v2 fixed the pairing problem (gaps 0.33–0.53) |
| **Task 4A** (ARC-Mini v2) | test-time LoRA adaptation | 0 → 4.4% (failed its ≥ 5-point criterion); an oracle depth choice reached 9.6% | gradient-based per-task correction was weak; the depth choice had more headroom |
| **Tasks 7S / 7SF / 7V** (speculative generator–verifier, flood fill) | candidates proposed, a learned verifier ranks them, a statistical rule accepts | the verifier ranked well (Spearman 0.68) and beat exhaustive checking, **but a fixed edit C1 beat every policy and the oracle**. Small-n maxima overstate gains. Acceptance against a weak incumbent is uninformative | any corrective mechanism needs a **strong matched control**. Selecting among re-reads or loop answers on small evidence will be biased. Confidence alone must not decide acceptance |
| **Task 8 and S0** (persistence, versioning) | ledgered, exactly revertible persistent edits; a protected core | built and tested (S0 closed) | reused unchanged for the slow, persistent path (§7) |
| **Tasks 9G / 10** (learned updaters, recursive self-modification; linear and synthetic environments) | an improver that modifies itself | recursion did not beat a frozen updater (D − C = −0.0014); 0 of 30 checkpoints accepted | a self-improving mechanism is only as good as the **verified signal** it learns from. FCR is meant to create that signal at the per-problem level |
| **ModelRSI unified generator** (`modelrsi_hr/.../UNIFIED_GENERATOR_DESIGN.md`) | a value model ranks the proposals | see its retrospective (`RETROSPECTIVE_GENERATOR_CAPABILITY.md`) | the Q-head plays the same role as a value model here, and is already reliable |
| **Looped-RSI design** (`LOOPED_RSI_DESIGN.md` §3.2) | the improvement head reads per-loop trajectory tokens (predictions, confidence, answer changes, halting logit) and error maps on the leave-one-out demonstrations; ablations H-traj / H-notraj / H-final | not yet built | with static trajectories after loop 2, **H-traj and H-final would be nearly identical**, so the trajectory hypothesis would be untestable. FCR is a prerequisite for that experiment |
| **S1 / V1 / loop pilot** | deep supervision with a detached carry; the per-example embedding updated inside a draw (S1, unverified hypothesis); two-loop credit | see §1 | objectives acting only through the carry were too weak; this proposal changes the *inputs* |

## 3. Closest published mechanisms (overlap and what differs)

| work | what it does | source level | overlap with FCR |
|---|---|---|---|
| **TRM** (Jolicoeur-Martineau, arXiv 2510.04871) | keeps an embedded input x, an **answer state y** and a latent z; updates z from (x, y, z) several times, then y from (y, z); deep supervision with the state detached between supervision steps; halting head | [P] | **Our trunk is this** (z_H = y). The current answer is already fed back, **as a continuous latent**. FCR adds the *decoded discrete* answer and an explicit correctness estimate as inputs |
| **HRM, and the ARC Prize analysis** (arcprize.org/blog/hrm-analysis) | the analysis reports that the outer-loop refinement ("predict, ask 'am I done?', stop or refine") drove much of the performance, and that the hierarchy added little over a similar transformer | [P] | supports working on the outer refinement loop. A later paper (arXiv 2601.10679, read only in summary) argues HRM's outer loop scales "guessing"; this is to be checked before citing |
| **Iterative Error Feedback** (Carreira et al., CVPR 2016) | the current estimate is rendered into the input, and the network predicts a *correction* to it, iteratively from an initial guess | [P]; training details ("fixed path consolidation") [R] | the closest template: **prediction feedback plus correction targets** |
| **AlphaFold2 recycling** (Jumper et al., Nature 2021) | the previous outputs are re-embedded as inputs for further iterations; more recycles improve predictions at inference | [P]; training with a random number of recycles and gradient only through the last [R] | discrete and geometric output recycling; the training recipe is to be verified |
| **Self-conditioning** (Analog Bits, Chen, Zhang and Hinton, arXiv 2208.04202) | the previous estimate of x₀ is concatenated to the input | [P]; 50% probability of feedback during training, with stop-gradient [R] | **the training trick FCR relies on**: feedback that is sometimes present and sometimes absent, with stop-gradient |
| **SCoRe** (Kumar et al., arXiv 2409.12917, ICLR 2025) | supervised training on correction traces collapses to "a strong first attempt, then minimal edits"; a second stage rewards flipping wrong answers to right | [P]; edit-distance evidence disputed in secondary discussion | **the main risk for FCR is copy collapse.** The mitigations are on-policy errors and balanced targets (§6) |
| **Deep equilibrium models** (Bai, Kolter and Koltun, 2019) | a weight-tied iteration converges to a fixed point of the input-conditioned map | [R] | explains what we measured: a fixed input gives one fixed point |

**Novelty (honest):**
- The parts are known: answer recycling, self-conditioning, iterative error feedback, learned halting.
- The claim would be narrower: that in a tiny looped ARC learner, **explicit feedback of its own decoded answer and learned correctness estimate, plus selective demonstration re-reading, creates measurable wrong-to-right corrections that the control lacks**.
- Those corrections would then supply the verified trajectory signal an RSI improvement head needs.
- If the effect does not appear, that is a result too.

## 4. The existing recursion, formally
- **Inputs:**
  - task prefix p = φ₀ + [Enc(D), 0, …, 0] ∈ ℝ^{E×d}, where D is the context pairs;
  - grid embedding e = E_tok(x) ∈ ℝ^{L×d};
  - injection **u = √d · [p; e]**, constant over loops.
- **Loop t = 1 … T:** (z_H^t, z_L^t) = F_θ(sg(z_H^{t−1}), sg(z_L^{t−1}); u).
  - F_θ runs H − 1 cycles without gradient and 1 cycle with gradient.
  - sg is stop-gradient: the carry is detached between supervision steps.
- **Outputs:** ŷ_t = argmax O(z_H^t[E:]), and q_t = Q(z_H^t[0]).
- **Loss per loop:** CE(O(z_H^t), y) + ½ BCE(q_t, 𝟙[ŷ_t = y]).
- **Dynamics:**
  - Because u is constant, loop t applies the **same autonomous map** G(z) = F_θ(z; u).
  - Empirically G is contractive near its fixed point, with relative updates shrinking from 0.19 to 0.003.
  - So the iteration converges to one z* per (x, D), and ŷ* = decode(z*). More loops cannot change a converged wrong answer.
  - Training never shows the network a distribution of "wrong current answer, correct target" transitions it can control: the carry is whatever its own dynamics produce, and no gradient crosses loops.

## 5. FCR architecture

**Loop input at t** (everything new is zero-initialised, so the 5-pass checkpoint's loop 1 is reproduced exactly at the start of fine-tuning):

u_t = √d · [ p_t ; e + A(ŷ_{t−1}) + 𝟙 ⊗ B(c_{t−1}) ]

- **A:** an embedding table over {NONE, PAD, EOS, colour 0–9} for the previous decoded prediction at each cell. ŷ_{t−1} is discrete and stop-gradient; ŷ₀ = NONE everywhere, and A(NONE) = 0.
- **B:** a small map (a 16-bin table, or a 2-layer MLP) from the previous correctness estimate c_{t−1} = sg(σ(q_{t−1})) to ℝ^d, broadcast to every cell. At t = 1, c₀ = "unknown", with B(unknown) = 0.
- **p_t** (selective demonstration re-reading, optional; §5.2): p_t = p_{t−1} + R(residual evidence) when re-reading is triggered, else p_t = p_{t−1}.
- **Unchanged:** the carry update (z_H^t, z_L^t) = F_θ(sg z_H^{t−1}, sg z_L^{t−1}; u_t), O, Q, the trunk, the encoder and halting. u_1 = u exactly.

### 5.1 Does the latent state already contain this information? Yes, by construction; why explicit feedback may still help
- **Already present:** ŷ_t = argmax O(z_H^t) and q_t = Q(z_H^t[0]) are *linear readouts* of the state, so the prediction and the correctness estimate are fully contained in z_H [M: Q AUROC 0.88–0.96].
- **Not new information:** so explicit feedback adds **no** new information (re-reading is the exception). It can still help for four reasons [H]:
  1. **Control over the training distribution.** With explicit inputs we can *present* answers that are wrong (the model's own mistakes, or plausible alternatives), paired with the correct target. That directly teaches the map (x, D, previous answer, correctness) → y, including "this answer is wrong, produce a different one". The latent carry cannot be set to "a state that encodes a specific wrong answer" without constructing states.
  2. **Discrete commitment breaks the smooth contraction.** The fed-back argmax is piecewise constant, so the map G_t(z) = F_θ(z; u(ŷ(z), c(z))) is discontinuous at decision boundaries. A changed answer changes the *input* of the next loop, instead of being averaged away in a contracting state.
  3. **The correctness estimate reaches every cell directly.** q is read at prefix position 0; B broadcasts it to all grid tokens, so every cell can condition on "the current answer is probably wrong".
  4. **An explicit channel that can be inspected and edited,** by the verifier and by a future improvement head (§7).
- **The read-only check in §8, step 0,** tests whether the current trunk *uses* its correctness information: whether states move more after loop 2 for items with q ≤ 0 than for q > 0. If they do not, the information is present but unused, which is the case this proposal addresses.

### 5.2 Selective demonstration re-reading (optional source of *new* evidence)
- **The only genuinely new information** a loop can get at test time is how well the current task reading explains the demonstrations, whose outputs are known.
- **Trigger** (selective, budgeted): c_{t−1} < τ **and** a stall (ŷ_{t−1} = ŷ_{t−2}), at most r_max re-reads per item.
- **Variant R0 (no new parameters; evaluated at inference only):** run the existing `refine` (K steps of position-0 deltas on the leave-one-out visible demonstrations) only for triggered items. This measures the corrective value of demonstration evidence with **no training at all**, on any checkpoint, the 5-pass baseline included.
- **Variant R1 (learned, later, only if R0 shows value):**
  - predict each visible demonstration from the others with the current prefix (1–2 loops);
  - form residual maps r_k = 𝟙[ŷ_k ≠ y_k];
  - encode (x_k, y_k, r_k) with a residual-aware encoder R into a prefix update.
  - This is amortised correction from evidence, the fast analogue of the improvement head's error-map input. It is not part of the minimal plan.

## 6. Training objective (fine-tuning from the 5-pass checkpoint; no backpropagation across loops)
- **Per slot and supervision step t,** with the ACT carry, batch, data, optimiser and halting exactly as in the loop pilot:
  - **inputs:** ŷ_{t−1} and c_{t−1} (both stop-gradient; NONE and unknown at t = 1);
  - **loss (unchanged form):** ℓ_t = CE(O(z_H^t), y) + ½ BCE(q_t, 𝟙[ŷ_t = y]).
  - **Gradient reaches A and B directly:** they are inputs of the current step, so no cross-loop credit assignment is needed. This is why exact backpropagation through all loops is **not** proposed; the pilot's A1 showed that credit through the carry was about 0.5% of the gradient.
- **Source of the fed-back answer** (self-conditioning style, drawn per slot when it is refilled and kept for the example):
  - **own** (p = 0.5): the model's own previous prediction and estimate. This keeps the data on-policy, the SCoRe lesson, and includes its real mistakes.
  - **alternative** (p = 0.25): a *realistic wrong answer*. Either the model's own prediction under a different augmentation (inverted), or the target with k ∈ {1, …, 4} random cell or colour changes; each with c = 0 ("known wrong"). A realistic wrong answer is preferred to random noise.
  - **none** (p = 0.25): NONE and unknown. This keeps the loop-1 pathway trained and unchanged.
- **Preventing copy collapse:** steps where the fed-back answer is wrong and steps where it is right get equal total weight (α = 0.5 each, renormalised per batch). Copying is then optimal only when the previous answer is right.
  - **No reward for change itself,** so loops are not forced to change anything: if the answer is right, repeating it is optimal.
- **Escaping a wrong fixed point without degrading early loops:**
  1. **Loop 1 is unchanged in form** (NONE feedback, zero-initialised A and B), and its accuracy is a **guard** against the control.
  2. **The correction signal comes from** the learned correctness input plus trained correction examples. It comes neither from noise injected into states (which would degrade predictions artificially) nor from a bonus for changing.
  3. **When the model repeats a wrong answer with low c,** the stall trigger can call selective re-reading (R0), the only step that adds new evidence.
- **Train/test mismatch for c:** at test time c comes from Q, not from ground truth. The "own" source always uses Q's estimate; "alternative" uses c = 0 (a label-derived value, used in training only). An ablation trains with Q's estimate only (c never label-derived).

## 7. How FCR supports the learned improvement head and persistent weight updates (the RSI objective)
- **Two timescales:**
  - **fast** (per problem, no weight change): the FCR loop with its answers ŷ_t, estimates c_t, stalls and re-reads;
  - **slow** (persistent): the improvement head H_ψ proposes weight edits Δθ; the separate-process verifier accepts or reverts them on held-out demonstrations (S0/Task 8 infrastructure, unchanged).
- **The signal the head needs becomes measurable and label-free at deployment.** On each task's leave-one-out demonstrations (outputs known), FCR yields per-problem events: a correction (wrong → right), a persistent error after re-reading, and residual maps showing *where* the task is misapplied.
  - Today these trajectories are constant after loop 2, so the design's H-traj vs H-final ablation (§3.2 of the design) could not show anything.
  - With FCR, the head's input contains real variation: which problems it can fix itself and which it cannot.
- **What the head optimises:** future-task held-out-demonstration accuracy *after* the FCR loop, including the correction rate, verified by the verifier with the discrete-feedback whitelist. Edits to the trunk, encoder or A/B/R are committed only on verified improvement, with exact revert.
  - Failed self-corrections (low c after re-reads) are the natural target set: the head should propose edits that make those problems correctable.
- **Improving the improvement mechanism:** A, B, R and the re-read threshold τ are *editable parameters* of the fast corrector. Edits to them go through the same proposal and verification. This is a concrete, measurable way for the system to change how it reconsiders its own answers, the "improve its own improvement" objective, without unverified self-modification.
- **Reused as is:** the Q-head's reliability (AUROC 0.88–0.96) makes it both the fast-loop control signal and a cheap pre-screen for the verifier. As Task 7V showed, the pre-screen may order candidates but never decides acceptance.

## 8. Minimal experimental plan (Mac only; each step needs approval; nothing here is approved yet)

**Step 0: read-only, no training (about 5 Mac minutes)**
- On the 5-pass checkpoint and the fixed 128 items:
  - (a) per-item state change after loop 2 for q ≤ 0 against q > 0 items (is correctness information used by the trunk?);
  - (b) **inference-only R0:** for items with c < 0.5 that stall after loop 2, run `refine` with K = 20 once, and measure corrections, regressions and added time.
- This tells us, before any training, whether demonstration evidence can correct this model at all.

**Step 1: fine-tuning pilot**
- The same protocol as the loop pilot: 5-pass start, 1,500 supervision steps per arm, batch 64, identical data ordering, the fixed 128 items, EMA and live weights.

| arm | A (prediction feedback) | B (confidence feedback) | purpose |
|---|---|---|---|
| **C0, matched-compute control** | present, always fed NONE | present, always fed "unknown" | same parameters, FLOPs and training, **no feedback information** |
| **F-pred** | fed ŷ_{t−1} | "unknown" | the prediction-feedback ablation |
| **F-conf** | NONE | fed c_{t−1} | the confidence-feedback ablation |
| **F-both** | fed | fed | the full FCR |

- **Reference:** the loop pilot's A0 (already run) tells whether C0's extra parameters alone change anything.
- **R0 at inference:** run on every arm as a secondary evaluation (not trained), with its cost reported separately.

**Metrics** (all on the fixed 64 familiar + 64 base_val items):
- **Wrong-to-right corrections and regressions:** against loop 1 and loop 2, at the halting step and at loop 16, and the "halting after loop 2 only" variant.
- **Absolute accuracy:** exact at the halting step (familiar, base_val), plus the 8-augmentation vote.
- **Generalisation:** base_val corrections reported separately from familiar ones. base_val means new instances of familiar rules only, not unfamiliar rules.
- **Guards:**
  - loop-1 accuracy and halting-step accuracy each within 3 items of C0 (paired);
  - pairing gaps ≥ 0.10;
  - valid ≥ 0.95;
  - Q AUROC ≥ 0.85.
- **Dynamics:** state change after loop 2 split by q; flips and oscillations (A→B→A); re-read triggers and their outcomes.
- **Cost:** wall time per item and per optimiser step, FLOPs per item including re-reads, and added parameters.
- **Trajectory informativeness for the head:** AUROC of trajectory features (answer change, c trend, re-read outcome) for (a) final correctness and (b) future correction.

**Success, fixed before any run:**
- An FCR arm succeeds if, over the 128 items, **its net corrections (halting step against loop 2) exceed C0's by ≥ 5**. Its own corrections against regressions must pass an exact McNemar test at p < 0.05, **and** every guard must hold.
- base_val corrections are reported separately and must not be net negative.
- Attribution comes from the ablations: F-pred against F-conf against F-both.
- **Early stop:** non-finite values, or halting-step exact more than 5 items below C0.
- **If no arm succeeds:** "not demonstrated under the tested conditions". The next step is a written proposal, not more training.

**Budget estimate:**
- Step 0: about 5 Mac minutes.
- Step 1: four arms at about the A0 cost (0.9 s per optimiser step; the added parameters and embedding lookups are negligible). About 27 minutes per arm, so **about 1.8 h of Mac time** on AC power, plus about 10 minutes of R0 evaluation.
- Not proposed: a GPU, larger runs, or exact backpropagation through all loops.

## 9. Risks and open questions [H]
- **Copy collapse** (SCoRe). Mitigated by on-policy data, realistic wrong alternatives and balanced weighting; measured by corrections, regressions and flips.
- **Train/test mismatch in c.** Addressed by the Q-only ablation.
- **Unrealistic alternatives.** Mitigated by using the model's own other-augmentation predictions.
- **Oscillation between two answers.** Measured; halting is unchanged.
- **Gains that are only extra compute** (re-reading). Costs are counted separately, and C0 controls for parameters and FLOPs of the feedback path.
- **Literature items marked [R]** (the AlphaFold2 training recipe, the self-conditioning rate, IEF's fixed path consolidation) are to be read from the papers before any build.
