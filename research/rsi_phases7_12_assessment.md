# Research assessment: Phases 7–12 of the latent RSI project (2026-12-27)

Written for: the project owner deciding what comes next. It consolidates the findings documents of Phases 7–12, the Phase 12
learned-writer study and its exploratory follow-up (research/rsi_phase12_lw_findings.md, research/rsi_phase12_lwx_findings.md), and
the Stage C literature review (research/rsi_phase12_stagec_literature.md). Earlier verdicts are unchanged. No RSI claim is made.

**Standing goal:** a neural network that learns to improve its own learning algorithm during its lifetime, such that the improved
algorithm makes it better at learning previously unseen problems, without external gradient updates. **Not met.**

## 1. The setting in one paragraph

Each lifetime is a stream of small regression tasks (5 examples each) on Gaussian inputs in D = 4, whose targets depend on a hidden
1- or 2-dimensional subspace (multi-index functions g(Uᵀx)). Seven environments vary how that subspace changes over the lifetime:
stationary, gradual, abrupt, recurring, and three recurring/switching variants. Learning ability is measured on probe tasks of
held-out function classes, and in the follow-up also on never-seen classes, as prediction error after 1–10 examples.

The network (Q7) carries a lifetime state:
- a bank of slot learners;
- an input metric Q written at the end of every task from the network's own input-gradient outer products (AGOP);
- a learned accumulation rate and a learned recursion strength ε.

No weights change within a lifetime. Q is the only "learning-algorithm" state that persists and improves.

## 2. What each phase established

| Phase | Question | Answer (key numbers) |
|---|---|---|
| 7 | Does a lifetime-written metric Q help? | Yes, mechanistically: accumulation beats last-task-only by 0.13 and beats no Q by 0.18 (seed 0). The transfer rule failed (2 of 4 classes). |
| 8 | What role does the bank play? | Claim 1 passed for the first time (3 seeds, fresh worlds) when the bank is reset on entering a new family: rung 2, "larger gain from experience than the conventional learner, not lower first-contact error". |
| 8b / 9 | Can the network learn when to reset (an autonomous gate)? | No. The learned gate never opened (vanishing gradient); G1–G5 failed. A hand rule "fresh path for the first 3 examples" removes about 90% of the first-contact gap. |
| 9 X | Geometry × learner | Q7's written geometry beats AGOP geometry for both learners and is near the true-subspace oracle. Q7's own learner is 0.05–0.12 worse than a GP at every geometry. |
| 10 | Does learning contribute to the geometry? | Practically no: trained and untrained Q7 geometry are equivalent (−0.006). Online recursive AGOP (online RFM) and a batch shared-metric GP match it. The advantage over summed AGOP comes from per-task normalisation and recursion. |
| 11 | Does experience-dependent rate regulation beat a learned count schedule and conventional adaptive estimators? | No (primary not met). Realised η barely varies. The learned count schedule helps under change. Learned ε equals a constant 0.3. |
| 12 Stage 0 / 0-E | Where is the headroom? | Not in rate regulation (oracle reset −0.002). Partly in retrieval of returning worlds (−0.02 to −0.03 oracle; causal recovery 6%). Mainly in per-task write quality: privileged true-gradient writes give 0.044. No conventional write rule or spectral readout beats the network. |
| 12 LW | Can a learned writer, trained only on future-task error, capture the write headroom? | Partly. A reliable, confirmed gain on independent worlds: GP −0.0083 / −0.0083 / −0.0068, below the registered 0.010, so the primary is not met. It needs direction changes; reweighting alone gains ≤ 0.0008. |
| 12 LW follow-up (exploratory) | What does the writer do, and does it generalise? | See section 3. |

## 3. What the learned writer does (exploratory, confirmed on c1 and b)

1. **It improves Q7's own neural predictions, not only a downstream GP:** −0.010 / −0.010 / −0.008 (c1), consistent. That is
   about 11% of Q7's own geometry headroom.
2. **It transfers to function classes never used anywhere** (prod, cubic, saw, gpsample): −0.007 to −0.017 (GP) and −0.006 to
   −0.022 (own). It is a better subspace estimate, which every g(Uᵀx) shares.
3. **It depends on relevant lifetime experience.** With another world's history it gains nothing (dir_shuf − net_shuf ≈ 0, all CIs
   include 0). The matched-minus-shuffled interaction is −0.006 to −0.012, consistent. It is not a generically regularised matrix.
4. **What changes:** about two-thirds directions and one-third eigenvalue shape; magnitude is negligible (norm-matched results are
   unchanged).
5. **It learned a discovery bias.** Relative to the network's own estimate in the same state, its write moves weight off the
   already dominant direction (−0.07) and onto the undiscovered true direction (+0.045). In rank-2 worlds this raises recovery of
   the second direction from about 84% to 88%, halves estimation failures and cuts retention failures by a quarter. It does the
   opposite of self-reinforcement.
6. **Limits:**
   - No gain at first contact with a new world (k_eff ≤ 2). The gain appears after about 3 tasks and plateaus; it does not grow
     with experience.
   - About 4–8% fewer examples for equal error.
   - The rank-2 residual is mostly wrong-direction mass, not a missing direction.
7. **Independent worlds and unseen settings (B1):** the gain holds on completely new worlds and in every unseen setting tested, smallest under high noise (section 7).

## 4. Three different things, kept separate

| | What it means | Where this project is |
|---|---|---|
| **Learning representations** | the system acquires features or a metric | Q (the lifetime-written metric) is a representation learned within the lifetime, by a hand-designed rule. Phases 7–10 show it works and is near-oracle, but learning (meta-training) adds almost nothing over online RFM. |
| **Learning update rules** | an outer loop (external gradients) produces the rule applied within a lifetime | the learned rate (Phase 11: a count schedule, nothing experience-dependent) and the learned writer (Phase 12: a reliable but small improvement over the AGOP write, with a discovery bias and transfer to unseen classes). |
| **Improving update rules during deployment** | the rule itself changes within the lifetime, without external updates, and the change makes later learning better | **not demonstrated.** Q improves within a lifetime, but the rule that writes Q (AGOP, or the frozen writer) is fixed after meta-training. Phases 9 and 11 found that the learned components which could have adapted the rule (the gate, the experience-dependent rate) were not used. |

The goal sits in the third row. Everything achieved so far is in the first two.

## 5. Literature position (details in research/rsi_phase12_stagec_literature.md)

**Strongest existing methods for this exact setting:**
- online recursive AGOP / RFM with a count schedule (equal to Q7);
- method-of-moments subspace estimation for nonlinear multi-index meta-learning;
- batch shared-metric GP;
- in context, pretrained transformers that learn multi-index targets with prompt length scaling with the subspace dimension (Oko
  et al. 2024; Nishikawa et al. 2025; arXiv 2610.24441, which treats exactly g(Uᵀx) with a shared subspace).

**What this architecture adds:**
- (a) a constant-memory, streaming, explicit geometry state that handles drifting and recurring subspaces;
- (b) to our knowledge, the first meta-trained replacement for the AGOP write in an online RFM, trained only on future prediction
  error. It generalises to unseen classes and worlds, and has an interpretable mechanism (discovery bias against self-reinforcement).

**What it does not add:** deployment-time improvement of the rule. That is the territory of self-referential weight matrices (Irie
et al. 2022), TTT and Titans (test-time memory updates with meta-learned hyperparameters) and, at system level, the Darwin Gödel
Machine. None of them demonstrates rule improvement in our controlled sense either.

## 6. Is this a competitive ICML direction?

**Not yet, as it stands.**

**Against:**
- The effects are small: 0.007–0.010 absolute, about 1–2% relative error, and 4–8% of examples.
- The setting is synthetic and tiny (D = 4, rank ≤ 2).
- The writer is meta-trained, so it is a learned update rule, which is well-trodden ground (learned optimisers, meta-learned
  preconditioners).
- There is no comparison to the in-context transformer baselines that a 2027 reviewer will expect.
- The headline claim of the goal (deployment-time rule improvement) is not shown.

**For:**
- The evaluation discipline is unusually strong: pre-registration, frozen checkpoints with hashes, independent confirmation
  worlds, never-seen function classes, and shuffled-history and matched-norm controls.
- The mechanism (learned discovery bias in a recursive feature machine) is clean and analysable. There is a natural theoretical
  angle: why is anti-reinforcement optimal for AGOP recursion in multi-index models with few examples? It connects to IRLS and
  linear RFM theory.
- The streaming, non-stationary subspace setting is underexplored by the in-context-learning theory papers.

**What would make it competitive:**
- (i) Scale: D = 16–64, rank 2–8, where AGOP's self-reinforcement and the missing-direction problem should be much worse and a
  learned discovery bias much more valuable.
- (ii) Head-to-head comparison against a pretrained in-context transformer and online RFM under identical streams and compute.
- (iii) Either a theory result for the discovery bias, or a demonstration of deployment-time rule adaptation (row 3).

## 7. Independent worlds and unseen settings (B1)

- **Independent worlds** (new tag, generated for the first time here, frozen hash-verified checkpoints): dir − net gp −0.0067 to
  −0.0073 and own −0.0070 to −0.0097, consistent. Unfamiliar classes are also consistent, −0.007 to −0.018 (gp).
- **Unseen settings:**
  - the gain is consistent for noise 0.03 and for 3 or 10 examples per history task;
  - with high noise (0.3) it is small (gp −0.001 to −0.003; own not consistent).
  - It is largest when per-task evidence is scarce (3 examples: −0.008 to −0.012).
- **Against the strongest conventional rules** under identical evaluation: the writer beats wpow:2 (the best causal rule) by about
  −0.009 and wqp:0.5 by −0.011 to −0.015. The network itself beats wpow:2 slightly.
- **Equivalent examples saved:** about 2–8%. That is useful but modest.

## 8. The strongest next experiment

**Recommendation: test deployment-time adaptation of the writer's discovery bias**, which is row 3 of section 4 in its smallest
decisive form.

**Design:**
- Keep the frozen network and the frozen writer.
- Expose one scalar: the strength α of the writer's residual (α = 0 gives the network; α = 1 gives the trained writer).
- Let α change within the lifetime from the network's own prequential error on each new task's examples (an in-lifetime
  self-supervised signal). Use no external gradients, true gradients or environment labels.
- The adaptation rule would be fixed and simple (a sign-based or Bayesian comparison of the errors predicted under nearby α), or
  meta-learned with a small rule network.
- **Primary:** whether the lifetime-adapted α beats both the frozen writer (α = 1) and the best fixed α on independent worlds and
  never-seen classes.

**Precondition: an evaluation-only headroom check, about 0.4 CPU-h, not run here because it is outside the approved stages.**
- Evaluate α ∈ {0, 0.5, 1, 1.5, 2} on c1.
- Measure how much a per-world (oracle) α beats the best global α, by rank and environment.
- If the oracle-α headroom is below about 0.003, in-lifetime adaptation cannot matter. This is the lesson of Phase 11, where
  learned rate regulation had no headroom. The next step would then be scale (D = 16) and the transformer comparison, not adaptation.

**Why this first:**
- It is the only remaining path to the stated goal that this architecture supports.
- It is cheap to falsify.
- Its answer decides between the two directions that remain: deployment-time rule adaptation, or a scaled representation-learning
  paper with a theory angle.

## Compute

Phase 12 used about 94 CPU-h of the original 100. The follow-up and Stages A–B used 3.42 CPU-h of the approved 6, with 0 missing
outputs. Nothing was trained and no architecture was changed.

## Addendum 2026-12-27 (follow-up D; exploratory): "discovery bias" corrected

Follow-up D (`research/rsi_phase12_supp_findings.md`) tested whether the mechanism in section 3 item 5 is genuine or simple
suppression. Sections 3–8 above are kept as written. Read them with these corrections:
- **Item 5 is mis-described.** The weight the writer removes from the dominant direction is redistributed in proportion, slightly
  anti-selectively:
  - Δshare2 is −0.004 to −0.009 and Δlog κ is −0.04 to −0.07, consistent on c1 and b;
  - proportional prediction 27.8% vs 27.7% observed.
  - It is not selective discovery of the missing direction. "Discovery bias against self-reinforcement" (sections 4, 5, 6 and 8)
    should read **context-dependent spectral shaping of the write**:
    - it reinforces a correct, solitary dominant direction (rank-1 worlds: σ −0.10 to −0.34);
    - it suppresses it when the world looks rank-2 (σ +0.46 to +0.51) or the direction is stale.
- **The writer still beats conventional suppression.** The best fixed λ (selected on split a) captures 0–14% of the gain; the frozen
  rule reads OUTPERFORMS. Most of the lead over suppression is in rank-1 worlds.
- **Rank-2 recovery** (84% → 88%) is reproduced, and exceeded, by fixed suppression of the same size (88–90%), which is nonetheless
  worse than the network downstream. Recovery is not where the gain comes from.
- **present2 measures non-collapse, not discovery** (identity: 1.00). Selective presence (dir 0.55–0.56, identity 0.11) is the
  meaningful version.
- **Section 8.** Before any α adaptation or scale-up, two evaluation-only checks are recommended:
  - Gate 0: a conditional conventional suppression rule (rank and staleness), the comparator implied by follow-up D;
  - the α-headroom check.
  - A D = 16 / 32 experiment is drafted in `research/rsi_phase13_scale_draft.md` (not approved, needs training).
- **Compute:** 1.36 CPU-h; the extra budget used is 4.78 of 6. The registered verdict is unchanged. No RSI claim is made.

## Addendum 2026-12-27 (follow-up E; exploratory): Gate 0 and α headroom

Details: `research/rsi_phase12_gate_findings.md`.
- **Gate 0: WRITER BEYOND.** A 3-parameter conditional suppression/sharpening rule, tuned on split a, collapses to λ ≈ 0 (the
  network) on every seed. It captures 0% of the writer's gain on c1 and b, for both learners. The u1-axis pattern described in the
  previous addendum is therefore not the source of the gain; the writer's off-u1 direction changes are.
- **α headroom: NO HEADROOM.** The trained strength α = 1 is the best global α. A causal per-world α rule loses −0.0012 to −0.0018
  against it (CIs below 0); only in-sample oracles gain. Section 8's recommended route, in-lifetime adaptation of the writer's
  strength, is closed: it cannot improve the rule during deployment in this architecture.
- **Consequence:** per the frozen branch, the scale-up in `research/rsi_phase13_scale_draft.md` is justified as a representation and
  update-rule study. The stated goal (row 3, deployment-time rule improvement) would need a different design, whose own headroom
  must be tested first.
- **Compute:** 1.99 CPU-h against 1.22 approved (0.77 over; my estimate was about 2× low). The extra budget is 6.77 of 6. The
  registered verdict is unchanged.

## Addendum 2026-12-27 (Phase 13 M0): correction to the Gate 0 interpretation

The statement that the writer's dominant-direction (u1-axis) behaviour "is not the source of the gain" is **wrong**
(`research/rsi_phase13_m0_findings.md`).
- A control that applies the writer's **exact per-task** strength along u1, while keeping the network's remaining directional
  distribution (matched_u1), retains 83–91% of the GP gain and 84–113% of the own-learner gain.
- The writer's off-u1 changes retain only 13–32%.
- What Gate 0 actually showed: this per-task strength cannot be predicted by simple conventional features (accumulated λ2/λ1, the
  write's agreement with u1). The writer computes it from label-dependent evidence; shuffling labels within a task destroys the gain.

The Gate 0 result itself stands (the conditional rule captured 0%); only its interpretation is corrected.
