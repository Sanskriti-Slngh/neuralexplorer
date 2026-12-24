# Phase 6 pilot: plan and decision rules (fixed 2026-12-23, before any Phase 6 training)

Approved 2026-12-23: the world-stream generator, validity tests and the seed-0 pilot proposed in `rsi_phase6_proposal.md`, after the
Phase 5 replication finishes. No multi-seed replication and no architecture change without a new approval. Everything below is
written before any Phase 6 model is trained. The proposal's rules S1–S3 are kept word for word; the rest adds thresholds, never
loosens them.

**Single seed (exploratory).** A pass is evidence worth replicating, not an established result.

**Claims.** Nothing in this phase is called recursive self-improvement:

- Subspace discovery and positive cross-family transfer, if they appear, are intermediate achievements.
- They show a learner improving *how it learns* within a lifetime, from structure shared across problems, with no external gradient
  updates.
- They do not show that the improved learner improves its own improvement process.

## 1. What is run

| Item | Detail |
|---|---|
| Streams | `p6_tasks.batch_world`, 480 examples per lifetime, one world per lifetime: hidden subspace U (D = 4, r = 1 or 2, each with probability ½). Families are the Phase 4 training classes (relu, tree, sine, line, plane) seen through P = UUᵀ. Task lengths, hazard, ids and marks follow the Phase 5 L streams. |
| Held-out classes (never trained) | far: quad, bump; near: abs (in the span of relu-type features), sine-two (a Phase 4 development kind). |
| Arms (seed 0, 5,000 steps, 12 streams × 480 per step = 28.8 M examples) | **L6**: `p4-bankAI-0`, lr 0.003. **fixL6**: `p4-bankfixAI-0`, lr 0.003. **omL6**: `p4-omAI-0`, lr 0.0003. Learning rates as in Phase 5. The optional Transformer is left out: it has no adapters, so neither the capture measure (A1) nor the swaps (A2) apply to it, and it keeps the pilot inside its budget. |
| Extra reference (evaluation only) | The Phase 5 L model, which never saw world streams. |
| Conventional references (`p6_refs.py`, same streams) | fresh GP; privileged oracle GP in U; **hand-coded online subspace learner** (AGOP of per-task GP fits, metric G = M/λmax + 0.05 I). |
| Evaluation (`p6_cross.py`, 300 streams per class) | Conditions P0, same12, same48, diff48, plus the interventions after a flushed 48-task prefix: swapA, keepA, resetA, swapMu, swapSig, swapN. n_t ∈ {0, 4, 12}; announced and unannounced. Adapter capture of U. |
| Validity tests | `test_p6.py`, all passing before training (`results/rsi/p6/tests.txt`): independent worlds, unseen classes, identical targets and observations across conditions, subspace dependence, scale, reference sanity, capture sanity, and flushing that leaves predictions exactly unchanged. |
| Compute | About 1.85 CPU-seconds per step for the bank: about 2.6 + 2.0 + 1.8 ≈ 6.5 CPU-hours, within the approved 8–10. Evaluations about 30 minutes. |

## 2. Metrics

- **Early error e:** probe error after n = 1, 2, 3 examples, divided by D (positions 1–3 of the 0..10 curve), as in Phase 5. Also
  reported at n = 5 and 10.
- **Primary cell (fixed now):** announced, n_t = 0.
  - Announced: the target task is marked as a new family, exactly as a fresh learner starts a new task. This removes switch detection
    as a confound, and isolates transfer from earlier, unrelated families to a new problem.
  - n_t = 0: the learner has seen nothing of the target class.
  - Unannounced and n_t = 4, 12 are reported alongside and are not used by the rules.
- **Pairing:** every difference is computed per stream on identical target tasks and observations.
  - 95% intervals come from 1,000 bootstrap resamples of streams.
  - "4-class mean" is the per-stream mean over the four held-out classes, bootstrapped jointly.
- **Transfer:** Δ = e(same48) − e(P0). Negative means unrelated same-world experience helps.

## 3. Decision rules

**S1 (positive transfer; proposal rule, unchanged).** For L6: Δ ≤ −0.02, with the upper bound of its interval below 0, on at least 3 of
the 4 held-out classes. Each arm is reported against the same rule.

**S2 (it is the world inference; proposal rule, unchanged, made numerical).** Assessed only for an arm that passes S1:

- e(diff48) − e(same48) ≥ 0.5 × (e(P0) − e(same48)) on the 4-class mean;
- the lower bound of the interval of e(diff48) − e(same48) is above 0.

If S1 passes and S2 fails, the gain is generic warm-up, not world inference.

**S3 (where it lives; proposal rule, unchanged).** Δ(L6) − Δ(fixL6) ≤ −0.02 on the 4-class mean, with the interval excluding 0. Only
then do the writable representations matter for the transfer.

**B1 (against conventional statistical learning; new).**

- Gains: model gain g = e_model(P0) − e_model(same48); conventional gain g_c = e_fresh-GP − e_AGOP(same48); ceiling
  c = e_fresh-GP − e_oracle.
- Reported: g / c and g_c / c, per class and as a 4-class mean.
- "The network transfers more than conventional online subspace learning" requires g − g_c ≥ 0.02 on the 4-class mean, with the
  interval excluding 0 (paired per stream).
- Absolute errors e_model(same48) against e_AGOP(same48) are reported alongside; no rule is attached to them.

**A1 (do the adapters recover the subspace; new).** For an arm with adapter writes (L6, omL6). Capture is the share of the adapter
change dW = AB⊤ − A0B0⊤ that lies inside U. Isotropic chance is r / D, 0.375 on average. A1 holds if both:

- capture(same48) − capture(diff48), both measured against the target's U and paired, is ≥ 0.10 with the interval excluding 0;
- capture(diff48 against its own world U2) − capture(diff48 against U) is ≥ 0.10 with the interval excluding 0.

The hand-coded learner's metric capture is reported as a comparison; on 60 streams it was 0.56–0.61. "The adapters recover the hidden
subspace" is written only if A1 holds. Better prediction error alone is never taken as subspace recovery.

**A2 (accumulated world knowledge or changed learning mechanism; new, no training).**

- World effect: G6 = e(fdiff48) − e(fsame48), 4-class mean, primary cell. Assessed only if the lower bound of G6's interval is above 0.
- Share of each component X ∈ {A (adapters), Mu (slot means), Sig (slot prior covariances), N (counts, ages, sticky weights)}:
  share_X = (e(swapX) − e(fsame48)) / G6.
- For the adapters also: keep share = (e(fdiff48) − e(keepA)) / G6.
- A component "carries the world effect" if its share is ≥ 0.5 and the interval of e(swapX) − e(fsame48) excludes 0.
- Interpretation, fixed now:

  | Component | Reading |
  |---|---|
  | Adapters | the representation, i.e. the input metric the in-task learner uses: a change to the **learning mechanism's features** |
  | Sig | the in-task learner's prior covariance, i.e. its shrinkage and metric: a change to the **learning rule** |
  | Mu | **accumulated function knowledge** |
  | N | **rates and allocation** |

  A share from Mu alone would mean stored knowledge, not a changed learning mechanism.
- resetA is reported alongside: adapters at their lifetime-start values, with no world information and no wrong-world information.

**Nothing more is run after the pilot.** A pass on S1 makes seeds 1–2 eligible, but they need a new approval. A fail is reported as it
stands, with no redesign.

## 4. Outputs

- Checkpoints: `results/rsi/p6/pilot/{L6,fixL6,omL6}_0/`.
- Evaluations: `results/rsi/p6/cross/*.pt`.
- References: `results/rsi/p6/refs.pt`.
- Report: `results/rsi/p6/report.txt` (`p6_report.py`, written before the runs finish and applied unchanged).
- Findings: `research/rsi_phase6_findings.md`.
