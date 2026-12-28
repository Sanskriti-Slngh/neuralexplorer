# Phase 13 R0 pilot: revised plan (frozen before training)

Frozen 2026-12-28. This revises `research/rsi_phase13_t16b_redesign.md` with the user's seven amendments (approval of the same date).
Approved: implementation, tests, the four seed-0 training variants and the evaluations below, under an **enforced 16 CPU-h cap**
(57,600 CPU-s, ledger `results/rsi/p13/cpu_ledger_r0.json`). The approval ends at the R0 gate: **no R1 training and no GPU training
without approval.** Code: `experiments/rsi/p13_r0.py`; tests `test_p13_r0.py` (6/6), `test_p13_icl.py` (11/11), `test_p13_arms.py` (21/21).

## 1. Mechanism at D = 16 (amendment 1)

matched_u1 and complement (`p13_mech.py`, unchanged) on the **existing** D = 16 dir checkpoints at their T16a-selected steps, seeds 0–2,
**split a** (development worlds). Retention R = (e_net − e_interv) / (e_net − e_dir), GP R\* readout, e(1-10). Reading as at D = 4 (M0):
R(matched_u1) ≥ 0.5 means the dominant-direction strength still carries the gain at D = 16. Write cosines to the true-gradient write are
recorded for each intervention.

## 2. Arms (seed 0; same 2,000 steps, same training streams, checkpoints every 250)

| arm | writer | training signal | privileged supervision |
|---|---|---|---|
| dirA | DirWriter (as dir) | future error + β (1 − cos(Gw, T5)), β = 1 | **yes** (meta-training only) |
| dirH | DirWriterH | future error only | no |
| dirAH | DirWriterH | future error + β (1 − cos(Gw, T5)) | **yes** |
| dirS | DirWriter | auxiliary only (diagnostic; never a P1 arm) | **yes** |

**DirWriterH (amendment 2).** It has 256 hidden units. Three more input vectors are x Mp, g Mp and b Mp, with Mp = unit(Mh⁴): a polynomial in
the current geometry. That is a smooth spectral function, a soft projector onto the dominant subspace. It is **not** a raw eigenvector, so it
has no sign ambiguity, it is continuous at repeated eigenvalues, and it is zero for an empty geometry. Tests:
- equivariance under random rotations and reflections (sign flips), max error < 2e-4;
- empty geometry: finite, unit norm;
- identity geometry and a repeated top eigenvalue: finite, and continuous under a 1e-6 perturbation.

**Separation of privileged supervision (amendment 3).** Arms without the auxiliary loss train on `p12_lw.train_batch`. Those batches contain
no true gradients (tested). Arms with it train on `train_batch_g`, which reproduces `train_batch` exactly (tested on every field) and adds
the true gradients at the 5 stored inputs from an independent generator. At evaluation every writer sees only causal inputs. Tests:
- target alignment: a stub writer that returns the flushed task's own target gives loss < 1e-5; offset by one task, 0.155;
- zero-norm targets are excluded;
- zero and tiny writes give finite values and gradients;
- a non-finite gradient stops training.

## 3. Evaluation, gate and labelling (amendments 4, 5)

- Every arm is evaluated on split a at checkpoints 0–2,000 (step 250). Selection = the best split-a e(1-10); ties go to the earlier step.
  **This selection is exploratory**, because the same split a selects the checkpoint and the arm.
- ρ(X) = (e_net − e_X) / H_priv5(a), with H_priv5(a) = 0.114 and net and t5 from the reachability run on the same streams.
- **Gate (unchanged):** X\* = the best of dirA, dirH and dirAH by ρ. PASS (propose R1) if ρ(X\*) ≥ 0.15 **and** X\* − dir@sel ≤ −0.005 on split a with CI
  below 0. Otherwise NOT PASSED.
- **The original P1 endpoint is preserved separately.** It remains defined for dir as registered. Any R1 winner gets its own endpoint, stated
  in a dated addendum before any conf world is generated. Thresholds are unchanged.
- **A failure of R0, or a dirS ceiling, is not read as an information-theoretic limit.** It bounds only these architectures, inputs,
  objectives and this training budget.

## 4. Attribution (amendment 7)

For dir and each R0 arm at its selected checkpoint (split a, seed 0), three things:
- R(matched_u1), the **regulation of the existing dominant direction**;
- R(complement), **changes among the other directions**: discovery of new or corrected directions;
- the write cosine to the true-gradient write, i.e. direction quality.

Together with the supervision column, these say whether a gain comes from better direction discovery, better regulation of existing
directions, or privileged supervision. Supervision is read from dirA vs dir and dirAH vs dirH, the same architecture with and without it.

## 5. ICL Transformer audit (amendment 6; no training)

The fixes are in `p13_icl.py` (docstring), with tests in `test_p13_icl.py`:
- **Positional coverage.** Absolute positions reached 386 at evaluation but at most 376 in training. They are replaced by (recency, slot)
  embeddings. Recency is clipped at 71, the training maximum. Training now covers probe tasks 1–71, so every evaluation recency is trained;
  only the oldest task of the last probe is clipped.
- **10 versus 20 examples.** The plan's "0–20" was wrong. The streams hold 10 probe examples and every arm reports e(1-10). The protocol is
  n = 0–10, and icl_e is identical to probe_e.
- **Exposure.** MATCHED_STEPS = 2,000 steps of the writer's own training streams, i.e. the same 84,000 lifetimes. Longer runs are labelled
  "more data than the writer".
- **Supervision.** The same label sources. The Transformer's extra next-label losses on history positions are reported as a difference in
  training signal.

## 6. Compute (profiled: 3.9 CPU-s per training step idle, 4.7 under load)

4 × 2,000 × 4.7 ≈ 37.6k, plus evaluation (36 checkpoints × ≈ 65 s ≈ 2.3k), plus mechanism (3 dir seeds + 4 arms, ≈ 7 × 200 s ≈ 1.4k), plus tests
and profiles (≈ 0.1k). **Total ≈ 41.5k CPU-s (11.5 CPU-h) of the 57.6k cap.**
