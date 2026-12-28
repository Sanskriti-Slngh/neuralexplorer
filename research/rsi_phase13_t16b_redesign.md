# Phase 13 T16b redesign (proposal; not run; needs approval)

Written 2026-12-28 after T16a, the headroom check and the reachability check. It does not change P1/P2 thresholds or any registered
result. Evidence it rests on:

- T16a: dir − net = −0.008 to −0.009 at D = 16 (split b), CIs below 0; HF ≈ 0.026.
- Headroom: H_priv5 = 0.108 (b) / 0.114 (a): perfect gradients at the 5 stored inputs. The writer captures 8% (17% at D = 4). The
  opportunity grows with D; the writer does not.
- Reachability: no causal conventional estimator reaches it (GP gradients are worse than the network). It is data-limited (40 examples
  per task → 43%). The writer improves directions a little (cosine to the truth 0.48 vs 0.42).

**The question for T16b is therefore:** can a learned update extract substantially more direction information from the same 5 examples plus
the lifetime's history? Or is about 8% the ceiling for this family of learned AGOP corrections? Three competing explanations for the low
capture are testable cheaply:

| hypothesis | prediction | arm |
|---|---|---|
| **H-obj**: the downstream future-task error is too weak or noisy a training signal | an auxiliary direction loss raises capture | dirA |
| **H-cap**: capacity / inputs (64 hidden units; no explicit subspace inputs) limit the writer | a wider writer with the current geometry's top eigenvectors as extra inputs raises capture | dirH |
| **H-info**: the 5 examples plus history do not contain the information | neither helps, and even direct supervision (dirS) stays near the current cosine | dirS (ceiling diagnostic) |

## Stage R0: pilot (seed 0 only, split a)

Arms (same 2,000 steps, same training streams, same evaluation pipeline as T16a; checkpoints every 250):

- **dirA**: DirWriter + β · (1 − cos(Gw, T5)), β = 1 fixed (not tuned). T5 = AGOP of the true gradients at the task's 5 stored inputs.
  **This uses privileged supervision during meta-training only** (simulated worlds). At evaluation the writer sees the same causal inputs as
  dir. The claim would become "meta-trained with direction supervision". That is stated wherever it is reported.
- **dirH**: hid 256, plus u1, u2 of the current geometry as two more input vectors (Gram features stay rotation-invariant), downstream loss
  only.
- **dirAH**: both.
- **dirS**: the auxiliary loss only (no downstream loss): the architecture's direction-estimation ceiling. Diagnostic only, never a P1 arm.

**Frozen gate (to R1):** let X* be the best of dirA, dirH and dirAH at its own selected checkpoint on split a. Proceed to R1 only if
ρ(X\*) ≥ 0.15 (about twice dir's 0.08) **and** X\* − dir@sel ≤ −0.005 on split a with CI below 0. Otherwise conclude that learned per-task
direction correction of the AGOP write is limited to about 8% of H_priv5 at D = 16 with these inputs (dirS says whether by information or by
training). The remaining decisive test is then the ICL Transformer comparison (S4), proposed separately.

**Compute (measured D = 16 step 4.7 CPU-s; auxiliary true gradients +15% est.; hid 256 +10% est.):** 4 arms × 2,000 steps ≈ 40–48k CPU-s, plus
split-a evaluation (9 checkpoints × 4 arms ≈ 2.6k), plus implementation smoke tests (≈ 0.3k). **≈ 12–14 CPU-h, enforced cap 16 CPU-h**, laptop,
4 parallel jobs (≈ 3.5 h wall).

**Implementation needed (before R0, included in the cap):** true gradients at the 5 stored inputs in the training streams (`p12_s0.true_grad`),
an auxiliary-loss hook in `p12_lw.train` (the writes are already recorded), `DirWriterH`, registration in `L.WRITERS`, and property tests
(the auxiliary target is aligned with the flushed task; dirA at β = 0 equals dir bit-for-bit for the same seed).

## Stage R1 (only if the gate passes; separate approval)

The winning arm and dir at 3 seeds. fwp and dir−g (P2), lam (S6). The ICL Transformer (S4; TITAN RTX ≈ 1 GPU-h). Online RFM, AGOP½,
FACT-RFM and CMA-ES conditional suppression (C\*). Worlds: E-main, E-unfamiliar, E-mislead, E-rank (r = 4), then conf worlds.

Before any conf world is generated, P1 is restated for the winning arm in a dated addendum, with the threshold unchanged (−0.010 vs C\*). Estimate
≈ 40 CPU-h + 1 GPU-h.

## What is not proposed

More examples per task (it changes the problem), further strength-along-u1 variants (settled), α adaptation (settled), writer
extension beyond 2,000 steps (user decision: no).
