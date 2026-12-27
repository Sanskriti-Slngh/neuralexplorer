# Phase 12 LW follow-up D: is the learned "discovery bias" a mechanism or simple suppression? (plan, frozen before computing)

Date: 2026-12-27. **EXPLORATORY, evaluation only.** No training, no architecture change. Budget: the remaining ~2.5 CPU-hours
(Phase 12 LW extra budget: 3.42 of 6 CPU-h used). The registered LW verdict (primary NOT MET) and every earlier result are unchanged.
Frozen checkpoints (frozen.json; SHA-256 verified on every writer load on c1). Code: `experiments/rsi/p12_supp.py` (compute),
`experiments/rsi/p12_supp_analyse.py` (report -> `results/rsi/p12/lw/supp/report_supp.txt`, `summary_supp.json`).

## Motivation

B3 found that the writer moves weight off the already-dominant direction u1 (rho1 0.653 -> 0.585) and onto the undiscovered true
direction v2 (rho2 0.231 -> 0.276). The user notes that proportional redistribution of the removed weight over the remaining
directions predicts rho2 = 0.231 x 0.415 / 0.347 = 27.8%, against 27.6% observed. If so, the "discovery bias" may be generic
suppression of the dominant direction rather than selective discovery. This study tests that directly, with a conventional
suppression writer.

## 1. Dominant-direction suppression baseline (conventional writer, same harness and inputs as the learned writer)

`SuppWriter(lam)`: in the LW harness (network frozen, the network's rate eta, metric Qof, predictor and gradient estimate Gnet
unchanged). The writer has the same inputs as the learned writer; only the write changes:
- u = dominant eigenvector of the accumulated geometry before the write (Mcur = Macc); A = I - lam u u^T;
- Gw = unitF(A Gnet A^T). If lambda_max(Mcur) <= 1e-9 (empty geometry) or ||A Gnet A^T||_F <= 1e-12, Gw = Gnet.
- Exact property: logit(rho1_w) = logit(rho1_n) + 2 log(1 - lam) for every write (a constant log-odds shift), and the weight
  distribution inside u^perp is unchanged (pure suppression; zero selectivity by construction).
- lam grid {0, 0.1, ..., 1.0}. lam = 0 must reproduce the stored network geometries (check < 1e-4).
- **supp@tuned**: lam selected per seed on the development split a only, by the score used to select the writer checkpoints
  (R*, e(1-10), mean over 7 environments x 4 classes, all probes; ties -> smaller lam).
- **supp@matched** (secondary): lam_m = 1 - exp(-sigma_med / 2), with sigma_med the median per-write log-odds suppression of the
  selected direction writer on split a (all valid writes). This is suppression of the same typical amount as the writer.
- Comparison arms on b and c1: net, dir@sel, rw@sel, supp@tuned, supp@matched, all through identical downstream evaluation:
  GP R* and Q7's own learner with identical fresh prediction states (as in the follow-up, item 1), e(1-10) and e(1-3).
  No conventional baseline is substituted by the network on the grounds of earlier equivalence.

## 2. Selective discovery versus generic suppression (rank-2 worlds, every write)

Per write (task t, arm a; u1 = top eigenvector of the arm's own Mcur; Ut = the task's true basis; v2 = the true direction
orthogonal to u1, as in B3; P_N = I - Ut Ut^T, the 2-dim irrelevant subspace; hat = trace-normalised):
- rho1 = u1^T Ghat u1, rho2 = v2^T Ghat v2, irr = tr(P_N Ghat) / 2 (mean weight per irrelevant direction);
- share2 = rho2 / (1 - rho1) (v2's share of the weight remaining after excluding u1). Proportional prediction:
  rho2_pred = rho2_n (1 - rho1_w) / (1 - rho1_n).
- selectivity log kappa = log(rho2 / irr). **Delta log kappa = log kappa(writer) - log kappa(network estimate on the same write)**.
  Pure suppression gives exactly 0 when u1 lies in the true subspace (A acts as the identity on v2 and N); > 0 = selective discovery.
- Reported per write (mean of per-write values, cluster bootstrap) and as the aggregate ratio of means (reproducing 27.78 / 27.64).
- Fraction of writes with Delta log kappa > 0.
- **Reading (dir):** SELECTIVE if Delta log kappa > 0 AND share2(w) - share2(n) > 0, CI excluding 0 on all three seeds, on c1 and
  on b; ANTI-SELECTIVE if both < 0 likewise; otherwise GENERIC (no consistent selectivity beyond suppression).

## 3. Mechanism validation

(a) Misleading dominant direction. Per write, misleadingness m = 1 - ||Ut^T u1||^2 (u1's off-subspace mass; all ranks).
Suppression sigma = logit(rho1_n) - logit(rho1_w). Bins m < 0.1 / 0.1-0.5 / >= 0.5; contrast sigma(m >= 0.5) - sigma(m < 0.1).
Also writes right after a change (k = 0: u1 learned in the previous world) vs k >= 1. **Reading:** suppresses more when misleading
if the contrast > 0 with CI excluding 0 on all three seeds (c1 and b). supp@tuned has a constant sigma by construction.

(b) Evidence that another direction is relevant. Within writes where u1 is correct (m < 0.1), rank-2 worlds: e_true = 1 - u1^T
Gt5hat u1 (true-gradient mass off u1 at the 5 observed inputs; privileged) and e_net = 1 - rho1_n (the network's estimate; what the
writer can see). Tertiles of each, cut points from the pooled valid writes of the dir arm per split and seed (recorded); contrast
sigma(top tertile) - sigma(bottom tertile). Same reading rule as (a). Also in rank-1 worlds with m < 0.1 (no other relevant
direction): sigma there is pure cost.

(c) Harmful versus beneficial corrections.
- Downstream, per probe geometry: Delta = e_arm - e_net (e(1-10); GP and own). Beneficial if Delta < -0.005, harmful if
  Delta > +0.005 (half the registered effect size); also sign counts with |Delta| > 1e-4. Report the fractions, mean gain of the
  beneficial and mean loss of the harmful ones, for dir, rw, supp@tuned, supp@matched.
- Per write: distance to the task's normalised true projector, d = ||unitF(G) - unitF(Ut Ut^T)||_F; beneficial if
  d_w < d_n - 1e-3, harmful if d_w > d_n + 1e-3; by rank.

(d) Rank-2 diagnostics excluding numerically divergent streams. The B3 classes (recovered / insufficient evidence / estimation
failure / retention failure, tau = 0.05, as in B3) are recomputed with full-batch trajectories (the batch composition of the
registered evaluation). A stream is divergent if any of its probe geometries deviates by > 1e-4 (i) between the full-batch
trajectory and the stored registered geometry (net, dir, rw), or (ii) between the rank-2-subset trajectory used by B3 and the
full-batch trajectory (net, dir). B3 is reported: as published, full-batch all streams, full-batch excluding divergent streams.

(e) Why identity and random full-rank geometries beat the learned model on "second-direction presence". present2 = (s2 >= tau)
uses only the eigenvalues inside the true subspace, so an isotropic geometry (I: s2 = 1) passes trivially. For net, dir, rw,
supp, I, rand4 (full rank), rand2 (rank 2), on rank-2 probes: on-subspace mass, s2, present2, **selective presence** = present2
AND c_min(U^T Xhat U) > lambda_max(P_N Xhat P_N) (the weaker true direction outweighs every irrelevant direction), and the GP
error. I, rand4 and rand2 are generated as in the follow-up decomposition (L.rand_psd, same generator seeds).

## 4. Conditional next direction (decision rule frozen here)

On c1 (primary) and b, both learners, e(1-10), all three seeds, supp@tuned:
- **OUTPERFORMS**: dir - supp@tuned < 0 with the CI excluding 0 on all three seeds for both learners on c1 AND on b.
- **REPRODUCES**: share captured = (net - supp) / (net - dir) >= 0.8 (point estimate) on all three seeds for both learners on c1,
  and not OUTPERFORMS.
- **PARTIAL** otherwise (report the share captured).
If REPRODUCES: write up the mathematical principle (dominant-direction suppression / spectral flattening of the write) and its
relationship to existing feature-learning methods (RFM power, whitening, orthogonal/novelty-seeking updates). If OUTPERFORMS:
draft (do not run) a D = 16 / D = 32 experiment with direct comparisons against online RFM, R-evid and an in-context Transformer,
including environments where previously useful directions become misleading. If PARTIAL: both, with the share as the headline.
Stop before any training.

## Statistics

Cluster bootstrap over schedules within strata (2000 resamples, A.boot_ratio), as in the follow-up. "Consistent" = CI excludes 0
in the same direction on all three seeds. Writes: valid = lambda_max(Mcur) > 1e-9 (and k >= 1 for the B3-comparable quantities).
