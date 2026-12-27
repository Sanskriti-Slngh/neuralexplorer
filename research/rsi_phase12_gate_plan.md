# Phase 12 LW follow-up E: Gate 0 (conditional suppression) and α headroom (plan, frozen before computing)

Date: 2026-12-27. **EXPLORATORY, evaluation only**, approved by the user ("Both checks"). No training, no architecture change.
Budget: the remaining 1.22 CPU-h of the Phase 12 LW extra budget (4.78 of 6 used). The registered verdict and every earlier result
are unchanged. Code: `experiments/rsi/p12_gate.py`, `experiments/rsi/p12_gate_analyse.py` -> `results/rsi/p12/lw/gate/`.
Profiling: about 1 CPU-s per configuration per stratum (batch tiling gives no saving), which sets the grid sizes below.

## Gate 0: a conditional conventional suppression rule (three parameters)

`CondSupp(a, b, c)`, in the same harness and with the same inputs as the learned writer and SuppWriter:
- u = dominant eigenvector of Macc; r21 = lambda_2 / lambda_1 of Macc; rho1n = u^T Gnet_hat u (trace-normalised network write).
- z = a + b * x1 + c * x2, with x1 = standardised log(r21 + 1e-6) and x2 = standardised logit(rho1n). The standardisation (mean,
  sd over valid writes) comes from the network's own trajectory on the tuning streams of split a, per seed.
- lambda = -0.5 + 1.5 * sigmoid(z), in [-0.5, 1]. lambda < 0 sharpens toward u; lambda > 0 suppresses u. Gw = unitF(A Gnet A^T),
  A = I - lambda u u^T. Gw = Gnet when lambda_1(Macc) <= 1e-9.
- It can express what follow-up D found the writer doing: sharpen when the geometry looks rank-1 and the write agrees with u;
  suppress when it looks rank-2 or the write disagrees.

**Tuning on split a only, per seed.**
- Streams: schedules 0-4 of every stratum (half of split a; whole schedules, 20 streams per stratum).
- Score: R* e(1-10), mean over 7 environments x 4 classes (the writer-selection score).
- Stage 1 grid (36 configurations): a in {-1.5, -0.7, 0, 0.7}, b in {-1.5, 0, 1.5}, c in {-1.5, 0, 1.5}.
  - The b = c = 0 row is a fixed lambda: -0.23 / -0.00 / +0.25 / +0.50.
- Stage 2: the best Stage-1 point plus/minus 0.75 in a, b and c, one coordinate at a time (6 configurations); the overall best wins.
- Ties within 1e-5 go to the simpler configuration (more zeros, then smaller |a|).

**Evaluation:** the selected rule per seed on b and c1, GP R* and Q7's own learner (fresh states), e(1-10) and e(1-3). It is
compared with net, dir and supp@tuned from follow-up D on the same streams (curves taken from `supp/{split}/mech_s{seed}.pt`;
a recompute check on one stratum must agree within 1e-5).

**Reading (frozen in research/rsi_phase13_scale_draft.md):**
- share = (net - cond) / (net - dir) on c1, both learners, all three seeds, e(1-10).
- **RULE CAPTURES** if share >= 0.8 for every seed and learner: the writer's contribution is a rule a human can write down, and
  the next step studies the principle.
- **WRITER BEYOND** if share < 0.5 for every seed and learner: scale-up is justified.
- **BETWEEN** otherwise: scale-up with cond-supp as the main conventional comparator.
- Also reported: dir - cond with CIs, by rank; the selected lambda's behaviour (mean lambda by rank x misleadingness, as in
  follow-up D's post hoc table).

## α headroom: could in-lifetime adaptation of the writer's strength matter?

`AlphaWriter(alpha)`: the selected direction writer with its residual scaled, g' = g_hat + alpha * sum_b c_b V_b and
Gw = unitF(g'^T g'). alpha = 1 is the trained writer; alpha = 0 is the network's own normalised-gradient write (PSD for every
alpha). alpha in {0, 0.5, 1, 1.5, 2}. alpha = 1 is taken from follow-up D, with a recompute check on one stratum (within 1e-5).
Splits: b (selection of the global alpha) and c1 (headroom). GP R* primary, own secondary, e(1-10).

Headroom on c1 per seed, each measured against the global alpha* selected on b:
- **H_lag (primary, causal):** at each probe, use the alpha that had the lowest error at the previous probe of the same stream if
  that probe lies in the same world segment (k >= 4 tasks since the latest change); otherwise alpha*. Gain = e(alpha*) - e(lag).
  This is what a rule could exploit with one probe of feedback per world. Limitation: the curves come from constant-alpha
  lifetimes, so a truly adaptive alpha would also change the later trajectory.
- In-sample oracle bounds (optimistic; reported, not decisive): best alpha per stratum (environment x class), per stream
  (constant within a lifetime), and per probe.
- Also: e(alpha = 1) - e(alpha*), and the error at every alpha by rank.

**Reading:**
- **HEADROOM** if the H_lag gain is >= 0.003 with the CI excluding 0 on all three seeds (GP).
- **NO HEADROOM** if the H_lag gain is < 0.003 (point) on all three seeds. In that case in-lifetime alpha adaptation cannot matter
  here (as with Phase 11's rate); the next step would be scale and the Transformer comparison, or the principle (Gate 0).
- **MIXED** otherwise.

## Statistics

Cluster bootstrap over schedules within strata (2000 resamples, A.boot_ratio). "Consistent" = CI excludes 0 in the same
direction on all three seeds.
