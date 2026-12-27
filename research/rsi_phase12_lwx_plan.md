# Phase 12 learned writer: exploratory follow-up analyses (plan, 2026-12-27)

**Status:** EXPLORATORY. Evaluation only, approved 2026-12-27 within at most the remaining 6 CPU-h. There is no training and no
architecture change. The registered verdict (research/rsi_phase12_lw_findings.md: primary on c1 NOT MET) is preserved and is not
re-tested here. Nothing below is a pre-registered hypothesis. These definitions are fixed before any of these analyses is
computed, so that the follow-up cannot be tuned to its own results.

**Data reused:**
- the stored probe geometries M (each arm's Macc at the 18 probes) of the frozen arms on splits b and c1 (results/rsi/p12/lw/{b,c1}/s*/);
- the frozen checkpoints (hash-verified on c1, as before);
- the regenerated (deterministic) evaluation streams.

Arms are the original network (net), the trained direction writer (dir@sel) and the reweight-only control (rw@sel), at the steps in
frozen.json. Code: experiments/rsi/p12_lwx.py (compute) and p12_lwx_analyse.py (report). Output: results/rsi/p12/lw/x/.

## 1. Q7's own neural predictions (priority)

**Learner:** the frozen Q7-drift network itself (`p4_eval.learn`), not the downstream GP. At each probe the network sees the
probe's 10 examples one at a time and predicts the 16 queries after 0..10 examples. Its error is normalised by D, as in Phase 9 X.

**Identical fresh prediction state:** the network's initial state (bank reset to its initial values, as in the Phase 8 "entry"
state), with:
- the task count N set to the probe position;
- Macc set to the arm's stored geometry;
- Q = the network's own map Qof(Macc) (learned ε; no tuning).

The state is identical across arms except for the geometry. Probes are unannounced (mark 0, use 0), as in the network's
evaluation streams.
- Check made before this plan: this state gives the same errors as the Phase 8 entry state built from the network's own lifetime
  state, and is within about 0.015 of the full lifetime state.

**Reported:**
- e(1–10) and e(1–3) for net, dir and rw;
- contrasts dir − net, rw − net and dir − rw (same cluster bootstrap as the registered analysis, 95% CIs);
- per environment;
- references: the identity geometry (Macc = 0, Q = I) and the true-subspace geometry P = U Uᵀ (unit Frobenius norm, Q = Qof(P)),
  to show the own learner's headroom.

**Secondary: own lifetime state.** Each arm's own full state at the probe (its bank differs between arms, so this is not an
identical-state comparison). Each arm's trajectory is re-run, and its Macc is checked against the stored M.

## 2. Corrected decomposition on the writer geometries; the second direction (priority)

**Decomposition:** the §6 decomposition, with identical code, cells, τ = 0.05 and fixed readouts R* and d1:1, applied to dir@sel
and rw@sel as well as net. Identity and random references are included. It runs on b and c1, with k_eff ≥ 1 and rank-1 and
rank-2 worlds reported separately. The Shapley shares, the share of the identity → P gap closed and the off-subspace mass are
reported.

**Second direction (rank-2 worlds, k_eff ≥ 1).** With X̂ = X / tr X and U the true 4 × 2 basis at the probe:
- **on-subspace mass:** tr(U Uᵀ X̂);
- **second-direction strength:** c₂ / c₁, where c₁ ≥ c₂ are the eigenvalues of Uᵀ X̂ U;
- **second direction present:** c₂ / c₁ ≥ τ (0.05), the same criterion by which the M cell counts a direction as missing;
- **subspace alignment:** ‖Uᵀ V₂‖²_F / 2, where V₂ holds the top-2 eigenvectors of X. Its expectation for a random 2-D subspace of
  4-D is 0.5.

For each metric, dir − net and rw − net are reported per seed with 95% cluster-bootstrap CIs. Rank-1 worlds get the top-1
alignment for reference.

## 3. Per function class, and genuinely unfamiliar classes

**Held-out classes:** quad, bump, abs and sine-two are reported separately (GP R* from the stored outputs, and Q7's own learner
from item 1). These classes were held out from the writer's gradient training and from the network's training, but they were
used for checkpoint selection on development worlds.

**Unfamiliar classes:** prod, cubic, saw and gpsample (Phase 10 definitions, p10_worlds). They were never used in any training,
selection or tuning of Q7-drift or of the writers.
- Probes of these classes are drawn in the same worlds as the existing streams, at the same probe positions, with the same true
  subspace and rank. Each uses 10 examples and 16 queries, from a new seed namespace "p12-lwx-new". So each stream's stored
  geometry applies unchanged.
- Reported for each class: dir − net and rw − net for the GP R* learner and for Q7's own learner (fresh state).

## 4. Sample efficiency

**Error curves:** e(n), n = 0..10, pooled over all probes with equal weight per (environment, class) stratum, for each arm and
learner: GP R* and Q7's own learner (fresh state), on held-out and unfamiliar classes.

**Equivalent examples:** for n = 1..10, n_net(n) is the number of examples the network geometry needs to reach the error the writer
geometry reaches after n examples. It is computed by linear interpolation on the network's curve, from the curve's maximum
onwards, because Q7's own curve first rises. If the target is not reached within 10 examples, it is reported as "> 10".

The same is reported for rw. CIs come from the cluster bootstrap over schedules within strata (1,000 resamples).

## 5. Shuffled-world geometry control

**Shuffle:** within each (environment, class) stratum and rank group, every stream's geometry is replaced by the geometry of the
next stream in the same group (a cyclic shift). That stream comes from a different world but has the same rank and the same
lifetime position, so the amount of experience is matched and its relevance is removed.

**Applied to:** net, dir and rw, with both learners (GP R* and Q7's own, fresh state).

**Reported:**
- dir_shuf − net_shuf: does the writer still gain when the geometry carries irrelevant experience?
- dir − dir_shuf and net − net_shuf: the value of relevant experience.

## Compute

The estimate is about 1.5 CPU-h, as one job per (split, seed) plus one decomposition job per split, at most 3 concurrently. The
work stops before 6 CPU-h. It stops after reporting, before any further training or redesign.
