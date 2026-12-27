# Phase 12 learned writer: Stages A–C (plan, 2026-12-27, definitions frozen before computing)

**Status:** EXPLORATORY. Evaluation only, on the user's instruction of 2026-12-27, with no training and no architecture change. The
budget is at most 6 CPU-h in total, including the follow-up in research/rsi_phase12_lwx_plan.md (about 1.3 CPU-h). The registered
verdict (primary on c1 NOT MET) is unchanged.

**Thresholds:** none is changed or introduced to produce a positive result. "Consistent" always means the 95% paired CI excludes 0
in the same direction on all three seeds.

- Code: experiments/rsi/p12_lwx2.py (compute) and p12_lwx2_analyse.py (report).
- Output: results/rsi/p12/lw/x2/.
- Arms: as in the follow-up (net, dir@sel, rw@sel; frozen checkpoints, SHA-256 verified on every writer load in new worlds).
- Learners: `gp` = the registered GP R* learner; `own` = Q7's own neural learner in the identical fresh state (follow-up item 1).

## Stage A: what the writer learns (runs regardless of results)

### A1. Directions, eigenvalue shape and magnitude, with norms matched

At every probe, the eigendecompositions are M_net = U_n diag(λ_n) U_nᵀ and M_dir = U_d diag(λ_d) U_dᵀ, with eigenvalues ascending and
paired by rank. The spectrum is split into a shape s = λ / ‖λ‖ and a magnitude m = ‖λ‖ = ‖M‖_F. This gives 8 cells:

**cell(a, b, c) = U_a diag(s_b) U_aᵀ · m_c**, with a, b, c ∈ {n, d}.

- cell(n, n, n) = M_net and cell(d, d, d) = M_dir, exactly.
- Three-factor Shapley contributions to Δ = e(ddd) − e(nnn): directions, shape and magnitude. The weights are 1/3, 1/6, 1/6, 1/3,
  as in §6. Each contribution is a fixed linear combination of cell errors, so it gets the same paired cluster bootstrap.
- **Explicit norm matching:** e(d, d, n) − e(n, n, n) compares the writer geometry scaled to the network's Frobenius norm with the
  network. Q7's native map Qof depends on the norm; the GP R* readout normalises it away, so for the GP the magnitude factor is 0 by
  construction (a check).

**Subspace split (privileged; analysis only).** With ΔM = M_dir − M_net and P = U Uᵀ the true projector at the probe:
- rel = PSD-clamp(M_net + P ΔM P): only the writer's change inside the relevant subspace;
- irr = PSD-clamp(M_net + ΔM − P ΔM P): only its change outside or across it.

e(rel) − e(net) and e(irr) − e(net) are reported for both learners.

### A2. Matched versus shuffled histories: the interaction

The shuffled-history geometry is the follow-up item-5 geometry: another world's lifetime of the same rank and position, with the same
permutation for every arm.

**I = (dir − net) − (dir_shuf − net_shuf),** estimated directly as one four-term paired cluster-bootstrap contrast per seed, for
both learners, e(1–10) and e(1–3).

### A3. Relevant directions or generic regularisation

The reading is fixed now:
- **Relevant-direction recovery** if both hold:
  - the interaction I < 0 consistently (the gain needs the stream's own history);
  - rel captures at least 50% of Δ on every seed for that learner.
- **Generic regularisation** if dir_shuf − net_shuf < 0 consistently and I is not consistently < 0.
- **Mixed** otherwise. The on-subspace mass, alignment and second-direction metrics of follow-up item 2 are reported alongside.

### A4. Growth with experience

- **Stationary:** probes at lifetime positions j = 4, 8, 16, 32, 64 (all supported: probes occur every 4 tasks up to 72).
- **Six changing environments:** k_eff bins 3–5, 6–11, 12–23, 24–47, 48–72 (centred on 4, 8, 16, 32, 64 tasks in the current world).
- Reported: dir − net and rw − net for gp and own, with 95% CIs.

## Stage B: conditional investigations

The conditions are decided on c1 and b from follow-up item 1 (own) and the registered rank results. Each branch runs only if its
condition holds.

- **B1 (own improves):** own e(1–10) dir − net consistently < 0 on c1 and on b.
- **B2 (GP improves, own does not):** gp consistent and own not consistent on c1.
- **B3 (rank 2 weaker):** on c1 the rank-2 gain is less than half the rank-1 gain on every seed, for gp or own.

### B1 (if the condition holds)

1. **Independent worlds:** a new tag "p12-lwx-ind", never generated before, with the same design (7 environments × 4 held-out
   classes × 40 streams, 18 probes) and fresh trajectories from the frozen checkpoints.
   - Arms: net, dir@sel, rw@sel, and the strongest conventional rules from Phase 12 Stage 0-E under identical downstream evaluation:
     wpow:2 (the best causal rule) and wqp:0.5. Stage 0-E found no conventional rule better than the network. Phase 10–11 adaptive
     recursive AGOP (online RFM, R-evid) matched the network, so the network itself is the strongest Phase 10–11 conventional
     reference.
   - The unfamiliar classes are also probed.
2. **Unseen settings** (same new worlds; generators patched through p10_worlds.setting):
   - noise 0.03 and 0.3 (training 0.1);
   - examples per history task 3 and 10 (training 5).
   - Arms: net, dir, rw and wpow:2.
   - Longer histories are not supported by the evaluation design (probes stop at task 72). Shorter ones are covered by A4.
3. **Equivalent examples saved** (follow-up item-4 definition) at n = 5 and 10, per setting, rank and class. Difficulty is ordered
   by the network's own error level in that group (rank, class, noise or examples per task). The equivalent examples are reported
   against it descriptively, with no fitted trend claimed.

### B2 (if the condition holds)

The same geometries go through the native learner, the GP, linear ridge regression on Q-transformed inputs, and kernel ridge (RBF on
Q-transformed inputs). These differ from the GP only in using a fixed length-scale median heuristic and no evidence weighting.
Diagnostic: the native learner's starting error (n = 0) and its error slope.

### B3 (if the condition holds): rank-2 worlds of c1, all three seeds, arms net and dir

For every history task t (5 stored inputs) in the current world, the trajectory records:
- the writer's write G_w, the network's estimate G_net (computed in the same state), and the rate η;
- the true-gradient writes at the same 5 inputs, G_true5, and at all 40 observed inputs, G_true40 (privileged, `S.streamsx`).

Second-direction strength s2(G) = c₂ / c₁ of Uᵀ Ĝ U, as in follow-up item 2. At each probe (rank 2, k_eff ≥ 1, sums over the current
world's tasks so far):
- **evidence** E5 = s2(Σ G_true5) and E40 = s2(Σ G_true40);
- **estimate** W = s2(Σ G_arm);
- **retained** R = s2(M at the probe).

Each probe falls into one class, using the follow-up's τ = 0.05:
- insufficient evidence (E5 < τ);
- estimation failure (E5 ≥ τ, W < τ);
- retention failure (W ≥ τ, R < τ);
- recovered (R ≥ τ).

The fractions are reported per arm, with E40 showing whether more examples would supply the evidence.

**Reinforcement.** For each task, u₁ is the top eigenvector of the current geometry before the write, and v₂ is the unit component of
the true subspace orthogonal to P u₁. Then ρ₁(G) = u₁ᵀ Ĝ u₁ and ρ₂(G) = v₂ᵀ Ĝ v₂.
- dir arm: ρ₁(G_w) − ρ₁(G_net) and ρ₂(G_w) − ρ₂(G_net), paired within the same state, with 95% CIs.
- The writer "reinforces at the expense of discovery" if ρ₁ rises and ρ₂ falls consistently.

## Stage C: research assessment (regardless of results)

- A focused literature review: learned geometry updates, recursive feature machines and AGOP, learned metric estimation, nonlinear
  multi-task representation learning, and learned online optimisers.
- The strongest existing methods, what this architecture adds, and whether the results support a competitive ICML direction.
- A consolidated assessment of Phases 7–12 that distinguishes learning representations, learning update rules and improving update
  rules during deployment, and the strongest next experiment.

## Compute and order

1. Stage A: about 0.5 CPU-h.
2. B3: about 0.4.
3. B1 independent worlds: about 0.8.
4. B1 settings: about 1.5.
5. B2 only if triggered.

Settings come last and are dropped if the budget runs short. The work stops at 6 CPU-h in total and after Stage C.
