# Phase 12 learned geometry writer: findings (2026-12-27)

Pre-registration: research/rsi_phase12_lw_plan.md (committed 9a0e0d6 before training; review addendum 18fb808 before any b or c1
result). Log: research/rsi_phase12_lw_log.md. Full numbers: results/rsi/p12/lw/report.txt, decisions.json. Checkpoints and design
frozen in results/rsi/p12/lw/frozen.json (2bf19c8) before the confirmation worlds p12-conf-s1 (c1) were generated. Earlier verdicts
are unchanged. No RSI claim is made.

## Verdict

**Primary on c1: NOT MET.** Δ = e(dir@sel) − e(net), R* readout, e(1–10), 95% paired cluster-bootstrap CI:

| seed | Δ | 95% CI | threshold −0.010 met? |
|---|---|---|---|
| 0 | −0.0083 | [−0.0097, −0.0071] | no |
| 1 | −0.0083 | [−0.0095, −0.0071] | no |
| 2 | −0.0068 | [−0.0080, −0.0057] | no |

Under the pre-registered interpretation (§4.4) this is the middle case: **a learnable write improvement exists (the CI is below
zero on all three seeds), but it is below the pre-registered size of 0.010.** It is about 16–19% of the 0.044 privileged headroom
from Stage 0-E. Split b (estimation) agrees: −0.0070 / −0.0080 / −0.0076. Split a (selection, optimistic): −0.0082 / −0.0085 / −0.0079.

What was trained: a residual direction writer (8,519 parameters) placed between the frozen Q7-drift network's gradient estimate and
its geometry accumulator. It was trained only on the downstream GP's future-task error, with fresh training worlds every step and no
true gradients, hidden subspaces or environment identities. The predictor, rate network and recursion strength stayed frozen
(`network_unchanged = True` on all six trainings). Evaluation is on the held-out function classes (held out from gradient training;
checkpoint selection used them on development worlds) in worlds generated after freezing.

## Secondaries (c1, Bonferroni over 4, adjusted 98.75% CIs)

| contrast | seed 0 | seed 1 | seed 2 |
|---|---|---|---|
| S1 dir@sel − rw@sel | −0.0075 [−0.0091, −0.0060] | −0.0079 [−0.0094, −0.0064] | −0.0063 [−0.0078, −0.0048] |
| S2 dir@sel − dir@0 (untrained) | −0.0083 [−0.0099, −0.0067] | −0.0082 [−0.0098, −0.0066] | −0.0070 [−0.0085, −0.0055] |
| S3 rw@sel − net | −0.0008 [−0.0013, −0.0003] | −0.0004 [−0.0011, +0.0002] | −0.0005 [−0.0010, −0.0001] |
| S4 dir@sel − net, native readout | −0.0072 [−0.0088, −0.0058] | −0.0075 [−0.0088, −0.0060] | −0.0059 [−0.0073, −0.0045] |

- **S1** favours the direction writer on all three seeds. The pre-registered prediction ("on at most one seed") was wrong. S1
  compares writers that differ in capacity (8,519 vs 4,929 parameters) and input information as well as in whether they can change
  directions (plan, review item 5). The directional ablation below separates these within one trained architecture.
- **S2:** the gain comes from training. The untrained writer equals the network (|Δ| ≤ 0.0001).
- **S3:** reweighting the network's own eigen-directions gains at most 0.0008.
- **S4:** the gain persists with the network's native readout (about 0.001 smaller).
- **Isolation:** replaying the network's own η schedule (dir-ns) gives the same Δ to 4 decimals. The gain does not act through the
  rate network. The frozen rate network's η barely depends on the geometry: per-stream probe errors differ by about 2–9e-4, and the
  means agree.

## Where the gain is (c1, descriptive, 95% CIs)

- **Per environment:** dir@sel < net with the CI below 0 in all 7 environments on all 3 seeds. Stationary is largest (−0.0092 to
  −0.0109); the others run −0.005 to −0.010.
- **Rank:** rank-1 worlds −0.0124 / −0.0119 / −0.0103 (beyond 0.010 there); rank-2 worlds −0.0043 / −0.0049 / −0.0034.
- **Early adaptation (six changing environments, by k_eff):**

  | k_eff | seed 0 | seed 1 | seed 2 |
  |---|---|---|---|
  | 0 | −0.0041 [−0.0229, +0.0077] | −0.0118 [−0.0370, +0.0020] | −0.0054 [−0.0186, +0.0043] |
  | 1–2 | +0.0018 [−0.0053, +0.0113] | −0.0020 [−0.0078, +0.0043] | −0.0010 [−0.0070, +0.0066] |
  | 3–7 | −0.0075 [−0.0111, −0.0040] | −0.0063 [−0.0097, −0.0029] | −0.0029 [−0.0085, +0.0042] |
  | ≥ 8 | −0.0096 [−0.0114, −0.0080] | −0.0091 [−0.0107, −0.0076] | −0.0074 [−0.0089, −0.0061] |

  There is no reliable gain in the first two tasks of a new world. The gain builds with tasks written in the current world. The
  writer improves accumulation within a world; it does not make first contact faster. In stationary, early probes (p ≤ 12) gain
  −0.009 to −0.013 and later probes −0.009 to −0.011.
- **Interpretation for the goal:** the improvement is in the within-lifetime learning rule (better geometry from the same 5 examples
  per task, compounding over tasks), measured on unseen problem classes and unseen worlds, with no gradient updates during the
  lifetime. It was obtained by external meta-training of the writer, and it is below the pre-registered size. The standing goal is
  not met.

## Section 5: the wqp:0.5 tradeoff

| | b | c1 |
|---|---|---|
| H5a (stationary, wqp:0.5 better) | holds: −0.0034 / −0.0038 / −0.0034 | holds: −0.0041 / −0.0047 / −0.0029 |
| H5b (worse at k_eff ≤ 2, gap shrinking by k ≥ 8) | does not hold (k ≤ 2 CI includes 0: the k = 0 bin is wide) | holds: +0.0102 / +0.0105 / +0.0070; (k≥8)−(k≤2) −0.0080 / −0.0090 / −0.0043 |

The plan reads the tradeoff as "denoising versus inertia after a change" only if both hypotheses hold on both splits, so that reading
is **supported on c1 but not established**. On b, wqp:0.5 is clearly worse at k_eff 1–2 and 3–7 (+0.010 to +0.011); only the k = 0
bin is too noisy. The trained writer does not share the early cost: dir@sel − net is near 0 at k_eff ≤ 2 and negative after.

## Section 6: corrected reading of the Stage 0-E decomposition

The decomposition was run on b and replicated on c0 (k_eff ≥ 1, τ = 0.05, fixed readouts R* and d1:1, rank-1 and rank-2 separate).
The figures below are from b with R*, all seven environments; c0 agrees to within about 0.01 of share.

| geometry | rank-1: O share | rank-1: off-subspace mass (isotropic 0.75) | rank-2: O share | rank-2: off-subspace mass (isotropic 0.50) |
|---|---|---|---|---|
| network (3 seeds) | 116–118% (W −16 to −18%) | 0.235–0.238 | 80–82% (M 19–21%) | 0.164–0.166 |
| identity | 100% | 0.750 | 100% | 0.500 |
| random full-rank | 104% | 0.749 | 94% | 0.499 |
| random rank-2 | 100% | 0.751 | 73% | 0.505 |

- **The Stage 0-E 90% figure is not evidence of a specific network defect.** O (injecting the true subspace) gives about 100% for
  the identity by construction (O(I) = P) and 73–104% for random geometries. The network's O share does differ from the controls
  by more than 10 points in every rank × environment group, so the pre-registered "indistinguishable" reading does not apply. But
  the difference has a different cause in each rank:
  - in rank 1 the network's share exceeds 100% because equalising retained eigenvalues (W) then hurts;
  - in rank 2 the share falls to 64–84% because missing current directions (M) account for 19–30% of the gap. This compares with
    4–8% for random full rank. The network often holds only one of the two true directions.
- **Informative numbers:**
  - the network closes 63% (rank 1) and 33% (rank 2) of the identity → P gap with R*, all seven environments. With d1:1 it closes
    75% and 56%;
  - its off-subspace mass is about a third of the isotropic value in both ranks.
  - Corrected statement: the network's geometry is far better than no geometry. Its remaining error is wrong-direction mass in
    rank-1 worlds and wrong-direction mass plus a missing second direction in rank-2 worlds. This fits the writer helping more in
    rank-1 than in rank-2 worlds.
- **Prediction check:** "identity and random have O shares ≥ 90%" holds for the identity and random full rank. It fails for random
  rank 2 in rank-2 worlds (69–81%). "Network off-subspace mass between isotropic and 0" holds.

## Additional analyses (review 2026-12-26; separate from the registered verdict)

- **Directional ablation (split b, evaluation only).** The trained dir writer with off-diagonal components removed in the original
  write's eigenbasis at every task, renormalised:
  - dirdiag − net: −0.0007 / −0.0012 / −0.0009;
  - dir − dirdiag: −0.0064 / −0.0067 / −0.0066 (all CIs below 0).
  - About 84–91% of the writer's gain on b (dir − net −0.0070 / −0.0080 / −0.0076) needs the direction changes. The ablated writer was trained with its off-diagonal
    components present, so dirdiag is not an optimally trained reweighter. The trained reweighter (rw, S3) also gains only
    ≤ 0.0008.
- **e(1–3), error after the first three examples** (c1): dir@sel − net −0.0053 / −0.0054 / −0.0041 (CIs below 0), negative in every
  environment. The gain at the registered e(1–10) is larger: the geometry helps more as the probe learner sees more examples.
- **Recovery by tasks since the latest change** (c1, five environments with changes; new versus returning worlds):
  - **new worlds:**
    - since = 0 and 1–2: dir shows no reliable gain. With e(1–3) at 1–2 it leans worse (+0.0074 / +0.0030 / +0.0055, CIs include 0).
    - since 3–7: −0.0078 to −0.0099.
    - since ≥ 8: −0.0085 to −0.0108.
    - The reweighter gains at since = 0 in new worlds (−0.0105 / −0.0142 / −0.0062, CIs below 0), the only bin where it helps
      materially.
  - **returning worlds:**
    - since = 0 and 1–2: dir shows no gain (point estimates at since = 0 are +0.003 to +0.007, CIs include 0).
    - since 3–7: −0.006 to −0.008.
    - since ≥ 8: about −0.007.
  - Recovery after a change is therefore not where the writer helps. It neither speeds re-entry into returning worlds nor speeds
    the first tasks of new ones.
- **Training data composition:** 54 of 71 consecutive training transitions are within-family (plan, review item 8).

## Limitations

- The training gradient is truncated: the recursion is realised in the forward pass but is not differentiated through earlier
  writes.
- Only one writer architecture and one budget were tried. The selected step was the last one (2000) on every seed, and split-a
  scores were still slowly falling. A longer training might give a somewhat larger gain, but that was not tested and is not claimed.
- The writer's gain is measured with the frozen network's downstream GP probe. It is not a change to the network's own predictions.

## Compute

| item | CPU-s | jobs | failed |
|---|---|---|---|
| 6 trainings (2,000 steps) | 24,089 | 6 | 0 |
| selection on split a | 2,630 | 57 | 0 |
| split-a extras, split-b arms, dec b, dec c0 | 1,638 | 32 | 0 |
| confirmation c1 (hash-verified) | 1,112 | 21 | 0 |
| **total job CPU** | **29,469 (8.19 CPU-h)** | **116/116 outputs** | **0** |

Profiling and tests add an estimated ≤ 0.3 CPU-h. The total is within the 13 CPU-h stop rule and the 14.5 CPU-h approval. Phase
12 total is about 94 of the 100 authorised CPU-h.

Stopped after the results, as instructed. No further training, redesign or architecture change.

## Addendum 2026-12-27: exploratory follow-up (the verdict above is unchanged)

Evaluation-only follow-up analyses (research/rsi_phase12_lwx_findings.md) found the following:
- the writer also improves Q7's own neural predictions (c1 −0.010 / −0.010 / −0.008);
- it transfers to four function classes never used anywhere, and to completely independent worlds and unseen noise and
  task-length settings;
- its gain needs relevant lifetime experience (no gain with shuffled histories);
- it changes directions (about 2/3) and eigenvalue shape (about 1/3), not magnitude;
- it has learned to shift weight from the dominant direction to undiscovered true directions.

These results are exploratory and do not alter the registered primary (NOT MET).
