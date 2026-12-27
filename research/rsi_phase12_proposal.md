# Phase 12 proposal: experience-dependent regulation of learning strategies

Status: proposal for approval, 2026-12-26. Nothing here trains a network or changes an architecture. The headroom study behind it is
exploratory: development worlds only, evaluation only. Its plan and three addenda (research/rsi_phase12_headroom_plan.md) were
committed before the results they cover. Reports: results/rsi/p12/head_report_a.txt (selection), head_report_b.txt (estimation, as
planned), head_report_b2.txt (code-review analyses). Coverage: every expected configuration and seed is present (verify table at the
top of each report). Literature: research/rsi_phase12_literature.md. Phase 11 verdicts are unchanged; the p12-conf worlds have not
been generated.

## Addendum 2026-12-26 (user review): terminology for the privileged rate results

The privileged rate controllers are **restricted oracle families**:
- the oracle reset at true change points;
- the environment-level choice of constant or floor;
- the piecewise schedule over k, tuned per environment by local coordinate descent.

Their gains (-0.002, -0.0016 and -0.004) are **restricted-oracle results**. They are lower bounds on what a privileged rate
controller could gain, **not a mathematical ceiling**. The families depend only on k and the environment, the search is local, and
no oracle is tuned per stream. Wherever this proposal says "ceiling" or "privileged ceiling" for rate regulation (sections 1, 4, 5
and 6), read "restricted-oracle result". H12.1 is renamed "restricted-oracle rate result". The original text is kept unchanged
below. Stage 0 was approved on 2026-12-26; its pre-registration is research/rsi_phase12_stage0_plan.md.

## Addendum 2026-12-26 (Stage 0 results)

Stage 0 (evaluation only) is complete; see research/rsi_phase12_stage0_findings.md. The Stage 1 gate for causal retrieval was **not passed** on any seed (causal retrieval recovers 6% of the matched privileged retrieval gain and is equivalent to equal-weight mixing). 0-B attributes 91-96% of the remaining gap to what is written (biased geometry estimation 64-70%, observations 28%). The recommendation is to prioritise learning better geometry updates; nothing in this proposal is started without approval. The sections below are unchanged.

## 1. Bottom line

**Rate regulation has no meaningful achievable headroom** in our setting, even for privileged oracles. Inside the identical frozen
network (predictor, writer, eps, readout), the measured gains over the learned count schedule are:
- best causal controller (any signal, any form): about -0.002;
- an oracle that knows every change point: -0.002;
- a richer piecewise oracle tuned per environment: -0.004.

These sit against a practical margin of 0.02 on a 0.44 error scale. Two places do hold headroom:
1. **Retrieval of previously encountered environments.** Oracle retrieval that keeps the retrieved geometry gains -0.020 to -0.029
   in the environments with returns. It is privileged (it knows which world returned).
2. **The quality of each task's geometry write.** Every regulated accumulator stops at 0.434. The true-subspace geometry gives 0.331.
   That 0.10 gap cannot be reached by reweighting the same writes.

**Recommendation.**
- **Do not train a new experience-dependent rate controller.** The ceiling is below the margin, so the experiment cannot succeed on
  the pre-registered scale.
- **Instead, run Stage 0 (evaluation only):**
  - a causal retrieval test (can recognition of a returning world be done from completed tasks?);
  - a write-quality diagnostic;
  - a volatility dose-response;
  - confirmation of the rate-ceiling result on fresh worlds.
- **Stage 1 (training a learned retrieval controller)** only if Stage 0 shows causal retrieval worth at least 0.01. It needs your
  approval and new budget.

## 2. What the headroom study found (split b, 3 seeds, selected on split a; native e(1-10), lower is better)

| all six changing environments pooled | seed 0 | seed 1 | seed 2 |
|---|---|---|---|
| identity metric (nothing written) | 0.512 | 0.512 | 0.512 |
| learned count schedule (Q7-drift's own eta) | 0.438 | 0.439 | 0.439 |
| best causal controller (Nassar/BOCPD-style, evidence-driven) | 0.437 | 0.437 | 0.437 |
| oracle reset at true change points | 0.436 | 0.436 | 0.436 |
| oracle piecewise schedule, per environment (coordinate descent) | 0.434 | 0.435 | 0.434 |
| true-subspace geometry (unattainable reference) | 0.331 | 0.331 | 0.331 |

**Item 1. Constants vs the learned schedule** (identical frozen predictor, writer, eps). The best development-selected constant is
η = 0.3: -0.0003 pooled (n = 3 seeds), +0.0006 in the Phase 11 environments, -0.0036 in stationary. The best floor schedule is
max(0.3, 1/(N+1)): -0.0006. The learned schedule is in effect a tuned constant near 0.3-0.34.

**Item 2. Oracles; environment-level vs dynamic.**
- Environment-level selection (best constant/floor per environment, chosen on split a): -0.0016 pooled. Its larger gain is in
  stationary (-0.012) and svs-rec (-0.008).
- Dynamic oracle reset: -0.0021.
- Richer piecewise oracle: -0.0039 / -0.0042 / -0.0042, 95% CIs within [-0.0055, -0.0027]. It was tuned on seed 0, so seeds 1-2
  are cross-seed transfer.
- Coordinate descent converged: a second sweep improved by ≤ 0.002 per environment, and in 3 of 6 environments by 0.
- Remaining uncertainty: the family is still restricted. It depends only on k and the environment, the search is local, and the
  oracle is not per stream. A fully dynamic oracle could do better, so these numbers are a lower bound on the privileged ceiling,
  not an upper bound.
- The size of the gap to the true geometry (0.10) shows that timing is not where the error is.

**Item 3. Evidence of change** (split a, network's own η; AUC for "this task starts a new world", average ranks; detection within
0 / 1 / 3 tasks at a 5 % false-alarm rate, crediting only detections before the next change):

| signal | AUC | detected within 0 / 1 / 3 tasks |
|---|---|---|
| geometry disagreement | 0.69-0.70 | 0.22 / 0.33 / 0.43 |
| GP evidence ratio | 0.65 | 0.21 / 0.32 / 0.41 |
| prequential error ratio | 0.63 | — |
| network surprise | 0.58 | — |
| recent error | 0.54 | — |
| fast-vs-slow disagreement | 0.51 overall (0.63 in svs, half detected within one task) | — |
| responsibility r (Phase 11's signal) | 0.46-0.54 | — |
| task count | 0.50 | — |

Change is weakly detectable from one 5-example task. This matches Phase 11, where r never varied.

**Item 4. Causal controllers** (completed tasks only):
- 22 families, 167 configurations: soft, boost or reset on 7 signals, plus a change-probability controller.
- All are within -0.002 to +0.002 of the learned schedule. The best is the Nassar/BOCPD-style controller on the evidence ratio:
  -0.0016 when tuned on seed 0 (n = 1), and -0.0019 under both cross-seed transfer and independent tuning (n = 2). Independent
  per-seed tuning chose the same configuration as seed 0 in 9 of 10 cases.
- The conventional estimators with their own writer remain slightly worse than the network: R-evid +0.0046, R-sched +0.0047,
  R-forget +0.0092, R-adapt +0.0124. This replicates Phase 11's -0.007 in direction.

**Item 5. Volatility-switching environments.**
- svs (stable → volatile → stable, fresh worlds): every controller within ±0.003.
- svs-rec (the same with two alternating worlds): environment-level oracle -0.008, causal Nassar -0.006.

These are the largest regulation gains anywhere, and they are still below the margin.

**Item 6. Detection, recovery and retrieval, separated** (environments with returns):
- **Detection:** see item 3.
- **Recovery in a new world** (error at k = tasks of the world written so far): instant of change 0.69 → 0.42 after one task →
  0.35 after 2-3. Controllers change the instant-of-change error by at most 0.02 and later bins by < 0.01.
- **Retrieval:**
  - Oracle immediate retrieval that keeps memory cuts the return-instant error from 0.51 to 0.39, -0.028 pooled over the returning
    environments.
  - Oracle retrieval after the first returning task gains -0.020. Keeping the retrieved geometry (η at the returning task = 0 to
    0.1) matters: the original C = 1 variant gains only +0.001.
  - Retrieval added on top of the learned η gives -0.022 (immediate) and -0.014 (after the first task).
  - A rate controller without memory gains nothing on returns: oracle reset -0.003, as the literature predicts.

## 3. Competing explanations for the small regulation headroom, and their status

| explanation | status after the headroom study |
|---|---|
| (a) low per-task detectability of change | **supported**: AUC ≤ 0.70, about a third of changes detected within one task |
| (b) the downstream GP compresses metric differences | **not sufficient**: the GP separates identity (0.512) from the true subspace (0.331) by 0.18 |
| (c) volatile phases too short to estimate volatility | **open**: largest gains in svs-rec (-0.006 to -0.008); dose-response untested (Stage 0-C) |
| (d) difficulty mistaken for change (stochasticity) | **partly controlled**: detectors calibrated to 5 % false alarms on stationary streams; not tested further |
| (e) write bottleneck: each task's AGOP is a noisy, biased estimate, and regulation only reweights it | **supported**: perfect timing reaches 0.434, against 0.331 for the true subspace |

## 4. Proposed Phase 12 stages

### Stage 0: evaluation only, no training, no architecture change (about 5 CPU-h)

**0-A. Causal retrieval (recognition).**
- Conventional recognisers on the frozen Q7-drift networks: store the accumulator when a world is left (at a detected change). After
  each completed task, compare the GP log-evidence of that task under each stored geometry with the evidence under the current one,
  and retrieve on a margin. A second variant uses fixed-share weighting over stored geometries.
- Measured outputs: recognition AUC; the fraction of the oracle after-first-task retrieval gain (-0.020) that is recovered; the cost
  of false retrievals in abrupt and svs (no returns).
- Note: this adds a memory of stored geometries to the *evaluation controller*, not to the trained network. If you count that as an
  architectural change, Stage 0-A waits for your approval; the other Stage 0 items do not depend on it.

**0-B. Write-quality diagnostic.**
- Decompose the 0.10 gap: per-task AGOP noise against bias. Measure:
  - the capture of single G_task;
  - the oracle accumulation of all writes in the current world;
  - the same writes computed with more examples per task;
  - GP-gradient AGOP as the conventional rules use it.
- This tells whether the headroom lies in what is written rather than when.

**0-C. Volatility dose-response.**
- Lifetimes of 144 tasks.
- Volatile-phase hazard 1/8, 1/4, 1/2.
- Volatile-phase length 16-48 tasks.
- Measure environment-level oracle, causal Nassar and learned schedule. Existing networks only.

**0-D. Confirmation of the rate ceiling** on newly generated p12-conf worlds, which are never used for selection.
- Controllers: learned, the best constant, the Nassar controller, soft:evid, oreset, and the piecewise oracle, all with their split-a
  selections frozen.
- 3 seeds; equivalence test against ±0.01.

### Stage 1, needs your approval and new budget: learned retrieval

Only if Stage 0-A recovers ≥ 0.01 on the returning environments with causal information.
- Train Q7 with a small bank of stored geometries and a learned recognition/retrieval policy on recurring streams.
- Matched control: the same bank with the Stage 0-A conventional recogniser.
- 3 seeds; pre-registered primary comparison on p12-conf.
- Estimate: 6 trainings × about 3 CPU-h + evaluation ≈ 22 CPU-h.

**Not proposed:** a new experience-dependent rate controller. Under the current setting its privileged ceiling (about 0.004) is
below the margin.

## 5. Falsifiable hypotheses and achievable estimates

- **H12.1 (rate ceiling).** On p12-conf, no causal η controller using completed-task information improves the pooled changing-
  environment error by ≥ 0.01 over the learned count schedule.
  - Predicted: -0.002 ± 0.002, equivalent within ±0.01 on all seeds.
  - Falsified if any controller is superior by ≥ 0.01 on all seeds.
- **H12.2 (recognition is easier than detection).** Matched evidence (current task under a stored geometry vs under the current
  one) identifies a returning world with AUC ≥ 0.85, against ≤ 0.70 for detecting any change.
  - Falsified if AUC < 0.75.
- **H12.3 (achievable retrieval).** A causal recogniser recovers ≥ 50 % of the after-first-task oracle gain on the returning
  environments: about -0.010 of -0.020. That is about -0.005 pooled over the six changing environments.
  - Falsified if < 25 % (-0.005).
  - False retrievals in environments without returns cost < 0.003.
- **H12.4 (write bottleneck).** Oracle accumulation of all writes in the current world leaves ≥ 0.08 of the 0.10 gap to the true
  subspace.
  - Exploratory value: 0.434 vs 0.331, so about 0.10 remains.
  - Falsified if more examples per task or GP-gradient writes close < 25 % of it while oracle accumulation closes most of it.
- **H12.5 (volatility dose-response).** The gain of the environment-level oracle and of the causal Nassar controller over the
  learned schedule at least doubles from volatile hazard 1/8 to 1/2.
  - Falsified if flat (within ±0.003).
- **H12.6 (Stage 1, if approved).** A learned retrieval controller is equivalent (±0.005) to the conventional recogniser at equal
  information on p12-conf.
  - Beating it by ≥ 0.01 would need a misspecification it exploits, identified explicitly.

## 6. Novelty analysis (candid; details in the literature review, section 7)

**Already known:**
- Count schedules decaying to a floor are near-optimal ex ante (tracking and Kalman theory).
- Fixed schedules are minimax-optimal for a fixed drift class (Besbes et al. 2015).
- Volatility-adaptive and surprise-gated learning rates (Behrens et al. 2007; Nassar et al. 2010).
- Meta-trained networks learn adaptive rates (Wang et al. 2018; Ortega et al. 2019).
- Recurring environments need memory (RCD 2013; MOLe 2019).

Our findings confirm these in a new substrate.

**New, whatever the sign of the result:** a characterisation of regulated AGOP / recursive-feature-machine metric accumulation under
non-stationarity, with:
- measured detectability;
- privileged ceilings separated into timing, environment selection and retrieval;
- the write-quality bottleneck.

No prior work on non-stationary RFM/AGOP was found.

**Stronger, if Stage 1 runs:** a learned retrieval controller that matches a conventional recogniser without being given the
recurrence model, and transfers to unseen recurrence structures.

**Implausible without misspecification:** beating a well-specified Bayesian recogniser.

**Relation to the /goal:**
- A network that improves its own learning during its lifetime would, here, have to do so through retrieval or better writes, not
  through rate regulation.
- Phase 11's experience-dependent η failed partly because there was almost nothing to learn: the privileged ceiling is about 0.004.

## 7. Compute

- **Used:**
  - headroom study: about 9.3 CPU-h (cap 10);
  - Phase 11: the stationary trainings measured 3.5 CPU-h each, so the pre-registered budget rule was applied at 04:00 and the six
    priority-6 trainings were cut (research/rsi_phase11_log.md). Phase 11 is now projected at about 74-77 CPU-h.
  - Combined projection: about 84-87 of the authorised 100.
  - *Addendum 2026-12-26 10:30 (actuals):* Phase 11 finished at about 63.3 CPU-h (55.6 training + 7.7 evaluation; the last trainings took about 2.4 h, not 3.5). Combined use is about 72.6 of 100, leaving about 27 CPU-h. The priority-6 cut stands as applied.
- **Stage 0:** about 5 CPU-h (0-A 1.5, 0-B 1, 0-C 1.5, 0-D 1.2). It fits within the 100 CPU-h total.
- **Stage 1:** about 22 CPU-h, needing a new budget.
- All on the laptop CPU, at most 3 concurrent trainings.

## 8. Decisions needed from you
1. Approve Stage 0, items A-D. Say whether 0-A's evaluation-only geometry memory counts as an architectural change.
2. Stage 1 (learned retrieval) is conditional on Stage 0-A recovering ≥ 0.01 on the returning environments, and needs separate
   approval and budget.

## Addendum 2026-12-26: Stage 0-E results (evaluation only)

Pre-registered in research/rsi_phase12_stage0e_plan.md; findings in research/rsi_phase12_stage0e_findings.md. Stage 0 verdicts unchanged.
Primary on the new independent split e0 NOT MET: the best causal write rule from the 5 stored examples (wpow:2) is worse than the network with its strongest readout-only correction (+0.0016 / +0.0014 / +0.0016, CIs above 0). No conventional write rule or spectral readout improves on the network. Privileged headroom at the same 5 inputs (true-gradient AGOP, same schedule) is 0.044, so an opportunity for a learned writer exists in principle; whether it is learnable from 5 examples is not established and would need training (not started; requires approval). The dominant defect in the network's geometry is mass in wrong directions from biased 5-example gradients, not weighting, rank, or (under the network's own schedule) outdated history.

## Addendum 2026-12-27: learned geometry writer results

Pre-registered in research/rsi_phase12_lw_plan.md; findings in research/rsi_phase12_lw_findings.md. Earlier verdicts unchanged.
Primary on the reserved confirmation worlds c1 NOT MET: the trained direction writer improves on the network by −0.0083 / −0.0083 / −0.0068 (95% CIs below 0 on all seeds), below the registered 0.010. The reweight-only control gains ≤ 0.0008; the untrained writer equals the network; the gain needs direction changes (evaluation-only ablation on b: dir − dirdiag ≈ −0.0066) and does not act through the rate network. The gain builds within a world (k_eff ≥ 3) and is absent in the first tasks after a change. The corrected decomposition (§6) shows the Stage 0-E "90% from off-subspace mass" reading did not by itself locate a network defect (O(I) = P); the network closes 63% (rank 1) and 33% (rank 2) of the identity → P gap, and rank-2 worlds also lack a second direction. LW used 8.19 CPU-h of job CPU; Phase 12 total about 94 of 100.
