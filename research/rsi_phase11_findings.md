# Phase 11 findings: does experience-dependent regulation of the update rate help?

Date: 2026-12-26. Rules: `research/rsi_phase11_plan.md` (pre-registered). Running log: `research/rsi_phase11_log.md`.
Reports: `results/rsi/p11/report_test.txt`, `report_conf.txt`; decisions in `decisions_test.json`, `decisions_conf.json`.
Phase 10's registered verdict is unchanged. No RSI claim is made.

## 1. Answer

**The primary hypothesis is not met, on test and on the confirmation worlds.** On changing environments, the drift-trained network with an experience-dependent rate (Q7-drift) is equivalent to the same network trained with a count-only rate (Count-drift): P1 = −0.000 / +0.000 / +0.000 on test and +0.000 on conf. It is also equivalent to the best conventional method, R-evid: P2 = −0.007 on every test seed and −0.008 on conf, inside the ±0.02 equivalence margin. Per the pre-registration, **the D = 8 replication was not run.**

**Why:** the network never uses its experience signal. At task 48 the realised 5–95% range of η is 0.000–0.008, against a checkpoint sensitivity (r from 0 to 1) of up to 0.436. Replacing r by its development mean (r-mean) or shuffling it across streams (r-shuffle) changes nothing (|Δ| < 0.001).

**What does help, confirmed on p11-drift-conf (secondary):** the learned *count-based* rate schedule. In changing environments, η follows a learned function of the task count that stays much higher than 1/(N + 1):

| Contrast | Test | Conf |
|---|---|---|
| gradual: Q7-drift − Rate-drift (η = 1/(N+1)) | −0.046 | replicates |
| gradual: Q7-drift − Q7 (stationary-trained) | −0.039 | replicates |
| abrupt: Q7-drift − Rate-drift | −0.043 | replicates |
| abrupt: Q7-drift − Q7 | −0.046 | replicates |
| intact − rate transplant (learned schedule → 1/(N+1)) | −0.034 | replicates |
| long stable periods (k ≥ 16): Q7-drift − Rate-drift | −0.054 | replicates |
| stationary: Q7-drift − Q7 (cost of the higher rate) | +0.027 | replicates |
| intact − ε = e² | −0.069 | replicates |

All values are mean e(1–10), seeds averaged; every row is in the same category at the Bonferroni-adjusted level on all three seeds on both sets.

**ε (corrected 2026-12-26 01:40, see log).** The learned ε (0.281 / 0.285 / 0.277) matches the development-selected constant (0.3), and intact − ε at the development-optimal value is +0.000. The ε = e² contrast shows only that e² is a poor value. Learning ε gains nothing over a well-chosen constant.

## 2. Pre-registered predictions against outcomes

| Prediction (plan §10) | Outcome |
|---|---|
| P1 superior on all seeds: p ≈ 0.2, most likely equivalent | equivalent (as predicted) |
| P2 superior on all seeds: p ≈ 0.25 | equivalent |
| Primary success: p ≈ 0.1 | not met |
| Q7-drift − Rate-drift superior on abrupt and recurring | abrupt superior (−0.043); recurring equivalent (−0.010) |
| Q7-drift − Rate-drift equivalent on stationary | equivalent (+0.009) |
| intact − r-mean equivalent; r-shuffle equivalent or slightly worse | both equivalent, |Δ| < 0.001 |
| r-sensitivity exercised only weakly | not exercised on any seed (range ≤ 0.008) |
| C\* is R-forget or R-adapt | wrong: C\* is R-evid (dev 0.4385), then R-sched (0.4407) |
| R-mean clearly worst in abrupt and recurring | R-mean worst overall on changing (0.472) |
| Stationary: K1 equivalent; K4 equivalent at level I, superior at II(a); K7 equivalent | all as predicted on test; on conf, K4 level I is −0.013, with seed 1 inconclusive at the adjusted level |

## 3. Stationary block (secondary; Phase 10 primary cell; p11-test)

Mean e(1–10), seeds averaged (native / tuned readout): Q7 0.318 / 0.312; Q7init 0.448 / 0.321; T-ε-dev 0.319 / 0.313; T-rate 0.326 / 0.323; Count-stat 0.319 / 0.312; T-frozen-pred 0.435 / 0.396.

| Contrast | Seeds 0 / 1 / 2 | Category (adjusted) |
|---|---|---|
| K1 Q7 − T-ε-dev (native) | −0.000 / −0.003 / +0.001 | equivalent |
| K7 Q7 − Count-stat (native) | −0.001 / −0.002 / +0.001 | equivalent |
| Q7 − T-rate (native) | −0.007 / −0.009 / −0.007 | equivalent |
| K4 Q7 − Q7init (tuned, level I) | −0.008 / −0.010 / −0.008 | equivalent |
| K4 Q7 − Q7init (native) | −0.129 / −0.131 / −0.129 | superior |
| K3 Q7 − T-frozen-pred (native) | −0.112 / −0.117 / −0.120 | superior |
| K3 Q7 − T-frozen-pred (tuned) | −0.085 / −0.076 / −0.091 | superior |
| K6 Q7 − T-ε-dev (own learner) | +0.002 / −0.019 / −0.005 | equivalent / inconclusive / equivalent |
| K6 Q7 − Q7init (own learner) | −0.113 / −0.126 / −0.114 | superior |
| Q7 − cell:TLd (Q7 with the dev ε) | +0.001 / −0.000 / −0.000 | equivalent |
| Q7 − cell:IFl (trained ε in the untrained network) | −0.024 / −0.027 / −0.024 | superior |

K5 (native − tuned): Q7 +0.007; Q7init +0.127; T-frozen-pred +0.039; every trained arm with a reasonable ε ≤ +0.007.

**Reading.**
- In stationary environments too, neither experience dependence (K7) nor learning ε (K1, cell:TLd) adds anything over a count-only rate and a tuned constant ε.
- K4 repeats the Phase 10 audit: the trained network's large native advantage over its untrained initialisation (−0.129) is almost all calibration. With the readout tuned externally, the difference is −0.008, equivalent.
- **K3 should not be read as "learning the prediction mechanism matters".** With the predictor frozen at initialisation, training only the rate network and log ε drove ε to 2.9–4.4 and produced geometry that is *worse* than the untrained network's at the tuned readout (0.396 against Q7init 0.321). The contrast measures a degenerate control, not the value of predictor learning.
- The 5 contrasts superior on all seeds at the adjusted level (K3 native and tuned, K4 native, K6 Q7 − Q7init, cell:IFl) were re-tested on p11-conf. All 5 are confirmed (section 4).

## 4. Stationary confirmation (p11-conf)

All 66 geometry jobs and the evaluation completed (`p11_jobs_stat_conf.txt`, 0.56 CPU-h; evaluation only). The p11-conf worlds give higher absolute errors than p11-test (Q7 0.385 against 0.318, native), so the comparisons are relative.

| Flagged contrast | Seeds 0 / 1 / 2 on conf | Adjusted category | Status |
|---|---|---|---|
| K3 Q7 − T-frozen-pred (native) | −0.140 / −0.145 / −0.153 | superior ×3 | **confirmed** |
| K3 Q7 − T-frozen-pred (tuned) | −0.088 / −0.077 / −0.105 | superior ×3 | **confirmed** |
| K4 Q7 − Q7init (native) | −0.162 / −0.162 / −0.163 | superior ×3 | **confirmed** |
| K6 Q7 − Q7init (own learner) | −0.140 / −0.157 / −0.159 | superior ×3 | **confirmed** |
| Q7 − cell:IFl | −0.033 / −0.035 / −0.035 | superior ×3 | **confirmed** |

Unflagged contrasts on conf, for completeness:
- K1 (+0.001), K7 (−0.001 to −0.000), Q7 − T-rate (−0.010 to −0.012) and Q7 − cell:TLd are equivalent on all seeds.
- K4 tuned is −0.013 / −0.014 / −0.013. It is equivalent at the 95% level, but at the adjusted level seed 1 is inconclusive. The calibration reading still holds: tuning the readout removes more than 90% of the native gap (−0.162 → −0.013).
- K6 Q7 − T-ε-dev is inconclusive on all seeds.

The confirmed stationary findings are consistent with Phase 10:
- training changes the geometry little once the readout is calibrated (K4);
- most of the native advantage is the learned ε being near a good value (cell:IFl: the trained ε alone, put into the untrained network, leaves a gap of 0.03).

K3 remains a comparison against a degenerate control (section 3).

## 5. What Phase 11 establishes for the goal

- The network learned a better update-rate *schedule* than the hand-set 1/(N + 1): about 0.04 lower error in changing environments. But that schedule depends only on the task count. A conventional evidence-based rule (R-evid) does as well (equivalent at −0.007).
- The experience signal the network could have used to regulate its own learning is present at the input and is ignored in practice. So nothing here shows a network improving its own learning algorithm from its own experience during its lifetime.
- The Phase 12 headroom study (`research/rsi_phase12_proposal.md`) explains why: even privileged, oracle-informed rate controllers gain at most about 0.004 over the learned count schedule. The available headroom lies in retrieving previously seen environments (−0.020 to −0.029, privileged) and in per-task write quality, not in rate regulation.

## 6. Compute (combined cap 100 CPU-h)

| Item | CPU-h |
|---|---|
| Phase 11 trainings (21 × 5000 steps; measured `cpu_seconds`) | 55.6 |
| Phase 11 evaluations (runner logs, test + conf + stationary) | about 7.1 |
| Phase 11 stationary confirmation (p11-conf) | 0.56 |
| Phase 12 headroom study (evaluation only) | about 9.3 |
| **Total** | **about 72.6** |

The trainings measured 2.4–3.5 CPU-h each. The priority-6 trainings (T-ε-weak, T-ε-strong; 6 runs) were cut under the pre-registered budget rule (log, 04:00), at a time when the projection was 106 CPU-h. With the later trainings running faster than projected (about 2.4 h instead of 3.5 h), the final total is below the cap. The cut is not reversed: the rule was applied as registered.
