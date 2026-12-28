# Phase 13 T16a findings (D = 16): the learned direction writer keeps its gain at 4× the dimension

Written 2026-12-28. Plan: `research/rsi_phase13_plan.md` (sections 5, 7, 9). Driver `experiments/rsi/p13_t16.py`, job list
`experiments/rsi/p13_t16a_jobs.txt`. Results under `results/rsi/p13/d16/`. Report: `results/rsi/p13/d16/t16a/report_t16a.txt`
(corrected C\*); `report_t16a_v1.txt` is the first version (C\* over the three rules only, see "Correction" below).
Compute: 97,055 of the 108,000 CPU-s cap (26.96 of 30 CPU-h; ledger `results/rsi/p13/cpu_ledger_t16a.json`). Estimated 25 CPU-h:
network training took 11.9k CPU-s per seed (estimate ≈ 9.9k) and the writers 8.6–9.7k (estimate ≈ 8k). No job failed or was refused.
The run was paused for about 2 h (SIGSTOP; no CPU) while the laptop was on battery.

**Status of the claims.** This is stage T16a. It is not the primary test. P1 and P2 are evaluated on confirmation worlds with the full
arm set in T16b. Split a was used for selection; split b numbers below are the estimates.

## 1. Frozen early-exit decision: CONTINUE

Rule (frozen before training): EXIT if any seed's split-a gain net − dir@sel < 0.003 NMSE.

| seed | net (a) | dir@sel (a), selected step | gain (a) |
|---|---|---|---|
| 0 | 0.5163 | 0.5070, step 2,000 | +0.0093 |
| 1 | 0.5165 | 0.5067, step 1,750 | +0.0098 |
| 2 | 0.5162 | 0.5064, step 2,000 | +0.0098 |

Decision: **CONTINUE**.

## 2. Split b (estimation), e(1-10), GP R\* readout (identical for every arm), 95% paired cluster-bootstrap CIs

| contrast | seed 0 | seed 1 | seed 2 |
|---|---|---|---|
| dir − net | −0.0091 [−0.0103, −0.0079] | −0.0093 [−0.0106, −0.0079] | −0.0079 [−0.0090, −0.0068] |
| rw − net | −0.0004 [−0.0006, −0.0001] | −0.0007 [−0.0009, −0.0005] | −0.0005 [−0.0007, −0.0002] |
| dir − rw | −0.0087 [−0.0099, −0.0075] | −0.0086 [−0.0100, −0.0072] | −0.0074 [−0.0085, −0.0064] |
| dir − C\* (C\* = fixed suppression at λ = 0 = net) | −0.0091 | −0.0093 | −0.0079 |
| dir − R-evid (best tuned rule) | −0.0194 [−0.0214, −0.0172] | −0.0195 [−0.0213, −0.0175] | −0.0182 [−0.0201, −0.0162] |
| net − R-evid | −0.0103 [−0.0119, −0.0085] | −0.0102 [−0.0119, −0.0084] | −0.0103 [−0.0120, −0.0085] |

Levels (seed 0): net 0.5285, dir 0.5194, rw 0.5281, I 0.7179, oracle P 0.3850, R-evid 0.5387, R-sched 0.5382, R-mean 0.5567.

**Headroom fraction** HF(dir vs C\*) = (e_C\* − e_dir) / (e_I − e_P) = **0.027 / 0.028 / 0.024**.

## 3. Readings

1. **The gain survives a 4× increase in dimension.** dir − net on split b is −0.0079 to −0.0093 at D = 16. At D = 4 it was −0.0070 to
   −0.0080 (split b, Phase 12 learned writer; same NMSE units because ERR_NORM = 4 = D there). The CI is below zero on every seed. It
   is about 1.5–1.8% of the error level.
2. **Direction changes carry it, not reweighting.** rw gains 0.0004–0.0007, which is significant but about 15× smaller. This is the same
   pattern as at D = 4.
3. **No conventional arm tested so far reaches the network.** Fixed suppression tuned to λ = 0 on every seed (identical to the network).
   The three Phase 11 rules, re-tuned at D = 16, are about 0.010 worse than the network. At D = 4 no conventional correction beat the
   network either (Stage 0-E), but there the rules were not 0.010 behind. So at D = 16 the network's own AGOP write is the strongest
   conventional arm and the writer improves on it. Online RFM, AGOP^{1/2}, FACT-RFM, the meta-gradient metric and CMA-ES conditional
   suppression are T16b arms and have not been run; any of them could lower C\*.
4. **CE6 (rescue of rare failures): ruled out on split b.** Per-stream gains net − dir have medians of +0.0064 to +0.0075 and 10%-trimmed
   means of +0.0071 to +0.0083 (means +0.0079 to +0.0093). dir is better on 73–75% of the 1,120 streams per seed. This is a typical-case
   improvement, not a few avoided divergences.
5. **CE9 (selection on noise): small shrinkage.** Split-a gain 0.0093 / 0.0098 / 0.0098 versus split-b gain 0.0091 / 0.0093 / 0.0079.
6. **The effect is small relative to the available headroom.** HF ≈ 0.024–0.028: the writer captures under 3% of the distance from
   the identity geometry to the oracle subspace. The headroom fraction at D = 4 with the same arms (needed for S1) has not been
   computed yet. S1 (advantage grows with D) is therefore open.

## 4. What this means for the preregistered primary (honest projection, not a test)

- **P1** requires dir − C\* ≤ −0.010 with the CI below 0 on all seeds, on conf worlds. On split b, dir − C\* is −0.0079 to −0.0093. If conf
  behaves like b, **P1 would fail at the preregistered size on all three seeds**, even before the T16b conventional arms are added (they
  can only lower C\*). The sign condition would hold. This is the same "real but below the preregistered size" pattern as Phase 12
  (−0.0068 to −0.0083 on c1). The threshold is not changed.
- **P2** (AGOP structure matters: dir beats fwp and dir−g) and **S4** (ICL Transformer) are untouched by T16a. They decide novelty and
  framing.

## 5. Correction (dated 2026-12-28)

The first report (`report_t16a_v1.txt`) chose C\* from the three tuned rules only, which gave C\* = R-evid, dir − C\* ≈ −0.019 and
HF(dir vs C\*) ≈ 0.057. The plan's C\* (section 5) includes fixed suppression. Fixed suppression tuned to λ = 0, which equals the network,
and it beats R-evid on split a (0.5163 vs 0.5293). The corrected report uses C\* = fixed suppression. The contrast against R-evid is still
reported, but only as a contrast against one conventional rule. It is not the C\* comparison and does not bear on P1.

## 6. Open item for approval: writer training length

The plan says: "if the split-a selection curve is still improving at 2,000 steps, extend once to 4,000". "Still improving" was not
defined. The curves are nearly flat after step 1,000. Seeds 0 and 2 selected the last checkpoint (seed 0: 0.5073 at 1,500 vs
0.5070 at 2,000; seed 2: 0.5065 at 1,250 vs 0.5064 at 2,000); seed 1 selected step 1,750. Read literally ("the best checkpoint
is the last one"), the extension is triggered on 2 of 3 seeds. Read as "improving by more than noise", it is not. I have not chosen
between the readings after seeing the results. The extension would cost about 3 × 2 × 9.5k ≈ 16 CPU-h (dir and rw) or about 8 CPU-h for dir only.
The likely size of the effect (≤ 0.0005 from the slope) cannot move P1 across its threshold.

## 7. Compute

| item | CPU-s |
|---|---|
| smoke tests (D = 16 backbone and training) | 217 |
| backbones (3) | 930 |
| networks (3) | 35,064 |
| writers dir (3) / rw (3) | 27,588 / 27,854 |
| conv a (3 rules), supp a (3), refs b | 279 + 785 + 7 |
| eval a (6 jobs, 9 checkpoints each + net) | 3,542 |
| select, conv b, supp b, eval b, reports | 1 + 20 + 187 + 575 + 7 |
| **total (ledger)** | **97,055 of 108,000** |
