# Phase 8b findings: the fourth bank condition (2026-12-25, evaluation only)

Rules: `research/rsi_phase8b_plan.md` (committed before any evaluation, `dc8538d`), which applies `research/rsi_phase8_plan.md` unchanged to four conditions. Applied by `experiments/rsi/p8_report.py` (generalised to four conditions; it regenerates the stored Phase 8 report byte for byte).
Raw output: `results/rsi/p8b/report.txt`, `report.json`; evaluations `results/rsi/p8b/main/`, references `results/rsi/p8b/refs.pt`. Tests: `results/rsi/p8b/tests.txt` (all pass; the harness reproduces all 76 stored Phase 8 result tensors exactly).
Worlds: `cross-rep9`, a fifth independent set. N = 300 streams per class. 15 jobs, 0 failed. No training.

## 1. Verdicts (each seed judged separately; seeds 0 / 1 / 2)

| Condition | Verdict | S1 classes | B1 | A1 | Claim 2 | Claim 3 |
|---|---|---|---|---|---|---|
| normal (bank always carried) | rung 4 | 3 / 3 / 3 | pass / **fail** / pass | fail ×3 | pass / pass / **fail** | fail ×3 (T3) |
| entry (bank reset on entering the held-out family) | rung 2 | 3 / 3 / 3 | pass ×3 | fail ×3 | pass ×3 | fail / pass / fail |
| off (no bank) | rung 2 | 3 / 3 / 3 | pass ×3 | fail ×3 | fail ×3 | fail ×3 |
| **marked** (bank reset at every family start the stream announces) | **rung 2** | 3 / 3 / 3 | **pass ×3** | fail ×3 | **pass ×3** | fail / pass / fail |

Bank comparisons (examples 1–10 primary, threshold ±0.02 on all three seeds):

| Comparison | Seeds 0 / 1 / 2, examples 1–10 | Examples 1–3 | Verdict |
|---|---|---|---|
| H-carry: normal − entry | +0.019 / +0.038 / +0.013 | +0.052 / +0.065 / +0.047 | no material effect on 1–10 (two seeds below 0.02); clearly harmful on 1–3 |
| H-build: off − entry | +0.008 / +0.009 / +0.005 | +0.009 / +0.009 / +0.004 | no material contribution (as in Phase 8) |
| H-mark: marked − entry | +0.004 / +0.005 / +0.001 | +0.006 / +0.003 / +0.002 | no material effect |

**The predictions recorded before the run all held:** *marked* behaves like *entry* (Claim 1 and Claim 2 pass, A1 fails), and H-mark shows no material effect.

## 2. What the fourth condition shows

- Resetting the bank at every family start that the stream itself announces keeps both benefits on all three seeds:
  - the cross-family benefit (Claim 1: 3 of 4 classes, gain beyond AGOP's +0.082 to +0.097);
  - the within-family benefit (Claim 2 at 20 and 60 family examples).
- Neither the reset on entry alone nor the bank switched off does both on all three seeds.
- The rule uses only the announcement tokens the network already receives. It is still imposed by the experimenter, and it is unavailable when switches are unannounced: there, *marked* equals *normal* by construction.
- Resetting at every family start during the history does not degrade the Q the history writes (H-mark ≤ 0.005).

## 3. Absolute errors at first contact (averages of seeds 0–2)

| Learner | Examples 1–3 | Examples 1–10 |
|---|---|---|
| Oracle | 0.572 | 0.387 |
| AGOP, 48 same-world tasks | **0.656** | 0.503 |
| N7, no experience | 0.694 | 0.595 |
| Q7, 48 same-world tasks, entry | 0.699 | **0.462** |
| Q7, 48 same-world tasks, marked | 0.702 | 0.465 |
| Q7, 48 same-world tasks, off | 0.706 | 0.469 |
| Fresh GP, no experience | 0.710 | 0.561 |
| Q7, 48 same-world tasks, normal | 0.754 | 0.485 |
| Q7, no experience | 0.844 | 0.691 |

Within the family (examples 1–3): at n_t = 4, *marked* 0.591 and *normal* 0.598 against AGOP 0.657; at n_t = 12, *marked* 0.505 and *normal* 0.494 against AGOP 0.658. *off* stays at 0.69–0.70.

## 4. Variation across world sets (worth stating)

On these worlds the *normal* condition comes closer to passing Claim 1 than on the Phase 8 worlds. S1 passes on all three seeds and B1 on two, against S1 2 / 2 / 2 and B1 failing on all three in Phase 8. H-carry on examples 1–10 also falls below its threshold on two seeds. The sign and size on examples 1–3 are stable across both world sets (+0.05 to +0.07), and so are every conclusion in section 2 and every verdict for *entry*, *off* and *marked*. So the magnitude of the harm from carrying the bank, averaged over a whole first task, depends on the evaluation worlds. The early harm does not.

## 5. Phase 9 branch selection

Mechanical, by the rule fixed in the plan before this result: *marked* passes Claim 1 and Claim 2 on all three seeds → **Branch A** (the learned autonomous gate), recorded in `research/rsi_phase9_plan.md` at 02:31.

## 6. The diagnostic (reported separately)

See section 7, added when the diagnostic run is complete.
