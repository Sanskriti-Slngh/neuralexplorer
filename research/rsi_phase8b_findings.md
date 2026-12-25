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

See section 7, added when the diagnostic run was complete (04:26).

## 7. Diagnostic: does it matter *where* the bank is reset? (separate; enters no verdict and no branch decision)

Run 02:28–04:26, 9 jobs plus references, 0 failed. Worlds `var9` (never used before), N = 300 streams per class, family lengths in the history uniform on 2–6 per stream. Full output: `results/rsi/p8b/diag/report.txt` (`p8b_diag_report.py`).

**The design did what it was meant to.** Periodic resets (every 4 positions, random phase) fell on a genuine boundary 20.7% of the time and on the target entry 25.8%; random resets (matched count, 12.4 per stream) 21.1% and 20.2%. So periodic resets cannot track genuine boundaries better than chance. Periodic and random reset the bank 3.0 and 2.5 times inside the 12-task target family; genuine never does.

### 7.1 Pre-registered comparisons (trained Q7, same-world history, announced; seeds 0 / 1 / 2)

| | n_t = 0, ex. 1–3 | n_t = 0, ex. 1–10 | n_t = 4, ex. 1–3 | n_t = 12, ex. 1–3 |
|---|---|---|---|---|
| D1 genuine − none | **−0.098 / −0.111 / −0.099, lower** | **−0.032 / −0.043 / −0.037, lower** | −0.015 / −0.013 / −0.015, neither | −0.008 / +0.009 / −0.001, neither |
| D2 genuine − periodic | −0.019 / −0.022 / −0.022, neither | −0.004 / −0.008 / −0.007, neither | **−0.056 / −0.053 / −0.052, lower** | **−0.139 / −0.150 / −0.144, lower** |
| D3 genuine − random | **−0.032 / −0.034 / −0.034, lower** | −0.011 / −0.015 / −0.012, neither | **−0.035 / −0.038 / −0.035, lower** | **−0.111 / −0.117 / −0.113, lower** |
| D4 periodic − random | −0.013 / −0.012 / −0.012, neither | −0.006 / −0.007 / −0.005, neither | +0.020 / +0.015 / +0.016, neither | **+0.028 / +0.034 / +0.031, higher** |

"Lower/higher" = by at least 0.02 with the paired interval excluding 0 on all three seeds. D2 at n_t = 0, examples 1–3, misses the threshold on seed 0 only (−0.019, interval [−0.027, −0.011]).

Unannounced (reported, not pre-registered): every D1–D3 cell is "lower" except D1 at n_t = 4 and 12. At first contact the genuine advantage roughly doubles (D1 −0.18 to −0.20, D2 −0.07 to −0.08, D3 −0.10 to −0.11 on examples 1–3).

### 7.2 What it shows

1. **Where the reset falls matters, not just how often.** With the same number of resets, genuine beats random everywhere on examples 1–3: by 0.03 at first contact, 0.04 after 4 target tasks and 0.11 after 12. Periodic resets, which are more frequent but land on boundaries only at chance rate, are no better than random at first contact and worse later.
2. **The reset helps in two separate ways.**
   - *At entry.* Clearing the bank when the new family starts removes the interference that carried slots cause at first contact (D1, n_t = 0).
   - *By not resetting inside a family.* This keeps the within-family accumulation. After 12 target tasks the genuine schedule (0.478) and no reset (0.478) are equal, while periodic (0.623) and random (0.592) lose most of the within-family gain (D2 and D3 at n_t = 12). D1 is "neither" there by construction, because genuine and none differ only in the history.
3. **Announcement already supplies much of the entry benefit.** Announced, periodic is within 0.02 of genuine at first contact. Unannounced, it is 0.07–0.08 worse. Without the mark the model has no other boundary signal, and a misplaced reset can't replace the genuine one.
4. **The carried bank without resets is harmful when the boundary is unannounced.** Δ = e(same48) − e(no history), examples 1–3:

| Schedule | Announced (seeds 0 / 1 / 2) | Unannounced |
|---|---|---|
| none | −0.024 / −0.011 / −0.023 | +0.062 / +0.077 / +0.063 (history hurts) |
| genuine | −0.121 / −0.121 / −0.122 | the same |

   With genuine resets, history helps by 0.12 with or without an announcement, because what transfers is the input metric Q. This agrees with Phase 8 Option A.
5. **N7 (bank, no Q) gets nothing from history once the bank is reset.** Under genuine resets, its same-world first-contact error is 0.687, equal to its no-history error. Carried without resets, its bank hurts (0.844 announced, 0.943 unannounced). The transferable part of the lifetime state is Q, not the bank.

### 7.3 Absolute errors (examples 1–3, averages of seeds 0–2, announced, same-world history)

| | n_t = 0 | n_t = 4 | n_t = 12 |
|---|---|---|---|
| AGOP | 0.650 | 0.650 | 0.652 |
| fresh GP | 0.707 | – | – |
| oracle geometry | 0.568 | – | – |
| Q7 genuine | 0.684 | 0.576 | 0.478 |
| Q7 none | 0.787 | 0.590 | 0.478 |
| Q7 periodic | 0.705 | 0.629 | 0.623 |
| Q7 random | 0.718 | 0.612 | 0.592 |
| N7 genuine | 0.687 | 0.636 | 0.561 |

Over examples 1–10 at first contact: Q7 genuine 0.461, none 0.499, periodic 0.468, random 0.474; AGOP 0.496 and fresh GP 0.556 on the same `var9` worlds.

**Even with oracle resets, Q7 does not beat AGOP on the first three examples of a new family** (0.684 against 0.650). It beats AGOP after a few tasks in the family (0.576 at n_t = 4) and over examples 1–10. This is the A1 gap again: a better reset policy alone does not close it.

### 7.4 Consequence for Phase 9 (stated, not acted on beyond what was pre-registered)

The genuine schedule uses privileged boundary information, so it is a reference, not a mechanism. The diagnostic says what an autonomous gate would have to reproduce: reset (or bypass the bank) at a genuine switch, without resetting inside a family. Rate-matched resets placed blindly do not get there. This is the target the Branch A learned gate is measured against: the `oracle` schedule in Phase 9.
