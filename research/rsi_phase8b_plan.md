# Phase 8b: the fourth bank condition and a reset-schedule diagnostic (pre-registered 2026-12-25 02:05, before any evaluation)

**Approved scope:** evaluation only on the existing Phase 7 checkpoints. Fresh worlds, all previous criteria unchanged. The additional diagnostic is reported separately. No training and no redesign in this phase. All earlier verdicts stand.

This file, the harness (`experiments/rsi/p8b_eval.py`, `p8b_tasks.py`, `p8b_refs.py`) and its tests (`test_p8b.py`, `results/rsi/p8b/tests.txt`, all pass) are committed before any network is evaluated on the worlds named below. The tests ran only on the already-seen `cross-rep8` worlds and on development variable streams (`var-dev`).

## 1. Main evaluation: the fourth condition, criteria unchanged

**The fourth condition, *marked*.** The bank (A, B, mu, Sig, n, age, logpi) is reset at every family start that the stream itself marks: each family start in the 48-task history, and the entry to the held-out family. Q, Macc and N are carried as written. The marks are the announcement tokens the network already receives as input, so the rule uses no information the network does not see. In unannounced streams there are no marks, so *marked* is identical to *normal* by construction (test 2a). This is reported, not counted as a result.

- **Paired conditions:** the three Phase 8 conditions (normal, entry, off) are re-run with it on the same fresh worlds, so every comparison is paired. One harness computes all four. Test 1: it reproduces the stored Phase 8 normal / entry / off results exactly, on 76 of 76 tensors.
- **Worlds:** a fifth independent set, `RSI_CROSS_TAG=cross-rep9`, with references rebuilt on it. Test 7: independent of every earlier set.
- **Networks:** Q7, Q7r, N7 and untrained Q7 at seeds 0, 1, 2, plus trained Q7 on the training classes as targets (no rule).
- **Statistics and rules:** exactly `research/rsi_phase8_plan.md` sections 2, 3 and 5, applied to all four conditions. Claim 1 (S1, B1), Claim 2 (R1–R7), Claim 3 (T1–T8), A1 and the verdict ladder are unchanged. Each seed is judged separately, and a claim holds only if it holds on all three.
- **Bank comparisons:** H-carry and H-build as in Phase 8 section 4, plus one new comparison:
  - **H-mark:** e(same48, marked) − e(same48, entry), at n_t = 0, primary on examples 1–10. Both start the held-out family with an empty bank. They differ only in the Q written by a history whose bank was reset at every family start, against kept throughout. Same thresholds: ≥ +0.02 with the interval excluding 0 on all three seeds means the per-family resets degrade Q; ≤ −0.02 means they improve it; otherwise no material effect.

**What *marked* can and cannot establish (fixed now):** a rung-1 result in *marked* would show that the existing network, with the bank reset at the family starts its own input announces, reaches the goal standard at first contact. The reset rule is imposed by the experimenter, not learned. It depends on announcements, which are absent in unannounced streams. The update form is hand-designed, and there is one level of self-modification. It would not be a demonstration of recursive self-improvement.

**Predictions recorded before the run:** given H-build in Phase 8, *marked* behaves like *entry*: Claim 1 passes, Claim 2 passes, A1 fails, and H-mark shows no material effect.

## 2. Phase 9 branch-selection rule (fixed now, before the result exists)

Phase 9 (authorised 2026-12-25) has two branches. The choice is made mechanically from the MAIN evaluation above:

- **Branch A** (build a learned autonomous gate) **if, in the *marked* condition, announced, Claim 1 (S1 and B1) passes on all three seeds and Claim 2 passes on all three seeds.** That is, resetting at genuine family boundaries preserves both the cross-family and the within-family benefit.
- **Branch B** (investigate the starting learner) otherwise.

The diagnostic in section 3 does not enter this decision. A1 and Claim 3 do not enter it either; they are what Phase 9 tries to improve.

## 3. Additional diagnostic (separate; enters no verdict and no branch decision)

**Question:** does resetting at *genuine* boundaries matter, or would any reset at a similar rate do as well?

- **Streams:** `p8b_tasks.cross_streams_var`, which is `cross_streams` with variable family lengths in the history. Each stream draws its own lengths uniformly on {2, …, 6} (mean 4, as the fixed length of the original), so boundaries fall at unpredictable positions. Family kinds are drawn as in the original, and the held-out target family is unchanged. Worlds: `var9`, never used before; references rebuilt on these streams.
- **Schedules,** each a set of lifetime positions 1–60 before which the bank is reset (positions 48–59 are the target tasks; the probe after n_t target tasks is at 48 + n_t):

| Schedule | Where resets fall | Resets per stream (development streams) | At a genuine boundary | At the target-family entry |
|---|---|---|---|---|
| none | nowhere | 0 | – | never |
| genuine | at every genuine family start, including the target entry | 12.4 | 100% | always |
| periodic | every 4 positions, random phase per stream | 15 | about 21% | about 25% |
| random | the same number as genuine in that stream, at random positions | 12.4 | about 22% | about 22% |

Schedules are drawn with the stream generator, so they are identical for every arm.

- **Networks:** Q7, N7, untrained Q7 at seeds 0, 1, 2. Histories: none, 48 same-world, 48 different-world. n_t = 0, 4, 12. Announced and unannounced.
- **Pre-registered comparisons,** on trained Q7, each seed separately, same-world history, announced:

| | Comparison | Cells |
|---|---|---|
| D1 | genuine − none | n_t = 0 (examples 1–3 and 1–10), n_t = 4 and 12 (examples 1–3) |
| D2 | genuine − periodic | same |
| D3 | genuine − random | same |
| D4 | periodic − random | same |

Each is summarised as "lower error by ≥ 0.02 with the interval excluding 0 on all three seeds", "higher by ≥ 0.02 on all three", or neither. Also reported: Δ = e(same48) − e(no history) and absolute errors per schedule against AGOP and the fresh GP; within-family error at n_t = 4 and 12 under each schedule (resets inside a family discard its accumulation); N7 and untrained Q7 under each schedule; unannounced cells.

## 4. Compute

Main: 15 jobs, about 630 CPU-s each (757 s for the training-class job). Diagnostic: 9 jobs. Five at a time on the laptop CPU under the runner's thermal and battery guard: about one hour.

## 5. After the run

Apply the rules as written. Report all four conditions and the diagnostic separately. Record the branch the rule selects, commit and push, then proceed to the Phase 9 pre-registration for that branch.
