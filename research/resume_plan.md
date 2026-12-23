# Interrupt-and-resume: does the problem exist?

Written 2026-12-19, before any result. Changes after the pilot are logged at the bottom.

## Question
Do networks that can run each computation alone fail when several computations are interleaved,
and is that failure left unsolved by consistency objectives and simple checkpointing?

## Benchmark
One token = one operation on one thread. A thread starts with m random symbols (from 5) and each operation applies a
fixed permutation from S5 to all m. The model must output the thread's exact state after each operation.
Thread depth is 15 operations. Sequence length is 128. Thread ids are drawn from a pool of 32.

| Variable | Manipulation | Held fixed |
|---|---|---|
| Interruptions | 8 threads, run length 16 / 8 / 4 / 2 / 1 (7 to 127 switches) | the operations themselves, K, length, depth |
| Concurrent computations | K = 1 / 2 / 4 / 8, freed slots become filler | the target's operations and their positions |
| Suspension time | one gap of 0 / 14 / 28 / 56 / 112 tokens in mid-thread | depth, length, end position |
| Intervening work | gap holds filler / easy (commuting) / hard operations | target operations and positions |
| State size | m = 1 / 4 / 16 symbols (2.3 / 9.3 / 37 bits) | operation tables, so difficulty per step |

Training covers K = 1-8 and mixed schedules, so these tests are in range. K = 16 at length 256 is extrapolation and is reported apart.

## Models
tf (8 layers), loop (weight-tied, 2 layers x 8), serial (4-layer loop, one operation per loop, execution loss only),
serial_cs (same + wait/hold consistency with noise, adapted from Wang et al. 2612.15632), gru (one state vector),
slots (GRU + learned addressing into 33 slots), oracle (GRU state saved/restored by thread id), scratch (4-layer
transformer that writes each state back into its context).

## Decision rule
Accuracy = exact state after operation 15. Three seeds at m = 4.
- **Competent:** at least 95% on the uninterrupted thread (gap 0).
- **Collapse:** a competent model loses at least 20 points from run length 16 to run length 1, in every seed.
- **Solved:** serial_cs, slots or scratch is competent, loses at most 2 points on the same comparison and
  scores at least 95% at run length 1, in every seed.
- **Continue** only if tf, loop, serial or gru collapses and nothing solves it. Otherwise **pivot**.
- The oracle isolates threads by construction, so it is a ceiling and does not count as evidence of a solution.
- A model that is not competent says nothing about interruption.

## Change log
- 2026-12-19, pilot at 2,000 of 20,000 steps (seed 100, not used in the results): gru, slots, oracle and scratch settings frozen as written and
  their seeds 0-2 submitted. tf, loop, serial and serial_cs were not yet competent, so their settings are still open. Decision rule unchanged.
- 2026-12-19, pilot at 8,000-16,000 steps: **decision rule corrected.** "Solved" had no accuracy floor, so a model failing on both schedules
  would have passed (serial_cs was near 0% on both at the time). Added the 95% floor at run length 1. This makes "solved" harder to reach.
- Same time: tf, loop, serial and serial_cs frozen with 40,000 steps instead of 20,000, because they were still improving. Other settings unchanged.
  gru and slots stay at 20,000: their accuracy at run length 1 had been flat since step 4,000.
- State-size runs (m = 1 and 16, one seed): gru, slots, scratch, tf, loop.
- After the main results: unplanned follow-up checks added in diagnose.py (slot sharing, loop count and long pauses for serial_cs, distance vs
  other threads beyond the training range for tf). They explain results and do not feed the decision rule. Findings: resume_findings.md.
