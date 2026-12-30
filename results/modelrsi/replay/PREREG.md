# Replay-enabled baseline (written before running, 2026-12-30)

**Purpose.** H1's learner kept about 1% of earlier concepts, so loss of retention could not be measured. Find a baseline that keeps enough to lose.

**Change.** After each concept its 64 training examples go into memory. A fixed share of every batch of 8 is then drawn at random from memory. Batch size
and update count stay as in H1, so replay costs no extra training compute but leaves less room for new examples.

**Tuning.** Shares 25% and 50% on one stream of 7 concepts whose behaviours were not used before. Chosen by mean accuracy over all 7 concepts at the end of
the stream.

**Confirmation.** The chosen share on H1's streams 0, 1 and 3, paired with H1's recorded runs (same concepts, order, tests and starting adapter).

| | Usable as a retention baseline if | Threshold |
|---|---|---|
| R1 | It keeps earlier concepts: familiar accuracy at the end, 18 concepts | at least 0.30 |
| R2 | Share of learned accuracy that is kept (end / when learned, familiar) | at least 0.60 |
| R3 | New learning is not sacrificed: familiar accuracy when learned, against H1 | lower by at most 0.10 |

All three are needed. If one fails, it is reported and the next step is proposed, not taken. Cap: 2,700 s.
