# Environment v2: why the difficulty check failed (D3, D4), and what a revision needs

**Status:** 2026-12-30. CPU only, from the recorded difficulty-check traces (`../difficulty/traces`), with no model and no training. Script: `modelrsi/scripts/env2_investigate.py`; numbers: `report.json`.

**The preregistered verdict stands: not validated.** By its own written consequence, the D4 failure requires a revision first, and D3, which leaves 2 kinds, would too. Nothing here changes `tasks2.py`, the splits, or the difficulty check.

**The regrade reproduces the preregistered numbers exactly:**
- 67 of 445 right answers are lucky (15.06%);
- only code (`kit`) and pipelines reach the D3 level of .05 on unseen problems.

## D4: lucky answers (limit 15%)

| Kind | Lucky / right |
|---|---|
| **Dynamic programming** | **27 / 29** |
| Graph traversal | 13 / 33 |
| Sequences | 14 / 45 |
| Math operations | 9 / 42 |
| Digit functions | 2 / 51 |
| Pipelines | 2 / 95 |
| Code | 0 / 150 |

**D4 fails because of one kind.** Without dynamic programming the share is **9.6%**; without dynamic programming and graph it is 7.0%. Dynamic programming is also at the floor on familiar problems (valid .02, against .49 in v1), so in v2 it is both unlearnable within the budget and the main source of luck.

## D3: generalisation (unseen valid ≥ .05 in at least 4 of 7 kinds)

Unseen valid is .75 for code, .37 for pipelines, and .00–.04 for the other five. The wrong unseen answers fail in three different ways:

| Kind | Main failure on unseen problems | Reading |
|---|---|---|
| Sequences | Arithmetic slip, 87 of 92 | **Execution.** The rule is probably known: with the calculator, unseen valid goes from .04 to .46 |
| Math operations | Arithmetic slip, 73 of 94 | **Execution:** .02 to .22 with the calculator |
| Digit functions | Stops after the first step (48) or arithmetic slip (48) | **Composition never trained.** Training never shows two nested steps, so repeating one cannot be learned from the data. Familiar valid is .51 |
| Graph traversal | Wrong working (46), stops early (49) | **Structure:** the traversal does not extend to larger graphs |
| Dynamic programming | Wrong working, 77 of 96 | Not learned even on familiar problems |
| Pipelines, code | Wrong working | Pass D3 |

**What "unseen" measures, then.** In v2 it mixes three things:
1. execution on longer arithmetic, which is a solver property, not learning;
2. extrapolation that the training data cannot teach (digit nesting);
3. real structural generalisation.

Only (3) is the transfer the experiments want to measure.

## What a revision (v3) needs

These are proposals only; nothing has been implemented. v2 stays frozen, and v3 would be a new file and a new preregistered difficulty check.

1. **Dynamic programming:** remove the added constant and restore v1's ranges, or replace the kind with another `algo` kind. Familiar valid must leave the floor.
2. **Train what is tested for composition.** Training should contain 1- and 2-step nesting, and "long" should mean one step more than any training example. The same applies to sequences and operations. Transfer then tests *extending* a seen structure, not inventing an unseen one.
3. **Separate execution from generalisation in the measurement.** Report unseen valid both plainly and with the calculator, and attribute the difference to execution. This matches the verifier's learning/execution split. Keep D3 on the plain score, but add the checked score as a diagnostic.
4. **Graph:** reduce the size jump between familiar and long problems, or accept graph as "familiar only" by the preregistered exclusion rule, which allows excluding kinds if at least 4 kinds with at least 1 per family remain.

**Validation:** a new difficulty check for v3, run like the v2 check: 28 concepts at the measured 67.8 GPU-s per concept, about **1,900–2,300 GPU-s**. It needs approval, and it must not run while another GPU experiment (H2) is running.
