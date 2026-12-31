# Environment v3: audit and difficulty check (written before either ran, 2026-12-30)

**Why v3.**
- v2 failed its difficulty check (D3, D4), and the [investigation](../env_v2/investigation/REPORT.md) found the causes.
- v2 (`tasks2.py`, `splits_v2.json`) and every v1/v2 result are unchanged. The v3 audit checks that v2's files match the hashes v2's own audit recorded (K14).

**Code.** `modelrsi/mrsi/tasks3.py` and `modelrsi/mrsi/splits_v3.json`, built by `scripts/env3_splits.py`. That builder is v2's builder with `tasks2` replaced by `tasks3` and nothing else changed.

## Changes from v2 (only what made v2 fail)

| Kind | v2 | v3 | Reason |
|---|---|---|---|
| Dynamic programming | w 1–6, c 1–12, d 0–7; lists 5–6 / long 8–9 | w 1–4, c 1–6 (v1), **d 0–3**; lists 4–6 / long 7–8 | Familiar valid .02 and 27 of 29 right answers lucky. d 0–3 keeps ≥ 25 behaviours per split: with v1's d = 0, only 14 in evaluation (build output) |
| Digit functions | Familiar 1 application; long 2 | Familiar **1–2** nested applications; long 3 | Composition was never trained |
| Sequences | Familiar 3–4 terms; long 6–7 | Familiar **3–5**; long 6 | Long is one step beyond training |
| Graph traversal | Familiar 5–6 nodes; long 8 | Familiar 5–6; long **7** | Smaller step beyond training |
| Math operations, pipelines, code | | Unchanged | |

**v3 split groups** (build output, before the audit):

| Kind | Train | Selection | Evaluation |
|---|---|---|---|
| Sequences | 963 | 850 | 437 |
| Digit functions | 954 | 977 | 449 |
| Graph traversal | 1,025 | 991 | 463 |
| Dynamic programming | 187 | 170 | 75 |

## Audit (CPU), `scripts/env3_audit.py`

- Checks K1–K13 are identical to v2's, plus K14: v2 unchanged.
- **Behaviour target:** 400 in selection and evaluation for every small kind, except **dynamic programming: 25**. Fixed now, before the audit. v1's simpler DP rules cannot supply 400. 25 exceeds the DP concepts any planned experiment draws from one split.
- **Pass:** all checks. A failure is fixed by changing the environment, never a threshold (v2's rule), and the audit is then rerun.

## Difficulty check (GPU), `scripts/env3_difficulty.py`

The v2 check unchanged except for the environment: 28 concepts (4 per kind), `train` split, seeds 1000–1003, H1's learner, 64 examples, 24 updates. Scored before training and every 6 updates; final adapter also scored with the arithmetic checker.

| | Criterion | Threshold (as v2) |
|---|---|---|
| D0 | Not known beforehand | Mean valid before training ≤ .05 |
| D1 | Learnable | Familiar valid ≥ .20 in ≥ 6 of 7 kinds |
| D2 | Room to improve | Mean familiar valid ≤ .85 and mean unseen valid ≤ .85 |
| D3 | Generalisation measurable | Unseen valid ≥ .05 in ≥ 4 of 7 kinds |
| D4 | Luck is rare | ≤ 15% of right answers have wrong working |

**Verdict rule (as v2):**

| Result | Consequence |
|---|---|
| All five pass | Validated |
| D1 or D3 fails | The kinds below threshold are named and left out of later decisions, provided ≥ 4 kinds with ≥ 1 per family remain; otherwise revise |
| D0, D2 or D4 fails | Revise |

**Also reported, no threshold:**
- unseen valid with the calculator, and the share of unseen failures that are arithmetic slips (execution vs generalisation);
- pair and long separately;
- per-kind differences from v2 above .15.

**Run conditions:**
- **Cap:** 2,300 GPU-seconds (approved).
- **Runs only when no other GPU experiment is running** (H2 first).
- **H1b does not start unless v3 is validated.**
