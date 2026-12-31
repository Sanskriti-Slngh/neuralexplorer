# Environment v3 difficulty check: run notes

## Attempt 1 (2026-12-30 21:20–21:21): out of GPU memory, no results

- The check had been started with no other GPU process running. While it was running, the separate H2 session started its own inference work on the same Mac (`h2_supplement.py ask` and a Qwen `mrsi.llm` server). MLX shares unified memory, so the first concept (ops_1000) failed with `[METAL] Insufficient Memory`.
- 55.8 GPU-s were charged to this experiment's ledger (stage `ops_1000`) and stay charged against the 2,300 GPU-s cap. There is no `runs.jsonl` and no verdict; the report stage failed because there was no input.
- The partial trace `traces/ops_1000.jsonl.gz` is overwritten by the rerun (Recorder starts a clean trace). Logs are kept as `run_attempt1_oom.log` and `report_attempt1.log`.
- No criterion, threshold or task was changed. The rerun is the same preregistered check (PREREG.md unchanged) and starts after the H2 session confirmed that its GPU work had finished.

## Attempt 2 (2026-12-30 21:29–22:05): stopped by the cap, 27 of 28 concepts

- Ran after the H2 session confirmed that its GPU work had finished. No other GPU process ran.
- Completed 27 of the 28 preregistered concepts. The last, **kit_1003**, did not start: the ledger guard needs 130 GPU-s of headroom per concept, and 2,227 of 2,300 GPU-s had been spent, 55.8 of them by attempt 1.
- **No report has been run and no verdict recorded.** The preregistration specifies 28 concepts, and a verdict, once written, is never changed. No results were looked at before the decision on how to proceed, so that decision cannot depend on them.
- The cap was not extended. That decision is the user's: either approve more GPU-s for kit_1003 alone, or accept a 27-concept verdict as a documented deviation.

## Amendment (approved by the user, 2026-12-30): cap 2,300 → 2,400 GPU-s, kit_1003 only

- Approved: raise this check's cap from 2,300 to 2,400 GPU-s and run only the missing concept, kit_1003. The decision was made before any result of this check was looked at.
- The cap is changed only in the driver's ledger call (`scripts/env3_difficulty.py`). PREREG.md is unchanged. Criteria, thresholds, concepts and settings are unchanged.

## Attempt 3 and verdict (2026-12-30)

- Ran kit_1003 only (about 75 GPU-s). The total is 2,305 GPU-s, within the amended 2,400 cap. All 28 concepts are in place, and the report ran as preregistered.
- **Verdict: not passed** (`verdict.json`).

| Criterion | Result | Pass? |
|---|---|---|
| D0 | Valid before training 0.0 | yes |
| D1 | Familiar valid below .20 for graph (.135) and DP (.167): 5 of 7 kinds, 6 needed | **no** |
| D2 | Familiar .387, unseen .223 | yes |
| D3 | Unseen ≥ .05 in 5 kinds (ops, seq, pipe, graph, kit); v2 had 2 | yes |
| D4 | 22.5% of right answers lucky (119 of 529), above 15% | **no** |

- **Preregistered consequence:** D4 failed, so **revise**. H1b's gate (`h1b_headroom/calibration` requires `env_v3/difficulty`) stays closed.

### Exploratory (after the verdict; no bearing on it)

- **Lucky right answers by kind** (lucky / right): ops 15 / 43, seq 15 / 51, digits 6 / 38, pipe 8 / 101, graph 8 / 27, **DP 67 / 84 (80%)**, kit 0 / 185.
- **Without DP** the share is 11.7%. Without DP and graph it is 10.5%.
- The smaller DP ranges made right answers more common (answer .583), but mostly with wrong working (valid .167).
- **Unseen failures in math are mostly arithmetic slips:** ops 82 / 90, seq 86 / 87, digits 79 / 94. With the arithmetic checker, unseen valid rises to .979 for seq, .469 for digits and .333 for ops. So for these kinds, unseen performance measures execution more than generalisation.
