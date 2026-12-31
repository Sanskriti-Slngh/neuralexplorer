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
