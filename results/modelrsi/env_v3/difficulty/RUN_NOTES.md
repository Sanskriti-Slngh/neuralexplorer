# Environment v3 difficulty check: run notes

## Attempt 1 (2026-12-30 21:20–21:21): out of GPU memory, no results

- The check had been started with no other GPU process running. While it was running, the separate H2 session started its own inference work on the same Mac (`h2_supplement.py ask` and a Qwen `mrsi.llm` server). MLX shares unified memory, so the first concept (ops_1000) failed with `[METAL] Insufficient Memory`.
- 55.8 GPU-s were charged to this experiment's ledger (stage `ops_1000`) and stay charged against the 2,300 GPU-s cap. There is no `runs.jsonl` and no verdict; the report stage failed because there was no input.
- The partial trace `traces/ops_1000.jsonl.gz` is overwritten by the rerun (Recorder starts a clean trace). Logs are kept as `run_attempt1_oom.log` and `report_attempt1.log`.
- No criterion, threshold or task was changed. The rerun is the same preregistered check (PREREG.md unchanged) and starts after the H2 session confirmed that its GPU work had finished.
