# modelrsi

Can a system find better ways to learn, change its own learning mechanism, and then use the changed
mechanism to find further improvements? Task model: Qwen3-1.7B-Base (LoRA). Proposal model: Qwen3-1.7B.
This track is separate from `draftonrsi/` (own branch, data, ledger). Results: `../results/modelrsi/`.

| Task | Content | Status |
|---|---|---|
| H1 | Task environment, LoRA reasoner, exact evaluation, baseline learning curves | in progress |
| H2 | Generator: proposes changes to the learner and to its own proposal strategy | not started |
| H3 | Verifier: independent paired sequential evaluation, versioning, rollback | not started |
| H4 | Six-arm recursive experiment | not started |
| H5 | Transfer of the learned mechanism to a fresh model | not started |

## Layout
- `mrsi/tasks.py`: concepts (hidden rule plus invented names), 7 kinds in 3 families, exact verifiers
- `mrsi/model.py`: Qwen3 + LoRA on MLX: per-example losses, gradients, batched generation
- `mrsi/learner.py`: the learning mechanism, five hooks; this is what later tasks modify
- `mrsi/lifetime.py`: one online learning lifetime, learning curves, retention
- `mrsi/ledger.py`: GPU ledger with hard cap, crash-safe results
- `scripts/h1.py`: H1 stages; `scripts/audit_env.py`: shortcut audit

## Run
    python3.12 -m venv .venv && .venv/bin/pip install mlx==0.33.0 mlx-lm==0.32.2 numpy sympy pytest
    .venv/bin/pytest
    PYTHONPATH=. .venv/bin/python scripts/h1.py profile
