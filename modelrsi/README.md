# modelrsi

Can a system find better ways to learn, change its own learning mechanism, and then use the changed
mechanism to find further improvements? Task model: Qwen3-1.7B-Base (LoRA). Proposal model: Qwen3-1.7B.
This track is separate from `draftonrsi/` (own branch, data, ledger). Results: `../results/modelrsi/`.

| Order | Task | Content | Status |
|---|---|---|---|
| 1 | H1 | Task environment, weight-only learner, baseline learning curves | done: [fails C1](../results/modelrsi/h1/REPORT.md) (2 of 7 kinds reach 0.70) |
| 2 | H1b | Hand-built weight-only, harness-only and combined systems | approved (lean); [preregistered](../results/modelrsi/h1b/PREREG.md); blocked, because H1 failed C1 |
| 3 | H3 | Independent verifier, versioning, rollback | [plan](docs/H3_PLAN.md) approved, non-GPU part in progress; certification uses [environment v2](../results/modelrsi/env_v2/PREREG.md) |
| 4 | H2 | Typed generator: planted faults, then natural failures | after H3 |
| 5 | H4 | Six-arm recursive experiment | not started |
| 6 | H5 | Transfer of the learned mechanism to a fresh model | not started |

Architecture and claim levels: [docs/TYPED_MODIFICATION_PROPOSAL.md](docs/TYPED_MODIFICATION_PROPOSAL.md).

## Layout
- `mrsi/tasks.py`: concepts (hidden rule plus invented names), 7 kinds in 3 families, exact verifiers
- `mrsi/model.py`: Qwen3 + LoRA on MLX: per-example losses, gradients, batched generation
- `mrsi/learner.py`: the learning mechanism, five hooks; this is what later tasks modify
- `mrsi/lifetime.py`: one online learning lifetime, learning curves, retention
- `mrsi/record.py`: full trace of every answer, update and end-of-concept adapter
- `mrsi/verify/`: independent verifier (H3): typed edits, version store, sequential tests, separate process
- `mrsi/ledger.py`: GPU ledger with hard cap, crash-safe results
- `scripts/h1.py`: H1 stages; `scripts/audit_env.py`: shortcut audit

## Run
    python3.12 -m venv .venv && .venv/bin/pip install mlx==0.33.0 mlx-lm==0.32.2 numpy sympy pytest
    .venv/bin/pytest
    PYTHONPATH=. .venv/bin/python scripts/h1.py profile
