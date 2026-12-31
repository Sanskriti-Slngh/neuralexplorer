# modelrsi

Can a system find better ways to learn, change its own learning mechanism, and then use the changed
mechanism to find further improvements? Task model: Qwen3-1.7B-Base (LoRA). Proposal model: Qwen3-1.7B.
This track is separate from `draftonrsi/` (own branch, data, ledger). Results: `../results/modelrsi/`.

| Order | Task | Content | Status |
|---|---|---|---|
| 1 | H1 | Task environment, weight-only learner, baseline learning curves | done: [fails C1](../results/modelrsi/h1/REPORT.md) (2 of 7 kinds reach 0.70) |
| 1b | Baselines | [More data or more updates](../results/modelrsi/h1_diag/REPORT.md); [execution checking](../results/modelrsi/exec_check/REPORT.md); [replay](../results/modelrsi/replay/REPORT.md) | done: inconclusive; not adopted (fails E2); passes, usable as retention baseline |
| 1c | Audit | [Implementation audit](../results/modelrsi/audit/REPORT.md), [retention probe](../results/modelrsi/h1_probe/REPORT.md), [environment v2](../results/modelrsi/env_v2/REPORT.md) | done; v2 passes its 13 checks but [failed its difficulty check](../results/modelrsi/env_v2/difficulty/REPORT.md) |
| 2 | H1b | Hand-built weight-only, harness-only and combined systems | needs a new preregistration and an approved cost; not started |
| 3 | H3 | Independent verifier, versioning, rollback | [plan](docs/H3_PLAN.md) approved, non-GPU part in progress; measures learning, process, transfer, retention |
| 4 | H2 | Generator choosing among five categories: weights, memory, execution, learning procedure, itself | built, not run as a loop; Qwen3-1.7B [did not pass the diagnosis test](../results/modelrsi/h2/diagnosis/REPORT.md) |
| 5 | H4 | Main experiment: random, model, fixed and recursive proposers; learner, generator and recursive improvement reported separately | [draft design](docs/H4_PLAN.md) |
| 6 | H5 | Transfer of the learned mechanism to a fresh model | not started |

Architecture and claim levels: [docs/TYPED_MODIFICATION_PROPOSAL.md](docs/TYPED_MODIFICATION_PROPOSAL.md).

## Layout
- `mrsi/tasks.py`: concepts (hidden rule plus invented names), 7 kinds in 3 families, exact verifiers
- `mrsi/model.py`: Qwen3 + LoRA on MLX: per-example losses, gradients, batched generation
- `mrsi/learner.py`: the learning mechanism, five hooks; this is what later tasks modify
- `mrsi/lifetime.py`: one online learning lifetime, learning curves, retention
- `mrsi/record.py`: full trace of every answer, update and end-of-concept adapter
- `mrsi/verify/`: independent verifier (H3): typed edits, version store, sequential tests, separate process
- `mrsi/system.py`: runs a system description, i.e. every setting the generator may change
- `mrsi/measure.py`, `mrsi/grade1.py`: the four measurements; scoring by working
- `mrsi/tasks2.py`: environment v2 (`tasks.py` is v1 and frozen)
- `mrsi/ledger.py`: GPU ledger with hard cap, crash-safe results
- `scripts/h1.py`: H1 stages; `scripts/audit_env.py`: shortcut audit

## Run
    python3.12 -m venv .venv && .venv/bin/pip install mlx==0.33.0 mlx-lm==0.32.2 numpy sympy pytest
    .venv/bin/pytest
    PYTHONPATH=. .venv/bin/python scripts/h1.py profile
