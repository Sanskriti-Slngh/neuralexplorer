# draftonrsi — speculative RSI: dataset preparation (Task 1)

New, self-contained project. The earlier RSI project (`experiments/rsi`, `research/rsi_*`,
`results/rsi`) is untouched. No neural architecture is implemented or trained here.

Dataset **srsi-arctgi-v1**: 19,400 episodes from 24 ARC-TGI generators in three categories
(ARC-Mini → ARC-AGI-1 → ARC-AGI-2). See [reports/REPORT.md](reports/REPORT.md).

## Setup

```bash
git clone https://github.com/Omega-Reasoning/ARC-Task-Generators-Inventory third_party/arc_tgi
git -C third_party/arc_tgi checkout a614132ff5b2cb3628063d541e7cbd74a2cd2edb
uv venv --python 3.12 .venv
uv pip install --python .venv/bin/python numpy==2.6.0 scipy==1.18.1 matplotlib==3.11.2 shortuuid tqdm pytest
```
(`streamlit` from upstream `requirements.txt` is only for the upstream UI and is not installed.)

## Reproduce

```bash
.venv/bin/python scripts/scan_generators.py 40                       # stage 0: ARC-Mini scan
.venv/bin/python scripts/deep_scan.py                                # stage 0b: <=10x10 acceptance
.venv/bin/python scripts/scan_generators.py 20 ARC-AGI-1,ARC-AGI-2   # stage 0c: ARC-AGI scan
.venv/bin/python -m srsi_data.prepare                                # dataset -> data/arctgi_v1
.venv/bin/python -m srsi_data.audit --rebuild                        # audit -> reports/
.venv/bin/python -m pytest -q                                        # unit tests
```
`prepare --scale s` shrinks every split proportionally (budget fallback; not needed: ~25 CPU-s).

## Layout

| path | content |
|---|---|
| `srsi_data/tgi.py` | seeded wrapper around unmodified upstream generators |
| `srsi_data/selection.py` | frozen generator selection, split sizes, partitions, size policy |
| `srsi_data/prepare.py` | dataset preparation script |
| `srsi_data/loader.py` | loader: `Episode` (model-visible only), padding/masks, guarded targets, `Oracle` |
| `srsi_data/audit.py` | reproducibility, duplicates, overlap, degeneracy, inferability, shortcuts, separation |
| `data/arctgi_v1/public/` | model-visible grids (demos + query inputs) |
| `data/arctgi_v1/targets/` | query targets, non-sealed splits |
| `data/arctgi_v1/sealed/` | transfer targets + transfer seeds (sealed) |
| `data/arctgi_v1/privileged/` | research-only metadata (generator, family, seed, taskvars, difficulty) |
| `data/arctgi_v1/streams.json` | lifetime streams (blocked / interleaved) |
| `data/arctgi_v1/manifest.json` | split manifest: generator ids, families, seeds, rejections, file hashes |
| `data/scan/`, `data/reference/` | generator scans; official ARC-AGI-1/2 task-id lists (pinned commits) |
| `reports/` | report, audit.json, figures (2 examples per generator + difficulty distributions) |

## Access rules (enforced by the loader)

- `ARCData.episodes()` returns `Episode(uid, demos, queries)` only. No targets, no target shapes, no generator or seed.
- `training_targets()` works only for `(foundational, train)` and `(advanced, train)`.
- All other targets go through `Oracle.submit(uid, predictions)`. It scores first, allows one submission per episode, and returns targets only for `adapt` and `lifetime_prefix` episodes.
- `oracle("transfer")` needs `unseal="final-transfer-evaluation"`. Use it only for the final run.
- `research_metadata()` is for analysis. Never feed it to a model.
