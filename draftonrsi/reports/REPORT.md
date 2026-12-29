> **Superseded for the revised protocol by [REPORT_v2.md](REPORT_v2.md) (dataset srsi-arctgi-v2, Task 1B).** This v1 report and its data (`data/arctgi_v1`) are preserved unchanged for reproducibility.

# Task 1 report: ARC-TGI dataset for speculative RSI (srsi-arctgi-v1)

Date: 2026-12-28. No models were built or trained. CPU only. Total compute was about 10 CPU-minutes and about 25 minutes elapsed, against a cap of 1 CPU-hour and 60 minutes. The scans, five full generations, three audits (each with a full rebuild) and the tests are all included in that total.

**Scope change during the task.** The first brief asked for 24 ARC-Mini generators. The updated brief asked for the three ARC-TGI categories, used as follows:
- ARC-Mini for foundational pretraining.
- ARC-AGI-1 for advanced pretraining, plus held-out ARC-AGI-1 families for lifetime adaptation.
- Held-out ARC-AGI-2 families for transfer.

The updated brief gave no new counts, so the original split sizes are kept and mapped onto these roles. The target total of 19,400 episodes was met exactly.

## 1. Upstream and environment

- **ARC-TGI:** `a614132ff5b2cb3628063d541e7cbd74a2cd2edb` (2026-08-08), cloned to `third_party/arc_tgi`, which is git-ignored. The code is used unmodified.
- **Python:** 3.12.13, in the isolated environment `draftonrsi/.venv`. Packages: numpy 2.6.0, scipy 1.18.1, matplotlib 3.11.2, shortuuid, tqdm and pytest. Upstream's `streamlit` dependency is only for its UI, so it is not installed.
- **Official ARC task-id lists:** used to check category overlap and stored in `data/reference/arc_task_ids.json`. Sources: `fchollet/ARC-AGI@399030444e0a` (800 tasks) and `arcprize/ARC-AGI-2@f3283f727488` (1,120 tasks).
- **Paper (arXiv:2603.05099):** gives no ARC-Mini difficulty labels, no primitive taxonomy and no seeding protocol. It lists shortcut and ambiguity checks as future work. Every difficulty measure below is therefore derived by us.

## 2. Generator inventory (all generators scanned)

| category | generators | families | clean in scan | can fit ≤10×10 | notes |
|---|---|---|---|---|---|
| ARC-Mini | 180 | 170 (variants `_1`, `-new`) | 179 (1 timeout) | 89 (91 never fit in 40 draws) | most draw grid sizes from 7–30 |
| ARC-AGI-1 | 300 + 1 not loaded | 300 | 299 (`681b3aeb` timeout) | 55 fit ≥25% of the time | `Taske8593010.py` (capital T) is skipped by the loader |
| ARC-AGI-2 | 66 | 66 | 65 (`1a6449f1` raises) | 8 | **46 of 66 are ARC-AGI-1 tasks** (official ids); only 20 are ARC-2-only |

ARC-AGI-2's public training set contains 773 of the 800 ARC-AGI-1 tasks. Four ARC-AGI-2 generators even share a task hash with an ARC-TGI ARC-AGI-1 generator (`00576224`, `0962bcdd`, `0a938d79`, `150deff5`). For that reason, transfer uses only ARC-2-only tasks, and families are keyed by ARC task hash across both ARC-AGI categories.

## 3. Selection (24 generators, family-disjoint across splits)

| split | category | generator | primitive (research-only tag) | official ARC membership |
|---|---|---|---|---|
| foundational | Mini | `bNToUif2Y2QempJv3jPMba` | spatial: rotate 90° + colour remap | – |
| foundational | Mini | `TKboHv7Euxfcxf3HzF8JPB` | spatial: downscale 2×2 → cell | – |
| foundational | Mini | `QBfDBScsibpM2ASDDAHZE` | object: recolour by colour mapping | – |
| foundational | Mini | `4odGuajvdxnCdJktv8MqgL` | object: each cell → plus shape | – |
| foundational | Mini | `fGQvY4ECGiqPNkpCgwjFqj` | pattern: diagonal rays until blocked | – |
| foundational | Mini | `efuWq63Q4GHkkWrXtaWurn` | pattern: concentric-square fill | – |
| foundational | Mini | `BmszN4FfYKKSiswJRzvBeQ` | relational: row majority colour → column | – |
| foundational | Mini | `QyGcGH5Y2igBpVBj6GXZ99` | relational: recolour row by cell count | – |
| advanced | AGI-1 | `2072aba6` | spatial: ×2 upscale with checker | ARC-1 eval |
| advanced | AGI-1 | `0520fde7` | relational: AND of two panels | ARC-1 train |
| advanced | AGI-1 | `08ed6ac7` | relational: rank bars by height | ARC-1 train |
| advanced | AGI-1 | `7fe24cdd` | spatial: rotational 2×2 tiling | ARC-1 train |
| advanced | AGI-1 | `a61ba2ce` | object: assemble 4 corner pieces | ARC-1 train |
| advanced | AGI-1 | `d13f3404` | pattern: diagonal propagation | ARC-1 train |
| advanced | AGI-1 | `4093f84a` | object: move cells to a bar | ARC-1 train |
| advanced | AGI-1 | `f25fbde4` | object: crop + ×2 upscale | ARC-1 train |
| validation | AGI-1 | `9dfd6313` | spatial: transpose | ARC-1 train |
| validation | AGI-1 | `d2abd087` | object: recolour objects by size | ARC-1 train |
| lifetime | AGI-1 | `ce4f8723` | relational: OR of two panels | ARC-1 train |
| lifetime | AGI-1 | `e3497940` | spatial: fold halves and overlay | ARC-1 train |
| lifetime | AGI-1 | `f9012d9b` | pattern: periodic-pattern hole fill | ARC-1 train |
| transfer | AGI-2 | `17829a00` | object: move objects to same-colour boundary row | ARC-2 train only |
| transfer | AGI-2 | `1190bc91` | pattern + region: diagonal rays, then region flood-fill | ARC-2 train only |
| transfer | AGI-2 | `135a2760` | pattern: repair corrupted periodic patterns in frames | ARC-2 eval only |

Candidates were rejected on these criteria:
- copy-input shortcuts (`h9woyuLP`, `hnNKFsGw`, `ankHoMoA`)
- constant targets (`DKdeVpnU`)
- few unique targets (`9wpoCPn3`, `EHGJ82c2`)
- near-duplicate rules: only one member each of the column-fill, row-majority, cell-expansion and diagonal-extension clusters was eligible
- grids too large to sample cheaply

Two generators were replaced after generation exposed problems:
- `a3df8b1e`: only about 54 distinct episodes exist.
- `6HgqM5w6`: only about 666 distinct query pairs exist at ≤10×10, so 1,000 leak-free episodes are impossible.

## 4. Splits and episode counts (actual = target)

| split | category | generators × episodes | total | within-generator partition |
|---|---|---|---|---|
| foundational | ARC-Mini | 8 × 1000 | 8000 | 875 train / 100 held-out instances / 25 lifetime prefix |
| advanced | ARC-AGI-1 | 8 × 1000 | 8000 | same |
| validation | ARC-AGI-1 (held out) | 2 × 200 | 400 | 4 lifetimes × (30 adapt + 20 eval) |
| lifetime | ARC-AGI-1 (held out) | 3 × 500 | 1500 | 10 lifetimes × (30 adapt + 20 eval) |
| transfer | ARC-AGI-2 (ARC-2-only) | 3 × 500 | 1500 | 10 lifetimes × (30 adapt + 20 eval), **sealed** |
| **total** | | 24 | **19400** | |

Generalisation is measured at two levels:
- **New instances of a trained rule:** the `heldout_instances` partitions.
- **Entirely new families:** the validation, lifetime and transfer splits.

## 5. Representation and separation

Each episode keeps the upstream structure unchanged: 2–6 demonstration pairs and 1–3 query pairs from a single `create_grids()` call, never shuffled across tasks.

**Seeding.** Each episode's seed is `sha256("srsi-arctgi-v1|gen_id|attempt")[:4] & 0x7fffffff`. That seed is passed to both `random.seed` and `np.random.seed` before `create_grids()`.

**Storage.** Grids are stored ragged (flat int8 plus shapes and offsets). The loader pads them to a canvas you choose, filling with `-1`, and returns cell masks, true shapes and slot masks.

| layer | content | where |
|---|---|---|
| model-visible | demo in/out, query inputs, shapes, masks, opaque uid | `public/*.npz`, `Episode` |
| evaluation | query targets **and target shapes** | `targets/*.npz`; transfer in `sealed/` |
| privileged | generator id, family, primitive tag, seed, taskvars, difficulty features | `privileged/*.jsonl`, `manifest.json` |
| sealed | transfer targets, transfer seeds (seeds would regenerate targets) | `sealed/` |

Enforcement:
- **Opaque public files:** uids are hashes, and the public files are shuffled so episode order reveals no generator blocks. No public file or stream contains a generator name; the audit checks this.
- **Targets only for training partitions:** `training_targets()` refuses every partition except the two training partitions.
- **One-shot Oracle:** `Oracle` scores before revealing and allows one submission per episode. It returns targets only for adaptation and prefix episodes.
- **Sealed transfer:** opening transfer requires an explicit unseal phrase.
- **Integrity:** the loader verifies the SHA-256 of every file.

**Limits of this enforcement.** The enforcement is at the API and file-layout level, so the files remain readable on disk. Only `audit.py` unsealed transfer. It did so solely to score the fixed heuristics below and to render figures; nothing was selected or tuned.

**Not supplied:** reasoning traces, solution programs and verifiers. Upstream rule text and partially evaluated `transform_input` code are not stored with episodes, and the rule text is used only by the audit.

## 6. Lifetime protocol (`streams.json`)

Each lifetime runs in three phases:
1. **Prefix (familiar):** 40 `lifetime_prefix` episodes from the 16 pretraining families.
2. **Adaptation (unfamiliar):** 30 episodes from each held-out family. Each target is revealed only after the prediction is scored.
3. **Evaluation:** 20 fresh instances from each held-out family, scored without feedback.

There are two orderings of the adaptation phase, with matched exposure:
- **Blocked:** one family at a time, with the family order shuffled per lifetime.
- **Interleaved:** a random merge of the same episodes that keeps each family's internal order.

Prefix and evaluation are identical across the two orderings. Lifetimes are disjoint within a split, and the same structure exists for validation (4 lifetimes), lifetime (10) and transfer (10). The 400-episode prefix pool is shared across the three stream sets; these are training-family episodes that are not in the `train` partition.

## 7. Validation and audit (`reports/audit.json`)

| check | result |
|---|---|
| Reproducibility: regenerate 360 stored episodes from seed, fresh interpreter, `PYTHONHASHSEED=987654` | 0 mismatches |
| Reproducibility: full rebuild with `PYTHONHASHSEED=13`, compared array by array | 17/17 files identical |
| Duplicate episodes within or across splits | 0 / 0 |
| Query pair shared across splits; any pair shared across splits | 0 / 0 (20 query *inputs* recur across splits with different rules and targets, so they are not a leak) |
| Instance memorisation within a generator (query pair reappears as any pair) | 0 (guarded at generation, see blocker 3) |
| Invalid values, empty grids, identity episodes, target = query input | 0 everywhere (rejected at generation) |
| Ambiguity: alternative taskvars of the same generator that fit all demos but give a different query output (30 episodes × 40 alternatives per generator) | 0 of 720 |
| Family overlap across splits | none |
| Guards (eval and held-out targets blocked, transfer sealed); streams (matched, disjoint) | all pass |
| Unit tests (`tests/test_dataset.py`) | 13/13 pass |

Rejections at generation, per reason, are listed per generator in `manifest.json`:
- ARC-Mini `too_large`: 3–18k per generator. Acceptance under the size cap is 5–25%.
- `query_input_in_demos`: 910 for `2072aba6`.
- `query_pair_reused_within_generator`: 1,357 for `efuWq63Q`.

**Shortcut baselines.** These are exact match on all evaluation-type partitions, maximum over generators. None of them learns anything.

| split | copy input | last demo out | modal demo out | constant fill | colour map | train lookup | global template |
|---|---|---|---|---|---|---|---|
| foundational | 0 | 0 | 0 | 0 | **1.00 (`QBfDBScs`)** | 0 | 0 |
| advanced | 0 | .02 | .03 | .03 | 0 | 0 | .02 |
| validation | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| lifetime | 0 | .018 | .026 | .026 | 0 | 0 | .002 |
| transfer | 0 | 0 | 0 | 0 | 0 | 0 | 0 |

`QBfDBScs`'s rule *is* a colour mapping, so the colour-map heuristic is the correct solution rather than a leak. It is the easiest foundational family. The small non-zero values come from `f25fbde4` and `f9012d9b`, which have small output spaces and frequent single-colour targets: 327 of 8,000 and 238 of 1,500 targets respectively.

**Semantic overlap.** I read the upstream rule text of all 24 generators and also ran a TF-IDF screen over it. Different ids do not guarantee different primitives, and these pairs share primitives:
- Panel boolean: `0520fde7` AND (advanced) and `ce4f8723` OR (lifetime). This is intentional: it gives the lifetime a "related family" condition.
- Periodicity inference: `f9012d9b` (lifetime) and `135a2760` (transfer). This is near transfer, so analyse it separately.
- Move objects until contact: `4093f84a` (advanced) and `17829a00` (transfer). Also near transfer.
- Diagonal rays: `fGQvY4EC` (Mini), `d13f3404` (advanced) and the first stage of `1190bc91` (transfer).
- Scaling: `TKboHv7E` (Mini ↓), `2072aba6` and `f25fbde4` (advanced ↑).
- Geometric remap: `bNToUif2` (Mini, rotation), `7fe24cdd` (advanced, rotational tiling), `9dfd6313` (validation, transpose) and `e3497940` (lifetime, fold).
- Recolour by rule: `QBfDBScs` and `bNToUif2` (Mini), `08ed6ac7` (advanced), `d2abd087` (validation).
- Row statistics: `BmszN4Ff` and `QyGcGH5Y` (both foundational).

The highest TF-IDF pair, `d2abd087` vs `17829a00` (0.61), is lexical overlap only ("objects", "colour") with different rules. No two selected generators implement the same rule.

## 8. Statistics and difficulty variation

| split | max side (min–max) | visible cells p10 / p50 / p90 | objects in query p10 / p50 / p90 | demos | shape-changing |
|---|---|---|---|---|---|
| foundational (Mini) | 5–10 | 220 / 392 / 810 | 1 / 3 / 20 | 2–6 | 25% |
| advanced (AGI-1) | 5–21 | 234 / 729 / 1664 | 1 / 4 / 8 | 3–6 | 75% |
| validation (AGI-1) | 7–20 | 264 / 406 / 3179 | 3 / 4 / 8 | 3–6 | 0% |
| lifetime (AGI-1) | 6–15 | 199 / 412 / 885 | 3 / 9 / 19 | 3–6 | 100% |
| transfer (AGI-2) | 7–30 | 567 / 1575 / 3571 | 5 / 7 / 13 | 2–6 | 0% |

Category medians rise from Mini through ARC-AGI-1 to ARC-AGI-2 on every axis; see `figures/difficulty_distributions.png`. Within each generator, difficulty varies through its native parameters:
- grid size, for example `1190bc91` from 7 to 30 and `a61ba2ce` from 5 to 20
- object count, for example `BmszN4Ff` from 15 to 35
- number of demonstrations

Each episode carries research-only difficulty features: max side, visible cells, target cells, query objects, colours, demo count, demo change fraction, shape change, and a size tertile within its generator. These features support efficiency-versus-complexity analyses.

**Examples.** `figures/<split>__<generator>__{easy,hard}.png` holds two examples per generator (48 files), taken at the 10th and 90th percentile of visible cells. Targets are drawn and labelled "target (hidden)".

## 9. Blockers, deviations and caveats

1. **Grid-size policy differs by category.** Only ARC-Mini is held to ≤10×10, by rejection sampling whole episodes with no resizing or cropping. ARC-AGI-1/2 keep their native sizes up to 30, ARC's own limit. Only 8 of 65 clean ARC-AGI-2 generators ever fit 10×10, and a size filter would remove the difficulty variation this dataset is meant to keep. Generators with smaller native sizes were preferred, and the loader pads to whatever canvas is requested.
2. **Rejection sampling changes the distribution.** Conditioning on ≤10×10, on the query input not appearing among the demos, and on unique query pairs changes each generator's instance distribution but not its rule. Acceptance is as low as 5% (`QyGcGH5Y`, `4odGuajv`).
3. **Small instance spaces leaked instances.** In the first build, 47% of `6HgqM5w6` held-out queries and 32% of `7fe24cdd` held-out queries were solvable by lookup in their own training partition. Generation now rejects any episode whose query pair appears as any pair of another episode in the same generator. `6HgqM5w6` was replaced because it could not meet this condition.
4. **ARC-AGI-2 in ARC-TGI is mostly ARC-AGI-1 tasks.** Transfer uses ARC-2-only tasks, but only 20 such generators exist, and most are large (median max side 20–30).
5. **`efuWq63Q` has no size variation under the cap.** Every accepted episode has a 9×9 largest grid, so its variation is structural only (colours and nesting).
6. **The ambiguity test is partial.** It covers only the generator's task variables. Per-pair hidden variables and human-level alternative hypotheses are not tested, so "inferable from demonstrations" is established only inside each generator's own hypothesis space.
7. **Upstream defects (not fixed, not used):**
   - `ARC-Mini/taskjonFUmqw` and `ARC-AGI-1/681b3aeb` hit timeouts.
   - `ARC-AGI-2/1a6449f1` raises `IndexError`.
   - `Taske8593010.py` is skipped by the loader's case-sensitive glob.
8. **Enforcement is not cryptographic.** It is API-level, plus file layout and hashes. Downstream code must go through `ARCData`/`Oracle`.
9. **Validation and lifetime share a category.** Both are held-out ARC-AGI-1 families; validation is for update and hyperparameter selection, lifetime is for measurement.
