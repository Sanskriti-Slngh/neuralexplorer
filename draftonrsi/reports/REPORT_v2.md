# Task 1B report: dataset srsi-arctgi-v2 for the revised RSI protocol

Date: 2026-12-28. No puzzles were constructed, no architectures implemented and no models trained. Dataset v1 (`data/arctgi_v1`, commit 88bfb54) is preserved byte-for-byte; the refactored code still rebuilds it identically (17/17 files). v1 results (`reports/REPORT.md`, `reports/audit.json`, `reports/figures/`) are unchanged.

**Compute (over budget).** This task exceeded its 1 CPU-hour cap.
- **Cause:** my first capacity scan had no per-generator CPU cap. I stopped it after about 10 minutes because I misread its spawned workers as hung.
- **First scan:** its 8 workers were probably busy throughout, an estimated **≤ ~80 CPU-min**. This was not measured, because it was stopped before it logged anything.
- **Everything else, measured:** about 15 CPU-min. That is the second, capped scan (~10 CPU-min), the v1 rebuild, v2 generation (100 CPU-s), the audit with full rebuild (~2.6 CPU-min) and the tests.
- **Total:** up to about 95 CPU-min. Elapsed time was about 30 minutes, within the 60-minute limit.
- **Fix:** generation now runs under a per-generator CPU cap (30 s, reported as a shortfall if hit) and a crash-safe executor.

## 1. Design and counts (actual = target: 45,000; no shortfalls)

| split | category | generators × episodes | total | within-generator structure | role |
|---|---|---|---|---|---|
| base | ARC-Mini ≤10×10 | 24 × 1000 | 24000 | 875 train / 100 held-out instances / 25 lifetime prefix | base reasoning, adaptive computation |
| metatrain | ARC-Mini ≤10×10 | 12 × 1000 | 12000 | same | generator + verifier meta-training |
| devval | ARC-Mini ≤10×10 | 4 × 250 | 1000 | 5 lifetimes × (25 adapt / 10 update-val / 15 eval) | development validation |
| rsi | ARC-AGI-1, native | 8 × 500 | 4000 | 10 lifetimes × (25 / 10 / 15) | autonomous RSI |
| inter_transfer | ARC-AGI-1, native | 4 × 250 | 1000 | 5 lifetimes × (25 / 10 / 15) | intermediate transfer |
| final_transfer | ARC-AGI-2-only, native | 6 × 500 | 3000 | 10 lifetimes × (25 / 10 / 15), **sealed** | final transfer |

- **ARC-AGI-1 is in no pretraining, meta-training or development partition.** The only trainable partitions are `base/train` and `metatrain/train`.
- **Families are disjoint across all six splits.** The one same-split variant pair is `BmszN4Ff` and `BmszN4Ff_1`, both in base (24 generators, 23 families).

**Preserved from v1.** Episode seeds use the v1 namespace, so a generator carried over from v1 yields the same episodes. 14,400 v2 episodes are identical to v1 episodes; each privileged row records its `v1_uid`.

| v1 → v2 | generators |
|---|---|
| all 8 v1 ARC-Mini → `base` | 8,000 episodes identical |
| v1 ARC-AGI-1 → `rsi` | 0520fde7, ce4f8723, 08ed6ac7, 7fe24cdd, d13f3404, 4093f84a, f25fbde4, f9012d9b |
| v1 ARC-AGI-1 → `inter_transfer` | 9dfd6313, d2abd087, e3497940, a61ba2ce |
| v1 ARC-AGI-2 → `final_transfer` | 17829a00, 1190bc91, 135a2760 |
| dropped | `2072aba6` (12 of the 13 v1 ARC-AGI-1 generators were needed; it had the heaviest rejection) |

**New generators:**
- 28 ARC-Mini: 16 in base, 12 in metatrain, 4 in devval.
- 3 ARC-2-only: `11dc524f`, `291dc1e1`, `18447a8d`, all confirmed absent from ARC-AGI-1 by the official task-id lists.

**Selection inputs** (`data/scan/`):
- **Leak-free capacity** under the exact production guards (`capacity.log`, 90 candidates). Every selected ARC-Mini generator reached ≥1,050 distinct, leak-free episodes at ≤10×10.
- **Rule text.** Within the ARC-Mini splits, near-duplicate rule clusters were kept inside training splits: column fill, row majority, cell stamping, diagonal fill, line extension.
- **Excluded for capacity:** for example `6HgqM5w6` (666 episodes), `9wpoCPn3` (6), `EHGJ82c2` (11), `Q7PVog2E` (26).
- **Excluded for copy shortcuts:** `h9woyuLP`, `hnNKFsGw`, `ankHoMoA`.

## 2. Representation, separation and the lifetime protocol

- **Unchanged from v1:** episode structure, ragged storage, loader masks, opaque uids, shuffled public files, the guarded `training_targets()`, the sealed directory with its unseal phrase, and SHA-256 integrity.
- **Final transfer** targets and seeds are in `sealed/`. Seeds are sealed too, because they would regenerate the targets.
- **Oracle feedback by partition (new in v2):**

| partition | returned to the learner after a prediction |
|---|---|
| `lifetime_prefix`, `adapt` | correctness and target |
| `update_val` | correctness only (for accepting or rejecting self-modifications) |
| `eval`, `heldout_instances` | receipt only. Scores come from `Oracle.report()` and only after `Oracle.close()`; the oracle then refuses further submissions. |

  Every episode can be submitted once.
- **Lifetime streams** (`streams.json`): each lifetime runs familiar prefix (40 base/metatrain episodes), then adaptation, then update-validation, then evaluation.
  - Adaptation comes in two orders with matched exposure. **Blocked** runs one family at a time, with the family order shuffled per lifetime. **Interleaved** is a random merge that keeps each family's internal order.
  - Update-validation and evaluation are fresh instances of the same families, identical in both orders.
  - This structure applies to devval, rsi, inter_transfer and final_transfer.
- **Generalisation** is measured at two levels: `heldout_instances` for new instances of a trained rule, and the held-out-family splits for new rules.

## 3. Near versus far transfer (`eval_subsets.json → transfer_classes`)

**Rule.** Each generator carries research-only primitive tags read from the upstream rule text; the first tag is its primary primitive. A family is **near** if its primary primitive is the primary primitive of any family that comes earlier in the curriculum (base → metatrain → devval → rsi → inter → final). Otherwise it is **far**. Shared secondary tags are listed as well.

| split | family | class | primary | shares primary with (earlier) |
|---|---|---|---|---|
| inter | `9dfd6313` transpose | near | geom | 7fe24cdd (rsi), 6gaAGVbc, bNToUif2 |
| inter | `d2abd087` recolour by size | near | recolour_prop | 08ed6ac7 (rsi), RCdwdHBG, YV6g77BS |
| inter | `e3497940` fold and overlay | near | symmetry | LXDLNHiR_1 (devval) |
| inter | `a61ba2ce` assemble corners | **far** | compose | – |
| final | `17829a00` move to boundary row | near | move | 4093f84a (rsi), P497R3Hy, Q27925pd |
| final | `11dc524f` move toward block | near | move | same as above |
| final | `1190bc91` rays then region fill | near | ray | d13f3404 (rsi) and 6 base ray families |
| final | `135a2760` repair periodic pattern | near | periodic | f9012d9b (rsi) |
| final | `18447a8d` pair puzzle pieces | near | compose | a61ba2ce (inter) |
| final | `291dc1e1` restack blocks | **far** | sort | – (sort is secondary only, in 08ed6ac7) |

RSI families, for information: 4 near (`08ed6ac7`, `7fe24cdd`, `d13f3404`, `4093f84a`) and 4 far relative to ARC-Mini (`0520fde7`, `ce4f8723`, `f25fbde4`, `f9012d9b`).

**Caveat.** Most ARC-2-only rules reuse earlier primitives, so far transfer rests on one final family and one intermediate family. TF-IDF over the rule text is a lexical screen only. Its highest cross-split pair, `d2abd087` vs `17829a00` (0.62), is shared vocabulary ("objects", "colour") with different rules.

## 4. Matched-grid-size evaluation subsets (`eval_subsets.json`)

**Basis.** Bins use the model-visible maximum side, taken over demonstrations and query inputs; target size is privileged. The bins are 1–6, 7–8, 9–10, 11–15, 16–20 and 21–30. Pool: all `heldout_instances` and `eval` episodes. Sampling is deterministic.

**Cross-category matched sets.** Each set has an equal number of episodes per category in one bin.

| bin | categories | episodes per category |
|---|---|---|
| 1–6 | Mini, AGI-1 | 87 |
| 7–8 | Mini, AGI-1, AGI-2 | 28 |
| 9–10 | Mini, AGI-1, AGI-2 | 73 |
| 11–15 | AGI-1, AGI-2 | 184 |
| 16–20 | AGI-1, AGI-2 | 170 |
| 21–30 | AGI-1, AGI-2 | 24 |

Other matched sets:
- **Within a split, across families:** an equal number per family in one bin. For example, base 9–10 has 22 families × 28 episodes and rsi 11–15 has 7 families × 32. This compares rule complexity at a fixed size.
- **Within-family size ladders:** every evaluation uid of a family, grouped by bin. This measures the effect of size within one fixed rule.

**Limitation.** Mini stops at 10 by design, so Mini cannot be matched above 10. AGI-2 has only 28–73 episodes per category at ≤10.

## 5. Audit (`reports/v2/audit.json`) and tests

| check | result |
|---|---|
| Regenerate 870 stored episodes from seed (fresh interpreter, `PYTHONHASHSEED=987654`) | 0 mismatches |
| Full v2 rebuild (`PYTHONHASHSEED=13`), array-by-array | 21/21 files identical |
| v1 rebuild with refactored code | 17/17 identical; v1 manifest hashes verify |
| Duplicate episodes within or across splits; shared query pairs; any shared pair across splits | 0 / 0 / 0 / 0 (25 query *inputs* recur across splits with different rules and targets) |
| Instance memorisation within a generator | 0 (guard) |
| Invalid, empty, identity, or target = query input | 0 |
| Ambiguity under alternative taskvars (20 episodes × 30 alternatives per generator) | 0 / 1160 |
| Families in more than one split; forbidden keys or generator names in public files or streams | none |
| Guards: eval and held-out targets blocked; final transfer sealed; eval returns receipt only; scores blocked before `close()` | all pass |
| Streams: matched exposure; adapt / update-val / eval disjoint; lifetimes disjoint; prefix only from training families | all pass |
| Unit tests | 26/26 (13 v1 in `test_dataset.py`, 13 v2 in `test_dataset_v2.py`) |

**Shortcut baselines.** These are fixed heuristics with no learning, scored as exact match on evaluation-type partitions. Everything is ≤3% except:
- **Colour-map rules (training splits only):** `QBfDBScs` (base), `Ept4U7XM` and `VUoN2Euv` (metatrain) are each solved 100% by a cell-wise colour map read off the demos. The colour map is their actual rule.
- **`RUScYCCv` (devval):** the query target equals the last demo output in 10% of episodes, because the frame-drawing rule has a small output space. Subtract this baseline in development analyses.

Other per-split counts (training splits unless noted):
- `Ept4U7XM`: 95 episodes with identical demo outputs; fixed 4×4 grids.
- **rsi (an evaluation split):** single-colour targets in `f9012d9b` (238) and `f25fbde4` (158).
- Targets equal to a demo output: 53 (base), 103 (metatrain), 98 (devval), 92 (rsi).

## 6. Statistics and difficulty variation

| split | max side | visible cells p10 / p50 / p90 | query objects p10 / p50 / p90 | shape-changing |
|---|---|---|---|---|
| base | 5–10 | 225 / 448 / 832 | 1 / 7 / 30 | 16% |
| metatrain | 4–10 | 135 / 416 / 810 | 1 / 3 / 13 | 25% |
| devval | 5–10 | 251 / 441 / 729 | 1 / 2 / 5 | 0% |
| rsi | 5–21 | 222 / 576 / 1521 | 1 / 5 / 12 | 75% |
| inter_transfer | 5–20 | 277 / 718 / 2246 | 3 / 4 / 15 | 50% |
| final_transfer | 7–30 | 636 / 1575 / 4675 | 2 / 7 / 12 | 17% |

**Within-family variation.** Variation comes from each generator's native parameters: grid size, object count, demo count (2–6) and colours. Each episode carries research-only difficulty features: max side, visible max side, visible cells, target cells, query objects, colours, demos, change fraction, shape change, and its size tertile within the generator. Two generators have a fixed size: `efuWq63Q` (9×9, base) and `Ept4U7XM` (4×4, metatrain).

**Examples.** `reports/v2/figures/<split>__<generator>__{easy,hard}.png` holds an easy and a hard example for all 58 generators, at the 10th and 90th percentiles of visible cells; `difficulty_distributions.png` shows the per-category distributions.

## 7. Blockers, deviations and caveats

1. **CPU budget exceeded** (see the top). The data itself was unaffected.
2. **Few far-transfer families exist** among ARC-2-only ARC-TGI generators: only 20 such generators exist, and most share primary primitives with ARC-1 or ARC-Mini families. Final transfer is 5 near and 1 far; intermediate is 3 near and 1 far.
3. **The size-matched overlap is thin** between ARC-Mini (≤10) and ARC-AGI-2: 28 and 73 episodes per category in the two shared bins.
4. **Weak but valid generators were kept, not regenerated** under the budget: `Ept4U7XM` (fixed size, colour-map solvable), `RUScYCCv` (10% copy-demo-output) and `QBfDBScs`/`VUoN2Euv` (colour-map rules).
5. **Carried over from v1:** the ARC-Mini ≤10×10 cap by rejection sampling changes instance distributions, though not rules. The ambiguity test covers only generator taskvars. Enforcement is at the API and file level, not cryptographic. The upstream defects are unchanged.
6. **The primitive tags and near/far classes are my reading** of the upstream rule text; they are stored with the selection (`srsi_data/selection_v2.py`) for review.
