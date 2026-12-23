# Phase 4 diagnostics: the two bug fixes, slot behaviour, and capacity against experience

**Phase 4 closed 2026-12-22 (approved). The original Phase 4 findings stand as written; both bug fixes are kept as opt-in modes (suffixes A and I).**

2026-12-22. Seed 0, laptop CPU only. Only training and development kinds were used; the five final kinds were not touched. Nothing was redesigned and no decision rule was changed.

Raw outputs are in `results/rsi/p4/diag5k/`:
- `summary.txt`: gains and harm;
- `write.txt`: slots, gradients, features and the prior check;
- `cap_KIND_EX.txt`: capacity fits.

The scripts are in `experiments/rsi/diag/`.

## What was run

Six models were trained for 5,000 steps each, with the same seed, data, budget and learning rate within each family:

- the original bank, as the matched control;
- bank + A, the allocation fix;
- bank + I, the initialisation fix;
- bank + A + I;
- the original online mixture (OM);
- OM + A + I.

The two fixes:
- **A, allocation:** a slot is replaced only if the allocation value is above 0.5, with a straight-through gradient.
- **I, initialisation:** the adapter starts with A = 0 and B random, so the backbone's output is unchanged at the start but the gradient is not zero. The fresh path's B is meta-learned, and a new slot starts from the fresh path's adapter.

The original modes give bit-identical outputs to the pre-fix code.

The Phase 4 bank and OM at 20,000 steps are shown for reference. They are not matched to the 5,000-step runs.

## 1. Slot survival, allocation and use

| Model | Share of task ends that reset a slot | Median allocation value | Mean run between resets (tasks) | Effective slots used (relu / sine) |
|---|---|---|---|---|
| bank (original) | 100% | 0.039 | 3.25 | 2.6 / 3.5 |
| bank + A | 0% | 6×10⁻⁶ | 13, the whole stream | 2.6 / 3.3 |
| bank + I | 100% | 0.095 | 3.25 | 2.6 / 3.4 |
| bank + A + I | 0% | 3×10⁻⁵ | 13 | 2.5 / 3.4 |
| OM (original) | 100% | 0.003 | 3.25 | 3.6 / 3.7 |
| OM + A + I | 0% | 0.003 | 13 | 3.9 / 3.5 |

- **The bug is confirmed again, and it also affected OM.** In both originals, every task end hard-reset the oldest slot, although the allocation value was about 0.04 (bank) or 0.003 (OM).
- **With the fix, the models never allocate.** The learned allocation value falls to almost zero, so the four slots persist for the whole stream and are only written in place.
  - In effect, the fixed models are four persistent slots that are updated in place.
  - Allocation frequency is therefore 0, so there is no allocation behaviour left to study under this training distribution.
- **Use of the slots:**
  - The fresh path gets 2–7% of the mixing weight.
  - On relu one slot dominates: 64–69% of the weight in every bank variant.
  - On sine the weight is spread across about 3.3–3.5 effective slots.

## 2. Gradients and the actual changes to the adapters and features

Per task end, averaged over 200 streams. The change of effective adapter weights is ‖Δ(A Bᵀ)‖ relative to ‖W‖ = 6.12. The feature change is the RMS change on 256 fixed inputs.

| Model | Fresh-path ‖g_A‖ | Slot ‖g_A‖ | In-place ‖ΔAB‖ / ‖W‖ (relu, sine) | In-place feature change (relu, sine) | Feature change of a replaced slot |
|---|---|---|---|---|---|
| bank (original) | **0** | 2.2–2.5 | 0.7%, 0.9% | 0.007, 0.008 | 0.006 |
| bank + A | **0** | 3.2–4.3 | 0.6%, 1.0% | 0.007, 0.009 | none replaced |
| bank + I | 2.2–3.1 | 3.1–3.8 | 1.0%, 1.0% | 0.011, 0.010 | **0.105** |
| bank + A + I | 2.0–3.9 | 7.6–10.7 | 0.4%, 0.6% | 0.004, 0.005 | none replaced |
| OM (original) | **0** | 0.7–0.9 | 0.06%, 0.07% | 0.0007, 0.0008 | 0.0002 |
| OM + A + I | 1.9–2.4 | 2.8–3.3 | 0.3%, 0.3% | 0.0035, 0.0033 | none replaced |

- **Fix I works as intended:**
  - the fresh path's gradient is no longer zero;
  - a replaced slot now starts 15 times further from the backbone in feature space (0.105 against 0.006).
  - g_B on the fresh path is still 0, as expected while A = 0.
- **Writes stay tiny in every variant.** Adapters change by at most about 1% of the backbone weight per task, and features by at most about 0.01 RMS.
- **In bank + A + I, the gradients get larger but the changes get smaller.** The slot gradients are 3–4 times larger than in the original, but the actual in-place change is smaller. So the editor learned to take small steps; the steps aren't small because of missing gradient.

## 3. Does writing slot features invalidate the stored prior?

**No, at the size of writes these models make.**

The test scores the next task's log evidence per example under the written prior, first with the slot's new features and then with its old ones.
- The mean difference is between −0.0008 and +0.0008 nats in all 36 model × kind cells.
- The 10th percentile is at worst −0.006 nats.

This follows from section 2: the features move by about 0.01 RMS, so the mean and covariance estimated in the old feature space remain valid. The test does not tell us what would happen with larger feature writes, because none of the trained models makes them.

## 4. Adaptation gains after 1, 2, 4, 8 and 12 tasks

The gain is measured as a percentage of the model's own fresh early error. The share is the share of the told gap closed after 12 tasks. The 95% interval is for the gain after 12 tasks.

| Kind | bank (original) | bank + A | bank + I | bank + A + I | OM | OM + A + I | [P4 bank 20k] |
|---|---|---|---|---|---|---|---|
| relu | 1.7/5.9/11.6/15.5/**19.0**, 41% [15.3, 23.1] | 2.8/5.4/9.0/15.2/**18.9**, 41% | 2.1/5.6/10.3/15.0/**17.7**, 38% | 2.3/5.7/9.3/15.4/**18.9**, 41% | **14.3**, 30% | **12.0**, 25% | **20.0**, 42% |
| sine | 4.7/7.1/11.8/16.6/**20.4**, 27% [17.7, 23.3] | 4.2/6.5/12.2/19.5/**23.3**, 31% [20.3, 26.2] | **17.5**, 23% | **22.6**, 30% | **15.2**, 20% | **14.4**, 19% | **30.8**, 40% |
| relu-wide | **9.6**, 27% | **10.3**, 29% | **9.5**, 26% | **10.5**, 30% | **7.1**, 20% | **4.8**, 13% | **11.1**, 30% |
| sine-two | **9.8**, 21% [8.1, 11.6] | **12.8**, 27% [11.2, 14.6] | **9.0**, 19% | **12.2**, 26% | **6.9**, 15% | **6.0**, 13% | **15.3**, 31% |
| tree | **4.2**, 11% | **6.5**, 17% | **1.0**, 3% | **7.0**, 18% | **1.9**, 5% | **0.9**, 2% | **10.0**, 25% |
| tree-deep | **2.1**, 7% | **4.1**, 13% | **−0.4**, −1% | **4.6**, 15% | 0.3, 1% | −0.7, −2% | 7.2, 24% |
| mixture | **9.5**, 16% | **9.4**, 16% | **7.8**, 13% | **10.8**, 18% | 7.0, 12% | 5.5, 9% | 15.0, 25% |

The full sequences for every cell are in `summary.txt`.

- **Fix A gives a small, consistent gain:**
  - +3 points of gain on sine and sine-two, and +2 on tree and tree-deep;
  - nothing on relu;
  - the intervals overlap, apart from a bare separation on sine-two.
- **Fix I alone is slightly worse** than the original on every kind, and worst on trees.
- **A + I is about the same as A.**
- **For OM, the fixes slightly hurt.**
- **Training length matters more than either fix.** The Phase 4 bank at 20,000 steps beats every 5,000-step variant on sine (31 against at most 23 points) and on trees.
  - This happens although bank + A reaches the same validation loss at 5,000 steps (0.490 against 0.4915).
  - So validation loss doesn't track adaptation gain.
- **No variant comes near closing 50% of the told gap on any non-linear kind.**

## 5. Negative transfer after switches

The test runs 8 tasks of relu, tree and sine, then switches to a development kind. Announced harm is the early error measured right after an announced switch; unannounced harm is the settled error after a switch nobody announces. Each cell gives announced early harm (% of fresh) / unannounced settled harm.

| Model | relu-wide | tree-deep | sine-two | mixture |
|---|---|---|---|---|
| bank (original) | 1.5% / +0.023 | 3.2% / **+0.062** | 1.6% / +0.024 | 3.6% / +0.045 |
| bank + A | 4.8% / +0.037 | 2.3% / **−0.000** | 3.7% / +0.021 | 3.9% / +0.014 |
| bank + I | 0.6% / +0.008 | 4.4% / **+0.114** | 1.5% / +0.017 | 3.6% / +0.071 |
| bank + A + I | 4.9% / +0.039 | 1.9% / **−0.000** | 3.7% / +0.023 | 4.1% / +0.008 |
| OM (original) | 2.7% / +0.013 | 4.1% / +0.017 | 4.0% / +0.018 | 5.7% / +0.017 |
| OM + A + I | 4.5% / +0.019 | 4.9% / −0.006 | 5.6% / +0.011 | 6.9% / +0.005 |

- **Fix A removes the unannounced harm on tree-deep and mixture.** This was the harm that made the Phase 4 bank fail criterion 2 (0.059).
- **It roughly triples the announced early harm on relu-wide and sine-two** (from about 1.5% to about 4–5%). Slots that persist carry what they learned from earlier kinds into the first examples of a new kind.
- **Fix I alone nearly doubles the unannounced harm on tree-deep.**

## 6. Capacity against limited experience (relu, sine, relu-wide, sine-two)

A single slot (A, B, μ, L at R = 0 or 2) is fitted by maximum evidence to the first n tasks of each stream. Early stopping uses 20% of the tasks, held out. The table gives the share of the told gap closed on new tasks; the R = 2 fit is shown.

| Kind | Examples per task | n = 12 | 25 | 50 | 100 | Trained bank after 12 tasks |
|---|---|---|---|---|---|---|
| relu | 5 | 6% | 33% | 69% | 83% | 42% |
| relu | 10 | 41% | 65% | 81% | 90% | |
| sine | 5 | 4% | 37% | 81% | 94% | 40% |
| sine | 10 | 47% | 85% | 95% | 98% | |
| relu-wide | 5 | −13% | 5% | 43% | 62% | 30% |
| relu-wide | 10 | 4% | 42% | 69% | 78% | |
| sine-two | 5 | −19% | 6% | 21% | 55% | 31% |
| sine-two | 10 | 7% | 27% | 78% | 93% | |

- **Capacity:** a rank-2 slot can represent the smooth families. With 100 tasks of 10 examples, it closes 78–98% of the gap.
- **Limited experience:**
  - The models see 5 examples per task. At that rate, a slot fitted from scratch on 12 tasks closes at most 6%, and is negative on the two development kinds.
  - Closing 50% needs about 30–40 tasks on relu and sine, and about 60–90 on relu-wide and sine-two.
- **The trained bank already does far better than learning from scratch at 12 tasks** (30–42% against −19% to 6%).
- **What this does and does not establish** (corrected at closing, 2026-12-22):
  - The fit is one algorithm: maximum evidence from scratch with early stopping. Its curve is an upper bound on how much experience *that algorithm* needs. It is not an information-theoretic limit, so this test cannot separate too little information in 12 short tasks from a weak from-scratch fitting algorithm.
  - The bank's advantage at 12 tasks does not isolate knowledge from mechanism either. The bank differs from the fit both in what it learned during meta-training and in how it updates.
  - Separating these needs an estimator with matched meta-training knowledge, for example the Bayes posterior under the training distribution. That is planned for Phase 5; see `rsi_phase5_plan.md`.

The sine-two R = 0 and R = 2 fits show that the adapter matters only once there is enough data. At 50 tasks of 10 examples, R = 0 closes 44% and R = 2 closes 78%.

## Summary

1. **Both bugs are confirmed and fixed. Fixing them changes the mechanics, not the headline.**
   - Slots now persist, but the trained models then learn never to allocate.
   - New slots now get gradients and move away from the backbone.
   - The gains change by at most about 3 points, and no model closes half the told gap on a non-linear kind.
2. **Writes are tiny:** at most about 1% of the backbone weight per task. This is not caused by missing gradient once fix I is in.
3. **The stored prior is not invalidated** by feature writes of that size.
4. **Fix A removes the unannounced harm that failed Phase 4's criterion 2,** but it increases the announced early harm.
5. **Capacity is not the limit on the smooth families:** a slot can represent nearly all of the gap. Whether the remaining shortfall at 12 tasks is lack of information or a limitation of the learning algorithm is **not established** here (see section 6).
6. **More training helped more than either fix.** The Phase 4 bank at 20,000 steps beats every 5,000-step variant on sine and the trees.

### Caveats

- One seed.
- 5,000 steps, not the Phase 4 budget.
- The capacity fits use one slot, one seed and 1,000 streams per fit.
- The feature-invalidation test covers only the size of writes these models actually make.
