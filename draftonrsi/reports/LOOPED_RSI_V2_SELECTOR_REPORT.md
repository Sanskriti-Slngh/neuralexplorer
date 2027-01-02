# Learned candidate selector: results (2027-01-01)

**Protocol:** `reports/LOOPED_RSI_V2_SELECTOR_PREREG.md`.
- Frozen 5-pass base. The selector was trained on the fresh `selector_train` partition only.
- The **single-use** evaluation on `base_fresh` (1,380 fresh familiar-rule tasks) was run once. Its marker file `runs_lrsi/v2/selector/EVALUATED` exists, and nothing was tuned on its results.
- The frozen plan and models were committed before the evaluation (4e16c49).
- A dry run of the identical evaluation code on validation data (training data) caught one bug, a missing `detach`, before `base_fresh` was touched.
- **Mac compute:** 2,351.6 of the approved 3,600 s cumulative: data 5 s, timing 43 s, candidates about 2,150 s, tests, training, the dry run, the evaluation and the mismatch check.
- The candidate files (about 390 MB) are kept on the Mac under `runs_lrsi/v2/selector/` and are not committed.

## Verdict
**The primary comparison is not met.** S-sup F+R+T in "both" mode at 24 views reaches **0.5891**, against the q-weighted vote at matched compute (25 views) at **0.5877**:
- **+0.14 points, 30 corrections against 28 regressions, exact McNemar p = 0.90;**
- 1.2% of the oracle headroom recovered;
- the worst family is select_pred, net −4, beyond the −3 guard.

**A learned selector beating the q-weighted vote at matched compute is not demonstrated under the tested conditions.**

## All configurations (`base_fresh`, against the q-weighted vote at matched views; Holm–Bonferroni over the 13 secondaries)

| configuration | views (matched) | accuracy | vote at matched views | Δ points | corrections / regressions | p | p (Holm) | headroom recovered |
|---|---|---|---|---|---|---|---|---|
| **primary: S-sup F+R+T, both** | 24 (25) | 0.5891 | 0.5877 | **+0.14** | 30 / 28 | 0.90 | — | 1.2% |
| S-sup F+R+T, both | 8 (9) | 0.5826 | 0.5826 | 0.00 | 21 / 21 | 1.00 | 1.00 | 0% |
| S-sup F+R+T, both | 16 (17) | 0.5833 | 0.5855 | −0.22 | 32 / 35 | 0.81 | 1.00 | −2.1% |
| S-sup F+R+T, both | 35 (35) | 0.6014 | 0.5942 | +0.72 | 25 / 15 | 0.15 | 1.00 | 5.8% |
| S-demo F+R+T, both (no query labels) | 24 (25) | 0.5884 | 0.5877 | +0.07 | 11 / 10 | 1.00 | 1.00 | 0.6% |
| S-sup F+R+T, **rank only** (no gate) | 24 (25) | 0.5978 | 0.5877 | **+1.01** | 38 / 24 | 0.098 | 1.00 | 8.6% |
| S-sup F+R+T, **gate only** (rule replacement) | 24 (25) | 0.5899 | 0.5877 | +0.22 | 32 / 29 | 0.80 | 1.00 | 1.9% |
| inputs F only, both | 24 (25) | 0.5891 | 0.5877 | +0.14 | 10 / 8 | 0.81 | 1.00 | 1.2% |
| inputs R only, both | 24 (25) | 0.5884 | 0.5877 | +0.07 | 9 / 8 | 1.00 | 1.00 | 0.6% |
| inputs T only, both | 24 (25) | 0.5877 | 0.5877 | 0.00 | 6 / 6 | 1.00 | 1.00 | 0% |
| inputs F+R, both | 24 (25) | 0.5891 | 0.5877 | +0.14 | 17 / 15 | 0.86 | 1.00 | 1.2% |
| inputs F+T, both | 24 (25) | 0.5899 | 0.5877 | +0.22 | 37 / 34 | 0.81 | 1.00 | 1.9% |
| B1 conditional logit (B+F) | 24 (25) | 0.5906 | 0.5877 | +0.29 | 10 / 6 | 0.45 | 1.00 | 2.5% |
| B2 threshold rule | 24 (25) | 0.5877 | 0.5877 | 0.00 | 10 / 10 | 1.00 | 1.00 | 0% |

**Reference on `base_fresh`:**
- q-weighted vote: 0.5739 (8 views), 0.5826 (16), 0.5862 (24), 0.5942 (35);
- oracle: 0.662, 0.689, 0.705, 0.719.
- The selector's measured overhead is 0.74 ms per task, so every matched comparison gives the vote one extra view.

## Components (primary model, 24 views; amendment 3)
- **Vote-failure detection:** gate AUROC for "the q-weighted winner is wrong" **0.94**.
- **Fixability:** fixable failures against correct winners, AUROC **0.94**; **fixable against unfixable failures, AUROC 0.38.** The gate cannot tell a fixable failure from a hopeless one. If anything it is *more* confident about hopeless ones.
- **Replacement ranking:** on the 164 fixable failures, the learned score ranks a correct candidate first among the non-winners in **54%** of cases (within-task AUROC 0.76).
- **Net effect:** the gate overrides **24%** of tasks with **8.4% precision.** Most overrides fall on unfixable failures (harmless but useless), and the rest trade corrections (30) for regressions (28).

## Distribution mismatch (amendment 1)

| candidate statistics | `selector_train` (fresh) | `base_seen` (seen in pretraining) | `base_fresh` (evaluation, label-free) |
|---|---|---|---|
| q-weighted vote at 24 / 35 views | 0.584 / 0.592 | 0.591 / 0.613 | — |
| oracle at 24 / 35 | 0.704 / 0.717 | 0.704 / 0.726 | — |
| fixable-failure rate at 24 | 12.0% | 11.3% | — |
| mean number of candidates at 24 | 5.98 | 6.64 | 5.92 |
| mean winner q at 24 | −0.83 | −0.69 | −0.84 |

- Seen `base` tasks are only slightly easier than fresh ones: vote +0.7 to +2.1 points, same oracle, slightly higher confidence. The backbone has not memorised its training tasks much.
- The fresh training partition and `base_fresh` match closely on label-free statistics, so the selector's failure is **not** a train/test distribution shift.

## Interpretation
1. **Failure detection is solved, fixability is not.** The selector knows when the vote is wrong (0.94), as the simple q statistics already did (about 0.92). But it cannot separate fixable from unfixable failures (0.38). So its overrides are mostly spent where no candidate is right, and when they do land on fixable tasks, the replacement is right only about half the time.
2. **The gate is the weak component.** Ranking alone (no gate) gives the largest effect (+1.0 points, 38 / 24, p = 0.098, not significant after correction). The gate adds regressions without adding corrections.
3. **Neither representations nor trajectories add information.** The R and T ablations are at 0.0 to +0.2, and the simple conditional logit (+0.3) does as well as the full set model. The internal state offers no extra signal for choosing among the views' answers, at least in this form.
4. **The label-free S-demo variant** reaches +0.07, no better.
5. **Overall:** at this scale, the q-weighted vote is close to the best achievable by selecting among the model's own candidates with the features tested. The **generation** side is where the headroom is large: the oracle minus the vote is 11.9 points at 24 views, with a stable candidate distribution. But the errors that would have to be fixed are not separable from the winners with inference-time information.
