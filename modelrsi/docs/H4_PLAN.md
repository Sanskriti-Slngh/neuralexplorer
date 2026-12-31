# Main experiment: can the system discover better ways to learn, and get better at discovering them?

Status: **draft design, 2026-12-30.** Not preregistered, not started. It waits for the v2 difficulty check, the [Qwen diagnosis test](../../results/modelrsi/h2/diagnosis/PREREG.md)
and the [verifier validation](../../results/modelrsi/h3/validation/PREREG.md). Cost is filled in from their measured times.

## Comparisons
| Arm | What it establishes |
|---|---|
| Random proposer | Baseline for finding useful changes |
| Qwen generator, full diagnostics | Whether model-made proposals add value; reference for the next three |
| Fixed best change, the same for every learner | Whether choosing is necessary at all |
| Qwen generator, limited diagnostics (scores only) | Whether detailed feedback matters |
| Qwen generator, another learner's report | Whether the content of the report is used |
| Recursive generator | Whether improving the generator improves its later proposals |
| Hand-configured learner, and the unchanged learner | Upper reference and starting point |

The fixed best change is chosen on practice learners, never on the test learners.

## Three claims, reported separately
| Claim | Measured by | Does not count |
|---|---|---|
| **Learner improvement** | Verifier: final learner against the starting one, on fresh streams, five measurements, every concept listed | A better generator |
| **Generator improvement** | Best gain among k proposals (imp@k) of the new generator against the original, same learners, neither seen while it was changing itself | A better learner. Finding replay is this row's *input*, not evidence for it |
| **Recursive improvement** | Generators produced *by the improved generator* beat generators produced *by the original*, at equal budget, and this holds for another generation | One successful self-change, or a learner that keeps improving under a fixed generator |

Each ends as supported, contradicted or inconclusive, or "not measured". Only the third supports the word recursive.

## How recursion is tested
1. G0 proposes changes to learners. It then reads a report on its own proposals and changes one of its own settings: report detail, how it picks a category, drafts, memory of past attempts, temperature.
2. A self-change is kept only if imp@k rises on **practice** learners. This gives G1, then G2.
3. **Control without recursion:** the same number of self-changes, all proposed by the unchanged G0. If G1's self-changes are no better than G0's, there is improvement but no recursion.
4. **Control for luck:** self-changes drawn at random, kept by the same rule.
5. All generators are then frozen and compared on **test** learners with faults and combinations not used before.

## Fair budgets
- Every arm gets the same number of proposals and the same GPU price. Shared results are computed once, but charged to every arm that asks for them.
- The diagnostic tests in the full report are charged to that arm.
- Recursive and control arms get the same number of self-change evaluations.

## Known weak points
- **The self-change space is small** (5 settings, 10 alternatives). It can show that the procedure improves; it cannot show open-ended discovery. Notes written by the generator to itself, and later new operators,
  widen it.
- **Differences between generators may be small** next to noise between learners. The number of test learners is set from the measured noise before the run, and a run that could not detect a plausible effect is not started.
- **Qwen3-1.7B may not diagnose.** That is tested first. If it fails, this experiment does not start with it.
