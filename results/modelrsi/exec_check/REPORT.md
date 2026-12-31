# Execution checking: result

2026-12-30. 21 H1 concepts, H1's saved adapters, no training. Preregistered numbers: `report.json`. Scoring by working: `valid_report.json`
(added after the implementation audit, so descriptive).

## Verdict: not adopted. E1 passes, E2 fails
| | Requirement | Result | |
|---|---|---|---|
| E1 | Mean gain above 0 | +.113 [.057, .175] | Pass |
| **E2** | **At most 1% of right answers become wrong** | **16 of 452 = 3.5%** | **Fail** |

## What the 16 broken answers were
| Before checking | Number | Became wrong or invalid |
|---|---|---|
| Right answer, right working (valid) | 348 | **0** |
| Right answer, wrong working (lucky) | 104 | 16 became wrong, 10 became valid |

- The checker removed luck. It did not damage sound work.
- That zero is partly built in: valid working contains no false arithmetic, so the checker has nothing to change. It shows the checker behaves as designed. It does not
  show that checking is harmless in general.
- 122 wrong answers became valid. 8 became right with wrong working.

## Effect by measurement (mean of 21 concepts)
| | Plain | Checked | Change |
|---|---|---|---|
| Familiar, final answer | .593 | .800 | +.206 [.103, .321] |
| Familiar, valid | .526 | .752 | +.226 [.105, .353] |
| Unseen, final answer | .304 | .323 | +.020 [-.010, .058] |
| **Unseen, valid** | .165 | .200 | **+.036 [.002, .083]** |
| Unseen, share of steps right | .340 | .413 | +.073 [.022, .133] |

- The gain is in sequences, digit functions and math operations. The other four kinds hardly change, as predicted.
- It improves how answers are carried out, not what is learned: the adapters are identical.
- It costs about 45% more scoring time (9.9 s against 6.8 s a round).

## What would justify adopting it
E2 stays failed; it is not rewritten after the fact. The idea also came from errors on these same concepts. A new test needs new concepts from environment v2, where lucky
answers are rare, with this rule fixed in advance: valid accuracy rises, and at most 1% of **valid** answers are lost. The failed E2 measure is reported beside it.

## Known defect
Two of 1,008 answers used all 8 corrections and still contain a false statement. In one, the model added a digit to the corrected number. Not fixed here, so that the
recorded code matches the recorded result.
