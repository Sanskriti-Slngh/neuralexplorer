# H1 diagnostic: examples or updates?

7 new concepts, one per kind. GPU 1,065 of 2,190 s. Criteria: `PREREG.md`. Numbers: `report.json`.

**Verdict: inconclusive on both questions.** With 7 concepts only large effects could be seen, and neither is large.

| Accuracy | Update 24 | 48, new examples | 48, same 64 examples repeated |
|---|---|---|---|
| Familiar | .643 | .690 | .762 |
| Unseen | .179 | .185 | .262 |
| Both | .411 | .438 | .512 |

| Preregistered comparison (both structures) | Difference | 95% interval | Reading |
|---|---|---|---|
| More updates: repeat at 48 against update 24 | +.101 | -.015, .220 | Inconclusive |
| New examples beyond updates: new against repeat at 48 | -.074 | -.253, .051 | Inconclusive |

- There is **no sign that a shortage of examples is the limit**: repeating had the higher point estimate. That is not evidence that new examples hurt.
- Doubling the updates did not bring 6 of 7 kinds to 0.70 on familiar problems: 4 at update 24, 4 with new examples, 5 with repetition.
- **Late instability.** The code concept fell from .92 to .71 on familiar and from .54 to .04 on unseen problems in the last 6 updates with new
  examples. This one case drives much of the gap between the branches.
- Execution errors remained the largest group on familiar problems in both branches (32 of 52 and 28 of 40 failures).

H1's verdict is unchanged: it failed C1.
