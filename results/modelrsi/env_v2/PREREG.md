# Environment v2 preregistration: larger rule spaces and clean splits

Written 2026-12-30. **Not built.** To be built after H1b. v1 stays as it is: `mrsi/tasks.py` at commit 33764da, sha256
`85d91d08f24607a1c86dbe2a6aceb7ce46919e7096fb1b75e4ac6956ab0fb15e`. v2 goes in a new module, and v1 results are never pooled with v2 results.

## Why
1. v1 has too few rules in `selection`: graph 8, dynamic programming 29, digit functions 32, sequences 113.
2. v1 splits by how a rule is written. Some rules that behave identically fall in different splits (4 of 52 graph behaviours, 7 of 134
   dynamic-programming behaviours), and reordering a concept's components can change its split.

## Rules
- The same 7 kinds. Graph, dynamic programming, digit functions and sequences get larger rule spaces. The other three change only in how
  they are split.
- **Target:** at least 400 distinct behaviours in `selection` and 400 in `evaluation` for every kind.
- **Split by behaviour.** Each rule gets a canonical form, with components sorted, and a behaviour signature: its answers on a fixed set of 500
  probe inputs. The split is a hash of the signature, so equivalent rules always share a split.
- Shares: train 40%, selection 40%, evaluation 20%.
- `evaluation` stays sealed until H4 is frozen. Its use is logged, once.

## Contamination checks: all must pass before any model sees v2
| | Check | Pass |
|---|---|---|
| K1 | Signatures shared between splits | 0 |
| K2 | Same, on 2,000 new probe inputs not used to define the split | 0 |
| K3 | Every v2 rule that behaves like a v1 rule used in H1 or H1b | Forced into `train` |
| K4 | Near-duplicates: rules agreeing on over 90% of probes across splits | Reported; none above 98% |
| K5 | Components shared between splits (single list operations, single binary operations) | Reported per kind; cannot be 0 for list operations |
| K6 | Prompt overlap between learning and test instances | 0 |
| K7 | Score of always giving the most common answer | At most 0.35 per kind |
| K8 | Reference solutions accepted; false accepts by the code checker | 100%; 0 in 1,000 pairs |
| K9 | v1 module hash | Unchanged |

**No certification may use v2 until all nine checks have been completed and recorded as passed.** K4 and K5 also need their reports reviewed.
The verifier will require the saved check results, and their hash, before it opens a certificate.

## Difficulty check
After K1-K9 pass: Base and W on 14 v2 `train` concepts from the four changed kinds, compared with v1 (28 runs). If final accuracy differs by more
than 0.15 for a kind, its H1b findings are marked as not carried over to v2.

---
# Amendment 1 (2026-12-30, before any v2 code or result existed)

Moved ahead of H1b at the user's request, because the implementation audit found that v1 rewards lucky answers: about half of H1's right
answers on unseen problems had wrong working. K1-K9 above stay in force. Added:

**Scoring.** Every answer gets three scores: *final answer*, *valid* (final answer right and every line of working right) and *steps* (share of the needed
lines that are right before the first error). For code, the program is the working, so *valid* means it passes the hidden tests. *Valid* is primary.

**Repairs**
| | v1 problem | v2 |
|---|---|---|
| R1 | Stopping early or repeating a step could give the right answer | The final answer never equals an earlier intermediate result |
| R2 | Sequences that settle on one value | Rules whose commonest answer exceeds 25% are not used |
| R3 | Dynamic programming with look-back 4 rarely needed it | Every problem's answer changes if the look-back is ignored |
| R4 | Graph order often equal to plain ascending order | Every problem's answer differs from plain ascending order (descending, if the rule is ascending) and from the other visiting modes |
| R5 | Pipeline steps that do nothing, empty lists | Every step changes the list; no empty results; no removable steps |
| R6 | Code tests whose program was also a training target | No test program behaves like a training program; none is shown as the buggy version in training |
| R7 | Held-out pairs shown in buggy training programs | Never |
| R8 | Unseen mixed longer problems with held-out pairs | Two labelled kinds: *pair* (familiar length, held-out pair) and *long* (longer, no held-out pair) |
| R9 | Math-operation tests made only of steps seen in training | Each familiar test's last step never appears in training |
| R10 | Same invented word for two things in one stream | Names are unique within a stream |

**Extra checks, all must pass**
| | Check | Pass |
|---|---|---|
| K10 | R1 and R3-R10 violations over 20 concepts per kind | 0 |
| K11 | Targets agree with separately written solvers | 100% |
| K12 | Right answers if a perfect solver's answers are shuffled among problems | At most 0.15 per kind and structure |
| K13 | Longest worked solution | At most 200 tokens (limit 224) |

Near-duplicates (K4): rules of the four small kinds that agree on more than 98% of probes are grouped and always share a split.
