# Benchmark defects and learner weaknesses in v2

Rule used: a **defect** is something the learner could not get right however well it learned, or a score that does not mean what it says. Everything else that goes wrong is a **weakness**, and is left
for the generator to find.

## Is the right answer determined by the 64 worked examples?
Every rule of a kind that explains all 64 examples was listed, and test problems on which those rules disagree (in answer or working) were counted. 20 concepts per kind, 48 tests each. CPU only,
no model involved (`scripts/env2_defects.py`, [data](identifiability.json)).

| Kind | Concepts with exactly one explanation | Tests left open |
|---|---|---|
| ops, seq, digits, dp, pipe, kit | 20 of 20 each | 0 of 960 each |
| graph | 2 of 20 (up to 12 explanations) | **4 of 960** |

So a perfect learner could solve every v2 problem except those four.

## Defects
| Defect | Effect | What was done (v2 itself unchanged) |
|---|---|---|
| Graph: 4 of 960 tests left open | At most 0.4% of graph tests | The pilot layer redraws such tests (`mrsi/curriculum.py`) |
| Right answers with wrong working (15%) | Inflates *answer*; this failed D4 | No score the pilot uses counts them: every measurement needs valid working |
| Most unseen problems score near zero for this learner (failed D3) | Not unfair, but a change cannot be seen to make transfer worse, and small gains are missed | Stays a stated limit: transfer results are reported per kind, and zero is never read as "no harm" |
| Graph rules with near-twins in another split | Overstates how new a certification concept is; no effect inside one stream | Stated limit |

## Weaknesses, left alone
| Seen in the [difficulty check](../difficulty/REPORT.md) | Why it is a weakness | Settings that could address it |
|---|---|---|
| Nested `digits`: stops after the first step (90 of 96) | The question states two applications and the rule is known | Longer examples on request |
| `dp` nearly unlearned (.02) | Rule fully determined by the examples | Learning rate, batch, example order, longer examples |
| False arithmetic in `seq`, `ops`, `digits` | A calculator raises them to .84-.99 | Execution check, retries, voting |
| Earlier concepts forgotten | Replay fixes most of it | Memory settings |
| Longer programs and graphs fail | Determined by the examples | Longer examples, retrieval |

We have measured the calculator and replay by hand before; the generator is not told about either.

## Example complexity as something the generator controls
Two new settings: `learning.harder` (0, 25 or 50% of the new examples are longer than usual) and `learning.harder_when` (spread out, or at the end). The number of examples stays 64.

| | Familiar | May be asked for | Judges transfer ("far") |
|---|---|---|---|
| ops, steps | 1-2 | 3 | 4 |
| seq, last term | 3-4 | 5-7 | 8 |
| digits, applications | 1 | 2 | 3 |
| pipe, kit, length | 1-3 | 4 | 5, plus held-out pairs |
| dp, list length | 5-6 | 7-9 | 10 |
| graph, nodes | 5-6 | 7-8 | 9 |

- **Why transfer moves to "far".** v2's own `long` problems are as long as what may now be asked for, so they can no longer test transfer. Far problems can never be requested by any arm. Plain v2
  refuses the setting.
- **Checked** on 12 concepts per kind (scripts/curriculum_feasibility.py, [data](curriculum.json)): enough problems everywhere, no overlap with tests, tests identical whatever is requested, far solutions
  at most 213 tokens (limit 224).
- **It is new information, not only a new procedure.** The learner gets longer examples from its teacher. So the option is open to every arm, the extra tokens are charged, and a gain from it is reported
  as "asked for better examples".
- **Not tested on the model.** Whether it helps is for the generator to find out; trying it first would be manual tuning.
- **Found on the way:** the first version showed 3-step `digits` problems with a 1-step question, because v2's template only writes one or two. v2 never asks for three. Fixed, with a test that compares
  question and expected length.
- **Considered and left out:** the learner building longer examples from its own. It needs either knowledge of how each kind composes, supplied by us, or training on its own unverified answers.
