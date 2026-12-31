"""The ONLY channel from verification into the learner's inputs: discrete, whitelisted decision events (design §3.3,
"permitted feedback").

Permitted into the improvement head's history tokens:
- the V1 decision on the head's own proposal: provisional | reject | no_evidence | busy;
- the V2 settlement of a provisional edit: commit | revert.

Each is a discrete event about a proposal the head made. Revealing it adds essentially no information beyond deployment
itself: an accepted edit changes the deployed weights, which the learner observes through adaptation anyway.

Forbidden (never encoded; `Feedback` and `history_row` reject them):
- held-out losses, gains, exact flags or any other score;
- cotangents or gradients;
- reserved inputs or targets;
- verifier unit records;
- reasons as free text;
- any tensor.

The head's PARAMETERS have one separate, sanctioned channel. That is the J_dep update from role-E evidence: head evaluation,
stage S4 only, off by default (`head_update`). It is not an input channel and is documented separately (design §4, §3.3).

History row (HIST_DIM = 4), derived only from these events plus learner-side facts:
  [log10(proposal norm)/10   (from the head's own proposal: learner side),
   v1 code     (+1 provisional, 0 reject, -1 no_evidence, -0.5 busy),
   settle code (+1 commit, -1 revert, 0 none),
   position fraction  (public stream position)]
"""
from __future__ import annotations

import math
from dataclasses import dataclass

V1_CODES = {"provisional": 1.0, "reject": 0.0, "no_evidence": -1.0, "busy": -0.5}
SETTLE_CODES = {"commit": 1.0, "revert": -1.0}
PERMITTED = {f"v1:{k}" for k in V1_CODES} | {f"settle:{k}" for k in SETTLE_CODES}


class ForbiddenFeedback(TypeError):
    pass


@dataclass(frozen=True)
class Feedback:
    pos: int
    event: str

    def __post_init__(self):
        if not isinstance(self.pos, int) or isinstance(self.pos, bool):
            raise ForbiddenFeedback("pos must be an int")
        if not isinstance(self.event, str) or self.event not in PERMITTED:
            raise ForbiddenFeedback(f"not a permitted feedback event: {self.event!r}")


def history_row(proposal_norm, events, pos, n):
    """The head's history row for task `pos`. `events` must be Feedback objects about this task's proposal and/or the
    settlement that happened at this task; anything else raises."""
    if not isinstance(proposal_norm, float):
        raise ForbiddenFeedback("proposal_norm must be a float (the head's own proposal norm)")
    v1, settle = 0.0, 0.0
    for e in events:
        if not isinstance(e, Feedback):
            raise ForbiddenFeedback(f"only Feedback events may enter the history, got {type(e).__name__}")
        kind, val = e.event.split(":")
        if kind == "v1":
            v1 = V1_CODES[val]
        else:
            settle = SETTLE_CODES[val]
    return [math.log10(proposal_norm + 1e-12) / 10, v1, settle, pos / max(1, n)]
