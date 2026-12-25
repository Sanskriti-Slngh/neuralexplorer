"""Phase 9 training streams (research/rsi_phase9_plan.md): p7_tasks.batch_world7 (Phase 6 worlds, hazard family switches, new-family
final segment weighted x 2) with two changes, applied identically for every arm:
  1. no announcements: use = 0 in every stream, so no family-start mark is ever given (every switch is unannounced);
  2. related and substantially different consecutive families: at each family switch before the final segment, with probability
     P_REL = 0.5 the new family keeps the previous family's kind (new family parameters: a related family); otherwise its kind is
     drawn as before (and so differs from the previous one 80% of the time).
Family lengths stay geometric, switch hazard 0.05, 0.15 or 0.3 per task (drawn per stream), task lengths 5 or 10, so switch positions
are unpredictable and carry no period. Only training kinds are used.
"""
import inspect

import torch

import p4_tasks as T
import p7_tasks as P7
from p2_tasks import D, IDS, NOISE, tokens
from p6_tasks import TRAIN, draw_world, proj, project, scale6, draw_family, n_weights, n_comp, raw_values

P_REL = 0.5
CUT, TAIL_W = P7.CUT, P7.TAIL_W
LAST = {}

_src = inspect.getsource(P7.batch_world7)
_anchor = "    kind_of = torch.where(torch.arange(Tn)[None] >= fam_tail, novel.expand(B, Tn), kind_of)\n"
_use = "    use = (u(B) < 0.5).float()\n"
assert _src.count(_anchor) == 1 and _src.count(_use) == 1
_src = _src.replace("def batch_world7(", "def batch_world9(")
_src = _src.replace(_anchor, _anchor + (
    "    rel = u(B, Tn) < P_REL                                                 # Phase 9: related consecutive families\n"
    "    for f_ in range(1, Tn):\n"
    "        keep = rel[:, f_] & (f_ < fam_tail[:, 0])\n"
    "        kind_of[:, f_] = torch.where(keep, kind_of[:, f_ - 1], kind_of[:, f_])\n"))
_src = _src.replace(_use, "    use = (u(B) < 0.5).float() * 0.0                                       # Phase 9: no announcements\n")
_src = _src.replace("LAST.update(", "LAST.update(rel=rel, fam=fam, new=new, ")
exec(compile(_src, __file__ + ":batch_world9", "exec"), globals())
