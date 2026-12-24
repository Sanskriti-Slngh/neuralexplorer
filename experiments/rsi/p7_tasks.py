"""Phase 7 training streams (research/rsi_phase7_plan.md): Phase 6 world streams with a new-family final segment.

Each stream (one world, as in Phase 6) has n_ex = 480 examples. Its final segment (the tasks that START in the last CUT = 60 examples,
about 8 tasks) belongs to a training kind chosen per stream and never used earlier in that stream; a new family starts at the segment's
first task (families may still switch inside it, by the same hazard, but keep that kind). The loss weight of every query in the final
segment is multiplied by TAIL_W = 2. Everything else (task lengths, hazard, ids, marks, queries, worlds, scales) is p6_tasks.batch_world.
Only training kinds are used; the held-out classes stay unseen.
"""
import torch

import p4_tasks as T
from p2_tasks import D, IDS, NOISE, tokens
from p6_tasks import TRAIN, draw_world, proj, project, scale6, draw_family, n_weights, n_comp, raw_values

CUT, TAIL_W = 60, 2.0

def batch_world7(B, g, n_ex, kinds=TRAIN):
    """Phase 7: p6_tasks.batch_world with a NEW-FAMILY final segment (see module docstring). As p5_tasks.batch_long with segment=None (same task lengths, hazard, ids, marks, queries and loss weights), with one world per
    stream. Returns demos, q, yq, weight (and U, r as attributes of the call via LAST for tests)."""
    Tn = n_ex // T.SHORT
    u = lambda *s: torch.rand(*s, generator=g)
    p_short = u(B, 1).expand(B, Tn)
    lens = torch.where(u(B, Tn) < p_short, T.SHORT, T.LONG)
    start = torch.zeros(B, Tn + 1, dtype=torch.long)
    start[:, 1:] = lens.cumsum(1)
    hz = torch.tensor((0.05, 0.15, 0.3))
    hazard = hz[torch.randint(3, (B, 1), generator=g)].expand(B, Tn)
    new = u(B, Tn) < hazard
    new[:, 0] = True
    tail = start[:, :Tn] >= n_ex - CUT                                    # tasks of the final segment
    first_tail = tail & ~torch.cat([torch.zeros(B, 1, dtype=torch.bool), tail[:, :-1]], 1)
    new = new | first_tail
    fam = new.long().cumsum(1) - 1
    kind_of = torch.randint(len(kinds), (B, Tn), generator=g)
    novel = torch.randint(len(kinds), (B, 1), generator=g)                     # the final segment's kind, unused before it
    shift = torch.randint(1, len(kinds), (B, Tn), generator=g)
    kind_of = torch.where(kind_of == novel, (novel + shift) % len(kinds), kind_of)
    fam_tail = (new.long().cumsum(1) - 1).masked_fill(~first_tail, 10 ** 6).min(1).values[:, None]   # family index of the tail's first task
    kind_of = torch.where(torch.arange(Tn)[None] >= fam_tail, novel.expand(B, Tn), kind_of)
    pos = torch.arange(n_ex + 1).expand(B, -1).contiguous()
    task = torch.searchsorted(start[:, 1:].contiguous(), pos, right=True)
    te = task[:, :n_ex]
    x = torch.randn(B, n_ex, D, generator=g)
    cur = torch.cat([te[:, :1], te], 1)
    nxt = task.clamp(max=Tn - 1)
    boundary = (nxt != cur) & (pos < n_ex)
    boundary[:, 0] = True
    which_t = torch.stack([cur, torch.where(boundary, nxt, cur)], 2)
    xq = torch.randn(B, n_ex + 1, 2, D, generator=g)
    U, r = draw_world(B, g)
    Pm = proj(U)
    sc_of = lambda kind: torch.tensor([scale6(kind, 1), scale6(kind, 2)])[r - 1]
    xt, xqt = project(x, Pm), project(xq, Pm)
    y = torch.zeros(B, n_ex)
    yq = torch.zeros(B, n_ex + 1, 2)
    fam_kind = kind_of.gather(1, fam)
    for ki, kind in enumerate(kinds):
        S = draw_family(kind, B * Tn, g)
        k = n_weights(kind, S)
        a = torch.randn(B, Tn, k, generator=g)
        wh = torch.randint(n_comp(kind), (B, Tn), generator=g)
        fidx = (torch.arange(B)[:, None] * Tn + fam).flatten()
        Sf = T.subset(S, fidx)
        sc = sc_of(kind)
        at = a.gather(1, te[..., None].expand(-1, -1, k))
        wt = wh.gather(1, te)
        St = T.subset(Sf, (torch.arange(B)[:, None] * Tn + te).flatten())
        Pe = Pm.repeat_interleave(n_ex, 0)
        vals = raw_values(kind, St, at.reshape(B * n_ex, 1, k), wt.reshape(B * n_ex, 1), xt.reshape(B * n_ex, 1, 1, D), Pe)
        vals = vals.reshape(B, n_ex) * sc[:, None]
        sel = fam_kind.gather(1, te) == ki
        y = y + vals * sel
        tq = which_t
        aq = a.gather(1, tq.flatten(1)[..., None].expand(-1, -1, k)).reshape(B * (n_ex + 1) * 2, 1, k)
        wq = wh.gather(1, tq.flatten(1)).reshape(B * (n_ex + 1) * 2, 1)
        Sq = T.subset(Sf, (torch.arange(B)[:, None] * Tn + tq.flatten(1)).flatten())
        Pq = Pm.repeat_interleave((n_ex + 1) * 2, 0)
        qv = raw_values(kind, Sq, aq, wq, xqt.reshape(B * (n_ex + 1) * 2, 1, 1, D), Pq).reshape(B, n_ex + 1, 2) * sc[:, None, None]
        yq = yq + qv * (fam_kind.gather(1, tq.flatten(1)).view(B, n_ex + 1, 2) == ki)
    y = y + NOISE * torch.randn(B, n_ex, generator=g)
    perm = torch.rand(B, IDS, generator=g).argsort(1)
    ids = perm[:, torch.arange(Tn) % IDS]
    use = (u(B) < 0.5).float()
    mark = new.float() * use[:, None]
    take = lambda a_, i: a_.gather(1, i)
    demos = tokens(x, y, take(ids, te), take(mark, te), use[:, None], torch.zeros(B, 1))
    fl = which_t.flatten(1)
    q = tokens(xq, None, take(ids, fl).view(which_t.shape), take(mark, fl).view(which_t.shape), use[:, None, None], torch.zeros(B, 1, 1))
    weight = torch.stack([(pos > 0).float(), boundary.float()], 2)
    tail_q = tail.gather(1, which_t.flatten(1)).view(which_t.shape).float()             # the query's task is in the final segment
    weight = weight * (1.0 + (TAIL_W - 1.0) * tail_q)
    LAST.update(U=U, r=r, x=x, y=y, te=te, fam_kind=fam_kind, kinds=kinds, novel=novel[:, 0], tail=tail, weight=weight)
    return demos, q, yq, weight


LAST = {}
