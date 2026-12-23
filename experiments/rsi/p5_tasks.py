"""Phase 5 streams: long test histories (up to 100 tasks of one family) and long training streams for the horizon pilot.

Task ids: tokens carry a one-hot task id out of IDS = 24. Histories longer than 23 tasks reuse ids cyclically: task t gets
perm[t % 23] and the probe task always gets perm[23], so adjacent tasks never share an id and the probe's id never occurs in the
history. For n <= 23 tasks this is identical to distinct ids. (Multi models read ids only to detect task boundaries and whether
a query belongs to the current task; the Transformer groups tokens by id, so for it a reused id would merge two tasks; the
evaluation therefore gives the Transformer a window of its last 12 tasks, see p5_eval.)

Test sets (new seeds, independent of every Phase 4 test set; training and development kinds only, never the final kinds):
  long_within(kind, N)       100 short tasks of one family, then a probe task of the same family
  long_switch(old, N)        100 short tasks of an old family; then probes of new families are drawn by switch_probe(new, N)
  lifetime(kind, N, P, n)    P tasks of switching training families (each family 4 tasks, kinds drawn uniformly), then n tasks of
                             the target family, then a probe of it: longer lifetime without longer exposure to the target family
Training streams: batch_long(B, g, n_ex, segment) -- p4_tasks.batch with streams of n_ex examples instead of 60 and cyclic ids;
  segment=None    the same per-task family hazard as Phase 4 ("L": long lifetimes AND long uninterrupted runs of one family)
  segment=60      a new family is forced at the first task starting in each 60-example segment, and the hazard, the share of short
                  tasks and the kind draw are redrawn per segment ("L-concat": long lifetimes, the same family-run distribution as
                  60-example streams)
"""
import torch

import p4_tasks as T
from p2_tasks import D, IDS, NOISE, tokens

N_LONG, CYC = 100, IDS - 1
OLD = ("relu", "tree", "sine")


def seed5(*names):
    return 900_000 + sum((i + 1) * 137 * ord(ch) for i, ch in enumerate("/".join(names))) % 90_000


def cyc_ids(N, g, n_tasks):
    perm = torch.rand(N, IDS, generator=g).argsort(1)
    idx = torch.cat([torch.arange(n_tasks) % CYC, torch.tensor([CYC])])
    return perm[:, idx]                                                     # [N, n_tasks + 1]; last = probe id


def _probe(kind, S, N, g):
    a, w = T.draw_tasks(kind, S, N, 1, g)
    xn, yn = T.observe(kind, S, a, w, T.LONG, g)
    xq = torch.randn(N, 1, 16, D, generator=g)
    return dict(xn=xn[:, 0], yn=yn[:, 0], xq=xq[:, 0], yq=T.task_values(kind, S, a, w, xq)[:, 0])


def long_within(kind, N, n_hist=N_LONG):
    g = torch.Generator().manual_seed(seed5("within", kind))
    S = T.draw_family(kind, N, g)
    a, w = T.draw_tasks(kind, S, N, n_hist, g)
    x, y = T.observe(kind, S, a, w, T.SHORT, g)
    out = dict(kind=kind, S=S, x=x, y=y, ids=cyc_ids(N, g, n_hist))
    out.update(_probe(kind, S, N, g))
    return out


def long_switch(old, N, n_hist=N_LONG):
    g = torch.Generator().manual_seed(seed5("switch-old", old))
    S = T.draw_family(old, N, g)
    a, w = T.draw_tasks(old, S, N, n_hist, g)
    x, y = T.observe(old, S, a, w, T.SHORT, g)
    return dict(kind=old, S=S, x=x, y=y, ids=cyc_ids(N, g, n_hist))


def switch_probe(old, new, N):
    g = torch.Generator().manual_seed(seed5("switch-new", old, new))
    S = T.draw_family(new, N, g)
    out = dict(kind=new, S=S)
    out.update(_probe(new, S, N, g))
    return out


def lifetime(kind, N, P, n, run=4):
    """P tasks of switching training families (runs of `run` tasks), then n tasks of the target family, then a probe.
    marks[i] = 1 where a new family starts (announced streams)."""
    g = torch.Generator().manual_seed(seed5("lifetime", kind, str(P), str(n)))
    xs, ys, marks = [], [], []
    for f in range(P // run):
        k = T.TRAIN[int(torch.randint(len(T.TRAIN), (1,), generator=g))]
        Sf = T.draw_family(k, N, g)
        a, w = T.draw_tasks(k, Sf, N, run, g)
        x, y = T.observe(k, Sf, a, w, T.SHORT, g)
        xs.append(x), ys.append(y)
        marks += [1.0] + [0.0] * (run - 1)
    S = T.draw_family(kind, N, g)
    a, w = T.draw_tasks(kind, S, N, n, g)
    x, y = T.observe(kind, S, a, w, T.SHORT, g)
    xs.append(x), ys.append(y)
    marks += [1.0] + [0.0] * (n - 1)
    out = dict(kind=kind, S=S, x=torch.cat(xs, 1), y=torch.cat(ys, 1), ids=cyc_ids(N, g, P + n), marks=marks)
    out.update(_probe(kind, S, N, g))
    return out


# ------------------------------------------------------------------------------------------------ long training streams

def batch_long(B, g, n_ex, segment=None, kinds=T.TRAIN, meta=False):
    """As p4_tasks.batch (same outputs and loss weights), with n_ex examples per stream and cyclic task ids."""
    Tn = n_ex // T.SHORT
    u = lambda *s: torch.rand(*s, generator=g)
    if segment is None:
        p_short = u(B, 1).expand(B, Tn)
        lens = torch.where(u(B, Tn) < p_short, T.SHORT, T.LONG)
    else:
        nseg = n_ex // segment
        p_short = u(B, nseg)                                               # redrawn per segment (by the task's start below)
        lens = torch.full((B, Tn), T.SHORT)
    # task lengths, sequentially (segment mode needs each task's start to pick its segment's share of short tasks)
    r = u(B, Tn)
    start = torch.zeros(B, Tn + 1, dtype=torch.long)
    for t in range(Tn):
        if segment is not None:
            seg = (start[:, t] // segment).clamp(max=nseg - 1)
            lens[:, t] = torch.where(r[:, t] < p_short.gather(1, seg[:, None])[:, 0], T.SHORT, T.LONG)
        start[:, t + 1] = start[:, t] + lens[:, t]
    hz = torch.tensor((0.05, 0.15, 0.3))
    if segment is None:
        hazard = hz[torch.randint(3, (B, 1), generator=g)].expand(B, Tn)
    else:
        segh = hz[torch.randint(3, (B, nseg), generator=g)]
        tseg = (start[:, :Tn] // segment).clamp(max=nseg - 1)
        hazard = segh.gather(1, tseg)
    new = u(B, Tn) < hazard
    new[:, 0] = True
    if segment is not None:  # force a new family at the first task starting in each segment
        tseg = start[:, :Tn] // segment
        first = torch.cat([torch.ones(B, 1, dtype=torch.bool), tseg[:, 1:] != tseg[:, :-1]], 1)
        new = new | first
    if meta:
        return dict(start=start, new=new, lens=lens)
    fam = new.long().cumsum(1) - 1
    kind_of = torch.randint(len(kinds), (B, Tn), generator=g)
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
    y = torch.zeros(B, n_ex)
    yq = torch.zeros(B, n_ex + 1, 2)
    fam_kind = kind_of.gather(1, fam)
    ex_task = torch.nn.functional.one_hot(te, Tn).bool()                   # [B, n_ex, Tn]
    for ki, kind in enumerate(kinds):
        S = T.draw_family(kind, B * Tn, g)
        k = T.n_weights(kind, S)
        a = torch.randn(B, Tn, k, generator=g)
        wh = torch.randint(T.n_comp(kind), (B, Tn), generator=g)
        fidx = (torch.arange(B)[:, None] * Tn + fam).flatten()
        Sf = T.subset(S, fidx)
        # values of every example under its own task only (memory O(B * n_ex) per kind, not O(B * Tn * n_ex))
        at = a.gather(1, te[..., None].expand(-1, -1, k))                  # [B, n_ex, k]
        wt = wh.gather(1, te)
        St = T.subset(Sf, (torch.arange(B)[:, None] * Tn + te).flatten())
        vals = T.task_values(kind, St, at.reshape(B * n_ex, 1, k), wt.reshape(B * n_ex, 1), x.reshape(B * n_ex, 1, 1, D)).reshape(B, n_ex)
        sel = fam_kind.gather(1, te) == ki
        y = y + vals * sel
        tq = which_t                                                       # [B, n_ex+1, 2]
        aq = a.gather(1, tq.flatten(1)[..., None].expand(-1, -1, k)).reshape(B * (n_ex + 1) * 2, 1, k)
        wq = wh.gather(1, tq.flatten(1)).reshape(B * (n_ex + 1) * 2, 1)
        Sq = T.subset(Sf, (torch.arange(B)[:, None] * Tn + tq.flatten(1)).flatten())
        qv = T.task_values(kind, Sq, aq, wq, xq.reshape(B * (n_ex + 1) * 2, 1, 1, D)).reshape(B, n_ex + 1, 2)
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
    return demos, q, yq, weight


def run_stats(B, g, n_ex, segment=None):
    """Family-run lengths (tasks) and families per stream, from the same layout code as batch_long (layout only)."""
    lens_all, fams = [], []
    st = batch_long(B, g, n_ex, segment, meta=True)
    start, new = st["start"], st["new"]
    live = start[:, :-1] < n_ex                                            # tasks that start inside the stream
    for b in range(B):
        nb = new[b][live[b]].long().tolist()
        cuts = [i for i, v in enumerate(nb) if v] + [len(nb)]
        lens_all += [b2 - a2 for a2, b2 in zip(cuts, cuts[1:])]
        fams.append(len(cuts) - 1)
    return torch.tensor(lens_all, dtype=torch.float), torch.tensor(fams, dtype=torch.float), live.sum(1).float()
