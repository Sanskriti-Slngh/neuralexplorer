"""Phase 11 streams (research/rsi_phase11_plan.md sections 2 and 3).

batch_drift: p7_tasks.batch_world7 with a per-stream WORLD SCHEDULE (the hidden subspace may change from task to task; never marked).
  type uniform over {0 stationary, 1 gradual, 2 abrupt, 3 recurring}:
    gradual   U_t = exp(t theta A) U_0, A random skew-symmetric with |A|_F = sqrt 2, theta ~ U(1, 4) degrees per task
    abrupt    after task 4, each task with hazard h in {1/30, 1/15, 1/8} (per stream) starts a fresh world of the same rank
    recurring the same change process, alternating between two worlds
  Everything else (lengths, hazard of families, kinds, tail, ids, marks, queries, loss weights) as batch_world7.
"""
import math

import torch

import p4_tasks as T
from p2_tasks import D, IDS, NOISE, tokens
import p6_tasks as W6
from p6_tasks import RMAX, TRAIN, draw_world, proj, scale6, draw_family, n_weights, n_comp, raw_values
from p7_tasks import CUT, TAIL_W

LAST = {}


def world_schedule(B, Tn, g, U0, r, typ=None):
    """-> Ut [B, Tn, D, RMAX], typ [B], change [B, Tn] (a new world starts at that task)."""
    if typ is None:
        typ = torch.randint(4, (B,), generator=g)
    Z = torch.randn(B, D, D, generator=g)
    A = Z - Z.mT
    A = A / A.flatten(1).norm(dim=1).clamp(min=1e-9)[:, None, None] * math.sqrt(2)
    theta = (1 + 3 * torch.rand(B, generator=g)) * math.pi / 180
    t = torch.arange(Tn, dtype=torch.float)
    R = torch.linalg.matrix_exp(A[:, None] * (theta[:, None] * t)[:, :, None, None])      # [B, Tn, D, D]
    Ug = R @ U0[:, None]
    h = torch.tensor([1 / 30, 1 / 15, 1 / 8])[torch.randint(3, (B,), generator=g)]
    ch = torch.rand(B, Tn, generator=g) < h[:, None]
    ch[:, :4] = False
    seg = ch.long().cumsum(1)                                                               # [B, Tn]
    Un, _ = draw_world(B * (Tn + 1), g, r.repeat_interleave(Tn + 1))
    Un = Un.view(B, Tn + 1, D, W6.RMAX).clone()
    Un[:, 0] = U0
    Ua = Un.gather(1, seg[..., None, None].expand(B, Tn, D, W6.RMAX))
    Ur = torch.where((seg % 2 == 0)[..., None, None], U0[:, None].expand(B, Tn, D, W6.RMAX), Un[:, 1:2].expand(B, Tn, D, W6.RMAX))
    Us = U0[:, None].expand(B, Tn, D, W6.RMAX)
    ty = typ.view(B, 1, 1, 1)
    Ut = torch.where(ty == 1, Ug, torch.where(ty == 2, Ua, torch.where(ty == 3, Ur, Us)))
    change = ch & (typ >= 2)[:, None]
    return Ut, typ, change


def batch_drift(B, g, n_ex, kinds=TRAIN, typ=None):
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
    tail = start[:, :Tn] >= n_ex - CUT
    first_tail = tail & ~torch.cat([torch.zeros(B, 1, dtype=torch.bool), tail[:, :-1]], 1)
    new = new | first_tail
    fam = new.long().cumsum(1) - 1
    kind_of = torch.randint(len(kinds), (B, Tn), generator=g)
    novel = torch.randint(len(kinds), (B, 1), generator=g)
    shift = torch.randint(1, len(kinds), (B, Tn), generator=g)
    kind_of = torch.where(kind_of == novel, (novel + shift) % len(kinds), kind_of)
    fam_tail = (new.long().cumsum(1) - 1).masked_fill(~first_tail, 10 ** 6).min(1).values[:, None]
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
    Ut, typ_, change = world_schedule(B, Tn, g, U, r, typ)
    Pt = proj(Ut.reshape(B * Tn, D, W6.RMAX)).view(B, Tn, D, D)
    P_ex = Pt.gather(1, te[..., None, None].expand(B, n_ex, D, D))                           # [B, n_ex, D, D]
    nq = (n_ex + 1) * 2
    P_q = Pt.gather(1, which_t.reshape(B, nq)[..., None, None].expand(B, nq, D, D))         # [B, nq, D, D]
    sc_of = lambda kind: W6.scales(kind)[r - 1]
    xt = (x[..., None, :] @ P_ex)[..., 0, :]
    xqt = (xq.reshape(B, nq, D)[..., None, :] @ P_q)[..., 0, :].reshape(B, n_ex + 1, 2, D)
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
        Pe = P_ex.reshape(B * n_ex, D, D)
        vals = raw_values(kind, St, at.reshape(B * n_ex, 1, k), wt.reshape(B * n_ex, 1), xt.reshape(B * n_ex, 1, 1, D), Pe)
        vals = vals.reshape(B, n_ex) * sc[:, None]
        sel = fam_kind.gather(1, te) == ki
        y = y + vals * sel
        tq = which_t
        aq = a.gather(1, tq.flatten(1)[..., None].expand(-1, -1, k)).reshape(B * nq, 1, k)
        wq = wh.gather(1, tq.flatten(1)).reshape(B * nq, 1)
        Sq = T.subset(Sf, (torch.arange(B)[:, None] * Tn + tq.flatten(1)).flatten())
        Pq = P_q.reshape(B * nq, D, D)
        qv = raw_values(kind, Sq, aq, wq, xqt.reshape(B * nq, 1, 1, D), Pq).reshape(B, n_ex + 1, 2) * sc[:, None, None]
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
    tail_q = tail.gather(1, which_t.flatten(1)).view(which_t.shape).float()
    weight = weight * (1.0 + (TAIL_W - 1.0) * tail_q)
    LAST.update(U=U, Ut=Ut, typ=typ_, change=change, r=r, x=x, y=y, yq=yq, te=te, fam_kind=fam_kind, weight=weight)
    return demos, q, yq, weight
