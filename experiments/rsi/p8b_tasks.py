"""Phase 8b diagnostic streams (research/rsi_phase8b_plan.md): p6_tasks.cross_streams with VARIABLE family lengths in the 48-task history.

Every stream draws its own family lengths, uniform on {LMIN..LMAX} (mean 4, as the fixed RUN = 4 of the original), so family boundaries
fall at different, unpredictable positions in every stream and no fixed period can line up with them. Family kinds are drawn from the
training classes exactly as in the original; the held-out target family (NMAX tasks + probe) is unchanged.

Also returns three reset schedules over lifetime positions p = 0..60 (history tasks 0..47, target tasks 48..59; the probe after n_t
target tasks shares position 48 + n_t with target task n_t, so the probe after the 12th is at 60). A reset at p means the bank is reset before position p.
  R_genuine   at every genuine family start (history family starts and the target-family entry, p = 48)
  R_periodic  every P_PER = 4 positions, with a random phase per stream (independent of the boundaries)
  R_random    the same number of resets as R_genuine in that stream, at uniformly random positions in 1..60
Positions are drawn with the stream generator, so the schedules are identical for every arm (paired).
"""
import torch

import p4_tasks as T
import p6_tasks as W

LMIN, LMAX, FPOOL, P_PER = 2, 6, 24, 4
NPOS = W.PMAX + W.NMAX + 1        # positions 0..60: 48 history tasks, 12 target tasks, and the probe after the 12th


def cross_streams_var(kind, N, r=None, tag="var9"):
    g = torch.Generator().manual_seed(W.seed6(tag, kind, str(r)))
    U, rr = W.draw_world(N, g, r)
    U2, _ = W.draw_world(N, g, rr)
    L = torch.randint(LMIN, LMAX + 1, (N, FPOOL), generator=g)
    start = torch.cumsum(L, 1) - L                                          # [N, F] first task of each family
    j = torch.arange(W.PMAX)
    fam = (start[:, :, None] <= j[None, None]).sum(1) - 1                   # [N, 48] family index of each history task
    within = j[None] - start.gather(1, fam)                                 # position inside its family
    S5 = T.SHORT
    xp = torch.zeros(N, W.PMAX, S5, W.D)
    ys, yd = torch.zeros(N, W.PMAX, S5), torch.zeros(N, W.PMAX, S5)
    kinds = []
    for f in range(FPOOL):
        k = W.TRAIN[int(torch.randint(len(W.TRAIN), (1,), generator=g))]
        Sf = W.draw_family(k, N, g)
        a, w = W.draw_tasks(k, Sf, N, LMAX, g)
        x, y, eps = W.observe(k, Sf, a, w, S5, g, U, rr)
        _, y2, _ = W.observe(k, Sf, a, w, S5, g, U2, rr, x=x, eps=eps)
        sel = fam == f
        idx = within.clamp(0, LMAX - 1)
        gx = x.gather(1, idx[..., None, None].expand(-1, -1, S5, W.D))
        xp = torch.where(sel[..., None, None], gx, xp)
        ys = torch.where(sel[..., None], y.gather(1, idx[..., None].expand(-1, -1, S5)), ys)
        yd = torch.where(sel[..., None], y2.gather(1, idx[..., None].expand(-1, -1, S5)), yd)
        kinds.append(k)
    S = W.draw_family(kind, N, g)
    a, w = W.draw_tasks(kind, S, N, W.NMAX, g)
    xt, yt, _ = W.observe(kind, S, a, w, S5, g, U, rr)
    a1, w1 = W.draw_tasks(kind, S, N, 1, g)
    xn, yn, _ = W.observe(kind, S, a1, w1, T.LONG, g, U, rr)
    xq = torch.randn(N, 1, 16, W.D, generator=g)
    yq = W.values(kind, S, a1, w1, xq, U, rr)
    ids = W.cyc_ids(N, g, W.PMAX + W.NMAX)
    hist_marks = (within == 0).float()
    marks = torch.cat([hist_marks, torch.ones(N, 1), torch.zeros(N, W.NMAX)], 1)         # [N, 61]
    # ---- reset schedules (position 0 is the lifetime's first task: a reset there does nothing)
    Rg = marks.bool().clone()
    Rg[:, 0] = False
    phase = torch.randint(P_PER, (N, 1), generator=g)
    pos = torch.arange(NPOS)[None]
    Rp = ((pos + phase) % P_PER == 0) & (pos > 0)
    K = Rg.sum(1)
    order = torch.rand(N, NPOS - 1, generator=g).argsort(1) + 1             # random permutation of positions 1..60
    rank = torch.empty_like(order)
    rank.scatter_(1, order - 1, torch.arange(NPOS - 1).expand(N, -1).clone())
    Rr = torch.zeros(N, NPOS, dtype=torch.bool)
    Rr[:, 1:] = rank < K[:, None]
    return dict(kind=kind, U=U, U2=U2, r=rr, S=S, a1=a1, w1=w1, fam_len=L, fam=fam, fam_kinds=kinds,
                xp=xp, yp_same=ys, yp_diff=yd, xt=xt, yt=yt, ids=ids, marks=marks,
                xn=xn[:, 0], yn=yn[:, 0], xq=xq[:, 0], yq=yq[:, 0], R_genuine=Rg, R_periodic=Rp, R_random=Rr)
