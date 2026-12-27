"""Phase 6 world streams (research/rsi_phase6_proposal.md, approved 2026-12-23).

A lifetime ("world") draws a hidden subspace U (D x r, r = 1 or 2 with probability 1/2, orthonormal columns; for r = 1 the second
column is zero). Every family in that lifetime sees the inputs only through the projection P = U U^T: a task is
    y = scale6(kind, r) * a . f_S(P x) + noise,
with the Phase 4 family structure S and per-task weights a unchanged. The learner always sees the raw x. So nothing about any one family
carries over to a new family, but the input metric does: a learner that infers U from earlier, unrelated families can learn a NEW
function class faster. scale6 keeps E[y^2] = 4 under the projection, per kind and r (Monte Carlo, fixed seed).

Training classes: the Phase 4 training kinds (relu, tree, sine, line, plane), each composed with P.
Held-out classes (never used in any training stream, here or in earlier phases):
  far    quad (3 directions: (w . x)^2 - |w|^2),  bump (3 Gaussian bumps exp(-|x - c|^2 / 2), centres c inside the subspace)
  near   abs (3 units |w . x + b|; abs = relu(z) + relu(-z), so it lies in the span of relu-type features)
         sine-two (a Phase 4 development kind, evaluated in Phases 4-5 but never trained)
The Phase 4 final kinds (relu-tanh, tree-oblique, sine-relu, axis-lines, three-lines) are not used.

Independence: training streams draw U from the training generator (p2_train seeds >= 500,000,000 per step); evaluation streams draw U
from generators seeded by name (seed6, 2,000,000-2,090,000), so no evaluation world is a training world (tested in test_p6.py).
"""
import math
import os

import torch

import p4_tasks as T
from p2_tasks import D, IDS, NOISE, tokens

TRAIN = T.TRAIN
HELD_FAR, HELD_NEAR = ("quad", "bump"), ("abs", "sine-two")
HELD = HELD_FAR + HELD_NEAR
# Evaluation-world namespace. "cross" = the Phase 5-7 pilot worlds. Set RSI_CROSS_TAG to draw independent
# evaluation worlds (Phase 7 replication uses "cross-rep7"); every arm in a run must share one tag so streams stay paired.
CROSS_TAG = os.environ.get("RSI_CROSS_TAG", "cross")
OWN = ("quad", "bump", "abs")          # held-out classes defined here
RMAX = 2
CALLS = {}                             # kind -> number of value computations (instrumentation for the unseen-class test)


def seed6(*names):
    return 2_000_000 + sum((i + 1) * 131 * ord(ch) for i, ch in enumerate("/".join(names))) % 90_000


# ------------------------------------------------------------------------------------------------ worlds
RANKS = None   # Phase 13: optional tuple of ranks drawn uniformly when r is None (None = the original r in {1, 2} draw, unchanged)


def draw_world(N, g, r=None):
    """U [N, D, RMAX] (orthonormal columns; zero columns beyond r), r [N]."""
    if r is None and RANKS is not None:
        r = torch.tensor(RANKS)[torch.randint(len(RANKS), (N,), generator=g)]
    elif r is None:
        r = 1 + (torch.rand(N, generator=g) < 0.5).long()
    elif isinstance(r, int):
        r = torch.full((N,), r, dtype=torch.long)
    U, _ = torch.linalg.qr(torch.randn(N, D, RMAX, generator=g))
    U = U * (torch.arange(RMAX)[None, None, :] < r[:, None, None]).float()
    return U, r


def proj(U):
    return U @ U.mT                                                       # [N, D, D]


def project(x, Pm):
    """x [N, ..., D], Pm [N, D, D] -> P x per stream."""
    sh = x.shape
    return (x.reshape(sh[0], -1, D) @ Pm).reshape(sh)                     # P symmetric


# ------------------------------------------------------------------------------------------------ held-out classes
def draw_family(kind, N, g):
    z = lambda *s: torch.randn(*s, generator=g)
    if kind == "quad":
        w = z(N, 3, D)
        return {"w": w / w.norm(dim=2, keepdim=True)}
    if kind == "bump":
        return {"c": z(N, 3, D)}
    if kind == "abs":
        return {"W": z(N, 3, D), "b": 0.5 * z(N, 3)}
    return T.draw_family(kind, N, g)


def features(kind, S, xt, Pm=None):
    """Unscaled features of held-out classes at projected inputs xt [N, ..., D]."""
    sh = xt.shape
    xf = xt.reshape(sh[0], -1, D)
    if kind == "quad":
        w = S["w"] if Pm is None else S["w"] @ Pm                         # directions inside the subspace
        f = (xf @ w.mT).square() - w.square().sum(-1)[:, None]
    elif kind == "bump":
        c = S["c"] if Pm is None else S["c"] @ Pm                         # centres inside the subspace
        f = torch.exp(-0.5 * (xf[:, :, None] - c[:, None]).square().sum(-1))
    elif kind == "abs":
        f = (xf @ S["W"].mT + S["b"][:, None]).abs()
    else:
        raise ValueError(kind)
    return f.reshape(*sh[:-1], f.shape[-1])


def n_weights(kind, S):
    return 3 if kind in OWN else T.n_weights(kind, S)


def n_comp(kind):
    return 1 if kind in OWN else T.n_comp(kind)


def raw_values(kind, S, a, which, xt, Pm):
    """Unscaled noiseless values: a [N, T, k], xt [N, T, n, D] projected inputs."""
    CALLS[kind] = CALLS.get(kind, 0) + 1
    if kind in OWN:
        return (features(kind, S, xt, Pm) * a[..., None, :]).sum(-1)
    return T.task_values(kind, S, a, which, xt) / T.scale(kind)


SCALE6 = {}


def scales(kind):
    """Phase 13: per-rank scales for ranks 1..RMAX (RMAX read at call time); identical to the former [scale6(kind, 1), scale6(kind, 2)] at RMAX = 2."""
    return torch.tensor([scale6(kind, j) for j in range(1, RMAX + 1)])


def scale6(kind, r):
    """Weight scale so that E[y^2] = 4 under the world projection with subspace dimension r (Monte Carlo, fixed seed; cached)."""
    key = (kind, int(r))
    if key not in SCALE6:
        g = torch.Generator().manual_seed(54321 + 7 * int(r))
        N = 4000
        U, _ = draw_world(N, g, int(r))
        Pm = proj(U)
        S = draw_family(kind, N, g)
        k = n_weights(kind, S)
        a = torch.randn(N, 1, k, generator=g)
        wh = torch.randint(n_comp(kind), (N, 1), generator=g)
        x = torch.randn(N, 1, 64, D, generator=g)
        v = raw_values(kind, S, a, wh, project(x, Pm), Pm)
        CALLS[kind] -= 1                                                  # calibration is not a stream
        SCALE6[key] = math.sqrt(4.0 / v.square().mean().item())
    return SCALE6[key]


def values(kind, S, a, which, x, U, r):
    """Noiseless y of raw inputs x [N, T, n, D] in worlds (U, r) [N]."""
    Pm = proj(U)
    v = raw_values(kind, S, a, which, project(x, Pm), Pm)
    sc = scales(kind)[r - 1]
    return v * sc.view(-1, *[1] * (v.dim() - 1))


def draw_tasks(kind, S, N, Tn, g):
    return torch.randn(N, Tn, n_weights(kind, S), generator=g), torch.randint(n_comp(kind), (N, Tn), generator=g)


def observe(kind, S, a, which, n, g, U, r, x=None, eps=None):
    """Examples of N x Tn tasks; x and eps may be given (to reuse identical inputs and noise under another world)."""
    if x is None:
        x = torch.randn(*a.shape[:2], n, D, generator=g)
    if eps is None:
        eps = torch.randn(*a.shape[:2], n, generator=g)
    return x, values(kind, S, a, which, x, U, r) + NOISE * eps, eps


# ------------------------------------------------------------------------------------------------ training streams
def batch_world(B, g, n_ex, kinds=TRAIN):
    """As p5_tasks.batch_long with segment=None (same task lengths, hazard, ids, marks, queries and loss weights), with one world per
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
    U, r = draw_world(B, g)
    Pm = proj(U)
    sc_of = lambda kind: scales(kind)[r - 1]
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
    LAST.update(U=U, r=r, x=x, y=y, te=te, fam_kind=fam_kind, kinds=kinds)
    return demos, q, yq, weight


LAST = {}


# ------------------------------------------------------------------------------------------------ evaluation streams
PMAX, RUN, NMAX = 48, 4, 12


def cyc_ids(N, g, n_tasks):
    perm = torch.rand(N, IDS, generator=g).argsort(1)
    idx = torch.arange(n_tasks + 1) % IDS
    return perm[:, idx]


def cross_streams(kind, N, r=None):
    """Paired streams for a held-out target class. One draw serves every condition:
      prefix: PMAX tasks (runs of RUN tasks per family, training classes), raw inputs x and noise eps shared by both worlds;
              y_same in the target's world U, y_diff in an independent world U2 (same r);
      target: NMAX tasks + probe (LONG examples, 16 query points) of the held-out class, in world U only.
    So fresh, same-world and different-world conditions see identical target tasks and observations, and the two experienced
    conditions see identical prefix inputs, family structures and weights; only the world that generated the prefix y differs."""
    g = torch.Generator().manual_seed(seed6(CROSS_TAG, kind, str(r)))
    U, rr = draw_world(N, g, r)
    U2, _ = draw_world(N, g, rr)
    xs, ys, yd, marks, kinds = [], [], [], [], []
    for f in range(PMAX // RUN):
        k = TRAIN[int(torch.randint(len(TRAIN), (1,), generator=g))]
        Sf = draw_family(k, N, g)
        a, w = draw_tasks(k, Sf, N, RUN, g)
        x, y, eps = observe(k, Sf, a, w, T.SHORT, g, U, rr)
        _, y2, _ = observe(k, Sf, a, w, T.SHORT, g, U2, rr, x=x, eps=eps)
        xs.append(x), ys.append(y), yd.append(y2)
        marks += [1.0] + [0.0] * (RUN - 1)
        kinds.append((k, Sf, a, w, eps))
    S = draw_family(kind, N, g)
    a, w = draw_tasks(kind, S, N, NMAX, g)
    xt, yt, _ = observe(kind, S, a, w, T.SHORT, g, U, rr)
    a1, w1 = draw_tasks(kind, S, N, 1, g)
    xn, yn, _ = observe(kind, S, a1, w1, T.LONG, g, U, rr)
    xq = torch.randn(N, 1, 16, D, generator=g)
    yq = values(kind, S, a1, w1, xq, U, rr)
    return dict(kind=kind, U=U, U2=U2, r=rr, S=S, prefix=kinds, a1=a1, w1=w1,
                xp=torch.cat(xs, 1), yp_same=torch.cat(ys, 1), yp_diff=torch.cat(yd, 1), xt=xt, yt=yt,
                ids=cyc_ids(N, g, PMAX + NMAX), marks=marks + [1.0] + [0.0] * (NMAX - 1),
                xn=xn[:, 0], yn=yn[:, 0], xq=xq[:, 0], yq=yq[:, 0])
