"""Phase 2 task streams. One definition of every family, shared by training, tests and the ideal learners.

Every task is y = w.x + noise, with w = c + L z, z ~ N(0, I) and E|w|^2 = 4.
A family is made from standard normal latents, so drawing latents draws a family from its prior.
"""
import math
import os

import torch

D, N_EX, IDS, NOISE = int(os.environ.get("RSI_D", 4)), 48, 24, 0.1   # Phase 13: RSI_D selects the input dimension (default 4)
def result_root(sub, default):
    """Phase 13: results of runs at D != 4 live under results/rsi/p13/d{D}/{sub} so they never mix with the D = 4 results."""
    if D == 4:
        return default
    return os.path.normpath(os.path.join(os.path.dirname(os.path.abspath(__file__)), f"../../results/rsi/p13/d{D}/{sub}"))


ERR_NORM = 4.0   # Phase 13: target second moment E[y^2] (scale6 calibrates it to 4 at every D); errors and losses are / ERR_NORM.
                 # Up to Phase 12 they were / D, which equals / ERR_NORM exactly at D = 4, so no earlier result changes.
LONG = 6
TRAIN_KINDS = ("mean", "line", "plane", "none")
HELD_OUT = ("ellipsoid", "offset-line", "two-lines")
EIG = (2.8, 0.8, 0.3, 0.1)      # ellipsoid
EIG2 = (3.2, 0.8)               # ellipse inside the hidden plane of a linked stream
SPREAD = 0.3                    # mean
LATENTS = {"mean": 4, "line": 4, "plane": 8, "none": 0, "ellipsoid": 16, "offset-line": 8, "two-lines": 8}
D_IN = D + 2 + IDS + 3  # x, y, is-example, task id, new-family mark, marks in use, linked stream


def orth(A):
    """Gram-Schmidt on the columns of A [..., D, r]. Haar-distributed for normal A."""
    q = []
    for i in range(A.shape[-1]):
        v = A[..., i]
        for _ in range(2):
            for u in q:
                v = v - (v * u).sum(-1, keepdim=True) * u
        q.append(v / v.norm(dim=-1, keepdim=True))
    return torch.stack(q, -1)


def make(kind, z):
    """latents [..., LATENTS[kind]] -> c [..., D], L [..., C, D, r]; a task uses one of C components."""
    mat = lambda a, r: a.reshape(*a.shape[:-1], D, r)
    zero = z.new_zeros(*z.shape[:-1], D)
    if kind == "none":
        return zero, torch.eye(D, dtype=z.dtype).expand(*z.shape[:-1], 1, D, D)
    if kind == "mean":
        return math.sqrt(1 - SPREAD**2) * z, SPREAD * torch.eye(D, dtype=z.dtype).expand(*z.shape[:-1], 1, D, D)
    if kind == "line":
        return zero, 2 * orth(mat(z, 1))[..., None, :, :]
    if kind == "plane":
        return zero, math.sqrt(2) * orth(mat(z, 2))[..., None, :, :]
    if kind == "ellipsoid":
        return zero, (orth(mat(z, 4)) * z.new_tensor(EIG).sqrt())[..., None, :, :]
    if kind == "offset-line":
        return math.sqrt(0.5) * z[..., :4], math.sqrt(2) * orth(mat(z[..., 4:], 1))[..., None, :, :]
    if kind == "two-lines":
        return zero, 2 * torch.stack([orth(mat(z[..., :4], 1)), orth(mat(z[..., 4:], 1))], -3)
    raise ValueError(kind)


def make_linked(kind, zp, zf):
    """Families inside one hidden plane: zp [..., 8] plane latents, zf [..., F, 3] latents of each family.

    line: one direction in the plane.  disc: the whole plane.  mix: each family is one or the other
    (training).  ellipse: both directions, one stronger (held out)."""
    P, R = orth(zp.reshape(*zp.shape[:-1], D, 2)), zf[..., :2] / zf[..., :2].norm(dim=-1, keepdim=True)
    rot = torch.stack([R, torch.stack([-R[..., 1], R[..., 0]], -1)], -1)
    scale = lambda a, b: zf.new_tensor((a, b)).sqrt().expand(*zf.shape[:-1], 2)
    if kind == "mix":
        s = torch.where(zf[..., 2:] > 0, scale(4.0, 0.0), scale(2.0, 2.0))
    else:
        s = scale(*{"line": (4.0, 0.0), "disc": (2.0, 2.0), "ellipse": EIG2}[kind])
    L = P[..., None, :, :] @ (rot * s[..., None, :])
    return L.new_zeros(L.shape[:-1])[..., :D], L[..., None, :, :]


def draw(c, L, n, g):
    """n tasks for each family: [..., n, D]"""
    C, r = L.shape[-3], L.shape[-1]
    z = torch.randn(*c.shape[:-1], n, r, generator=g, dtype=c.dtype)
    which = torch.randint(C, (*c.shape[:-1], n), generator=g)
    w = torch.einsum("...cdr,...nr->...ncd", L, z)
    return c[..., None, :] + w.gather(-2, which[..., None, None].expand(*which.shape, 1, D))[..., 0, :]


def observe(w, k, g):
    x = torch.randn(*w.shape[:-1], k, D, generator=g)
    y = (x * w[..., None, :]).sum(-1)
    return x, y + NOISE * torch.randn(y.shape, generator=g)


def tokens(x, y, ids, mark, use, linked):
    """x [..., D]; y [...] or None for a query; ids, mark, use, linked broadcast to x's leading shape."""
    s = x.shape[:-1]
    f = lambda a: torch.as_tensor(a, dtype=torch.float).expand(s)
    yy = torch.zeros(s) if y is None else y
    flag = f(0.0 if y is None else 1.0)
    return torch.cat([x, torch.stack([yy, flag], -1), torch.nn.functional.one_hot(ids.expand(s), IDS).float(),
                      torch.stack([f(mark), f(use), f(linked)], -1)], -1)


def random_ids(B, g):
    return torch.rand(B, IDS, generator=g).argsort(1)


def batch(cond, B, short, g):
    """cond: stay (one family per stream) | switch. Half of the streams are linked."""
    T, H = N_EX // short, B // 2
    u = lambda *s: torch.rand(*s, generator=g)
    pick = lambda opts, n: torch.tensor(opts)[torch.randint(len(opts), (n,), generator=g)]
    lens = torch.where(u(B, T) < u(B, 1), short, LONG)
    start = torch.cat([torch.zeros(B, 1, dtype=torch.long), lens.cumsum(1)], 1)  # [B, T+1]
    hazard = torch.cat([pick((0.15, 0.3), H), pick((0.05, 0.15, 0.3), B - H)]) * (cond == "switch")
    new = u(B, T) < hazard[:, None]
    new[:, 0] = True
    fam = new.long().cumsum(1) - 1
    # tasks
    n = lambda *s: torch.randn(*s, generator=g)
    cs, Ls = make_linked("mix", n(H, 8), n(H, T, 3))
    w = torch.empty(B, T, D)
    w[:H] = (Ls[:, :, 0].gather(1, fam[:H, :, None, None].expand(-1, -1, D, 2)) @ n(H, T, 2)[..., None])[..., 0]
    U = B - H
    kind = torch.randint(len(TRAIN_KINDS), (U, T), generator=g).gather(1, fam[H:])
    cand, f = [], fam[H:, :, None]
    for k in TRAIN_KINDS:
        c, L = make(k, n(U, T, LATENTS[k]))
        c, L = c.gather(1, f.expand(-1, -1, D)), L[:, :, 0].gather(1, f[..., None].expand(-1, -1, D, L.shape[-1]))
        cand.append(c + (L @ n(U, T, L.shape[-1])[..., None])[..., 0])
    w[H:] = torch.stack(cand, 2).gather(2, kind[..., None, None].expand(-1, -1, 1, D))[:, :, 0]
    ids = random_ids(B, g)[:, :T]
    use = (u(B) < 0.5).float()
    linked = (torch.arange(B) < H).float()
    mark = new.float() * use[:, None]
    # examples: which task each one belongs to
    pos = torch.arange(N_EX + 1).expand(B, -1).contiguous()
    task = torch.searchsorted(start[:, 1:].contiguous(), pos, right=True)  # task that example n (0-based) belongs to
    te = task[:, :N_EX]
    take = lambda a, i: a.gather(1, i)
    takew = lambda i: w.gather(1, i[..., None].expand(-1, -1, D))
    x = torch.randn(B, N_EX, D, generator=g)
    y = (x * takew(te)).sum(-1) + NOISE * torch.randn(B, N_EX, generator=g)
    demos = tokens(x, y, take(ids, te), take(mark, te), use[:, None], linked[:, None])
    # two questions after n examples: the task of the latest example, and at a boundary the next task
    cur = torch.cat([te[:, :1], te], 1)
    nxt = task.clamp(max=T - 1)
    boundary = (nxt != cur) & (pos < N_EX)
    boundary[:, 0] = True
    which = torch.stack([cur, torch.where(boundary, nxt, cur)], 2)
    weight = torch.stack([(pos > 0).float(), boundary.float()], 2)
    fl = which.flatten(1)
    xq = torch.randn(B, N_EX + 1, 2, D, generator=g)
    sh = which.shape
    q = tokens(xq, None, take(ids, fl).view(sh), take(mark, fl).view(sh), use[:, None, None], linked[:, None, None])
    return demos, q, (xq * takew(fl).view(*sh, D)).sum(-1), weight


# ------------------------------------------------------------------------------------------- test sets

N_HIST, N_OLD, N_AFTER, FAMS = 12, 8, 4, 4
PER_FAM = 3  # short tasks per family in linked tests


def _pack(w_hist, w_new, g, **extra):
    """History tasks get 3 examples (a test with 2 uses the first 2), probe tasks get LONG."""
    x, y = observe(w_hist, 3, g)
    xn, yn = observe(w_new, LONG, g)
    return dict(w_hist=w_hist, x=x, y=y, w_new=w_new, xn=xn, yn=yn, ids=random_ids(len(w_hist), g), **extra)


def seed_of(*names):
    return 900_000 + sum((i + 1) * 131 * ord(ch) for i, ch in enumerate("/".join(names))) % 90_000


def test_within(kind, N):
    """12 short tasks of one family, then a probe task of the same family."""
    g = torch.Generator().manual_seed(seed_of("within", kind))
    c, L = make(kind, torch.randn(N, LATENTS[kind], generator=g))
    w = draw(c, L, N_HIST + 1, g)
    return _pack(w[:, :-1], w[:, -1], g, c=c, L=L)


def test_linked(kind, N):
    """4 families of 3 short tasks inside one hidden plane, then a probe task of a fifth family."""
    g = torch.Generator().manual_seed(seed_of("linked", kind))
    c, L = make_linked(kind, torch.randn(N, 8, generator=g), torch.randn(N, FAMS + 1, 3, generator=g))
    w = draw(c, L, PER_FAM, g)
    return _pack(w[:, :FAMS].flatten(1, 2), w[:, FAMS, 0], g, c=c[:, FAMS], L=L[:, FAMS])


def test_switch(old, new, N):
    """8 short tasks of an old family, then a new family: a probe task, 4 short tasks, a second probe task."""
    g = torch.Generator().manual_seed(seed_of("switch", old, new))
    c, L = make(old, torch.randn(N, LATENTS[old], generator=g))
    w_old = draw(c, L, N_OLD, g)
    c, L = make(new, torch.randn(N, LATENTS[new], generator=g))
    w = draw(c, L, N_AFTER + 2, g)
    a, b = _pack(w_old, w[:, 0], g), _pack(w[:, 1:-1], w[:, -1], g)
    return dict(a, w_after=b["w_hist"], x_after=b["x"], y_after=b["y"], w_new2=b["w_new"], xn2=b["xn"], yn2=b["yn"])
