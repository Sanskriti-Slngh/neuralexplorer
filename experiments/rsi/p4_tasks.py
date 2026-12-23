"""Phase 4 task families: nonlinear function classes with shared structure inside a family.

A family = a shared structure S; a task = y = a . f_S(x) + noise, with a ~ N(0, s^2 I) drawn per task. Knowing S ("told the family")
turns every task into exact Bayesian linear regression on the features f_S(x); that is the privileged reference.

Kinds (Garg et al. 2022 for relu and tree; Finn et al. 2017 / Devos and Dandi 2021 for sine; Phase 2 for line and plane):
  training      relu (3 hidden units), tree (depth 2, sign splits), sine (direction u, |u| in [0.5, 1.5]), line, plane
  development   relu-wide (5 units), tree-deep (depth 3), sine-two (two directions), mixture (each task one of two skeletons)
  final         relu-tanh, tree-oblique, sine-relu, axis-lines, three-lines  -- untouched until the very end
Every kind is scaled so that E[y^2] = 4 before noise (as in Phases 2 and 3), so a fresh learner's error starts near 1.
Same token format as Phase 2 (p2_tasks.tokens), so every Phase 2/3 model reads these streams.
"""
import math

import torch

from p2_tasks import D, IDS, NOISE, random_ids, tokens

TRAIN = ("relu", "tree", "sine", "line", "plane")
DEV = ("relu-wide", "tree-deep", "sine-two", "mixture")
FINAL = ("relu-tanh", "tree-oblique", "sine-relu", "axis-lines", "three-lines")
SHORT, LONG, N_EX = 5, 10, 60
N_HIST, N_OLD = 12, 8


def _orth(A):
    q, _ = torch.linalg.qr(A)
    return q


def draw_family(kind, N, g):
    """Shared structure for N families: a dict of tensors."""
    z = lambda *s: torch.randn(*s, generator=g)
    if kind in ("relu", "relu-wide", "relu-tanh"):
        h = 5 if kind == "relu-wide" else 3
        return {"W": z(N, h, D), "b": 0.5 * z(N, h)}
    if kind in ("tree", "tree-deep"):
        depth = 3 if kind == "tree-deep" else 2
        return {"coord": torch.randint(D, (N, 2 ** depth - 1), generator=g), "depth": depth}
    if kind == "tree-oblique":
        return {"dirs": z(N, 3, D)}
    if kind == "sine":
        u = z(N, D)
        return {"u": u / u.norm(dim=1, keepdim=True) * (0.5 + torch.rand(N, 1, generator=g))}
    if kind == "sine-two":
        u = z(N, 2, D)
        return {"u": u / u.norm(dim=2, keepdim=True) * (0.5 + torch.rand(N, 2, 1, generator=g))}
    if kind == "sine-relu":
        u = z(N, D)
        return {"u": u / u.norm(dim=1, keepdim=True) * (0.5 + torch.rand(N, 1, generator=g)), "W": z(N, 2, D), "b": 0.5 * z(N, 2)}
    if kind == "line":
        return {"P": _orth(z(N, D, 1))}
    if kind == "plane":
        return {"P": _orth(z(N, D, 2))}
    if kind == "axis-lines":
        return {"P": torch.eye(D)[None].expand(N, D, D)}
    if kind == "three-lines":
        return {"P": _orth(z(N, D, 3))}
    if kind == "mixture":
        base = ("relu", "tree", "sine")[int(torch.randint(3, (1,), generator=g))]
        return {"base": base, "parts": [draw_family(base, N, g), draw_family(base, N, g)]}
    raise ValueError(kind)


def features(kind, S, x):
    """f_S(x) for every family: x [N, ..., D] -> [N, ..., k] (unscaled). For mixtures see task_values."""
    sh = x.shape
    xf = x.reshape(sh[0], -1, D)
    if kind in ("relu", "relu-wide"):
        f = torch.relu(xf @ S["W"].mT + S["b"][:, None])
    elif kind == "relu-tanh":
        f = torch.tanh(xf @ S["W"].mT + S["b"][:, None])
    elif kind in ("tree", "tree-deep"):
        depth, c = S["depth"], S["coord"]
        node = torch.zeros(xf.shape[:2], dtype=torch.long)
        for _ in range(depth):
            go = xf.gather(2, c.gather(1, node)[..., None])[..., 0] > 0
            node = 2 * node + 1 + go.long()
        leaf = node - (2 ** depth - 1)
        f = torch.nn.functional.one_hot(leaf, 2 ** depth).float()
    elif kind == "tree-oblique":
        s = (xf @ S["dirs"].mT > 0).long()
        leaf = 2 * s[..., 0] + torch.where(s[..., 0] > 0, s[..., 2], s[..., 1])
        f = torch.nn.functional.one_hot(leaf, 4).float()
    elif kind in ("sine",):
        t = xf @ S["u"][:, :, None]
        f = torch.cat([torch.sin(t), torch.cos(t)], -1)
    elif kind == "sine-two":
        t = xf @ S["u"].mT
        f = torch.cat([torch.sin(t), torch.cos(t)], -1)
    elif kind == "sine-relu":
        t = xf @ S["u"][:, :, None]
        f = torch.cat([torch.sin(t), torch.cos(t), torch.relu(xf @ S["W"].mT + S["b"][:, None])], -1)
    elif kind in ("line", "plane", "axis-lines", "three-lines"):
        f = xf @ S["P"]
    else:
        raise ValueError(kind)
    return f.reshape(*sh[:-1], f.shape[-1])


SCALE = {}


def scale(kind):
    """Per-kind weight scale so that E[y^2] = 4 (Monte Carlo, fixed seed; cached)."""
    if kind not in SCALE:
        g = torch.Generator().manual_seed(12345)
        base = kind
        S = draw_family(base, 4000, g)
        if base == "mixture":
            SCALE[kind] = 1.0  # parts carry their own scale
            return 1.0
        f = features(base, S, torch.randn(4000, 64, D, generator=g))
        SCALE[kind] = math.sqrt(4.0 / f.square().sum(-1).mean().item())
    return SCALE[kind]


def task_values(kind, S, a, which, x):
    """y without noise. a [N, T, k] per-task weights; which [N, T] mixture component (ignored otherwise); x [N, T, n, D]."""
    if kind == "mixture":
        b = S["base"]
        ys = [task_values(b, P, a, which, x) for P in S["parts"]]
        return torch.where(which[..., None] == 0, ys[0], ys[1])
    if kind in ("axis-lines", "three-lines"):  # each task uses one column of P
        f = features(kind, S, x)  # [N, T, n, cols]
        sel = f.gather(-1, which[..., None, None].expand(*f.shape[:-1], 1))[..., 0]
        return scale(kind) * a[..., :1] * sel * math.sqrt(f.shape[-1])
    return scale(kind) * (features(kind, S, x) * a[..., None, :]).sum(-1)


def n_weights(kind, S):
    if kind == "mixture":
        return n_weights(S["base"], S["parts"][0])
    g = torch.Generator().manual_seed(0)
    return features(kind, S, torch.zeros(len(next(v for v in S.values() if torch.is_tensor(v))), 1, D)).shape[-1]


def n_comp(kind):
    return {"mixture": 2, "axis-lines": D, "three-lines": 3}.get(kind, 1)


def draw_tasks(kind, S, N, T, g):
    k = n_weights(kind, S)
    a = torch.randn(N, T, k, generator=g)
    which = torch.randint(n_comp(kind), (N, T), generator=g)
    return a, which


def observe(kind, S, a, which, n, g):
    x = torch.randn(*a.shape[:2], n, D, generator=g)
    return x, task_values(kind, S, a, which, x) + NOISE * torch.randn(*a.shape[:2], n, generator=g)


def subset(S, idx):
    if isinstance(S, dict) and "parts" in S:
        return {"base": S["base"], "parts": [subset(P, idx) for P in S["parts"]]}
    return {k: (v[idx] if torch.is_tensor(v) else v) for k, v in S.items()}


# ------------------------------------------------------------------------------------------------ training streams

def batch(B, g, kinds=TRAIN):
    """`switch` streams of training kinds: families change with a hazard; tasks are SHORT or LONG examples.
    Same outputs as p2_tasks.batch: demos [B, N_EX, D_IN], queries [B, N_EX+1, 2, D_IN], targets, weights."""
    T = N_EX // SHORT
    u = lambda *s: torch.rand(*s, generator=g)
    lens = torch.where(u(B, T) < u(B, 1), SHORT, LONG)
    start = torch.cat([torch.zeros(B, 1, dtype=torch.long), lens.cumsum(1)], 1)
    hazard = torch.tensor((0.05, 0.15, 0.3))[torch.randint(3, (B,), generator=g)]
    new = u(B, T) < hazard[:, None]
    new[:, 0] = True
    fam = new.long().cumsum(1) - 1                       # family index of each task, per stream
    kind_of = torch.randint(len(kinds), (B, T), generator=g)  # kind of family f is kind_of[:, f]
    # task values: for each kind, draw T families per stream and all tasks; then pick per task
    pos = torch.arange(N_EX + 1).expand(B, -1).contiguous()
    task = torch.searchsorted(start[:, 1:].contiguous(), pos, right=True)
    te = task[:, :N_EX]
    x = torch.randn(B, N_EX, D, generator=g)
    cur = torch.cat([te[:, :1], te], 1)
    nxt = task.clamp(max=T - 1)
    boundary = (nxt != cur) & (pos < N_EX)
    boundary[:, 0] = True
    which_t = torch.stack([cur, torch.where(boundary, nxt, cur)], 2)
    xq = torch.randn(B, N_EX + 1, 2, D, generator=g)
    y = torch.zeros(B, N_EX)
    yq = torch.zeros(B, N_EX + 1, 2)
    fam_kind = kind_of.gather(1, fam)                    # [B, T] kind of each task's family
    for ki, kind in enumerate(kinds):
        S = draw_family(kind, B * T, g)                  # one family per (stream, family index)
        a, which = draw_tasks(kind, S, B * T, 1, g)      # placeholder shapes; redrawn per task below
        k = a.shape[-1]
        a = torch.randn(B, T, k, generator=g)
        wh = torch.randint(n_comp(kind), (B, T), generator=g)
        fidx = (torch.arange(B)[:, None] * T + fam).flatten()
        Sf = subset(S, fidx)                             # structure of each task's family [B*T]
        # examples
        xt = torch.zeros(B, T, N_EX, D)
        mask = te[:, None, :] == torch.arange(T)[None, :, None]
        xt = torch.where(mask[..., None], x[:, None], xt)
        vals = task_values(kind, Sf, a.reshape(B * T, 1, k), wh.reshape(B * T, 1), xt.reshape(B * T, 1, N_EX, D)).reshape(B, T, N_EX)
        sel = (fam_kind == ki)[:, :, None] & mask
        y = y + (vals * sel).sum(1)
        qt = xq[:, None].expand(B, T, N_EX + 1, 2, D).reshape(B * T, 1, (N_EX + 1) * 2, D)
        qv = task_values(kind, Sf, a.reshape(B * T, 1, k), wh.reshape(B * T, 1), qt).reshape(B, T, N_EX + 1, 2)
        qsel = (fam_kind == ki)[:, :, None, None] & (which_t[:, None] == torch.arange(T)[None, :, None, None])
        yq = yq + (qv * qsel).sum(1)
    y = y + NOISE * torch.randn(B, N_EX, generator=g)
    ids = random_ids(B, g)[:, :T]
    use = (u(B) < 0.5).float()
    mark = new.float() * use[:, None]
    take = lambda a_, i: a_.gather(1, i)
    demos = tokens(x, y, take(ids, te), take(mark, te), use[:, None], torch.zeros(B, 1))
    fl = which_t.flatten(1)
    q = tokens(xq, None, take(ids, fl).view(which_t.shape), take(mark, fl).view(which_t.shape), use[:, None, None], torch.zeros(B, 1, 1))
    weight = torch.stack([(pos > 0).float(), boundary.float()], 2)
    return demos, q, yq, weight


# ------------------------------------------------------------------------------------------------ test sets

def seed_of(*names):
    return 700_000 + sum((i + 1) * 131 * ord(ch) for i, ch in enumerate("/".join(names))) % 90_000


def test_within(kind, N):
    """12 short tasks of one family, then a probe task (LONG examples) of the same family."""
    g = torch.Generator().manual_seed(seed_of("within", kind))
    S = draw_family(kind, N, g)
    a, which = draw_tasks(kind, S, N, N_HIST + 1, g)
    x, y = observe(kind, S, a, which, SHORT, g)
    xn, yn = observe(kind, S, a[:, -1:], which[:, -1:], LONG, g)
    xq = torch.randn(N, 1, 16, D, generator=g)
    return dict(kind=kind, S=S, a=a, which=which, x=x[:, :N_HIST], y=y[:, :N_HIST], xn=xn[:, 0], yn=yn[:, 0], xq=xq[:, 0],
                yq=task_values(kind, S, a[:, -1:], which[:, -1:], xq)[:, 0], ids=random_ids(N, g))


def test_switch(old, new, N):
    """8 short tasks of an old family, then a probe task of a new family (other kind or same kind, new structure)."""
    g = torch.Generator().manual_seed(seed_of("switch", old, new))
    So = draw_family(old, N, g)
    a, w = draw_tasks(old, So, N, N_OLD, g)
    x, y = observe(old, So, a, w, SHORT, g)
    Sn = draw_family(new, N, g)
    an, wn = draw_tasks(new, Sn, N, 1, g)
    xn, yn = observe(new, Sn, an, wn, LONG, g)
    xq = torch.randn(N, 1, 16, D, generator=g)
    return dict(kind=new, S=Sn, a=an, which=wn, x=x, y=y, xn=xn[:, 0], yn=yn[:, 0], xq=xq[:, 0],
                yq=task_values(new, Sn, an, wn, xq)[:, 0], ids=random_ids(N, g))
