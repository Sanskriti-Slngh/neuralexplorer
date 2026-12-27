"""Phase 10 worlds (research/rsi_phase10_plan.md section 2 and 5).

- Multiple history schedules: every evaluation set is 10 independent schedules per class, each drawn by the unchanged Phase 6 / 8b
  generators under its own sub-tag "<tag>/s<j>"; the merged streams carry "sched" [N] (schedule index) for the cluster bootstrap.
- Zero-shot axes by temporarily setting module parameters of p6_tasks / p4_tasks / p6_refs (noise, history length, short-task length,
  maximum subspace rank, target complexity, history kinds) inside `setting(...)`; everything is restored on exit.
- Four new function classes (prod, cubic, saw, gpsample), defined 2026-12-25 in the pre-registration, added to p6_tasks's own
  held-out-class machinery by patching draw_family / features / n_weights / values / OWN. With the default setting the patched
  functions reproduce the original streams exactly (test_p10).
"""
import contextlib
import hashlib
import math

import torch

import p4_tasks as T
import p6_refs as RF
import p6_tasks as W
import p8b_tasks as V

NEW = ("prod", "cubic", "saw", "gpsample")
CONF = ("relu-tanh", "tree-oblique", "sine-relu", "axis-lines", "three-lines")     # confirmation kinds: never used
UNITS = [3]
ORIG = dict(draw_family=W.draw_family, features=W.features, n_weights=W.n_weights, values=W.values, OWN=W.OWN,
            NOISE=W.NOISE, RF_NOISE=RF.NOISE, PMAX=W.PMAX, SHORT=T.SHORT, RMAX=W.RMAX, TRAIN=W.TRAIN)


def _unit(a):
    return a / a.norm(dim=-1, keepdim=True)


def draw_family10(kind, N, g):
    k = UNITS[0]
    z = lambda *s: torch.randn(*s, generator=g)
    D = W.D
    if kind == "quad":
        return {"w": _unit(z(N, k, D))}
    if kind == "bump":
        return {"c": z(N, k, D)}
    if kind == "abs":
        return {"W": z(N, k, D), "b": 0.5 * z(N, k)}
    if kind == "prod":
        return {"u": _unit(z(N, 3, D)), "v": _unit(z(N, 3, D))}
    if kind == "cubic":
        return {"w": _unit(z(N, 3, D))}
    if kind == "saw":
        return {"w": _unit(z(N, 3, D)), "b": 2.0 * torch.rand(N, 3, generator=g)}
    if kind == "gpsample":
        return {"om": z(N, 8, D), "b": 2 * math.pi * torch.rand(N, 8, generator=g)}
    assert kind not in CONF, kind
    return T.draw_family(kind, N, g)


def features10(kind, S, xt, Pm=None):
    if kind in ("quad", "bump", "abs"):
        return ORIG["features"](kind, S, xt, Pm)
    sh = xt.shape
    xf = xt.reshape(sh[0], -1, W.D)
    P = (lambda a: a) if Pm is None else (lambda a: a @ Pm)
    if kind == "prod":
        u, v = P(S["u"]), P(S["v"])
        f = (xf @ u.mT) * (xf @ v.mT) - (u * v).sum(-1)[:, None]
    elif kind == "cubic":
        w = P(S["w"])
        zz = xf @ w.mT
        f = zz ** 3 - 3 * w.square().sum(-1)[:, None] * zz
    elif kind == "saw":
        zz = xf @ P(S["w"]).mT + S["b"][:, None]
        f = 1 - 2 * (torch.remainder(zz + 1, 2.0) - 1).abs()                 # triangle wave, period 2, range [-1, 1]
    elif kind == "gpsample":
        f = torch.cos(xf @ P(S["om"]).mT + S["b"][:, None])
    else:
        raise ValueError(kind)
    return f.reshape(*sh[:-1], f.shape[-1])


def n_weights10(kind, S):
    if kind in ("quad", "bump", "abs"):
        return UNITS[0]
    if kind in ("prod", "cubic", "saw"):
        return 3
    if kind == "gpsample":
        return 8
    return T.n_weights(kind, S)


def values10(kind, S, a, which, x, U, r):
    Pm = W.proj(U)
    v = W.raw_values(kind, S, a, which, W.project(x, Pm), Pm)
    sc = torch.tensor([W.scale6(kind, j) for j in range(1, W.RMAX + 1)])[r - 1]
    return v * sc.view(-1, *[1] * (v.dim() - 1))


@contextlib.contextmanager
def setting(noise=None, pmax=None, short=None, rmax=None, units=None, train_kinds=None, ranks=None):
    """Patch the generators for one axis level; restore everything on exit. Scale caches are cleared on entry and exit."""
    W.draw_family, W.features, W.n_weights, W.values = draw_family10, features10, n_weights10, values10
    W.OWN = ("quad", "bump", "abs") + NEW
    if noise is not None:
        W.NOISE = RF.NOISE = noise
    if pmax is not None:
        W.PMAX = pmax
    if short is not None:
        T.SHORT = short
    if rmax is not None:
        W.RMAX = rmax
    if units is not None:
        UNITS[0] = units
    if ranks is not None:                                                  # Phase 13: e.g. ranks=(1, 2, 4) with rmax=4
        assert max(ranks) <= W.RMAX, (ranks, W.RMAX)
        W.RANKS = tuple(ranks)
    if train_kinds is not None:
        assert not set(train_kinds) & set(CONF)
        W.TRAIN = tuple(train_kinds)
    W.SCALE6.clear()
    try:
        yield
    finally:
        W.draw_family, W.features, W.n_weights, W.values, W.OWN = (ORIG[k] for k in ("draw_family", "features", "n_weights", "values", "OWN"))
        W.NOISE, RF.NOISE, W.PMAX, T.SHORT, W.RMAX, W.TRAIN = (ORIG[k] for k in ("NOISE", "RF_NOISE", "PMAX", "SHORT", "RMAX", "TRAIN"))
        UNITS[0] = 3
        W.RANKS = None
        W.SCALE6.clear()


# axis levels (pre-registered section 5): name -> (setting kwargs, r, targets)
HELD = W.HELD
AXES = {
    "r=1": (dict(), 1, HELD), "r=2": (dict(), 2, HELD), "r=3": (dict(rmax=3), 3, HELD),
    "noise=0.03": (dict(noise=0.03), None, HELD), "noise=0.3": (dict(noise=0.3), None, HELD), "noise=0.5": (dict(noise=0.5), None, HELD),
    "P=4": (dict(pmax=4), None, HELD), "P=12": (dict(pmax=12), None, HELD), "P=24": (dict(pmax=24), None, HELD),
    "P=96": (dict(pmax=96), None, HELD), "P=192": (dict(pmax=192), None, HELD),
    "ex=3": (dict(short=3), None, HELD), "ex=10": (dict(short=10), None, HELD),
    "units=1": (dict(units=1), None, ("quad", "bump", "abs")), "units=6": (dict(units=6), None, ("quad", "bump", "abs")),
    "hist=new": (dict(train_kinds=NEW), None, HELD), "hist=mixed": (dict(train_kinds=tuple(W.TRAIN) + NEW), None, HELD),
    "targets=new": (dict(), None, NEW),
}
OFF_TRAINING = ("r=3", "noise=0.03", "noise=0.3", "noise=0.5", "P=96", "P=192", "ex=3", "units=1", "units=6", "hist=new",
                "hist=mixed", "targets=new")
# 12 off-training levels (the pre-registration's "13" was a counting error; addendum 1: >= 75% means >= 9 of these 12)


def _merge(parts):
    out = {}
    for k, v in parts[0].items():
        if torch.is_tensor(v) and v.dim() > 0 and v.shape[0] == parts[0]["xn"].shape[0]:
            out[k] = torch.cat([p[k] for p in parts])
        elif isinstance(v, dict) and all(torch.is_tensor(x) for x in v.values()):
            out[k] = {kk: torch.cat([p[k][kk] for p in parts]) for kk in v}
        else:
            out[k] = [p[k] for p in parts]
    if isinstance(parts[0].get("marks"), list):
        assert all(p["marks"] == parts[0]["marks"] for p in parts)
        out["marks"] = parts[0]["marks"]
    out["sched"] = torch.cat([torch.full((p["xn"].shape[0],), j) for j, p in enumerate(parts)])
    return out


def seed10(*names):
    """Phase 10 generator seeds: SHA-256 of the name, in [3e9, 4e9) -- disjoint from p6_tasks.seed6 (2,000,000-2,090,000, which
    collides for about 5 pairs among the ~1,000 Phase 10 sub-tags) and from every training seed (< 1e9). Logged 13:30."""
    return 3_000_000_000 + int(hashlib.sha256("/".join(names).encode()).hexdigest(), 16) % 1_000_000_000


def streams(kind, N, tag, var=False, r=None, n_sched=10):
    """N streams of one class: n_sched schedules x N / n_sched streams, each schedule from its own sub-tag (seeded by seed10)."""
    assert N % n_sched == 0
    parts = []
    old_seed = W.seed6
    W.seed6 = seed10
    try:
        parts = _streams(kind, N, tag, var, r, n_sched)
    finally:
        W.seed6 = old_seed
    return _merge(parts)


def _streams(kind, N, tag, var, r, n_sched):
    parts = []
    for j in range(n_sched):
        sub = f"{tag}/s{j}"
        if var:
            parts.append(V.cross_streams_var(kind, N // n_sched, r=r, tag=sub))
        else:
            old = W.CROSS_TAG
            W.CROSS_TAG = sub
            try:
                parts.append(W.cross_streams(kind, N // n_sched, r=r))
            finally:
                W.CROSS_TAG = old
    return parts


def world_set(name):
    """-> (tag, var, use, classes, setting kwargs, r) for a named evaluation set."""
    if name == "bridge":                                   # section X test worlds, original single-schedule generator
        return "cross-rep10", False, 1.0, HELD, {}, None
    if name == "dev":
        return "p10-dev", False, 1.0, HELD, {}, None
    if name == "test":
        return "p10-test", False, 1.0, HELD, {}, None
    if name == "var":
        return "p10-var-test", True, 0.0, HELD, {}, None
    if name == "trainworld":
        return "p10-trainworld", False, 1.0, tuple(W.TRAIN), {}, None
    if name.startswith("gen:"):
        lev = name[4:]
        kw, r, cls = AXES[lev]
        return f"p10-gen/{lev}", False, 1.0, cls, kw, r
    raise ValueError(name)


N_OF = {"dev": 150, "trainworld": 150}


def n_of(name):
    return N_OF.get(name, 300)


def streams_for(set_name, cls):
    """Streams of one class of a named set (inside the set's setting)."""
    tag, var, use, classes, kw, r = world_set(set_name)
    N = n_of(set_name)
    if set_name == "bridge":
        old = W.CROSS_TAG
        W.CROSS_TAG = tag
        try:
            full = W.cross_streams(cls, N)
        finally:
            W.CROSS_TAG = old
        full["sched"] = torch.zeros(N, dtype=torch.long)
        return full
    return streams(cls, N, tag, var=var, r=r)
