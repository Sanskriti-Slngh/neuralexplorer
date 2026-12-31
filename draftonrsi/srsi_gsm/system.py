"""System description, its schema, and the system-aware adaptation loop (TASK10_DESIGN.md section 3.1).

A System is (config, theta): `theta` = the generator's editable tensors under interface I1 (G1 + LoRA B = 0 is exactly G1),
`config` = flat {path: value} over the typed schema below. Every non-weight component acts inside the UNCHANGED
srsi_meta.adapt.adapt_core loop through a rule wrapper and a support-loss closure; with the default config the wrapper
returns the generator's own step untouched, so results are bit-identical to srsi_meta.linear.evaluate_linear (tested).

Support data only: every closure here reads task["support"]; evaluation / hidden data are never touched (they are Held,
and the adaptation runs inside adaptation_lock).
"""
from __future__ import annotations

import hashlib
import json
import math
import sys
from dataclasses import dataclass
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from srsi_meta import linear as L, selfmod as S  # noqa: E402
from srsi_meta.adapt import adapt_core  # noqa: E402

DEV = torch.device("cpu")

# ---------------------------------------------------------------- discovery-cost meter (Amendment 7): CPU-s and FE by category
import contextlib
import time as _time
COST = {"cat": None, "by": {}}


@contextlib.contextmanager
def cost(cat):
    """Top-level discovery-cost category (not nested): every system_adapt inside adds its actual FE to this category."""
    prev = COST["cat"]; COST["cat"] = cat; t0 = _time.process_time()
    try:
        yield
    finally:
        d = COST["by"].setdefault(cat, {"fe": 0.0, "cpu_s": 0.0, "calls": 0, "analytic_fe": 0.0})
        d["cpu_s"] += _time.process_time() - t0; d["calls"] += 1; COST["cat"] = prev


def cost_add(key, x):
    if COST["cat"] is not None:
        COST["by"].setdefault(COST["cat"], {"fe": 0.0, "cpu_s": 0.0, "calls": 0, "analytic_fe": 0.0})[key] += x


def cost_snapshot():
    return {k: dict(v) for k, v in COST["by"].items()}


def cost_diff(a, b):
    return {k: {m: b[k][m] - a.get(k, {}).get(m, 0.0) for m in b[k]} for k in b}
LS_GRIDS = {"narrow": (0.5, 1.0, 2.0), "wide": (0.25, 1.0, 4.0), "extreme": (0.25, 4.0)}
COMPONENTS = ("weights", "learning", "execution", "tools", "workspace")

# path: (type, domain). float/int: (lo, hi); cat: tuple of allowed values.
SCHEMA = {
    "learning.log_lr_scale": ("float", (-3.0, 3.0)),
    "learning.lr_decay": ("float", (0.0, 0.5)),
    "learning.example_power": ("float", (0.0, 2.0)),
    "learning.minibatch_frac": ("float", (0.25, 1.0)),
    "learning.write_policy": ("cat", ("all", "improved", "none")),
    "execution.backtrack_retries": ("int", (0, 3)),
    "execution.backtrack_shrink": ("float", (0.1, 0.9)),
    "execution.early_stop_tol": ("float", (0.0, 0.5)),
    "tools.linesearch": ("cat", (False, True)),
    "tools.ls_grid": ("cat", tuple(LS_GRIDS)),
    "tools.ls_subset": ("int", (0, 32)),
    "tools.grad_project": ("float", (0.0, 1.0)),
    "workspace.enabled": ("cat", (False, True)),
    "workspace.organization": ("cat", ("svd", "raw")),
    "workspace.capacity": ("int", (4, 32)),
    "workspace.rank": ("int", (1, 4)),
    "workspace.retrieval": ("cat", ("global", "nearest")),
    "workspace.init_mix": ("float", (0.0, 1.0)),
}
DEFAULTS = {
    "learning.log_lr_scale": 0.0, "learning.lr_decay": 0.0, "learning.example_power": 0.0, "learning.minibatch_frac": 1.0,
    "learning.write_policy": "all",
    "execution.backtrack_retries": 0, "execution.backtrack_shrink": 0.5, "execution.early_stop_tol": 0.0,
    "tools.linesearch": False, "tools.ls_grid": "narrow", "tools.ls_subset": 0, "tools.grad_project": 0.0,
    "workspace.enabled": False, "workspace.organization": "svd", "workspace.capacity": 16, "workspace.rank": 4,
    "workspace.retrieval": "nearest", "workspace.init_mix": 0.0,
}
assert set(SCHEMA) == set(DEFAULTS)


def validate_value(path, v, schema=None):
    schema = SCHEMA if schema is None else schema
    if path not in schema:
        raise KeyError(f"unknown setting {path}")
    kind, dom = schema[path]
    if kind == "float":
        if not (isinstance(v, (int, float)) and not isinstance(v, bool) and dom[0] <= float(v) <= dom[1] and math.isfinite(v)):
            raise ValueError(f"{path}={v!r} outside {dom}")
    elif kind == "int":
        if not (isinstance(v, int) and not isinstance(v, bool) and dom[0] <= v <= dom[1]):
            raise ValueError(f"{path}={v!r} outside {dom}")
    elif v not in dom or (isinstance(v, bool) != any(isinstance(d, bool) for d in dom)):
        raise ValueError(f"{path}={v!r} not in {dom}")
    return True


@dataclass(frozen=True)
class System:
    config: tuple          # sorted ((path, value), ...): immutable
    theta: tuple           # editable generator tensors (I1); never mutated in place

    @classmethod
    def make(cls, theta, config=None):
        c = dict(DEFAULTS); c.update(config or {})
        for p, v in c.items():
            validate_value(p, v)
        return cls(tuple(sorted(c.items())), tuple(t.detach().clone() for t in theta))

    @property
    def cfg(self):
        return dict(self.config)

    def hash(self):
        cj = json.dumps(self.config, sort_keys=True, default=str)
        return hashlib.sha256((cj + "|" + S.editable_hash(list(self.theta))).encode()).hexdigest()

    def with_changes(self, changes, theta=None):
        c = self.cfg
        for p, v in changes.items():
            validate_value(p, v); c[p] = v
        return System(tuple(sorted(c.items())), tuple(t.detach().clone() for t in (theta if theta is not None else self.theta)))

    def component_view(self, comp):
        return {p: v for p, v in self.config if p.startswith(comp + ".")}


# ---------------------------------------------------------------- context (environment + one generator object)
class Ctx:
    """Environment, frozen solver model, edit space and ONE I1-prepared generator object whose editable tensors are set
    from System.theta before each use (the base weights of G1 are never modified)."""

    def __init__(self, dist="R2"):
        from scripts import task9f as TF, task9g as T9G
        self.dist = dist
        self.env, self.model, self.space = T9G.setup(dist)
        self.sampler = T9G.sampler(dist)
        self.iface = S.IFACES["I1"]
        self.gen = TF.gen_for(self.space, "I1")
        self.theta_root = tuple(S.get_editable(self.gen, self.iface))
        self.tau = self.env.cfg.tau
        self._mem = {}

    def root_system(self):
        return System.make(self.theta_root)


# ---------------------------------------------------------------- workspace (cross-task memory of own adapted solutions)
def task_key(ctx, support, r=4):
    """Support-only key: top-r right singular vectors of the initial support gradient dMSE/d(dW) at dW = 0."""
    X, Y = support["X"], support["Y"]
    G = 2.0 / Y.numel() * (X @ ctx.env.W0.T - Y).T @ X
    return torch.linalg.svd(G)[2][:r].detach()


def _rows_basis(M, r):
    return torch.linalg.svd(M)[2][:r].detach()


def memory_basis(memory, cfg, key):
    """Orthonormal basis rows [rank, d] retrieved from memory under the workspace organisation / retrieval settings."""
    ent = memory[-cfg["workspace.capacity"]:]
    if not ent:
        return None
    r = cfg["workspace.rank"]
    if cfg["workspace.retrieval"] == "nearest":
        score = [float((key @ _rows_basis(e["dW"], 4).T).pow(2).sum()) for e in ent]
        order = sorted(range(len(ent)), key=lambda i: -score[i]); ent = [ent[i] for i in order[:4]]
    else:
        ent = ent[::-1]                                                          # most recent first
    if cfg["workspace.organization"] == "raw":
        return _rows_basis(ent[0]["dW"], r)
    return _rows_basis(torch.cat([e["dW"] for e in ent], 0), r)


class InitSpace:
    """EditSpace proxy whose starting A factors (zeros() and the generator's p0 = A0 feature) come from the workspace."""

    def __init__(self, base, A_init):
        self._base, self.A0 = base, A_init

    def zeros(self):
        z = self._base.zeros(); z["A"] = [a.clone() for a in self.A0]; return z

    def __getattr__(self, n):
        return getattr(self._base, n)

    def project(self, st, tau):
        out = self._base.project(st, tau); self.last_saturated = self._base.last_saturated; return out


def workspace_A_init(space, basis, beta):
    A0 = space.A0[0]; r = basis.shape[0]
    rows = [(1 - beta) * A0[i] + beta * A0[i].norm() * basis[i % r] for i in range(A0.shape[0])]
    return [torch.stack(rows)]


# ---------------------------------------------------------------- rule wrapper: learning / tools / execution inside the loop
class SystemRule:
    dense = False

    def __init__(self, gen, cfg, sup_loss, basis, acct, n_support):
        self.gen, self.cfg_s, self.sup_loss, self.basis, self.acct, self.n = gen, cfg, sup_loss, basis, acct, n_support
        self.reusable = cfg["learning.example_power"] == 0.0 and cfg["learning.minibatch_frac"] >= 1.0
        self.cfg = gen.cfg                                    # adapt_core computes features iff the rule has .cfg
        self.stopped = False
        c = cfg
        self.lr_mod = c["learning.log_lr_scale"] != 0.0 or c["learning.lr_decay"] != 0.0
        self.ls = bool(c["tools.linesearch"])
        self.proj = basis is not None and c["tools.grad_project"] > 0.0
        self.bt = c["execution.backtrack_retries"] > 0
        self.es = c["execution.early_stop_tol"] > 0.0
        self.any = self.lr_mod or self.ls or self.proj or self.bt or self.es
        # Amendment 6: hard FE budget enforced INSIDE the loop (actual-compute view). None = no budget (reserved view / step view).
        self.budget, self.spent = None, 0.0
        q = cfg["learning.minibatch_frac"]; self.base_fe = 1.0 + 2.0 * q
        sub = cfg["tools.ls_subset"]; self.ls_fe = (len(LS_GRIDS[cfg["tools.ls_grid"]]) * ((min(sub, n_support) / n_support) if sub else 1.0)) if self.ls else 0.0
        self.cmp_min = (1.0 + (0.0 if self.reusable else 1.0)) if (self.bt or self.es) else 0.0

    def step_min_fe(self):
        return self.base_fe + self.ls_fe + self.cmp_min

    def init(self, ts):
        return self.gen.init(ts)

    def _halt_if_next_step_cannot_fit(self):
        if self.budget is not None and self.spent + self.step_min_fe() > self.budget + 1e-12:
            self.stopped = True; self.acct["budget_halts"] = self.acct.get("budget_halts", 0) + 1

    def step(self, ts, grads, state, feats=None, k=1, K=1, space=None, st=None, layout=None, fo=True):
        self.acct["gen_steps"] += 1
        if self.stopped:
            self.acct["stopped_steps"] += 1
            return [t.detach() for t in ts], state
        if self.budget is not None:
            self.spent += self.base_fe
        if not self.any:
            out = self.gen.step(ts, grads, state, feats=feats, k=k, K=K, space=space, st=st, layout=layout, fo=fo)
            self._halt_if_next_step_cannot_fit(); return out
        c = self.cfg_s
        if self.proj:                                         # tool: blend A-factor gradients toward the workspace subspace
            P = self.basis.T @ self.basis; b = c["tools.grad_project"]; n = len(ts) // 2
            M = (1 - b) * torch.eye(P.shape[0], dtype=P.dtype) + b * P
            grads = [g @ M if i < n else g for i, g in enumerate(grads)]
        new, st2 = self.gen.step(ts, grads, state, feats=feats, k=k, K=K, space=space, st=st, layout=layout, fo=fo)
        with torch.no_grad():
            ts_d = [t.detach() for t in ts]
            delta = [n_.detach() - t for n_, t in zip(new, ts_d)]
            if self.lr_mod:
                s = math.exp(c["learning.log_lr_scale"]) * (1.0 - c["learning.lr_decay"]) ** (k - 1)
                delta = [s * d for d in delta]
            at = lambda dl, sub=0: self.sup_loss(space.project(space.from_tensors(st, [t + d for t, d in zip(ts_d, dl)]), self.tau), sub)
            if self.budget is not None:
                self.spent += self.ls_fe + self.cmp_min                     # fixed extras of this step (guaranteed to fit)
            if self.ls:
                grid = LS_GRIDS[c["tools.ls_grid"]]; sub = c["tools.ls_subset"]
                vals = [at([a * d for d in delta], sub) for a in grid]; self.acct["extra_fwd"] += len(grid)
                self.acct["ls_fwd_fe"] += len(grid) * ((min(sub, self.n) / self.n) if sub else 1.0)
                a = grid[min(range(len(grid)), key=lambda i: vals[i])]; self.acct.setdefault("ls_alpha", []).append(a)
                delta = [a * d for d in delta]
            if self.bt or self.es:
                L0, L1 = at([torch.zeros_like(d) for d in delta]), at(delta); self.acct["extra_fwd"] += 2
                self.acct["l0_fwd"] += 1; self.acct["cmp_fwd"] += 1; self.acct["pre_fwd"] += 0 if self.reusable else 1
                r = 0
                while self.bt and L1 > L0 and r < c["execution.backtrack_retries"]:
                    if self.budget is not None and self.spent + 1.0 > self.budget + 1e-12:
                        break                                                # a retry only if it fits (never exceed)
                    delta = [c["execution.backtrack_shrink"] * d for d in delta]; L1 = at(delta); r += 1; self.acct["extra_fwd"] += 1
                    if self.budget is not None:
                        self.spent += 1.0
                self.acct["retries"] += r; self.acct["increases"] += int(L1 > L0)
                if self.es and (L0 - L1) / max(L0, 1e-30) < c["execution.early_stop_tol"]:
                    self.stopped = True; self.acct["early_stops"] += 1
                    if L1 > L0:
                        delta = [torch.zeros_like(d) for d in delta]
            out = [t + d for t, d in zip(ts_d, delta)]
        st2["du"] = [d.clone() for d in delta]                    # the increment actually applied (9D in-trajectory convention)
        self._halt_if_next_step_cannot_fit()
        return out, st2


def new_acct():
    """Operation counts. Raw (what executed): gen_steps, extra_fwd, l0_fwd (pre-step losses always computed here),
    cmp_fwd (post-step losses), retries, ls_fwd_fe. Charged FE additionally uses pre_fwd (pre-step losses an efficient
    implementation cannot take from the step's own forward) and stopped_steps (steps after an early stop cost nothing in
    an implementation that halts). See srsi_gsm.compute.realised_fe."""
    return {"gen_steps": 0, "extra_fwd": 0, "retries": 0, "increases": 0, "early_stops": 0, "stopped_steps": 0,
            "ls_fwd_fe": 0.0, "l0_fwd": 0, "cmp_fwd": 0, "pre_fwd": 0}


def system_adapt(ctx, system, support, K, memory=None, acct=None, fe_budget=None):
    """K-step adaptation of the solver edit on `support` under `system`. Returns (dense dW, adapt_core log, accounting)."""
    c = system.cfg; acct = acct if acct is not None else new_acct()
    S.set_editable(ctx.gen, list(system.theta), ctx.iface)
    X, Y = support["X"], support["Y"]; n = X.shape[0]
    basis = None
    if c["workspace.enabled"] and memory:
        basis = memory_basis(memory, c, task_key(ctx, support))
    space = ctx.space
    if basis is not None and c["workspace.init_mix"] > 0.0:
        space = InitSpace(ctx.space, workspace_A_init(ctx.space, basis, c["workspace.init_mix"]))
    plain = c["learning.example_power"] == 0.0 and c["learning.minibatch_frac"] >= 1.0
    p, q = c["learning.example_power"], c["learning.minibatch_frac"]
    kref = [0]

    def forward():
        kref[0] += 1
        pred = ctx.model(X); r = pred - Y
        if plain:
            loss = r.pow(2).mean()                                     # exactly srsi_meta.linear.adapt_linear
        else:
            e = r.pow(2).mean(-1); rd = r.detach()
            if q < 1.0:                                                 # example selection: rotating deterministic minibatch
                m = max(1, round(q * n)); idx = torch.tensor([((kref[0] - 1) * m + j) % n for j in range(m)])
                e, rd = e[idx], rd[idx]
            w = rd.pow(2).mean(-1).clamp_min(1e-30).pow(p / 2.0) if p > 0 else torch.ones_like(e)
            loss = (w / w.mean() * e).mean()
        return {"loss": loss, "r": r, "X": X, "Y": Y, "rep": r}

    def sup_loss(st, sub=0):
        space.apply(st)
        Xs, Ys = (X[:sub], Y[:sub]) if sub else (X, Y)
        v = float((ctx.model(Xs) - Ys).pow(2).mean())
        return v

    rule = SystemRule(ctx.gen, c, sup_loss, basis, acct, n); rule.tau = ctx.tau
    if fe_budget is not None:
        rule.budget = float(fe_budget)
        if rule.step_min_fe() > rule.budget + 1e-12:
            raise ValueError("fe_budget below one step: allocate K = 0 instead")
    with torch.enable_grad():
        st, lg = adapt_core(space, rule, K, DEV, forward, L.regression_stats, tau=ctx.tau, n_support=n)
    if fe_budget is not None:
        acct["budget_spent"] = rule.spent
    if COST["cat"] is not None:
        from srsi_gsm.compute import realised_fe
        cost_add("fe", realised_fe(acct, c, n))
    return L.dense_of(space, st), lg, acct


# ---------------------------------------------------------------- memory build from experience (support data only)
def build_memory(ctx, system, experience, K=16):
    """Workspace content written by experience: the system (workspace use off, to avoid self-reference) adapts on each
    experience task's SUPPORT and stores (key, adapted edit) subject to learning.write_policy. Deterministic; cached."""
    c = system.cfg
    if not c["workspace.enabled"] or c["learning.write_policy"] == "none" or not experience:
        return []
    ck = (system.hash(), tuple(f"{t['split']}#{t['i']}" for t in experience), K)
    if ck in ctx._mem:
        return ctx._mem[ck]
    writer = system.with_changes({"workspace.enabled": False})
    mem = []
    for t in experience:
        sup = t["support"]
        dW, _, _ = system_adapt(ctx, writer, sup, K)
        f0 = float((sup["X"] @ ctx.env.W0.T - sup["Y"]).pow(2).mean()); f1 = float(L.mse_with(ctx.env, dW, sup))
        if c["learning.write_policy"] == "improved" and f1 > 0.5 * f0:
            continue
        mem.append({"key": task_key(ctx, sup), "dW": dW.detach().clone()})
    ctx._mem[ck] = mem
    return mem
