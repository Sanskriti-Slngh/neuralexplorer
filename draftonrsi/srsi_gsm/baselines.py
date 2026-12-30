"""Fixed baselines (Amendment 1 section 1.1): G1 + line search, and external configuration search X_Q / X_C on its own
data (namespace t10_X: search tasks, retention, experience; never used by any other role). Also the fixed-modification
policies used by B1.
"""
from __future__ import annotations

import numpy as np

from srsi_gsm import modification as M, system as SY, verify as V

LS_CHANGES = {"tools.linesearch": True, "tools.ls_grid": "narrow", "tools.ls_subset": 0}


def g1_ls(ctx, base=None):
    return (base or ctx.root_system()).with_changes(LS_CHANGES)


def random_config(rng):
    c = {}
    for p, (kind, dom) in SY.SCHEMA.items():
        if kind == "float":
            c[p] = float(rng.uniform(*dom))
        elif kind == "int":
            c[p] = int(rng.integers(dom[0], dom[1] + 1))
        else:
            c[p] = dom[int(rng.integers(len(dom)))]
    return c


def local_move(cfg, rng):
    c = dict(cfg); paths = list(SY.SCHEMA)
    for p in rng.choice(paths, size=int(rng.integers(1, 3)), replace=False):
        kind, dom = SY.SCHEMA[p]
        if kind == "cat":
            c[p] = [v for v in dom if v != c[p]][int(rng.integers(len(dom) - 1))]
        else:
            lo, hi = dom; u = (float(c[p]) - lo) / (hi - lo); u = float(np.clip(u + 0.15 * rng.standard_normal(), 0, 1))
            c[p] = int(round(lo + u * (hi - lo))) if kind == "int" else float(lo + u * (hi - lo))
    return c


def search_data(ctx, seed, n_tasks=8, n_ret=6, n_exp=8):
    from scripts import task9d as T9D
    return {"tasks": [ctx.sampler(ctx.env, ("t10_X", "search", seed), i) for i in range(n_tasks)],
            "retain": [T9D.orig_task(ctx.env, ("t10_X", "retain", seed), i) for i in range(n_ret)],
            "experience": [V.support_only(ctx.sampler(ctx.env, ("t10_X", "exp", seed), i)) for i in range(n_exp)]}


def external_search(ctx, v, seed, n_random, n_local, log=None):
    """Evaluates every configuration in BOTH views once (shared random set); local refinement per view from that view's
    best feasible configuration. Feasible: K16 gain >= -0.005 and retention gain >= -0.01 against G1 in that view."""
    D = search_data(ctx, seed); root = ctx.root_system(); rng = np.random.default_rng([seed, 99])
    base = {w: (v.metrics_view(w, ctx, root, D["tasks"]), v.retention_view(w, ctx, root, D["retain"])) for w in ("Q", "C")}

    def score(cfg, w):
        s = SY.System.make(ctx.theta_root, cfg); mem = SY.build_memory(ctx, s, D["experience"])
        m = v.metrics_view(w, ctx, s, D["tasks"], mem); r = v.retention_view(w, ctx, s, D["retain"], mem)
        g = V.mean_gain(base[w][0], m); gk = V.mean_gain(base[w][0], m, "k16"); gr = float(np.mean(np.array(base[w][1]) - np.array(r)))
        return {"aulc_gain": g, "k16_gain": gk, "ret_gain": gr, "feasible": gk >= -0.005 and gr >= -0.01}

    best = {"Q": (dict(SY.DEFAULTS), {"aulc_gain": 0.0, "feasible": True}), "C": (dict(SY.DEFAULTS), {"aulc_gain": 0.0, "feasible": True})}
    hist = []
    for i in range(n_random):
        cfg = random_config(rng); sc = {w: score(cfg, w) for w in ("Q", "C")}; hist.append({"cfg": cfg, **{w: sc[w] for w in sc}})
        for w in ("Q", "C"):
            if sc[w]["feasible"] and sc[w]["aulc_gain"] > best[w][1]["aulc_gain"]:
                best[w] = (cfg, sc[w])
    for w in ("Q", "C"):
        for i in range(n_local):
            cfg = local_move(best[w][0], rng); sc = score(cfg, w); hist.append({"cfg": cfg, w: sc, "local": w})
            if sc["feasible"] and sc["aulc_gain"] > best[w][1]["aulc_gain"]:
                best[w] = (cfg, sc)
    return {"best": {w: {"config": best[w][0], "search_score": best[w][1]} for w in best}, "n_evaluated": len(hist), "history": hist}


def fixed_modification_candidates(records, top=8):
    """records: [(component, changes dict, selection gain)] from the selector pool; distinct change sets ranked by gain."""
    seen, out = set(), []
    for comp, ch, g in sorted(records, key=lambda r: -r[2]):
        if comp == "weights":
            continue                                               # a weight delta is start-specific, not a fixed setting
        k = (comp, tuple(sorted(ch.items())))
        if k not in seen:
            seen.add(k); out.append((comp, ch))
        if len(out) >= top:
            break
    return out


def apply_fixed(start, comp, changes, editor="fixed_policy"):
    """A fixed modification as absolute settings; a no-op (returns None) if the start already has them."""
    cfg = start.cfg; ch = {p: v for p, v in changes.items() if cfg[p] != v}
    return None if not ch else M.apply(start, M.config_mod(start, comp, editor, ch))
