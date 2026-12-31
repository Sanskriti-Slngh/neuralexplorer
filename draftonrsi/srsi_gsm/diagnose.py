"""Diagnosis report (TASK10_DESIGN.md section 3.4): support-data-only behaviour features and one-change probes.

Inputs are support-only task views (verify.support_only). Every number is a SUPPORT-loss quantity: no evaluation,
hidden, acceptance or retention data is read. The probes are a hand-designed diagnostic instrument (each reruns the
diagnosis tasks with ONE setting changed); the mapping from probe outcomes to strategies is NOT encoded anywhere and
must be learned by the selector.
"""
from __future__ import annotations

import math

import numpy as np
import torch

from srsi_gsm import system as SY
from srsi_meta import linear as L

TRAJ_K = (1, 2, 4, 8, 16)
PROBE_K = 8
BEHAVIOUR = [f"sup_k{k}" for k in TRAJ_K] + ["frac_increase", "stop_frac", "edit_rel_norm", "sat_rate", "ls_log_alpha"]
PROBES = ["p_lr_up", "p_lr_down", "p_backtrack", "p_early_stop_off", "p_linesearch", "p_workspace", "p_root_weights"]
FEATURES = BEHAVIOUR + PROBES                                   # diagnosis v1 (Stage 4, Gate 2): unchanged
PROBES_V2 = PROBES + ["p_minibatch", "p_example_weight"]        # Amendment 4: minibatch-size and example-weighting probes
FEATURES_V2 = BEHAVIOUR + PROBES_V2
CONFIG_FEATURES = sorted(p for p in SY.SCHEMA)


def _sup_ratio(ctx, dW, sup):
    f = float((sup["X"] @ ctx.env.W0.T - sup["Y"]).pow(2).mean())
    return max(float(L.mse_with(ctx.env, dW, sup)), 1e-12) / max(f, 1e-12)


def _probe_systems(ctx, system):
    c = system.cfg; ln3 = math.log(3.0)
    clipf = lambda x: float(min(max(x, -3.0), 3.0))
    ws_on = {"workspace.enabled": True, "workspace.init_mix": 1.0} if not c["workspace.enabled"] else {"workspace.enabled": False}
    return {"p_lr_up": system.with_changes({"learning.log_lr_scale": clipf(c["learning.log_lr_scale"] + ln3)}),
            "p_lr_down": system.with_changes({"learning.log_lr_scale": clipf(c["learning.log_lr_scale"] - ln3)}),
            "p_backtrack": system.with_changes({"execution.backtrack_retries": 2 if c["execution.backtrack_retries"] == 0 else 0}),
            "p_early_stop_off": system.with_changes({"execution.early_stop_tol": 0.0}),
            "p_linesearch": system.with_changes({"tools.linesearch": not c["tools.linesearch"], "tools.ls_grid": "narrow", "tools.ls_subset": 0}
                                                if not c["tools.linesearch"] else {"tools.linesearch": False}),
            "p_workspace": system.with_changes(ws_on),
            "p_root_weights": system.with_changes({}, theta=ctx.theta_root),
            # v2 only
            "p_minibatch": system.with_changes({"learning.minibatch_frac": 1.0 if c["learning.minibatch_frac"] < 1.0 else 0.5}),
            "p_example_weight": system.with_changes({"learning.example_power": 0.0 if c["learning.example_power"] > 0.0 else 1.0})}


def diagnose(ctx, system, diag, experience, probes=True, version=1):
    """diag: support-only task views; experience: support-only views used to build each probe system's own memory."""
    for t in diag + experience:
        if set(t) - {"i", "split", "support"}:
            raise PermissionError("diagnosis receives support-only task views")
    mem = SY.build_memory(ctx, system, experience)
    feats = {k: [] for k in BEHAVIOUR}
    base8 = []
    for t in diag:
        sup = t["support"]; acct = SY.new_acct()
        _, lg, acct = SY.system_adapt(ctx, system, sup, 16, mem, acct)
        tr = [_sup_ratio(ctx, ctx.space.dense(st)[0].detach(), sup) for st in lg["trace"]]     # trace[0] = start
        for k in TRAJ_K:
            feats[f"sup_k{k}"].append(math.log10(tr[k]))
        feats["frac_increase"].append(float(np.mean([b > a for a, b in zip(tr[:-1], tr[1:])])))
        feats["stop_frac"].append(acct["stopped_steps"] / 16.0)
        feats["edit_rel_norm"].append(float(ctx.space.dense(lg["trace"][-1])[0].detach().norm() / ctx.env.W0.norm()))
        feats["sat_rate"].append(float(np.mean([any(s) for s in lg["saturated"]])) if lg["saturated"] else 0.0)
        feats["ls_log_alpha"].append(float(np.mean(np.log2(acct["ls_alpha"]))) if acct.get("ls_alpha") else 0.0)
        dW8, _, _ = SY.system_adapt(ctx, system, sup, PROBE_K, mem)
        base8.append(_sup_ratio(ctx, dW8, sup))
    out = {k: float(np.mean(v)) for k, v in feats.items()}
    if probes:
        names = PROBES if version == 1 else PROBES_V2
        for name, ps in ((k, v) for k, v in _probe_systems(ctx, system).items() if k in names):
            pm = SY.build_memory(ctx, ps, experience)
            vals = [_sup_ratio(ctx, SY.system_adapt(ctx, ps, t["support"], PROBE_K, pm)[0], t["support"]) for t in diag]
            out[name] = float(np.mean([math.log10(v / b) for v, b in zip(vals, base8)]))
    else:
        out.update({k: 0.0 for k in (PROBES if version == 1 else PROBES_V2)})
    out["score"] = float(np.mean([out[f"sup_k{k}"] for k in TRAJ_K]))           # aggregate (for the scores-only control)
    return out


def config_vector(system):
    c = system.cfg; enc = []
    for p in CONFIG_FEATURES:
        kind_, dom = SY.SCHEMA[p]; v = c[p]
        enc.append((float(v) - dom[0]) / (dom[1] - dom[0]) if kind_ in ("float", "int") else float(dom.index(v)) / max(1, len(dom) - 1))
    return np.array(enc)


FULL_NAMES = (FEATURES_V2 + [f"cfg:{p}" for p in CONFIG_FEATURES] + [f"{p}*score" for p in PROBES_V2] + [f"best_probe:{p}" for p in PROBES_V2])


def vector(report, kind="behaviour", system=None):
    if kind == "behaviour":
        return np.array([report[k] for k in FEATURES], dtype=float)
    if kind == "behaviour_v2":
        return np.array([report[k] for k in FEATURES_V2], dtype=float)
    if kind == "full":
        """Amendment 4: v2 behaviour + probes, current configuration, probe x severity interactions, and which single probe
        repaired most (one-hot; all zeros if no probe lowered the support loss)."""
        pv = np.array([report[k] for k in PROBES_V2]); sc = report["score"]
        best = np.zeros(len(PROBES_V2))
        if pv.min() < 0:
            best[int(np.argmin(pv))] = 1.0
        return np.concatenate([vector(report, "behaviour_v2"), config_vector(system), pv * sc, best])
    if kind == "scores_only":
        return np.array([report["score"]], dtype=float)
    if kind == "with_config":
        c = system.cfg
        enc = []
        for p in CONFIG_FEATURES:
            kind_, dom = SY.SCHEMA[p]; v = c[p]
            enc.append((float(v) - dom[0]) / (dom[1] - dom[0]) if kind_ in ("float", "int") else float(dom.index(v)) / max(1, len(dom) - 1))
        return np.concatenate([vector(report), np.array(enc)])
    raise ValueError(kind)
