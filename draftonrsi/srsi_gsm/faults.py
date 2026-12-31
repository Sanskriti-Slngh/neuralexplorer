"""Planted-fault starts and episode pools (TASK10_PREREG.md section 2 regime P; Amendment 1 section 4.2).

Training-pool fault types: learning_low, execution, tools, weights, none. Held-out types (never used in development, in
the selector pool or in meta-decisions): workspace, learning_high, minibatch_small, backtrack_aggressive.
Pools (disjoint namespaces t10P_<pool>_...): pool (selector pre-training), b1 (B1 held-out evaluation), mcon (F
training episodes = meta-construction), msel (meta-selection), macc (meta-acceptance, sealed), mrep (replication),
mevc (C1 / C2 measurement), cert (certification windows).
"""
from __future__ import annotations

from pathlib import Path

import torch

from srsi_gsm import verify as V
from srsi_meta import selfmod as S

TRAIN_TYPES = {"learning_low": [-1.5, -2.0, -2.5], "execution": [0.2, 0.3, 0.45], "tools": [1, 2, 3],
               "weights": [0.6, 0.8, 1.0], "none": [0, 1, 2]}
HELDOUT_TYPES = {"workspace": [(1, 1.0), (2, 1.0), (1, 0.7)], "learning_high": [1.5, 2.0, 2.5],
                 "minibatch_small": [(0.25, 2.0), (0.25, 1.5), (0.35, 2.0)],
                 "backtrack_aggressive": [(0.1, 3, 1.5), (0.1, 3, 2.0), (0.15, 2, 2.0)]}
POOLS = ("pool", "b1", "mcon", "msel", "macc", "mrep", "mevc", "cert")
SIZES_P = {"construct": 4, "diag": 4, "experience": 8, "select": 8, "accept": 8, "retain": 8}
_DIR = {}


def weight_fault_dir(ctx, root):
    p = Path(root) / "weight_fault_dir.pt"                    # fixed namespace t10s4_faultdir (Stage 4); cached
    if "u" not in _DIR:
        if p.exists():
            _DIR["u"] = torch.load(p, weights_only=False)
        else:
            from scripts import task9f as TF
            obj = TF.gen_for(ctx.space, "I1"); tasks = [ctx.sampler(ctx.env, ("t10s4_faultdir",), i) for i in range(8)]
            g, _, _ = S.performance_gradient(ctx.env, ctx.model, ctx.space, obj, list(ctx.theta_root), tasks, iface=ctx.iface)
            u = S.flat(g); _DIR["u"] = u / u.norm(); torch.save(_DIR["u"], p)
    return _DIR["u"]


def faulted(ctx, fault, sev, root_dir, base=None):
    root = base or ctx.root_system()
    if fault in ("learning_low", "learning_high"):
        return root.with_changes({"learning.log_lr_scale": float(sev)})
    if fault == "execution":
        return root.with_changes({"execution.early_stop_tol": float(sev)})
    if fault == "tools":
        return root.with_changes({"tools.linesearch": True, "tools.ls_grid": "extreme", "tools.ls_subset": int(sev)})
    if fault == "workspace":
        r, mix = sev
        return root.with_changes({"workspace.enabled": True, "workspace.retrieval": "global", "workspace.rank": int(r), "workspace.init_mix": float(mix)})
    if fault == "weights":
        u = weight_fault_dir(ctx, root_dir); radius = 0.10 * float(S.flat(list(ctx.theta_root)).norm())
        return root.with_changes({}, theta=S.unflat(S.flat(list(root.theta)) + float(sev) * radius * u, ctx.iface))
    if fault == "minibatch_small":
        q, p = sev
        return root.with_changes({"learning.minibatch_frac": float(q), "learning.example_power": float(p)})
    if fault == "backtrack_aggressive":
        shrink, R, lr = sev
        return root.with_changes({"execution.backtrack_shrink": float(shrink), "execution.backtrack_retries": int(R), "learning.log_lr_scale": float(lr)})
    if fault == "none":
        return root
    raise KeyError(fault)


def make_episode(ctx, pool, fault, si, seed, root_dir, base=None):
    assert pool in POOLS
    types = TRAIN_TYPES if fault in TRAIN_TYPES else HELDOUT_TYPES
    sev = types[fault][si]
    eid = f"{pool}:{fault}:{si}:{seed}"
    data = V.roles(ctx, seed, 0, SIZES_P, prefix=f"t10P_{pool}_{fault}_{si}")
    return {"id": eid, "pool": pool, "fault": fault, "sev": str(sev), "seed": seed, "start": faulted(ctx, fault, sev, root_dir, base), "data": data,
            "intended": {"learning_low": "learning", "learning_high": "learning", "minibatch_small": "learning", "execution": "execution",
                         "backtrack_aggressive": "execution", "tools": "tools", "workspace": "workspace", "weights": "weights", "none": "none"}[fault]}


def episodes(ctx, pool, types, n_per_cell, seed0, root_dir):
    """n_per_cell episodes for every (type, severity) cell; seeds seed0, seed0 + 1, ..."""
    return [make_episode(ctx, pool, f, si, seed0 + k, root_dir) for f in types for si in range(len(types[f])) for k in range(n_per_cell)]


# ---------------------------------------------------------------- Amendment 4 (B1'): balanced families, held-out severities
# family: (training severities [3], held-out severity). Every family is a TRAINING family; what is held out is one severity
# level per family (never trained on) and individual instances (new seeds). learning_low / execution / tools / weights / none
# reuse the Gate-2 TRAINING-pool episodes (outcomes reused; diagnosis recomputed); the other five families are new.
B1P_FAMILIES = {
    "learning_low": ([-1.5, -2.0, -2.5], -2.25), "learning_high": ([1.5, 2.0, 2.5], 2.25),
    "minibatch_small": ([(0.25, 2.0), (0.25, 1.5), (0.35, 2.0)], (0.3, 1.75)),
    "workspace": ([(1, 1.0), (2, 1.0), (1, 0.7)], (2, 0.85)),
    "execution": ([0.2, 0.3, 0.45], 0.375), "backtrack_aggressive": ([(0.1, 3, 1.5), (0.1, 3, 2.0), (0.15, 2, 2.0)], (0.125, 3, 1.75)),
    "tools": ([1, 2, 3], 4), "weights": ([0.6, 0.8, 1.0], 0.9), "weights_small": ([0.1, 0.2, 0.3], 0.25), "none": ([0, 1, 2], 3),
}
B1P_REUSED = ("learning_low", "execution", "tools", "weights", "none")
# entirely unseen fault types (exploratory generalisation test only; never trained on)
B1P_UNSEEN = {"lr_decay_strong": [0.3, 0.4, 0.5], "grad_project_harmful": [0.7, 0.85, 1.0],
              "example_power_extreme": [1.5, 1.75, 2.0], "weights_random": [0.6, 0.8, 1.0]}
B1P_INTENDED = {"learning_high": "learning", "minibatch_small": "learning", "workspace": "workspace", "backtrack_aggressive": "execution",
                "weights_small": "weights", "lr_decay_strong": "learning", "grad_project_harmful": "tools", "example_power_extreme": "learning",
                "weights_random": "weights", "learning_low": "learning", "execution": "execution", "tools": "tools", "weights": "weights", "none": "none"}


def random_weight_dir(ctx):
    if "r" not in _DIR:
        g = torch.Generator().manual_seed(int.from_bytes(__import__("hashlib").sha256(b"t10_weights_random").digest()[:4], "little"))
        u = torch.randn(int(S.flat(list(ctx.theta_root)).numel()), generator=g, dtype=torch.float64); _DIR["r"] = u / u.norm()
    return _DIR["r"]


def faulted_b1p(ctx, fault, sev, root_dir):
    root = ctx.root_system(); radius = 0.10 * float(S.flat(list(ctx.theta_root)).norm())
    if fault == "weights_small":
        return faulted(ctx, "weights", sev, root_dir)
    if fault == "weights_random":
        return root.with_changes({}, theta=S.unflat(S.flat(list(root.theta)) + float(sev) * radius * random_weight_dir(ctx), ctx.iface))
    if fault == "lr_decay_strong":
        return root.with_changes({"learning.lr_decay": float(sev)})
    if fault == "grad_project_harmful":
        return root.with_changes({"workspace.enabled": True, "tools.grad_project": float(sev)})
    if fault == "example_power_extreme":
        return root.with_changes({"learning.example_power": float(sev)})
    return faulted(ctx, fault, sev, root_dir)


def make_episode_b1p(ctx, pool, fault, sev, level, seed, root_dir):
    """pool in {'b1p_train', 'b1p_test_sev', 'b1p_test_inst', 'b1p_unseen'}; level = severity index (3 = held-out level)."""
    eid = f"{pool}:{fault}:{level}:{seed}"
    data = V.roles(ctx, seed, 0, SIZES_P, prefix=f"t10P_{pool}_{fault}_{level}")
    return {"id": eid, "pool": pool, "fault": fault, "sev": str(sev), "level": level, "seed": seed, "start": faulted_b1p(ctx, fault, sev, root_dir),
            "data": data, "intended": B1P_INTENDED[fault]}
