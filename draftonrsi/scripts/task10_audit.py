"""Task 10 Amendment 8: no-training audit of the existing modification space under equal compute (reports/TASK10_AUDIT.md).

Question: do useful NON-WEIGHT modifications exist in this environment at all, independently of the generator's ability to
find them? Only evaluation runs here (no editor, selector, generator training or self-modification).

  sweep    every single setting change from G1 over its domain grid, plus pairs of the 6 best singles by view-Ca gain;
           views Q, C (reserved), Ca (actual); audit set t10_audit (24 in-family, 12 retention, 8 experience supports)
  confirm  the top 5 by Ca and top 5 by Q on a FRESH confirmation set t10_audit_confirm (32 in-family, 16 retention), with
           one-sided 95 % lower bounds Bonferroni-corrected over the confirmed configurations; weight-only references
           (Task-10 B and PG-cm heads) on the same set; generalisation (held-out subspaces, R3) of the confirmed configs
Ledger runs10/audit_ledger.json, cap 300 CPU-s (within the approved 8,600 experiment total).
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from srsi_gsm import system as SY, verify as V  # noqa: E402
from srsi_model.budget import CPUBudget  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "runs10"
LEDGER, CAP = OUT / "audit_ledger.json", 300.0

SINGLES = (
    [{"learning.log_lr_scale": x} for x in (-1.0, -0.5, -0.25, 0.25, 0.5, 1.0)]
    + [{"learning.lr_decay": x} for x in (0.05, 0.1, 0.2, 0.35, 0.5)]
    + [{"learning.example_power": x} for x in (0.25, 0.5, 1.0, 1.5, 2.0)]
    + [{"learning.minibatch_frac": x} for x in (0.25, 0.5, 0.75)]
    + [{"execution.backtrack_retries": r} for r in (1, 2, 3)]
    + [{"execution.backtrack_retries": 1, "execution.backtrack_shrink": s} for s in (0.25, 0.75)]
    + [{"execution.early_stop_tol": x} for x in (0.01, 0.02, 0.05, 0.1)]
    + [{"tools.linesearch": True, "tools.ls_grid": g, "tools.ls_subset": k} for g in ("narrow", "wide", "extreme") for k in (0, 4, 8, 16)]
    + [{"workspace.enabled": True, "workspace.init_mix": m, "workspace.retrieval": r, "workspace.rank": k}
       for m in (0.5, 1.0) for r in ("nearest", "global") for k in (4, 2)]
    + [{"workspace.enabled": True, "tools.grad_project": b} for b in (0.25, 0.5)]
    + [{"workspace.enabled": True, "workspace.init_mix": 1.0, "learning.write_policy": "improved"}]
)
VIEWS = ("Q", "C", "Ca")


def jdump(p, o):
    p.parent.mkdir(parents=True, exist_ok=True); t = p.with_suffix(".tmp"); t.write_text(json.dumps(o, indent=1, default=float)); t.replace(p)


def sets(ctx, tag, n_in, n_ret, n_exp=8):
    from scripts import task9d as T9D
    return ([ctx.sampler(ctx.env, (tag, "in"), i) for i in range(n_in)], [T9D.orig_task(ctx.env, (tag, "ret"), i) for i in range(n_ret)],
            [V.support_only(ctx.sampler(ctx.env, (tag, "exp"), i)) for i in range(n_exp)])


def evaluate(ctx, v, system, tasks, ret, exp):
    mem = SY.build_memory(ctx, system, exp); out = {}
    for w in VIEWS:
        m = v.metrics_view(w, ctx, system, tasks, mem); out[w] = {"aulc": [x["aulc"] for x in m], "k16": [x["k16"] for x in m],
                                                               "ret": v.retention_view(w, ctx, system, ret, mem)}
    return out


def gains(base, r, alpha=0.05, n_boot=5000, seed=0):
    g = {}
    for w in VIEWS:
        d = np.array(base[w]["aulc"]) - np.array(r[w]["aulc"]); dk = np.array(base[w]["k16"]) - np.array(r[w]["k16"])
        dr = np.array(base[w]["ret"]) - np.array(r[w]["ret"]); rng = np.random.default_rng(seed)
        bs = np.array([d[rng.integers(0, len(d), len(d))].mean() for _ in range(n_boot)])
        bk = np.array([dk[rng.integers(0, len(dk), len(dk))].mean() for _ in range(n_boot)])
        br = np.array([dr[rng.integers(0, len(dr), len(dr))].mean() for _ in range(n_boot)])
        g[w] = {"aulc_gain": float(d.mean()), "lower": float(np.quantile(bs, alpha)), "k16_gain": float(dk.mean()), "k16_lower": float(np.quantile(bk, alpha)),
                "ret_gain": float(dr.mean()), "ret_lower": float(np.quantile(br, alpha))}
        g[w]["feasible"] = bool(g[w]["k16_gain"] >= -0.005 and g[w]["ret_gain"] >= -0.01)
    return g


def key(ch):
    return json.dumps(ch, sort_keys=True)


def stage_sweep():
    ctx = SY.Ctx("R2"); v = V.SystemVerifier(); root = ctx.root_system(); T, R, E = sets(ctx, "t10_audit", 24, 12)
    path = OUT / "audit_sweep.json"; res = json.loads(path.read_text()) if path.exists() else {}
    if "G1" not in res:
        res["G1"] = {"changes": {}, "eval": evaluate(ctx, v, root, T, R, E)}; jdump(path, res)
    base = res["G1"]["eval"]
    for ch in SINGLES:
        k = key(ch)
        if k not in res:
            r = evaluate(ctx, v, root.with_changes(ch), T, R, E); res[k] = {"changes": ch, "eval": r, "gains": gains(base, r), "kind": "single"}; jdump(path, res)
            print("single", k, {w: round(res[k]["gains"][w]["aulc_gain"], 4) for w in VIEWS}, flush=True)
    singles = [x for x in res.values() if x.get("kind") == "single" and x["gains"]["Ca"]["feasible"]]
    top = sorted(singles, key=lambda x: -x["gains"]["Ca"]["aulc_gain"])[:6]
    for i in range(len(top)):
        for j in range(i + 1, len(top)):
            a, b = top[i]["changes"], top[j]["changes"]
            if set(a) & set(b):
                continue
            ch = {**a, **b}; k = key(ch)
            if k not in res:
                r = evaluate(ctx, v, root.with_changes(ch), T, R, E); res[k] = {"changes": ch, "eval": r, "gains": gains(base, r), "kind": "pair"}; jdump(path, res)
                print("pair", k, {w: round(res[k]["gains"][w]["aulc_gain"], 4) for w in VIEWS}, flush=True)


def load_head(p):
    d = torch.load(p, weights_only=False); return SY.System(tuple((a, b) for a, b in d["config"]), tuple(d["theta"]))


def stage_confirm():
    from scripts import task9g as T9G
    ctx = SY.Ctx("R2"); v = V.SystemVerifier(); root = ctx.root_system()
    sweep = json.loads((OUT / "audit_sweep.json").read_text())
    cand = [x for k, x in sweep.items() if k != "G1"]
    feas = lambda w: [x for x in cand if x["gains"][w]["feasible"]]
    chosen = {key(x["changes"]): x["changes"] for x in sorted(feas("Ca"), key=lambda x: -x["gains"]["Ca"]["aulc_gain"])[:5]}
    chosen.update({key(x["changes"]): x["changes"] for x in sorted(feas("Q"), key=lambda x: -x["gains"]["Q"]["aulc_gain"])[:5]})
    m = len(chosen); T, R, E = sets(ctx, "t10_audit_confirm", 32, 16)
    path = OUT / "audit_confirm.json"; res = json.loads(path.read_text()) if path.exists() else {}
    if "G1" not in res:
        res["G1"] = {"eval": evaluate(ctx, v, root, T, R, E)}; jdump(path, res)
    base = res["G1"]["eval"]
    for k, ch in chosen.items():
        if k not in res:
            r = evaluate(ctx, v, root.with_changes(ch), T, R, E)
            res[k] = {"changes": ch, "gains_bonferroni": gains(base, r, alpha=0.05 / m), "gains": gains(base, r)}; jdump(path, res)
            print("confirm", k, {w: (round(res[k]["gains"][w]["aulc_gain"], 4), round(res[k]["gains_bonferroni"][w]["lower"], 4)) for w in VIEWS}, flush=True)
    for name, pat in (("weights_only_B", "O_B_s[0-4]"), ("PG_cm", "PG_PG_cm_s[0-4]")):         # weight-only references
        for p in sorted((OUT / "lifetimes").glob(pat + "/head.pt")):
            k = f"{name}:{p.parent.name}"
            if k not in res:
                r = evaluate(ctx, v, load_head(p), T, R, E); res[k] = {"reference": name, "gains": gains(base, r)}; jdump(path, res)
                print("reference", k, {w: round(res[k]["gains"][w]["aulc_gain"], 4) for w in VIEWS}, flush=True)
    # generalisation of the confirmed non-weight configurations (view Ca): held-out subspaces and R3 (n_S = 12)
    c3 = SY.Ctx("R3"); held = [ctx.env.task9("t10_audit_held", "structured", T9G.HELD9G[i % 4], 4, i) for i in range(16)]
    r3 = [c3.sampler(c3.env, ("t10_audit", "R3"), i) for i in range(16)]
    gen = res.get("_generalisation", {})
    for k, ch in list(chosen.items()) + [("G1", {})]:
        if k in gen:
            continue
        s = root.with_changes(ch); out = {}
        for name, c, ts in (("held_out_subspaces", ctx, held), ("R3", c3, r3)):
            out[name] = [x["aulc"] for x in v.metrics_view("Ca", c, s, ts, SY.build_memory(ctx, s, E))]
        gen[k] = out; res["_generalisation"] = gen; jdump(path, res)
    for k in chosen:
        res[k]["generalisation_Ca"] = {n: float(np.mean(np.array(gen["G1"][n]) - np.array(gen[k][n]))) for n in ("held_out_subspaces", "R3")}
    jdump(path, res)


if __name__ == "__main__":
    torch.set_num_threads(1)
    with CPUBudget(LEDGER, CAP, f"task10_audit:{sys.argv[1]}"):
        {"sweep": stage_sweep, "confirm": stage_confirm}[sys.argv[1]]()
