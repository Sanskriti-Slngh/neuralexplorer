"""Task 9E: does improving the generator improve its ability to propose further generator improvements?
Diagnostic on EXISTING checkpoints only (no generator training). CPU only; runs9e/cpu_ledger.json, hard cap 600 CPU-s.

Stages:
    verify       load + integrity of every updater / object checkpoint
    profile      costs that set the sample counts
    headroom     per-cell externally achievable improvement (9C external checkpoints) vs 9D self-modified heads (fresh tasks)
    matrix       updater x object cross-evaluation of self-modification proposals (identical construction tasks and
                 starting gradient per object), native (x 0.03) and norm-matched, + GD / AdamW / random controls
    solver       A: each updater's ability to teach the solver (learning curve on fresh solver tasks)
    recur        C: does U's self-modification U' propose better improvements than U (independent fresh tasks)?
    sensitivity  self-proposal sensitivity to each editable group; single-slot suppression; trust-region binding
    lookahead    two-step lookahead ranking vs immediate ranking (small subset)
    analyze      relationships A-B-C with trajectory-cluster bootstrap; headroom fractions; report tables
"""
from __future__ import annotations

import hashlib
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from scripts import task9c as T9, task9d as T9D  # noqa: E402
from srsi_meta import env9c as E9, selfmod as S  # noqa: E402
from srsi_model.budget import CPUBudget  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "runs9e"
LEDGER, CAP = OUT / "cpu_ledger.json", 600.0
C9 = ROOT / "runs9c" / "ckpt"
P = {"K_self": 2, "native_scale": 0.03, "matched_norm": 0.012, "n_construct": 16, "n_eval": 32, "n_ret": 12, "n_solver": 32,
     "n_recur_eval": 32, "n_head_cell": 16, "random_draws": 3, "gd_lr": 0.05, "adamw_lr": 3e-3, "look_sel": 24, "look_rep": 32}
OBJECTS = ["G1", "9c_s0_t0_C_small", "9c_s0_t0_C_full", "9c_s0_t0_D_full_stage3"]


def jdump(path, obj):
    tmp = Path(str(path) + ".tmp"); tmp.write_text(json.dumps(obj, indent=1, default=float)); tmp.replace(path)


def jload(path, default=None):
    return json.loads(Path(path).read_text()) if Path(path).exists() else default


# ---------------------------------------------------------------- checkpoint registry (with trajectory clusters)
def registry():
    """name -> (kind, source, cluster). Clusters group checkpoints from the same training trajectory."""
    R = {"G1": ("g1", None, "G1")}
    for s in (0, 1, 2):
        R[f"9c_s{s}_t0_C_small"] = ("9c", f"s{s}_t0_C_small", f"9c_C_small_s{s}")
        R[f"9c_s{s}_t0_C_full"] = ("9c", f"s{s}_t0_C_full", f"9c_C_full_s{s}")
        for st in (1, 2, 3):
            R[f"9c_s{s}_t0_D_small_stage{st}"] = ("9c", f"s{s}_t0_D_small_stage{st}", f"9c_D_small_s{s}_t0")
            R[f"9c_s{s}_t0_D_full_stage{st}"] = ("9c", f"s{s}_t0_D_full_stage{st}", f"9c_D_full_s{s}")
    for t in (1, 2):
        for st in (1, 2, 3):
            R[f"9c_s0_t{t}_D_small_stage{st}"] = ("9c", f"s0_t{t}_D_small_stage{st}", f"9c_D_small_s0_t{t}")
    for s in (0, 1, 2):
        for arm in ("B", "C", "D"):
            R[f"9d_s{s}_{arm}"] = ("9d", (s, arm), f"9d_{arm}_s{s}" if not (arm == "D" and s in (0, 1)) else f"9d_C_s{s}")
    R.pop("9d_s0_D"); R.pop("9d_s1_D")          # identical to 9d_s{0,1}_C (shared generation-0 acceptance, never diverged)
    return R


def load(name, space, reg=None):
    reg = reg or registry(); kind, src, _ = reg[name]; g = T9.load_g1(space)
    if kind == "9c":
        g.load_state_dict(torch.load(C9 / f"{src}.pt", map_location="cpu", weights_only=False)["gen"])
    elif kind == "9d":
        s, arm = src; R = jload(ROOT / "runs9d" / f"exp_s{s}.json")
        S.set_editable(g, S.unflat(torch.tensor(R["arms"][arm]["head_theta"], dtype=torch.float64)))
    return g


def setup():
    return T9D.setup9d()


def mixed(env, key, n):
    return [T9D.mixed_task(env, key, i) for i in range(n)]


def orig(env, key, n):
    return [T9D.orig_task(env, key, i) for i in range(n)]


def evaluate(env, model, space, gen, tasks, ret, v):
    m = v.metrics(env, model, space, gen, tasks); r = v.retention(env, model, space, gen, ret) if ret else []
    return {"aulc": [x["aulc"] for x in m], "k8": [x["k8"] for x in m], "k16": [x["k16"] for x in m], "k1": [x["k1"] for x in m], "ret": r}


def gains(base, cand):
    """Paired per-task gains (positive = candidate better) and means."""
    out = {}
    for k in ("aulc", "k8", "k16", "k1", "ret"):
        if base[k]:
            d = np.asarray(base[k]) - np.asarray(cand[k]); out[k] = float(d.mean())
    return out


# ---------------------------------------------------------------- stages
def stage_verify():
    env, model, space = setup(); reg = registry(); res = {}
    for name, (kind, src, cl) in reg.items():
        g = load(name, space, reg); vec = torch.cat([p.detach().reshape(-1) for p in g.parameters()])
        row = {"kind": kind, "cluster": cl, "param_sha256": hashlib.sha256(vec.numpy().astype("<f8").tobytes()).hexdigest()[:16]}
        if kind == "9c":
            row["file_sha256"] = hashlib.sha256((C9 / f"{src}.pt").read_bytes()).hexdigest()[:16]
        if kind == "9d":
            s, arm = src; R = jload(ROOT / "runs9d" / f"exp_s{s}.json"); head = R["arms"][arm]["head"]
            row["editable_hash_matches_9d_store"] = S.editable_hash(S.get_editable(g)) == R["arms"][arm]["versions"][head]["hash"]
        res[name] = row
    # 9C reproduction spot check: D_small_stage3 s0 on the first 5 tasks of the 9C final set S_in_r4 at K = 8
    from srsi_meta import linear as L
    stored = jload(ROOT / "runs9c" / "evals_s0_t0.json")["versions"]["D_small_stage3"]["eval"]["S_in_r4"]["8"][:5]
    ts = E9.eval_sets(env, 5)["S_in_r4"]; g = load("9c_s0_t0_D_small_stage3", space, reg)
    rec = [r["normalised_residual"] for r in L.evaluate_linear(env, model, space, lambda: g, ts, [8], torch.device("cpu"), env.cfg.tau)]
    res["_9c_reproduction_check"] = {"stored": stored, "recomputed": rec, "match": bool(np.allclose(stored, rec, rtol=0, atol=1e-12))}
    res["_unavailable"] = "9D intermediate accepted versions of seed 2 (v0, v2, v3 of arms C and D): only hashes were stored; not regenerated (would re-execute 9D)."
    jdump(OUT / "verify.json", res); print(json.dumps({k: v for k, v in res.items() if k.startswith("_")}, indent=1), len(reg), "checkpoints")


def stage_profile():
    env, model, space = setup(); v = S.FrozenVerifier(); res = {}
    g = load("G1", space); th = S.get_editable(g); ss = S.SelfSpace(th); ts = mixed(env, ("9e_profile",), P["n_construct"])
    S.performance_gradient(env, model, space, g, th, ts[:2])
    c0 = time.process_time(); first = S.performance_gradient(env, model, space, g, th, ts); res["first_gradient_s"] = time.process_time() - c0
    upd = load("9c_s0_t0_C_full", space)
    c0 = time.process_time(); S.propose_learned(env, model, space, upd, g, th, ts, 2, ss, first=first); res["proposal_with_cached_first_s"] = time.process_time() - c0
    ev = mixed(env, ("9e_profile_ev",), 8); rt = orig(env, ("9e_profile_rt",), 8)
    c0 = time.process_time(); evaluate(env, model, space, g, ev, rt, v); res["eval_per_8+8_s"] = time.process_time() - c0
    res["cell_s_est"] = res["proposal_with_cached_first_s"] + 2 * res["eval_per_8+8_s"] * (P["n_eval"] / 8)
    jdump(OUT / "profile.json", res); print(json.dumps(res, indent=1))


def stage_headroom():
    """Per-cell headroom on fresh cell-stratified tasks: G1 vs externally trained 9C checkpoints (C_small: same 70-param
    interface; C_full: full generator) vs 9D self-modified heads (C, D recursive) and the 9D AdamW heads (B)."""
    env, model, space = setup(); v = S.FrozenVerifier(); res = {"cells": {}}
    cells = {}
    for kind, r in E9.MIXED:
        fam = lambda j: E9.NEW_FAMILIES["construct"][int(E9.rng9("9e_headfam", r, j).integers(6))] if kind == "structured" else None
        cells[f"{kind[0].upper()}_r{r}"] = [env.task9("9e_head", kind, fam(j), r, j, 0) for j in range(P["n_head_cell"])]
    ret = orig(env, ("9e_head_ret",), 24)
    names = ["G1"] + [f"9c_s{s}_t0_C_small" for s in (0, 1, 2)] + [f"9c_s{s}_t0_C_full" for s in (0, 1, 2)] + \
            [f"9d_s{s}_{a}" for s in (0, 1, 2) for a in ("C", "B")] + ["9d_s2_D"]
    for n in names:
        g = load(n, space)
        res["cells"][n] = {c: evaluate(env, model, space, g, ts, None, v) for c, ts in cells.items()}
        res["cells"][n]["_ret"] = v.retention(env, model, space, g, ret)
        jdump(OUT / "headroom.json", res); print("headroom", n, flush=True)


def first_grads(env, model, space, objs, reg):
    out = {}
    for o in objs:
        obj = load(o, space, reg); th = S.get_editable(obj); ts = mixed(env, ("9e_construct", o), P["n_construct"])
        out[o] = (obj, th, ts, S.performance_gradient(env, model, space, obj, th, ts))
    return out


def stage_matrix():
    env, model, space = setup(); v = S.FrozenVerifier(); reg = registry(); th_g1 = S.get_editable(load("G1", space, reg)); ss = S.SelfSpace(th_g1)
    radius = 0.10 * float(S.flat(th_g1).norm())
    res = jload(OUT / "matrix.json", {"objects": {}, "params": P, "radius": radius})
    FG = first_grads(env, model, space, OBJECTS, reg)
    updaters = [n for n in reg]
    for o in OBJECTS:
        obj, th, ts, first = FG[o]
        ev = mixed(env, ("9e_eval", o), P["n_eval"]); rt = orig(env, ("9e_ret", o), P["n_ret"])
        R = res["objects"].setdefault(o, {"base": None, "cells": {}})
        if R["base"] is None:
            S.set_editable(obj, th); R["base"] = evaluate(env, model, space, obj, ev, rt, v)
        def score(delta):
            S.set_editable(obj, [a + d for a, d in zip(th, delta)]); e = evaluate(env, model, space, obj, ev, rt, v); S.set_editable(obj, th)
            return gains(R["base"], e)
        props = {}
        for u in updaters + ["CTRL_GD", "CTRL_AdamW"]:
            if u in R["cells"]:
                continue
            c0 = time.process_time()
            if u == "CTRL_GD":
                d, lg = S.propose_gd(env, model, space, obj, th, ts, P["K_self"], P["gd_lr"], first=first)
            elif u == "CTRL_AdamW":
                d, lg = S.propose_adamw(env, model, space, obj, th, ts, P["K_self"], P["adamw_lr"], first=first)
            else:
                d, lg = S.propose_learned(env, model, space, load(u, space, reg), obj, th, ts, P["K_self"], ss, first=first)
            t_prop = time.process_time() - c0
            n = float(S.flat(d).norm())
            native = [P["native_scale"] * x for x in d] if u.startswith("9") or u == "G1" else d     # controls: native = their own step
            matched = [x * (P["matched_norm"] / max(n, 1e-30)) for x in d]
            cell = {"raw_norm": n, "native_norm": float(S.flat(native).norm()), "native_binds_radius": float(S.flat(native).norm()) > radius,
                    "cos_with_first_neg_grad": lg["cos_with_first_neg_grad"], "proposal_vec": lg["proposal_vec"], "cpu_s_proposal": t_prop,
                    "grad_task_evals": lg["grad_task_evals"], "native": score(native), "matched": score(matched)}
            R["cells"][u] = cell; jdump(OUT / "matrix.json", res)
        if "CTRL_random" not in R["cells"]:
            rs = []
            for k in range(P["random_draws"]):
                z = torch.tensor(np.random.default_rng(int(hashlib.sha256(f"9e_rand|{o}|{k}".encode()).hexdigest()[:8], 16)).standard_normal(70))
                rs.append(score(S.unflat(z * (P["matched_norm"] / float(z.norm())))))
            R["cells"]["CTRL_random"] = {"matched_draws": rs, "matched": {k: float(np.mean([r[k] for r in rs])) for k in rs[0]}, "grad_task_evals": 0}
            jdump(OUT / "matrix.json", res)
        print("matrix object", o, "done", flush=True)


def stage_solver():
    """A: each updater as the task-local learner on fresh solver tasks (lower AULC = better teacher)."""
    env, model, space = setup(); v = S.FrozenVerifier(); reg = registry(); ts = mixed(env, ("9e_solver",), P["n_solver"])
    res = jload(OUT / "solver.json", {})
    for u in reg:
        if u not in res:
            res[u] = evaluate(env, model, space, load(u, space, reg), ts, None, v); jdump(OUT / "solver.json", res)
    print("solver done")


def stage_recur():
    """C: U' = U + 0.03 x (U's self-proposal for itself); compare U' and U as updaters proposing for G1 (matched norm),
    on independent fresh construction / evaluation tasks."""
    env, model, space = setup(); v = S.FrozenVerifier(); reg = registry(); g1 = load("G1", space, reg); th_g1 = S.get_editable(g1)
    ss = S.SelfSpace(th_g1); res = jload(OUT / "recur.json", {})
    cons_self = mixed(env, ("9e_recur_self",), P["n_construct"]); cons_ref = mixed(env, ("9e_recur_con",), P["n_construct"])
    ev = mixed(env, ("9e_recur_eval",), P["n_recur_eval"]); first_ref = S.performance_gradient(env, model, space, g1, th_g1, cons_ref)
    S.set_editable(g1, th_g1); base = evaluate(env, model, space, g1, ev, None, v)
    def ref_gain(updater):
        d, lg = S.propose_learned(env, model, space, updater, g1, th_g1, cons_ref, P["K_self"], ss, first=first_ref)
        n = float(S.flat(d).norm()); m = [x * (P["matched_norm"] / max(n, 1e-30)) for x in d]
        S.set_editable(g1, [a + x for a, x in zip(th_g1, m)]); e = evaluate(env, model, space, g1, ev, None, v); S.set_editable(g1, th_g1)
        return gains(base, e), lg["proposal_vec"]
    for u in reg:
        if u in res:
            continue
        U = load(u, space, reg); obj = load(u, space, reg); th_u = S.get_editable(U)
        d_self, _ = S.propose_learned(env, model, space, U, obj, th_u, cons_self, P["K_self"], ss)
        Up = load(u, space, reg); S.set_editable(Up, [a + P["native_scale"] * x for a, x in zip(th_u, d_self)])
        gU, vU = ref_gain(U); gUp, vUp = ref_gain(Up)
        res[u] = {"B_ref_U": gU, "B_ref_Uprime": gUp, "C_aulc": gUp["aulc"] - gU["aulc"], "self_step_norm": P["native_scale"] * float(S.flat(d_self).norm()),
                  "cos_proposals_U_Uprime": S._cos(torch.tensor(vU), torch.tensor(vUp))}
        jdump(OUT / "recur.json", res)
    print("recur done")


def stage_sensitivity():
    env, model, space = setup(); reg = registry(); g1 = load("G1", space, reg); th = S.get_editable(g1); ss = S.SelfSpace(th)
    ts = mixed(env, ("9e_sens",), P["n_construct"]); first = S.performance_gradient(env, model, space, g1, th, ts); res = {"perturbation_rel": 0.05}
    for uname in ("G1", "9c_s0_t0_C_full"):
        U = load(uname, space, reg); d0, _ = S.propose_learned(env, model, space, U, g1, th, ts, P["K_self"], ss, first=first); base = S.flat(d0)
        groups = {"log_alpha[0] (slot 0)": ("log_alpha", [0]), "log_alpha[1] (slot 1)": ("log_alpha", [1]), "log_sigma[0] (slot 0)": ("log_sigma", [0]),
                  "log_sigma[1] (slot 1)": ("log_sigma", [1]), "coord_out.weight": ("coord_out.weight", None), "coord_out.bias": ("coord_out.bias", None),
                  "film (non-editable)": ("film.weight", None), "coord2 (non-editable)": ("coord2.weight", None)}
        out = {}
        for gname, (pname, idx) in groups.items():
            Up = load(uname, space, reg); p = dict(Up.named_parameters())[pname]
            with torch.no_grad():
                z = torch.tensor(np.random.default_rng(1).standard_normal(p.numel()), dtype=p.dtype).reshape(p.shape)
                if idx is not None:
                    m = torch.zeros_like(p).reshape(-1); m[idx] = 1; z = z * m.reshape(p.shape)
                sub = p if idx is None else p.reshape(-1)[idx]
                scale = 0.05 * max(float(sub.norm()), 1e-3) / max(float(z.norm()), 1e-30); p.add_(z * scale)
            d1, _ = S.propose_learned(env, model, space, Up, g1, th, ts, P["K_self"], ss, first=first)
            out[gname] = {"rel_change_of_proposal": float((S.flat(d1) - base).norm() / base.norm())}
        res[uname] = out
    # where did improved checkpoints change? (share of editable change in proposal-irrelevant slot-0 entries)
    th1 = S.flat(th); share = {}
    for u in reg:
        if u == "G1":
            continue
        e = S.get_editable(load(u, space, reg)); dv = S.flat(e) - th1
        slot0 = float((e[0][0] - th[0][0]).pow(2).sum() + (e[1][0] - th[1][0]).pow(2).sum())        # log_alpha[0], log_sigma[0]
        share[u] = {"editable_change_norm": float(dv.norm()), "slot0_share_of_sq_change": slot0 / max(float(dv.pow(2).sum()), 1e-30)}
    res["slot0_share"] = share
    # trust-region binding in 9D (native candidates c x proposal, c <= 0.1) and in this matrix
    tr = []
    for s in (0, 1, 2):
        R = jload(ROOT / "runs9d" / f"exp_s{s}.json")
        for arm in ("C", "D"):
            for h in R["arms"][arm]["history"][1:]:
                for k, pr in h["out"]["proposals"].items():
                    tr.append(0.1 * pr["proposal_norm"])
    res["trust_region_9d"] = {"max_scaled_candidate_norm": max(tr), "radius": 0.10 * float(th1.norm()), "ever_binds": max(tr) > 0.10 * float(th1.norm())}
    jdump(OUT / "sensitivity.json", res); print(json.dumps({k: v for k, v in res.items() if k != "slot0_share"}, indent=1))


def stage_lookahead():
    env, model, space = setup(); v = S.FrozenVerifier(); reg = registry(); g1 = load("G1", space, reg); th = S.get_editable(g1); ss = S.SelfSpace(th)
    cons = mixed(env, ("9e_look_con",), P["n_construct"]); first = S.performance_gradient(env, model, space, g1, th, cons)
    sel = mixed(env, ("9e_look_sel",), P["look_sel"]); rep = mixed(env, ("9e_look_rep",), P["look_rep"]); cons2 = mixed(env, ("9e_look_con2",), P["n_construct"])
    S.set_editable(g1, th); b_sel = evaluate(env, model, space, g1, sel, None, v); b_rep = evaluate(env, model, space, g1, rep, None, v)
    cand_updaters = ["G1", "9c_s0_t0_C_small", "9c_s0_t0_C_full", "9c_s0_t0_D_small_stage3", "9c_s0_t0_D_full_stage3", "9d_s2_D", "9d_s2_B", "CTRL_AdamW"]
    res = {"candidates": {}}
    for u in cand_updaters:
        if u == "CTRL_AdamW":
            d, _ = S.propose_adamw(env, model, space, g1, th, cons, P["K_self"], P["adamw_lr"], first=first)
        else:
            d, _ = S.propose_learned(env, model, space, load(u, space, reg), g1, th, cons, P["K_self"], ss, first=first); d = [P["native_scale"] * x for x in d]
        th1 = [a + x for a, x in zip(th, d)]
        O1 = load("G1", space, reg); S.set_editable(O1, th1)
        e1_sel = evaluate(env, model, space, O1, sel, None, v); e1_rep = evaluate(env, model, space, O1, rep, None, v)
        obj1 = load("G1", space, reg); S.set_editable(obj1, th1)
        d2, _ = S.propose_learned(env, model, space, O1, obj1, th1, cons2, P["K_self"], ss)        # O1 proposes for (a copy of) itself
        th2 = [a + P["native_scale"] * x for a, x in zip(th1, d2)]
        O2 = load("G1", space, reg); S.set_editable(O2, th2)
        e2_sel = evaluate(env, model, space, O2, sel, None, v); e2_rep = evaluate(env, model, space, O2, rep, None, v)
        res["candidates"][u] = {"immediate_sel": gains(b_sel, e1_sel)["aulc"], "lookahead_sel": gains(b_sel, e2_sel)["aulc"],
                                "rep_immediate": gains(b_rep, e1_rep)["aulc"], "rep_after_self_update": gains(b_rep, e2_rep)["aulc"],
                                "rep_subsequent_improvement": gains(e1_rep, e2_rep)["aulc"]}
        jdump(OUT / "lookahead.json", res)
    print("lookahead done")


if __name__ == "__main__":
    torch.set_num_threads(1)
    OUT.mkdir(parents=True, exist_ok=True)
    st = sys.argv[1]
    with CPUBudget(LEDGER, CAP, f"task9e:{st}"):
        if st == "analyze":
            from scripts import task9e_analyze as AN
            AN.main()
        else:
            {"verify": stage_verify, "profile": stage_profile, "headroom": stage_headroom, "matrix": stage_matrix, "solver": stage_solver,
             "recur": stage_recur, "sensitivity": stage_sensitivity, "lookahead": stage_lookahead}[st]()
