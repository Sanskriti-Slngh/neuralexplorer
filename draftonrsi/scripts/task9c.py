"""Task 9C: generator-level successive improvement headroom (CPU only; reuses the Task 6C-T rank-4 environment and G1).

Stages (TASK9C_PREREG.md; every stage charges runs9c/cpu_ledger.json, hard cap 1,200 CPU-s):
    verify      checkpoint integrity (sha256 + exact reproduction of the stored val residual) and reproduction of the
                published K = 8 rank-4 results on FRESH equivalent tasks
    envcheck    support identifiability, analytical recoverability, edit rank, trust-region feasibility, split separation
    profile     per-update and per-meta-step CPU costs (drives the schedule and equal-compute baselines)
    tune        conventional baselines (SGD_dense, Adam_dense, LoRA_SGD, LoRA_Adam): lr per method and K on VALIDATION only
    pilot       meta-lr per editable subset {1e-3, 3e-3}: 100 steps on the mixed stream, selected on validation
    run SEED    arms for one task-stream seed, in priority order: D_small, E_small, C_full, C_small, D_full, E_full, B_full
    rep TSEED   generator-training-seed replicates of D_small and E_small on stream seed 0
    analyze     criteria, CIs, functional novelty, PSV evidence estimate (CPU, cheap)
The trained solver weights are frozen; task-local edits restart from the edit space's zero state for every task (adapt_core);
only generator parameters persist across stages.
"""
from __future__ import annotations

import hashlib
import json
import math
import sys
import time
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from scripts import task6c as T6  # noqa: E402
from srsi_meta import env9c as E9, linear as L  # noqa: E402
from srsi_meta.edits import EditSpace  # noqa: E402
from srsi_meta.generator import UpdateGenerator  # noqa: E402
from srsi_meta.rules import Adam  # noqa: E402
from srsi_model.budget import CPUBudget  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "runs9c"
LEDGER, CAP = OUT / "cpu_ledger.json", 1200.0
G1_CKPT = ROOT / "runs6ct" / "rank4" / "ckpt" / "main_G1.pt"
G1_SHA = "341f827ab97cd3096e0b374a76f07f284f6595fa6572da3533a80a12c5abce9e"
G1_STORED_VAL = ROOT / "runs6ct" / "rank4" / "main_G1.json"
LR0 = 0.1                                                  # 6C-T rank-4 lr0 (LoRA-Adam K = 8 selection, runs6ct/rank4/B_tune.json)
DEV = torch.device("cpu")
KS = [1, 2, 4, 8, 16]
K = 8
SMALL = ("log_alpha", "log_sigma", "coord_out")
P = {"steps": 240, "stages": 3, "meta_batch": 8, "n_group": 256, "bound_stage": 0.10, "bound_global": 0.30,
     "n_eval": 40, "n_val": 8, "n_repro": 100, "pilot_steps": 100, "meta_lrs": [1e-3, 3e-3], "seeds": [0, 1, 2], "tseeds": [1, 2]}
ARMS = ["D_small", "E_small", "C_full", "C_small", "D_full", "E_full", "B_full"]


# ---------------------------------------------------------------- setup
def setup():
    env = E9.Env9C(); model = env.model(); space = EditSpace(model, rank=env.cfg.rank)
    return env, model, space


def load_g1(space):
    torch.manual_seed(0)
    g = UpdateGenerator(space, LR0, "G1", rule_dim=16, stabilized=True)
    g.load_state_dict(torch.load(G1_CKPT, map_location="cpu", weights_only=False)["gen"])
    return g


def editable(name, subset):
    return subset == "full" or name.split(".")[0] in SMALL


def flat(gen, subset):
    return torch.cat([p.detach().reshape(-1) for n, p in gen.named_parameters() if editable(n, subset)])


_G1_NORM = {}


def g1_edit_norm(space, subset):
    """||editable subset of G1|| (the radius unit of the bounded modifications)."""
    if subset not in _G1_NORM:
        _G1_NORM[subset] = float(flat(load_g1(space), subset).norm())
    return _G1_NORM[subset]


def save_gen(gen, tag):
    (OUT / "ckpt").mkdir(parents=True, exist_ok=True)
    torch.save({"gen": gen.state_dict()}, OUT / "ckpt" / f"{tag}.pt")


def load_gen(space, tag):
    g = load_g1(space)
    g.load_state_dict(torch.load(OUT / "ckpt" / f"{tag}.pt", map_location="cpu", weights_only=False)["gen"])
    return g


def jdump(path, obj):
    tmp = Path(str(path) + ".tmp"); tmp.write_text(json.dumps(obj, indent=1, default=float)); tmp.replace(path)


def jload(path, default=None):
    return json.loads(Path(path).read_text()) if Path(path).exists() else default


# ---------------------------------------------------------------- bounded, subset-restricted meta-training
def meta_train(env, model, space, gen, task_fn, steps, lr, subset, bound_rel=None, meta_batch=8, warm=0.05, floor=0.05, anchor=None):
    """First-order meta-training of the editable generator subset (AdamW, warm-up + cosine, grad clip 1.0, as 6C-T).
    bound_rel: L2 ball around the stage-start editable vector, radius bound_rel * ||editable(G1)|| (projection after
    every step). Non-editable parameters keep requires_grad False and are verified unchanged."""
    names = [n for n, _ in gen.named_parameters()]
    for n, p in gen.named_parameters():
        p.requires_grad_(editable(n, subset))
    params = [p for n, p in gen.named_parameters() if editable(n, subset)]
    anchor = [p.detach().clone() for p in params] if anchor is None else [a.detach().clone() for a in anchor]
    frozen0 = {n: p.detach().clone() for n, p in gen.named_parameters() if not editable(n, subset)}
    radius = None if bound_rel is None else bound_rel * g1_edit_norm(space, subset)
    opt = torch.optim.AdamW(params, lr=lr, weight_decay=0.0, betas=(0.9, 0.95))
    log = {"curve": [], "steps": 0, "radius": radius, "projections": 0, "cpu_s": 0.0}
    c0 = time.process_time()
    for step in range(1, steps + 1):
        w = max(1, int(warm * steps))
        f = step / w if step <= w else floor + (1 - floor) * 0.5 * (1 + math.cos(math.pi * (step - w) / max(1, steps - w)))
        for gr in opt.param_groups:
            gr["lr"] = lr * f
        opt.zero_grad(set_to_none=True); tot = 0.0
        for j in range(meta_batch):
            t = task_fn(step, j)
            st, lg = L.adapt_linear(model, space, gen, t["support"], K, DEV, tau=env.cfg.tau)
            obj, parts = L.linear_objective(env, space, st, lg["trace"][1], t, lg["trace"])
            (obj / meta_batch).backward(); tot += parts["eval_norm_mse"] / meta_batch
        torch.nn.utils.clip_grad_norm_(params, 1.0); opt.step()
        if radius is not None:
            with torch.no_grad():
                dn = float(torch.sqrt(sum((p - a).pow(2).sum() for p, a in zip(params, anchor))))
                if dn > radius:
                    for p, a in zip(params, anchor):
                        p.copy_(a + (p - a) * (radius / dn))
                    log["projections"] += 1
        log["steps"] = step
        if step % 25 == 0 or step == 1:
            log["curve"].append({"step": step, "train_eval_norm_mse": tot})
    log["cpu_s"] = time.process_time() - c0
    for n, p in gen.named_parameters():
        p.requires_grad_(True)
        if n in frozen0:
            assert torch.equal(p.detach(), frozen0[n]), f"non-editable parameter {n} changed"
    log["names"] = names
    return log


# ---------------------------------------------------------------- evaluation
def eval_rule(env, model, space, rule_fn, sets, Ks):
    """{set: {K: [normalised residual per task]}} for the K-update edit of rule_fn()."""
    out = {}
    for name, ts in sets.items():
        rows = L.evaluate_linear(env, model, space, rule_fn, ts, Ks, DEV, env.cfg.tau)
        out[name] = {str(k): [r["normalised_residual"] for r in rows if r["K"] == k] for k in Ks}
    return out


def eval_gen(env, model, space, gen, sets, Ks):
    return eval_rule(env, model, space, lambda: gen, sets, Ks)


def drift(gen, g1):
    d = {}
    for subset in ("small", "full"):
        a, b = flat(gen, subset), flat(g1, subset)
        d[subset] = {"abs": float((a - b).norm()), "rel": float((a - b).norm() / b.norm())}
    return d


# ---------------------------------------------------------------- budget helpers
def used():
    L_ = jload(LEDGER, {"runs": []})
    return sum(r["cpu_s"] for r in L_["runs"])


def affordable(cost_s, reserve_s):
    return CAP - used() - reserve_s >= cost_s


# ---------------------------------------------------------------- stages
def stage_verify():
    env, model, space = setup(); res = {}
    sha = hashlib.sha256(G1_CKPT.read_bytes()).hexdigest()
    res["sha256"] = sha; res["sha256_matches_recorded"] = sha == G1_SHA
    g = load_g1(space)
    # exact reproduction of the stored validation residual (6C-T rank-4 val_in tasks, original namespace; verification only)
    ov = [env.task("val_in", i) for i in range(32)]
    v = float(np.mean([r["normalised_residual"] for r in L.evaluate_linear(env, model, space, lambda: g, ov, [K], DEV, env.cfg.tau)]))
    stored = jload(G1_STORED_VAL)["val_in_residual_K8"]
    res["val_in_K8_recomputed"] = v; res["val_in_K8_stored"] = stored; res["val_reproduced_exactly"] = abs(v - stored) < 1e-9
    # fresh equivalent tasks (namespace 'repro'): familiar structured (F_train), unfamiliar structured (F_test), unstructured rank 4
    n = P["n_repro"]
    sets = {"familiar_structured": [env.task9("repro", "structured", "F_train", 4, j) for j in range(n)],
            "unfamiliar_structured": [env.task9("repro", "structured", "F_test", 4, j) for j in range(n)],
            "unstructured_rank4": [env.task9("repro", "unstructured", None, 4, j) for j in range(n)]}
    e = eval_gen(env, model, space, g, sets, [K])
    pub = {"familiar_structured": 0.057, "unfamiliar_structured": 0.050, "unstructured_rank4": 0.165}
    res["repro_K8"] = {k: {"mean": float(np.mean(v[str(K)])), "sem": float(np.std(v[str(K)]) / np.sqrt(n)), "published": pub[k]} for k, v in e.items()}
    jdump(OUT / "verify.json", res); print(json.dumps(res, indent=1))


def principal_cc(A, B):
    return float(np.linalg.svd(A.T @ B, compute_uv=False)[0])


def stage_envcheck():
    env, model, space = setup(); res = {"cells": {}, "separation": {}}
    fam_groups = {"construct": E9.NEW_FAMILIES["construct"], "val": E9.NEW_FAMILIES["val"], "heldout": E9.NEW_FAMILIES["heldout"]}
    for ns, fams in fam_groups.items():
        for cell in E9.MIXED:
            ts = [E9.cell_task(env, ns, cell, j, 0, fams) for j in range(12)]
            dws = [t["hidden"].get()["dW"] for t in ts]
            res["cells"][f"{ns}:{cell[0]}:r{cell[1]}"] = {
                "support_rank_min": min(t["support_rank"] for t in ts), "support_cond_max": max(t["support_condition"] for t in ts),
                "edit_rank": sorted({int(torch.linalg.matrix_rank(dw, rtol=1e-8)) for dw in dws}),
                "rel_norm_max": max(float(dw.norm() / env.W0.norm()) for dw in dws), "tau": env.cfg.tau,
                "ls_recovery_err_max": max(float((L.ls_oracle(env, t["support"]) - dw).norm() / dw.norm()) for t, dw in zip(ts, dws)),
                "rank4_oracle_residual_max": max(L.edit_metrics(env, t, L.ls_oracle(env, t["support"], 4))["normalised_residual"] for t in ts)}
    for f in ("F_train", "F_test"):
        ts = [env.task9("final", "structured", f, 4, j) for j in range(12)]
        res["cells"][f"orig:{f}"] = {"edit_rank": sorted({int(torch.linalg.matrix_rank(t["hidden"].get()["dW"], rtol=1e-8)) for t in ts})}
    F = env.families
    def maxcc(a_names, b_names, k):
        return max(principal_cc(F[a][k], F[b][k]) for a in a_names for b in b_names if a != b)
    for k, side in ((0, "U"), (1, "V")):
        res["separation"][side] = {"construct_vs_heldout": maxcc(fam_groups["construct"], fam_groups["heldout"], k),
                                   "construct_vs_val": maxcc(fam_groups["construct"], fam_groups["val"], k),
                                   "heldout_vs_val": maxcc(fam_groups["heldout"], fam_groups["val"], k),
                                   "construct_vs_construct": maxcc(fam_groups["construct"], fam_groups["construct"], k),
                                   "new_vs_F_train": maxcc(sum(fam_groups.values(), []), ["F_train"], k)}
    # namespace separation: no support matrix shared between construction / validation / final / repro sets
    hs = {}
    for ns in ("construct", "cstream", "val", "final", "repro", "bstream"):
        for cell in E9.MIXED:
            for j in range(8):
                t = E9.cell_task(env, ns, cell, j, 0, E9.NEW_FAMILIES["construct"])
                hs.setdefault(hashlib.sha1(t["support"]["X"].numpy().tobytes()).hexdigest(), set()).add(ns)
    res["namespace_collisions"] = sum(len(v) > 1 for v in hs.values())
    res["checks"] = {"identifiable_support_full_rank": all(c.get("support_rank_min", 16) == 16 for c in res["cells"].values()),
                     "edit_rank_exact": all(c["edit_rank"] == [int(k.split(":r")[-1])] for k, c in res["cells"].items() if ":r" in k),
                     "trust_region_feasible": all(c.get("rel_norm_max", 0) < env.cfg.tau for c in res["cells"].values()),
                     "analytically_recoverable": all(c.get("ls_recovery_err_max", 0) < 1e-6 for c in res["cells"].values()),
                     "rank4_representable": all(c.get("rank4_oracle_residual_max", 0) < 1e-10 for c in res["cells"].values()),
                     "no_namespace_collision": res["namespace_collisions"] == 0}
    jdump(OUT / "envcheck.json", res); print(json.dumps(res["checks"], indent=1), json.dumps(res["separation"], indent=1))


def stage_profile():
    env, model, space = setup(); g = load_g1(space); t = env.task9("profile", "unstructured", None, 4, 0); res = {}
    rules = {"G1": lambda: g, **{n: (lambda c=c: c(0.01)) for n, c in T6.CONV.items()}}
    for name, mk in rules.items():
        L.adapt_linear(model, space, mk(), t["support"], 2, DEV)
        c0 = time.process_time()
        for _ in range(20):
            L.adapt_linear(model, space, mk(), t["support"], K, DEV)
        res[f"{name}_per_update_ms"] = (time.process_time() - c0) / 20 / K * 1e3
    fn = lambda s, j: env.task9("profile", "unstructured", None, 4, s * 8 + j)
    meta_train(env, model, space, load_g1(space), fn, 2, 1e-3, "full")          # warm-up (first-call overhead excluded)
    for subset in ("small", "full"):
        gg = load_g1(space); c0 = time.process_time()
        meta_train(env, model, space, gg, fn, 5, 1e-3, subset)
        res[f"meta_step_{subset}_ms"] = (time.process_time() - c0) / 5 * 1e3
    sets = E9.eval_sets(env, 4)
    c0 = time.process_time(); eval_gen(env, model, space, g, sets, KS); res["eval_curve_per_task_ms"] = (time.process_time() - c0) / sum(map(len, sets.values())) * 1e3
    c0 = time.process_time(); eval_gen(env, model, space, g, sets, [K]); res["eval_K8_per_task_ms"] = (time.process_time() - c0) / sum(map(len, sets.values())) * 1e3
    jdump(OUT / "profile.json", res); print(json.dumps(res, indent=1))


LR_GRID = T6.LR_GRID


def stage_tune():
    env, model, space = setup(); prof = jload(OUT / "profile.json"); vs = E9.val_sets(env, P["n_val"])
    ratio = {n: prof["G1_per_update_ms"] / prof[f"{n}_per_update_ms"] for n in T6.CONV}
    prev = jload(OUT / "tune.json", {"by_method": {}})["by_method"]          # reuse already-computed validation scores
    res = {"per_update_cost_ratio_G1_over": ratio, "by_method": {},
           "rule": "6C grid plus the 6C bounded half-decade extension (at most 2 points) when the best rate is at a grid edge"}
    for name, cls in T6.CONV.items():
        Ks = sorted(set(KS + [min(256, int(k * ratio[name])) for k in (8, 16)]))
        res["by_method"][name] = {}
        for k in Ks:
            sc = {float(a): b for a, b in prev.get(name, {}).get(str(k), {}).get("scores", {}).items()}

            def score(lr):
                if lr not in sc:
                    e = eval_rule(env, model, space, (lambda lr=lr, cls=cls: cls(lr)), vs, [k])
                    sc[lr] = float(np.mean([np.mean(v[str(k)]) for v in e.values()]))
                return sc[lr]
            orig = {lr: score(lr) for lr in LR_GRID[name]}
            added = []
            for _ in range(T6.MAX_EXTENSIONS):
                cur = {lr: sc[lr] for lr in list(orig) + added}
                best = min(cur, key=lambda lr: (cur[lr], lr))
                if best == min(cur):
                    new = best / 10 ** 0.5
                elif best == max(cur):
                    new = best * 10 ** 0.5
                else:
                    break
                score(new); added.append(new)
            cur = {lr: sc[lr] for lr in list(orig) + added}
            best = min(cur, key=lambda lr: (cur[lr], lr))
            res["by_method"][name][str(k)] = {"scores": cur, "extension_points": added, "selected": best, "at_edge": best in (min(cur), max(cur))}
    jdump(OUT / "tune.json", res); print(json.dumps({m: {k: v["selected"] for k, v in d.items()} for m, d in res["by_method"].items()}))


def mixed_stream(env, seed, ns="cstream"):
    """Amendment 1: the family index advances once per pass over the 8 cells, so every structured RANK cycles through
    ALL 6 construction families (the original indexing tied family parity to rank: each rank saw only 3 families)."""
    fams = E9.NEW_FAMILIES["construct"]

    def fn(s, j):
        idx = s * 8 + j
        kind, r = E9.MIXED[idx % 8]
        return env.task9(ns, kind, fams[(idx // 8) % len(fams)] if kind == "structured" else None, r, idx, seed)
    return fn


def val_score(env, model, space, gen):
    e = eval_gen(env, model, space, gen, E9.val_sets(env, P["n_val"]), [K])
    return float(np.mean([np.mean(v[str(K)]) for v in e.values()]))


def stage_pilot():
    env, model, space = setup(); res = {"G1_val": val_score(env, model, space, load_g1(space)), "candidates": {}}
    for subset in ("small", "full"):
        for lr in P["meta_lrs"]:
            g = load_g1(space)
            lg = meta_train(env, model, space, g, mixed_stream(env, 99, "pilot"), P["pilot_steps"], lr, subset)
            res["candidates"][f"{subset}_{lr}"] = {"val": val_score(env, model, space, g), "train_curve": lg["curve"], "cpu_s": lg["cpu_s"]}
            print(subset, lr, res["candidates"][f"{subset}_{lr}"]["val"], flush=True)
    res["selected"] = {s: min(P["meta_lrs"], key=lambda lr: (res["candidates"][f"{s}_{lr}"]["val"], lr)) for s in ("small", "full")}
    jdump(OUT / "pilot.json", res); print(json.dumps(res["selected"]))


def finite_group_fn(tasks, tseed, meta_batch):
    """Minibatches drawn from a FIXED finite task set, epoch-wise permutation with the generator-training seed."""
    rng = np.random.default_rng(1000 + tseed); order = []
    def fn(s, j):
        idx = (s - 1) * meta_batch + j
        while idx >= len(order):
            order.extend(rng.permutation(len(tasks)).tolist())
        return tasks[order[idx]]
    return fn


def stage_groups(env, seed):
    fams = E9.NEW_FAMILIES["construct"]; groups = {}
    for g, cells in E9.STAGE_CELLS.items():
        groups[g] = E9.group_tasks(env, f"construct_g{g}", cells, P["n_group"] // len(cells), seed, fams)
    return groups


def run_arm(env, model, space, arm, seed, tseed, evals, sets_full, lr):
    """Train one arm from G1; returns {version_tag: (gen, train_log)}; versions are evaluated by the caller."""
    kind, subset = arm.split("_")
    steps, mb = P["steps"], P["meta_batch"]
    if kind == "B":
        g = load_g1(space); fn = lambda s, j: env.task9("bstream", "structured", "F_train", 4, s * mb + j, seed)
        return {f"{arm}": (g, meta_train(env, model, space, g, fn, steps, lr, subset))}
    if kind == "C":
        g = load_g1(space)
        return {f"{arm}": (g, meta_train(env, model, space, g, mixed_stream(env, seed), steps, lr, subset))}
    groups = stage_groups(env, seed)
    if kind == "E":
        # Amendment 1: E matches D's optimisation pattern (3 cycles x steps/3, AdamW reset and warm-up + cosine per cycle)
        # on the shuffled UNION of D's groups, with one global ball of radius 0.30 around G1 (anchor fixed at G1).
        g = load_g1(space); union = sum(groups.values(), [])
        a0 = [p.detach().clone() for n, p in g.named_parameters() if editable(n, subset)]
        logs = []
        for cyc in range(1, P["stages"] + 1):
            logs.append(meta_train(env, model, space, g, finite_group_fn(union, tseed * 10 + cyc, mb), steps // P["stages"], lr, subset,
                                   P["bound_global"], anchor=a0))
        lg = {"curve": [c for l_ in logs for c in l_["curve"]], "cycles": [{k: v for k, v in l_.items() if k != "names"} for l_ in logs],
              "projections": sum(l_["projections"] for l_ in logs), "cpu_s": sum(l_["cpu_s"] for l_ in logs), "radius": logs[0]["radius"]}
        return {f"{arm}": (g, lg)}
    out = {}; g = load_g1(space)
    for stage in sorted(groups):
        lg = meta_train(env, model, space, g, finite_group_fn(groups[stage], tseed * 10 + stage, mb), steps // P["stages"], lr, subset, P["bound_stage"])
        snap = load_g1(space); snap.load_state_dict(g.state_dict())
        out[f"{arm}_stage{stage}"] = (snap, lg)
    return out


def est_cost(arm, prof):
    kind, subset = arm.split("_")
    train = P["steps"] * prof[f"meta_step_{subset}_ms"] / 1e3
    n_sets = 14 * P["n_eval"]
    ev = n_sets * prof["eval_curve_per_task_ms"] / 1e3 + (2 * n_sets * prof["eval_K8_per_task_ms"] / 1e3 if kind == "D" else 0)
    return train + ev


def do_run(seed, tseed, arms):
    env, model, space = setup(); prof = jload(OUT / "profile.json"); sel = jload(OUT / "pilot.json")["selected"]
    sets = E9.eval_sets(env, P["n_eval"]); g1 = load_g1(space)
    rf = OUT / f"evals_s{seed}_t{tseed}.json"; R = jload(rf, {"seed": seed, "tseed": tseed, "versions": {}, "logs": {}, "skipped": []})
    if "A" not in R["versions"] and tseed == 0 and seed == 0:
        R["versions"]["A"] = {"eval": eval_gen(env, model, space, g1, sets, KS), "drift": drift(g1, g1)}; jdump(rf, R)
    reserve = 40.0                                                       # analysis + bookkeeping reserve
    for arm in arms:
        if any(v.startswith(arm) for v in R["versions"]):
            continue
        c = est_cost(arm, prof)
        if not affordable(c, reserve):
            R["skipped"].append({"arm": arm, "est_cost_s": c, "used_s": used()}); jdump(rf, R); print("skip", arm, flush=True); continue
        lr = sel["full" if arm.endswith("full") else "small"]
        vers = run_arm(env, model, space, arm, seed, tseed, None, sets, lr)
        for tag, (g, lg) in vers.items():
            final = not (tag.endswith("stage1") or tag.endswith("stage2"))
            R["versions"][tag] = {"eval": eval_gen(env, model, space, g, sets, KS if final else [K]), "drift": drift(g, g1)}
            R["logs"][tag] = {k: v for k, v in lg.items() if k != "names"}
            save_gen(g, f"s{seed}_t{tseed}_{tag}")
        jdump(rf, R); print(arm, "done", round(used(), 1), flush=True)


def stage_baselines():
    """Conventional optimisers on the final sets at equal updates (K = 1..16) and equal compute (K_eq for K = 8, 16)."""
    env, model, space = setup(); tune = jload(OUT / "tune.json"); sets = E9.eval_sets(env, P["n_eval"]); res = {}
    for name, cls in T6.CONV.items():
        for k_str, v in tune["by_method"][name].items():
            k = int(k_str)
            res[f"{name}_K{k}"] = eval_rule(env, model, space, (lambda lr=v["selected"], cls=cls: cls(lr)), sets, [k])
    res["oracle_rank4_ls"] = {s: {"-1": [L.edit_metrics(env, t, L.ls_oracle(env, t["support"], 4))["normalised_residual"] for t in ts]} for s, ts in sets.items()}
    jdump(OUT / "baselines.json", res); print("baselines done")


if __name__ == "__main__":
    torch.set_num_threads(1)
    OUT.mkdir(parents=True, exist_ok=True)
    a = sys.argv[1:]; st = a[0]
    fns = {"verify": stage_verify, "envcheck": stage_envcheck, "profile": stage_profile, "tune": stage_tune, "pilot": stage_pilot,
           "baselines": stage_baselines,
           "run": lambda: do_run(int(a[1]), 0, ARMS), "rep": lambda: do_run(0, int(a[1]), ["D_small", "E_small"])}
    if st == "analyze":
        from scripts import task9c_analyze as AN
        with CPUBudget(LEDGER, CAP, "task9c:analyze"):
            AN.main()
        sys.exit(0)
    with CPUBudget(LEDGER, CAP, "task9c:" + ":".join(a)):
        fns[st]()
