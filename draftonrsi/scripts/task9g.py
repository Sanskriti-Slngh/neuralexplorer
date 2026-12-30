"""Task 9G (revision 2 + reviewer requirements A-C; TASK9G_DESIGN.md section 4A, TASK9G_AMENDMENT1.md). CPU only.
Ledger runs9g/cpu_ledger.json, hard cap 1,250 CPU-s. Linear environment unchanged (d = 16, rank-4 solver edits, frozen W0);
G1 never weakened; every distribution is a task distribution only.

Stages:  testA DIST   external headroom on distribution DIST (I0, I1, full x 2 seeds; cell specialists; held-out subspaces)
         testB SEED   B1 conservative recursive (9D rule), B2 cumulative recursive, B2-C cumulative frozen updater, B3 external
                      trajectory; experimental vs accepted checkpoints (G1 and best verified checkpoint always recoverable)
         testC        proposal quality and SUBSEQUENT-improvement ability of G1 / external / self-improved / frozen-updater generators
         analyze
"""
from __future__ import annotations

import json
import math
import sys
import time
from dataclasses import replace
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from scripts import task9c as T9, task9d as T9D, task9f as TF  # noqa: E402
from srsi_meta import env9c as E9, gen_lora as GL, linear as L, selfmod as S  # noqa: E402
from srsi_meta.edits import EditSpace  # noqa: E402
from srsi_model.budget import CPUBudget  # noqa: E402
from srsi_persist.evidence import EvidenceRegistry  # noqa: E402
from srsi_persist.psv import LifetimeAlpha  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "runs9g"
LEDGER, CAP = OUT / "cpu_ledger.json", 1250.0
NS = "9g"
HELD9G = [f"H9G{i}" for i in range(4)]
# richer distributions (cell weights; env overrides). Every target stays in the rank-4 solver edit space; tau = 0.5.
DISTS = {"R1": {"cells": {("unstructured", 3): 0.3, ("unstructured", 4): 0.3, ("structured", 4): 0.4}, "env": {}},
         "R2": {"cells": {("unstructured", 3): 0.3, ("unstructured", 4): 0.3, ("structured", 4): 0.4}, "env": {"rho": (0.2, 0.48)}},
         "R3": {"cells": {("unstructured", 3): 0.3, ("unstructured", 4): 0.3, ("structured", 4): 0.4}, "env": {"n_support": 12}}}
EXT = {"steps": 240, "batch": 8, "lr": {"I0": 3e-3, "I1": 3e-3, "full": 1e-3}}       # lr: 9F / 9C pilot selections
CKPTS = (2, 5, 10, 20, 40)
CUM_SCALE = 0.1                                                                       # per-step scale of cumulative routes (Amendment 1)
ACCEPT = {"eps_ret": 0.01, "eps_k16": 0.005}


def jdump(p, o):
    p = Path(p); tmp = p.with_suffix(p.suffix + ".tmp"); tmp.write_text(json.dumps(o, indent=1, default=float)); tmp.replace(p)


def jload(p, d=None):
    p = Path(p); return json.loads(p.read_text()) if p.exists() else d


def setup(dist):
    cfg = replace(E9.CFG9C, **DISTS[dist]["env"])
    env = E9.Env9C(cfg); T9D.add_9d_families(env)
    for f in HELD9G:
        env.families[f] = (L._orth(E9.rng9("fam9g", f, "U", 16), 16, E9.M_NEW), L._orth(E9.rng9("fam9g", f, "V", 16), 16, E9.M_NEW))
    model = env.model(); space = EditSpace(model, rank=4)
    return env, model, space


def sampler(dist, fams=None):
    cells = list(DISTS[dist]["cells"].items()); p = np.array([w for _, w in cells]); p = p / p.sum()
    fams = fams or E9.NEW_FAMILIES["construct"]
    def f(env, key, i):
        ns = ":".join(map(str, key)); rng = E9.rng9("draw9g", dist, ns, i)
        (kind, r) = cells[int(rng.choice(len(cells), p=p))][0]
        fam = fams[int(rng.integers(len(fams)))] if kind == "structured" else None
        return env.task9(ns, kind, fam, r, i, 0)
    return f


def final_sets(env, dist, n=32):
    """In-family cells of the distribution, held-out subspaces (H9G0-3, structured rank 4) and retention (original)."""
    S_ = {}
    for (kind, r), _ in DISTS[dist]["cells"].items():
        fam = (lambda j: E9.NEW_FAMILIES["construct"][int(E9.rng9("fin9g", dist, r, j).integers(6))]) if kind == "structured" else (lambda j: None)
        S_[f"{kind[0].upper()}_r{r}"] = [env.task9(f"{NS}_final_{dist}", kind, fam(j), r, j) for j in range(n)]
    S_["S_held_r4"] = [env.task9(f"{NS}_final_{dist}", "structured", HELD9G[int(E9.rng9("fin9gh", dist, j).integers(4))], 4, j) for j in range(n)]
    S_["orig_in"] = [env.task9(f"{NS}_final_{dist}", "structured", "F_train", E9.ORIG_RANK_PARAM, j) for j in range(24)]
    return S_


def evaluate(env, model, space, gen, sets, v):
    out = {}
    for k, ts in sets.items():
        if k == "orig_in":
            out[k] = {"k8": v.retention(env, model, space, gen, ts)}
        else:
            m = v.metrics(env, model, space, gen, ts); out[k] = {q: [x[q] for x in m] for q in ("aulc", "k1", "k8", "k16")}
    return out


def gain(base, ev, keys, q="aulc"):
    return float(np.mean(np.concatenate([np.array(base[k][q]) - np.array(ev[k][q]) for k in keys])))


def gen_iface(space, iface_name):
    if iface_name == "full":
        return TF.gen_for(space, "I0")
    return TF.gen_for(space, iface_name)


def full_params(gen):
    return [(n, tuple(p.shape)) for n, p in gen.named_parameters()]


def external(env, model, space, iface_name, task_fn, steps, lr, save_every=None, tag=None):
    """External AdamW meta-training from the untouched G1 (identical schedule for every interface)."""
    g = gen_iface(space, iface_name)
    if iface_name == "full":
        iface = tuple((n, (int(np.prod(sh)), 1)) for n, sh in full_params(g))
    else:
        iface = S.IFACES[iface_name]
    traj = []
    P = dict(g.named_parameters()); names = [e[0] for e in iface]; params = [P[n] for n in names]
    opt = torch.optim.AdamW(params, lr=lr, betas=(0.9, 0.95), weight_decay=0.0)
    for step in range(1, steps + 1):
        w = max(1, int(0.05 * steps)); f = step / w if step <= w else 0.05 + 0.95 * 0.5 * (1 + math.cos(math.pi * (step - w) / max(1, steps - w)))
        for gr in opt.param_groups:
            gr["lr"] = lr * f
        tasks = [task_fn(step, j) for j in range(EXT["batch"])]
        gg, _, _ = S.performance_gradient(env, model, space, g, S.get_editable(g, iface), tasks, iface=iface)
        for p, gi in zip(params, gg):
            p.grad = gi.reshape(p.shape).clone()
        torch.nn.utils.clip_grad_norm_(params, 1.0); opt.step(); opt.zero_grad(set_to_none=True)
        if save_every and step % save_every == 0:
            traj.append((step, {k: t.detach().clone() for k, t in g.state_dict().items()}))
    return g, traj


# ---------------------------------------------------------------- Test A
def stage_testA(dist):
    env, model, space = setup(dist); v = S.FrozenVerifier(); fs = final_sets(env, dist); smp = sampler(dist)
    res = jload(OUT / f"testA_{dist}.json", {"dist": dist, "external": {}, "specialists": {}})
    g1 = gen_iface(space, "I1")
    if "G1" not in res:
        res["G1"] = evaluate(env, model, space, g1, fs, v); jdump(OUT / f"testA_{dist}.json", res)
    for I in ("I0", "I1", "full"):
        for s in (0, 1):
            key = f"{I}_s{s}"
            if key in res["external"]:
                continue
            g, _ = external(env, model, space, I, lambda st, j: smp(env, (f"{NS}_ext_{dist}", I, s), st * EXT["batch"] + j), EXT["steps"], EXT["lr"][I])
            res["external"][key] = evaluate(env, model, space, g, fs, v)
            (OUT / "ckpt").mkdir(parents=True, exist_ok=True); torch.save({"gen": g.state_dict(), "iface": I}, OUT / "ckpt" / f"extA_{dist}_{key}.pt")
            jdump(OUT / f"testA_{dist}.json", res); print(dist, key, "AULC gain", round(gain(res["G1"], res["external"][key], [k for k in fs if k not in ("orig_in", "S_held_r4")]), 4), flush=True)
    # distinct directions: I1 specialists, one per cell (80 steps, same schedule), cross-cell transfer and parameter directions
    for (kind, r), _ in DISTS[dist]["cells"].items():
        c = f"{kind[0].upper()}_r{r}"
        if c in res["specialists"]:
            continue
        def fn(st, j, kind=kind, r=r):
            i = st * EXT["batch"] + j; fam = E9.NEW_FAMILIES["construct"][i % 6] if kind == "structured" else None
            return env.task9(f"{NS}_spec_{dist}_{c}", kind, fam, r, i)
        g, _ = external(env, model, space, "I1", fn, 80, EXT["lr"]["I1"])
        th = S.flat(S.get_editable(g, S.IFACES["I1"])) - S.flat(S.get_editable(g1, S.IFACES["I1"]))
        res["specialists"][c] = {"eval": evaluate(env, model, space, g, fs, v), "delta": th.tolist()}
        jdump(OUT / f"testA_{dist}.json", res)
    print("testA", dist, "done", flush=True)


# ---------------------------------------------------------------- Test B
class Cum:
    """Cumulative self-modification route: state theta_k; each step the updater (recursive: G[theta_k]; frozen: G1) proposes on
    FRESH construction tasks, scaled by CUM_SCALE and projected to the per-candidate trust radius, applied WITHOUT per-step
    statistical acceptance. Checkpoints are EXPERIMENTAL (may be worse); a checkpoint becomes ACCEPTED only if it passes the
    retention and K16 requirements against G1 on independent acceptance tasks."""

    def __init__(self, space, recursive):
        self.iface = S.IFACES["I1"]; self.recursive = recursive
        self.obj = gen_iface(space, "I1"); self.upd = gen_iface(space, "I1"); g1 = gen_iface(space, "I1")
        self.theta_g1 = S.get_editable(g1, self.iface); self.theta = [t.clone() for t in self.theta_g1]
        self.ss = S.SelfSpace(self.theta_g1, self.iface, S.iface_ref_norms(g1, self.iface))
        self.radius = 0.10 * float(S.flat(self.theta_g1).norm())

    def step(self, env, model, space, tasks):
        if self.recursive:
            S.set_editable(self.upd, self.theta, self.iface)
        d, lg = S.propose_learned(env, model, space, self.upd, self.obj, self.theta, tasks, 2, self.ss)
        d = S.project_ball([CUM_SCALE * x for x in d], self.radius)
        self.theta = [a + x for a, x in zip(self.theta, d)]
        return {"step_norm": float(S.flat(d).norm()), "cos_first_neg_grad": lg["cos_with_first_neg_grad"]}


def ba_rel(theta, iface, W2norm):
    t = S.unflat(S.flat(theta), iface); return float((t[5] @ t[4]).norm() / W2norm)


def stage_testB(seed, dist):
    env, model, space = setup(dist); v = S.FrozenVerifier(); smp = sampler(dist); iface = S.IFACES["I1"]
    acc_sets = {"acc": [smp(env, (f"{NS}_Bacc", seed), i) for i in range(48)], "ret": [T9D.orig_task(env, (f"{NS}_Bacc_ret", seed), i) for i in range(24)]}
    rep_sets = {"rep": [smp(env, (f"{NS}_Brep", seed), i) for i in range(48)], "held": [env.task9(f"{NS}_Brep_held", "structured", HELD9G[i % 4], 4, i, seed) for i in range(24)],
                "ret": [T9D.orig_task(env, (f"{NS}_Brep_ret", seed), i) for i in range(24)]}
    g1 = gen_iface(space, "I1"); W2 = float(g1.coord2.base.weight.norm())
    def ev_sets(gen, sets):
        return {k: ({"k8": v.retention(env, model, space, gen, ts)} if k == "ret" else {q: [x[q] for x in m] for m in [v.metrics(env, model, space, gen, ts)] for q in ("aulc", "k8", "k16")}) for k, ts in sets.items()}
    base_acc, base_rep = ev_sets(g1, acc_sets), ev_sets(g1, rep_sets)
    res = {"seed": seed, "dist": dist, "routes": {}}
    for route, recursive in (("B2_recursive", True), ("B2C_frozen", False)):
        cum = Cum(space, recursive); rows = []; best = {"step": 0, "aulc_gain": 0.0, "theta": S.flat(cum.theta_g1).tolist()}
        for k in range(1, CKPTS[-1] + 1):
            info = cum.step(env, model, space, [smp(env, (f"{NS}_Bcon", seed, k), i) for i in range(16)])
            if k in CKPTS:
                S.set_editable(cum.obj, cum.theta, iface)
                ea, er = ev_sets(cum.obj, acc_sets), ev_sets(cum.obj, rep_sets)
                ga = gain(base_acc, ea, ["acc"]); gk16 = gain(base_acc, ea, ["acc"], "k16"); gret = gain(base_acc, ea, ["ret"], "k8")
                accepted = bool(gret >= -ACCEPT["eps_ret"] and gk16 >= -ACCEPT["eps_k16"])
                row = {"step": k, "experimental": True, "accepted": accepted, "acc_aulc_gain": ga, "acc_k16_gain": gk16, "acc_ret_gain": gret,
                       "rep": {"aulc": gain(base_rep, er, ["rep"]), "k8": gain(base_rep, er, ["rep"], "k8"), "k16": gain(base_rep, er, ["rep"], "k16"),
                               "held_aulc": gain(base_rep, er, ["held"]), "ret": gain(base_rep, er, ["ret"], "k8")},
                       "distance_rel": float((S.flat(cum.theta) - S.flat(cum.theta_g1)).norm() / S.flat(cum.theta_g1).norm()),
                       "BA_rel_W2": ba_rel(cum.theta, iface, W2), "theta": S.flat(cum.theta).tolist(), **info}
                if accepted and ga > best["aulc_gain"]:
                    best = {"step": k, "aulc_gain": ga, "theta": row["theta"]}
                rows.append(row); S.set_editable(cum.obj, cum.theta, iface)
        res["routes"][route] = {"checkpoints": rows, "best_verified": best, "G1_recoverable": S.flat(cum.theta_g1).tolist()}
        jdump(OUT / f"testB_s{seed}.json", res); print("testB", seed, route, [(r["step"], round(r["rep"]["aulc"], 4), r["accepted"]) for r in rows], flush=True)
    # B1 conservative recursive: the 9D/9F rule (provisional per-generation acceptance), 6 generations
    cfgd = jload(ROOT / "runs9f" / "frozen_config.json")["config"]
    cfg = S.GenConfig(**{**{k: (tuple(x) if isinstance(x, list) else x) for k, x in cfgd.items()}, "iface": "I1"})
    arm = TF.Arm("D", "I1", space, seed, root=OUT / "versions" / f"B1_s{seed}"); hist = []
    for gen in range(6):
        data = S.generation_tasks(env, seed, gen, cfg, smp, T9D.orig_task, prefix=f"{NS}B1")
        o = S.run_generation("D", gen, env, model, space, arm.store, arm.updater_of, arm.obj, v, cfg, data, arm.registry, arm.alpha, arm.theta_g1, ref_norms=arm.ref_norms)
        arm.store.save(); hist.append({"gen": gen, "selected": o["selected"], "decision": o.get("decision")})
    S.set_editable(arm.obj, arm.store.theta(arm.store.head), iface); er = ev_sets(arm.obj, rep_sets)
    res["routes"]["B1_conservative"] = {"history": hist, "head": arm.store.head, "theta": S.flat(arm.store.theta(arm.store.head)).tolist(),
                                        "rep": {"aulc": gain(base_rep, er, ["rep"]), "k16": gain(base_rep, er, ["rep"], "k16"), "held_aulc": gain(base_rep, er, ["held"]), "ret": gain(base_rep, er, ["ret"], "k8")},
                                        "distance_rel": float((S.flat(arm.store.theta(arm.store.head)) - S.flat(arm.theta_g1)).norm() / S.flat(arm.theta_g1).norm())}
    # B3 external trajectory (I1, same distribution), checkpoints every 20 meta-steps, evaluated on the same reporting sets
    if seed == 0:
        g, traj = external(env, model, space, "I1", lambda st, j: smp(env, (f"{NS}_ext_{dist}", "I1", 0), st * EXT["batch"] + j), EXT["steps"], EXT["lr"]["I1"], save_every=20)
        rows = []
        for st, sd in traj:
            if st in (20, 60, 120, 240):
                gg = gen_iface(space, "I1"); gg.load_state_dict(sd); er = ev_sets(gg, rep_sets); th = S.get_editable(gg, iface)
                rows.append({"meta_step": st, "rep": {"aulc": gain(base_rep, er, ["rep"]), "k16": gain(base_rep, er, ["rep"], "k16"), "held_aulc": gain(base_rep, er, ["held"]), "ret": gain(base_rep, er, ["ret"], "k8")},
                             "distance_rel": float((S.flat(th) - S.flat(S.get_editable(g1, iface))).norm() / S.flat(S.get_editable(g1, iface)).norm()),
                             "BA_rel_W2": ba_rel(th, iface, W2), "theta": S.flat(th).tolist()})
        res["routes"]["B3_external"] = {"checkpoints": rows}
    jdump(OUT / f"testB_s{seed}.json", res); print("testB", seed, "done", flush=True)


# ---------------------------------------------------------------- Test C
def stage_testC(dist):
    """For each generator U: (1) proposal change vs G1 on identical inputs; (2) proposal QUALITY for a common object (G1) at matched
    functional norm, and alignment with the external direction / negative gradient / best of 8 random directions; (3) SUBSEQUENT
    self-improvement: U improves itself for 5 cumulative self-steps (c = 0.1) on fresh tasks; gain of U^(5) over U."""
    env, model, space = setup(dist); v = S.FrozenVerifier(); smp = sampler(dist); iface = S.IFACES["I1"]
    g1 = gen_iface(space, "I1"); th1 = S.get_editable(g1, iface); ss = S.SelfSpace(th1, iface, S.iface_ref_norms(g1, iface))
    cons = [smp(env, (f"{NS}_C_con",), i) for i in range(16)]; ev = [smp(env, (f"{NS}_C_ev",), i) for i in range(32)]; probe = [smp(env, (f"{NS}_C_probe",), i) for i in range(4)]
    first = S.performance_gradient(env, model, space, g1, th1, cons, iface=iface)
    S.set_editable(g1, th1, iface); base = v.metrics(env, model, space, g1, ev)
    def score(delta):
        dm, info = TF.match_functional(env, model, space, g1, th1, delta, iface, probe, 0.01)
        S.set_editable(g1, [a + x for a, x in zip(th1, dm)], iface); m = v.metrics(env, model, space, g1, ev); S.set_editable(g1, th1, iface)
        return float(np.mean([a["aulc"] - b["aulc"] for a, b in zip(base, m)])), info["achieved"]
    gens = {"G1": ("G1", 0.0, None)}
    for s in (0, 1):
        p = OUT / "ckpt" / f"extA_{dist}_I1_s{s}.pt"
        if p.exists():
            gens[f"external_final_s{s}"] = ("external", None, torch.load(p, weights_only=False)["gen"])
    for s in (0, 1, 2):
        B = jload(OUT / f"testB_s{s}.json")
        if not B:
            continue
        for route, cls in (("B2_recursive", "self_improved"), ("B2C_frozen", "frozen_updater_route")):
            for row in B["routes"].get(route, {}).get("checkpoints", []):
                if row["step"] in (5, 20, 40):
                    gens[f"{cls}_s{s}_k{row['step']}"] = (cls, row["distance_rel"], row["theta"])
        if "B1_conservative" in B["routes"]:
            gens[f"conservative_s{s}"] = ("conservative", B["routes"]["B1_conservative"]["distance_rel"], B["routes"]["B1_conservative"]["theta"])
        for row in B["routes"].get("B3_external", {}).get("checkpoints", []):
            gens[f"external_traj_m{row['meta_step']}"] = ("external", row["distance_rel"], row["theta"])
    def build(spec):
        cls, dist_rel, src = spec; U = gen_iface(space, "I1")
        if isinstance(src, dict):
            U.load_state_dict(src)
        elif src is not None:
            S.set_editable(U, S.unflat(torch.tensor(src, dtype=torch.float64), iface), iface)
        return U
    d_g1, _ = S.propose_learned(env, model, space, g1, gen_iface(space, "I1"), th1, cons, 2, ss, first=first)
    ext_dir = None
    if "external_final_s0" in gens:
        ext_dir = [a - b for a, b in zip(S.get_editable(build(gens["external_final_s0"]), iface), th1)]
    refs = {}
    if ext_dir is not None:
        refs["external_direction"] = score(ext_dir)[0]
    refs["neg_gradient"] = score([-x for x in first[0]])[0]
    rnd = []
    for k in range(8):
        z = torch.tensor(np.random.default_rng(900 + k).standard_normal(int(S.flat(th1).numel())), dtype=torch.float64); rnd.append(score(S.unflat(z, iface))[0])
    refs["best_of_8_random"] = max(rnd); refs["mean_random"] = float(np.mean(rnd))
    res = {"dist": dist, "reference_directions": refs, "generators": {}}
    sub_con = [[smp(env, (f"{NS}_C_sub", k), i) for i in range(16)] for k in range(5)]; sub_ev = [smp(env, (f"{NS}_C_subev",), i) for i in range(32)]
    for name, spec in gens.items():
        U = build(spec); obj = gen_iface(space, "I1")
        dU, lg = S.propose_learned(env, model, space, U, obj, th1, cons, 2, ss, first=first)
        q, ach = score(dU)
        # subsequent self-improvement: U modifies itself for 5 cumulative steps (c = 0.1), fresh tasks; compare U^(5) with U on sub_ev
        thU = S.get_editable(U, iface); cur = [t.clone() for t in thU]; Uk = build(spec); objk = build(spec)
        for k in range(5):
            S.set_editable(Uk, cur, iface)
            d, _ = S.propose_learned(env, model, space, Uk, objk, cur, sub_con[k], 2, ss)
            cur = [a + x for a, x in zip(cur, S.project_ball([CUM_SCALE * x for x in d], 0.10 * float(S.flat(th1).norm())))]
        S.set_editable(objk, thU, iface); m0 = v.metrics(env, model, space, objk, sub_ev)
        S.set_editable(objk, cur, iface); m5 = v.metrics(env, model, space, objk, sub_ev)
        res["generators"][name] = {"class": spec[0], "distance_rel": spec[1] if spec[1] is not None else float((S.flat(thU) - S.flat(th1)).norm() / S.flat(th1).norm()),
                                   "proposal_rel_change_vs_G1": float((S.flat(dU) - S.flat(d_g1)).norm() / S.flat(d_g1).norm()),
                                   "proposal_cos_vs_G1": S._cos(S.flat(dU), S.flat(d_g1)), "quality_matched_aulc_gain": q, "functional_achieved": ach,
                                   "cos_external_direction": S._cos(S.flat(dU), S.flat(ext_dir)) if ext_dir is not None else None,
                                   "cos_neg_gradient": lg["cos_with_first_neg_grad"],
                                   "subsequent_self_improvement_aulc": float(np.mean([a["aulc"] - b["aulc"] for a, b in zip(m0, m5)])),
                                   "proposal_vec": lg["proposal_vec"]}
        jdump(OUT / "testC.json", res); print("testC", name, round(q, 5), round(res["generators"][name]["subsequent_self_improvement_aulc"], 5), flush=True)
    print("testC done")


def stage_choose():
    """Preregistered rule (Amendment 1): the distribution with the largest I1 external in-family AULC gain (mean of 2 seeds)."""
    out = {}
    for d in DISTS:
        R = jload(OUT / f"testA_{d}.json")
        if not R:
            continue
        keys = [k for k in R["G1"] if k not in ("orig_in", "S_held_r4")]
        out[d] = {I: float(np.mean([gain(R["G1"], R["external"][f"{I}_s{s}"], keys) for s in (0, 1) if f"{I}_s{s}" in R["external"]])) for I in ("I0", "I1", "full")}
    choice = max(out, key=lambda d: out[d]["I1"])
    jdump(OUT / "chosen_dist.json", {"gains": out, "chosen": choice, "rule": "largest I1 external in-family AULC gain"})
    print("CHOSEN", choice, json.dumps(out))


if __name__ == "__main__":
    torch.set_num_threads(1)
    OUT.mkdir(parents=True, exist_ok=True)
    a = sys.argv[1:]
    with CPUBudget(LEDGER, CAP, "task9g:" + ":".join(a)):
        if a[0] == "analyze":
            from scripts import task9g_analyze as AN
            AN.main()
        else:
            {"testA": lambda: stage_testA(a[1]), "testB": lambda: stage_testB(int(a[1]), a[2]), "testC": lambda: stage_testC(a[1]),
             "choose": stage_choose}[a[0]]()
