"""Task 9F: expanded recursive self-modification interface (I0: 70 params; I1: + rank-2 LoRA on coord2; I2: + rank-4).

THIS TASK: implementation, tests, profiling, tiny smoke, preregistration ONLY (runs9f/cpu_ledger.json, cap 180 CPU-s).
The substantive stages below are implemented for review and are NOT run before approval.

Stages:
    tests        pytest tests/test_task9f.py
    profile      per-interface costs (performance gradient, proposal, external meta-step, evaluation)
    smoke        one tiny generation of arms A, B, C, D, G per interface + tiny headroom / calibration / sensitivity calls
  substantive (after review):
    calibrate_gd IFACE      gradient-descent lr calibration (no-reversal rule) on calibration namespaces
    headroom IFACE SEED     external AdamW meta-training of the interface on fresh tasks (matched experience budget)
    sensitivity             interface sensitivity of self-proposals (matched functional edit norms) + updater x object matrix
    run IFACE SEED          recursive experiment: arms C and D (lockstep, exact sharing), B (AdamW), G (calibrated GD)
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
from scripts import task9c as T9, task9d as T9D  # noqa: E402
from srsi_meta import env9c as E9, gen_lora as GL, linear as L, selfmod as S  # noqa: E402
from srsi_model.budget import CPUBudget  # noqa: E402
from srsi_persist.evidence import EvidenceRegistry  # noqa: E402
from srsi_persist.psv import LifetimeAlpha  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "runs9f"
LEDGER, CAP = OUT / "cpu_ledger.json", 180.0
NS = "9f"                                                     # every 9F task namespace starts with this prefix


def setup():
    return T9D.setup9d()


def gen_for(space, iface_name, ckpt=None):
    """G1 (or a 9C checkpoint) prepared for an interface (LoRA attached AFTER loading, so base weights are exact)."""
    g = T9.load_g1(space)
    if ckpt is not None:
        g.load_state_dict(torch.load(ckpt, map_location="cpu", weights_only=False)["gen"])
    return GL.prepare(g, iface_name)


def mixed(env, key, n):
    return [T9D.mixed_task(env, key, i) for i in range(n)]


def orig(env, key, n):
    return [T9D.orig_task(env, key, i) for i in range(n)]


# ---------------------------------------------------------------- arms (versions saved after every generation)
class Arm:
    def __init__(self, name, iface_name, space, seed, root=None):
        self.name, self.iface_name, self.iface = name, iface_name, S.IFACES[iface_name]
        self.g1 = gen_for(space, iface_name); self.obj = gen_for(space, iface_name); self.updater = gen_for(space, iface_name)
        self.theta_g1 = S.get_editable(self.g1, self.iface); self.ref_norms = S.iface_ref_norms(self.g1, self.iface)
        self.store = S.GenVersionStore(self.theta_g1, root or OUT / "versions" / f"{iface_name}_{name}_s{seed}")
        self.registry = EvidenceRegistry(); self.alpha = LifetimeAlpha(0.05); self.history = []

    def updater_of(self, store):
        if self.name == "D":
            S.set_editable(self.updater, store.theta(store.head), self.iface)
        return self.updater


def generation(arm, gen, env, model, space, v, cfg, seed):
    data = S.generation_tasks(env, seed, gen, cfg, T9D.mixed_task, T9D.orig_task, prefix=NS)
    out = S.run_generation(arm.name, gen, env, model, space, arm.store, arm.updater_of, arm.obj, v, cfg, data, arm.registry, arm.alpha,
                           arm.theta_g1, ref_norms=arm.ref_norms)
    arm.store.save()                                                        # every provisional / accepted version retained on disk
    return out


# ---------------------------------------------------------------- external headroom (substantive)
def external_meta_train(env, model, space, gen, iface, task_fn, steps, lr, meta_batch=8):
    """Conventional external meta-optimisation of the interface's parameters (AdamW on the first-order performance
    gradient of the 6C-T objective, warm-up + cosine as 9C). Only interface parameters change (verified)."""
    P = dict(gen.named_parameters()); names = [e[0] for e in iface]
    frozen = {n: p.detach().clone() for n, p in P.items() if n not in names}
    params = [P[n] for n in names]; opt = torch.optim.AdamW(params, lr=lr, betas=(0.9, 0.95), weight_decay=0.0)
    for step in range(1, steps + 1):
        w = max(1, int(0.05 * steps)); f = step / w if step <= w else 0.05 + 0.95 * 0.5 * (1 + math.cos(math.pi * (step - w) / max(1, steps - w)))
        for gr in opt.param_groups:
            gr["lr"] = lr * f
        tasks = [task_fn(step, j) for j in range(meta_batch)]
        g, _, _ = S.performance_gradient(env, model, space, gen, S.get_editable(gen, iface), tasks, iface=iface)
        for p, gi in zip(params, g):
            p.grad = gi.reshape(p.shape).clone()
        torch.nn.utils.clip_grad_norm_(params, 1.0); opt.step(); opt.zero_grad(set_to_none=True)
    for n, p in gen.named_parameters():
        if n in frozen:
            assert torch.equal(p.detach(), frozen[n]), n
    return gen


# ---------------------------------------------------------------- GD calibration (repairs the 9E overshoot)
def calibrate_gd(env, model, space, iface_name, v, lrs=(1e-3, 3e-3, 1e-2, 3e-2), n_batches=3, n_con=16, n_ho=64, K_self=2):
    """Plain 2-step GD on the performance gradient, per lr: held-out AULC gain and the reversal diagnostic
    cos(step2, step1). Rule: among lrs with cos(step2, step1) > 0 on every batch, pick the largest mean gain."""
    iface = S.IFACES[iface_name]; g = gen_for(space, iface_name); th = S.get_editable(g, iface); rows = {str(lr): [] for lr in lrs}
    for b in range(n_batches):
        cons = mixed(env, (f"{NS}_calgd_con", iface_name, b), n_con); ho = mixed(env, (f"{NS}_calgd_ho", iface_name, b), n_ho)
        g1s, _, _ = S.performance_gradient(env, model, space, g, th, cons, iface=iface)
        S.set_editable(g, th, iface); base = np.mean([m["aulc"] for m in v.metrics(env, model, space, g, ho)])   # once per batch
        for lr in lrs:
            st1 = [-lr * x for x in g1s]
            g2s, _, _ = S.performance_gradient(env, model, space, g, [a + d for a, d in zip(th, st1)], cons, iface=iface)
            st2 = [-lr * x for x in g2s]; delta = [a + c for a, c in zip(st1, st2)]
            S.set_editable(g, [a + d for a, d in zip(th, delta)], iface); cand = np.mean([m["aulc"] for m in v.metrics(env, model, space, g, ho)])
            S.set_editable(g, th, iface)
            rows[str(lr)].append({"gain": float(base - cand), "cos_step2_step1": S._cos(S.flat(st2), S.flat(st1)), "norm": float(S.flat(delta).norm())})
    res = {k: {"rows": r, "mean_gain": float(np.mean([x["gain"] for x in r])), "no_reversal": all(x["cos_step2_step1"] > 0 for x in r)} for k, r in rows.items()}
    ok = [lr for lr in lrs if res[str(lr)]["no_reversal"]]
    best = max(ok, key=lambda lr: res[str(lr)]["mean_gain"]) if ok else None
    return {"per_lr": res, "selected_lr": best, "arm_G_lrs": [best / 3, best, best * 3] if best else []}


# ---------------------------------------------------------------- matched FUNCTIONAL edit norm (comparable across interfaces)
def functional_norm(env, model, space, gen, theta, delta, iface, probe, K=8):
    """Functional size of a generator edit: mean over fixed probe tasks of ||dW_K(theta + delta) - dW_K(theta)|| / ||dW_K(theta)||,
    where dW_K is the K-step solver edit the generator produces (what the generator actually outputs)."""
    def edits(th):
        S.set_editable(gen, th, iface)
        return [L.dense_of(space, L.adapt_linear(model, space, gen, t["support"], K, torch.device("cpu"), tau=env.cfg.tau)[0]) for t in probe]
    e0 = edits(theta); e1 = edits([a + d for a, d in zip(theta, delta)]); S.set_editable(gen, theta, iface)
    return float(np.mean([float((b - a).norm() / a.norm().clamp_min(1e-30)) for a, b in zip(e0, e1)]))


def match_functional(env, model, space, gen, theta, delta, iface, probe, target, iters=2):
    """Rescale delta so its functional norm equals `target` (secant steps on the scale; reports the achieved value)."""
    c, f = 1.0, functional_norm(env, model, space, gen, theta, delta, iface, probe)
    for _ in range(iters):
        if f <= 0:
            break
        c = c * target / f; f = functional_norm(env, model, space, gen, theta, [c * d for d in delta], iface, probe)
    return [c * d for d in delta], {"scale": c, "achieved": f, "target": target}


# ---------------------------------------------------------------- interface sensitivity (substantive)
def proposal_sensitivity(env, model, space, iface_name, rel=0.05, n_con=16, K_self=2, updater_ckpt=None):
    """Change of the updater's self-proposal (direction, magnitude) for object G1 under matched-relative perturbations of
    (a) each original group (5% of its norm) and (b) the coord2 LoRA (B chosen so ||B A|| = 5% ||coord2.weight||, a
    matched FUNCTIONAL edit of coord2). Starting gradient cached and identical."""
    iface = S.IFACES[iface_name]; obj = gen_for(space, iface_name); th = S.get_editable(obj, iface)
    ss = S.SelfSpace(th, iface, S.iface_ref_norms(obj, iface)); cons = mixed(env, (f"{NS}_sens", iface_name), n_con)
    first = S.performance_gradient(env, model, space, obj, th, cons, iface=iface)
    U = gen_for(space, iface_name, updater_ckpt); d0, _ = S.propose_learned(env, model, space, U, obj, th, cons, K_self, ss, first=first); base = S.flat(d0)
    out = {}
    groups = [("log_alpha[1]", "log_alpha", [1]), ("log_sigma[1]", "log_sigma", [1]), ("coord_out.weight", "coord_out.weight", None), ("coord_out.bias", "coord_out.bias", None)]
    rng = np.random.default_rng(7)
    for gname, pname, idx in groups:
        Up = gen_for(space, iface_name, updater_ckpt); p = dict(Up.named_parameters())[pname]
        with torch.no_grad():
            z = torch.tensor(rng.standard_normal(p.numel()), dtype=p.dtype).reshape(p.shape)
            if idx is not None:
                m = torch.zeros(p.numel(), dtype=p.dtype); m[idx] = 1; z = z * m.reshape(p.shape)
            sub = p if idx is None else p.reshape(-1)[idx]
            p.add_(z * (rel * max(float(sub.norm()), 1e-3) / float(z.norm())))
        d1, _ = S.propose_learned(env, model, space, Up, obj, th, cons, K_self, ss, first=first)
        out[gname] = {"rel_change": float((S.flat(d1) - base).norm() / base.norm()), "cos_to_unperturbed": S._cos(S.flat(d1), base),
                      "norm_ratio": float(S.flat(d1).norm() / base.norm())}
    if GL.RANK[iface_name]:
        Up = gen_for(space, iface_name, updater_ckpt); c2 = Up.coord2
        with torch.no_grad():
            Bz = torch.tensor(rng.standard_normal(c2.lora_B.numel()), dtype=c2.lora_B.dtype).reshape(c2.lora_B.shape)
            scale = rel * float(c2.base.weight.norm()) / float((Bz @ c2.lora_A).norm()); c2.lora_B.copy_(Bz * scale)
        d1, _ = S.propose_learned(env, model, space, Up, obj, th, cons, K_self, ss, first=first)
        out["coord2 LoRA (||BA|| = 5% ||W2||)"] = {"rel_change": float((S.flat(d1) - base).norm() / base.norm()), "cos_to_unperturbed": S._cos(S.flat(d1), base),
                                                  "norm_ratio": float(S.flat(d1).norm() / base.norm())}
    return out


# ---------------------------------------------------------------- substantive stages (implemented for review; NOT run in this task)
EXP_LEDGER, EXP_CAP = OUT / "exp_ledger.json", 2000.0        # APPROVED 2026-12-30: I0 + I1, 3 seeds, 6 generations, ~2,000 CPU-s; I2 deferred
FINAL_N = 32                                                 # final-set size per set (the preregistered "smaller final sets" option)
RESERVE_S = 340.0                                            # final evaluation (~31 versions) + analysis
HELD9F = [f"H9F{i}" for i in range(4)]


def final_sets_9f(env, n):
    """Fresh 9F final sets with NEW held-out subspaces H9F0-3 (never used elsewhere)."""
    for f in HELD9F:
        if f not in env.families:
            env.families[f] = (L._orth(E9.rng9("fam9f", f, "U", env.cfg.d), env.cfg.d, E9.M_NEW), L._orth(E9.rng9("fam9f", f, "V", env.cfg.d), env.cfg.d, E9.M_NEW))
    S_ = {}
    for r in (1, 2, 3, 4):
        S_[f"S_in_r{r}"] = [env.task9(f"{NS}_final", "structured", E9.NEW_FAMILIES["construct"][int(E9.rng9("fin9f", "in", r, j).integers(6))], r, j) for j in range(n)]
        S_[f"S_heldnew_r{r}"] = [env.task9(f"{NS}_final", "structured", HELD9F[int(E9.rng9("fin9f", "held", r, j).integers(4))], r, j) for j in range(n)]
        S_[f"U_r{r}"] = [env.task9(f"{NS}_final", "unstructured", None, r, j) for j in range(n)]
    S_["orig_in"] = [env.task9(f"{NS}_final", "structured", "F_train", E9.ORIG_RANK_PARAM, j) for j in range(n)]
    S_["orig_out"] = [env.task9(f"{NS}_final", "structured", "F_test", E9.ORIG_RANK_PARAM, j) for j in range(n)]
    return S_


def report(env, model, space, gen, v, rep, rep_ret):
    m = v.metrics(env, model, space, gen, rep)
    return {"aulc": [x["aulc"] for x in m], "k1": [x["k1"] for x in m], "k8": [x["k8"] for x in m], "k16": [x["k16"] for x in m],
            "retention": v.retention(env, model, space, gen, rep_ret)}


def stage_headroom(iface_name, seed, steps=240, pilot_steps=100, lrs=(1e-3, 3e-3)):
    """External AdamW meta-training of interface parameters on FRESH mixed tasks (9C C-arm budget: 240 x 8); meta-lr by a
    100-step pilot scored on validation; final model evaluated later on the 9F final sets."""
    env, model, space = setup(); v = S.FrozenVerifier(); iface = S.IFACES[iface_name]
    val = mixed(env, (f"{NS}_head_val",), 32); pf = OUT / "headroom" / f"pilot_{iface_name}.json"; (OUT / "headroom").mkdir(parents=True, exist_ok=True)
    if pf.exists():                                                         # the pilot does not depend on the seed: run once per interface
        scores = {float(k): x for k, x in json.loads(pf.read_text()).items()}
    else:
        scores = {}
        for lr in lrs:
            g = gen_for(space, iface_name)
            external_meta_train(env, model, space, g, iface, lambda s_, j: T9D.mixed_task(env, (f"{NS}_head_pilot", iface_name, lr), s_ * 8 + j), pilot_steps, lr)
            scores[lr] = float(np.mean([m["aulc"] for m in v.metrics(env, model, space, g, val)]))
        pf.write_text(json.dumps({str(k): x for k, x in scores.items()}))
    lr = min(scores, key=lambda x: (scores[x], x))
    g = gen_for(space, iface_name)
    external_meta_train(env, model, space, g, iface, lambda s_, j: T9D.mixed_task(env, (f"{NS}_head_train", iface_name, seed), s_ * 8 + j), steps, lr)
    (OUT / "headroom").mkdir(parents=True, exist_ok=True)
    torch.save({"theta": S.flat(S.get_editable(g, iface)), "iface": iface_name, "lr": lr, "pilot": scores}, OUT / "headroom" / f"{iface_name}_s{seed}.pt")


def stage_run(iface_name, seed, n_gens=6, arms=("C", "D", "B", "G")):
    """Recursive experiment for one interface and seed: C and D in lockstep with exact sharing until the first acceptance
    (as 9D), then B (AdamW) and G (calibrated GD); per-generation reporting on fresh 9F reporting tasks."""
    env, model, space = setup(); v = S.FrozenVerifier()
    cfgd = json.loads((OUT / "frozen_config.json").read_text())["config"]
    cal = json.loads((OUT / f"calibrate_gd_{iface_name}.json").read_text())
    cfg = S.GenConfig(**{**{k: (tuple(x) if isinstance(x, list) else x) for k, x in cfgd.items()}, "iface": iface_name, "gd_lrs": tuple(cal["arm_G_lrs"])})
    rep, rep_ret = mixed(env, (f"{NS}_report", iface_name, seed), cfg.n_report), orig(env, (f"{NS}_report_ret", iface_name, seed), cfg.n_report_ret)
    est = len(arms) * n_gens * 8.5
    if EXP_CAP - exp_used_live() - RESERVE_S < est:
        (OUT / f"run_{iface_name}_s{seed}.json").write_text(json.dumps({"skipped": True, "reason": "budget", "est_s": est, "used": exp_used_live()})); return
    R = {"iface": iface_name, "seed": seed, "arms": {}}; cache = {}

    def rep_of(a):                                                          # reporting only when the head changes
        key = (a.name, a.store.head)
        if key not in cache:
            S.set_editable(a.obj, a.store.theta(a.store.head), a.iface); cache[key] = report(env, model, space, a.obj, v, rep, rep_ret)
        return cache[key]
    C, D = Arm("C", iface_name, space, seed), Arm("D", iface_name, space, seed)
    hist = {"C": [], "D": []}
    for gen in range(n_gens):
        shared = C.store.head == "G1" and D.store.head == "G1"
        oc = generation(C, gen, env, model, space, v, cfg, seed)
        if shared:
            od = json.loads(json.dumps(oc, default=float)); od["arm"] = "D"; od["shared_with_C"] = True
            if "candidate_vid" in oc:
                vid = D.store.propose(C.store.theta(oc["candidate_vid"]), gen, {"arm": "D", "shared_with_C": True})
                D.store.commit(vid, dict(C.store.versions[vid]["decision"])) if oc["decision"].startswith("accepted") else D.store.reject(vid, "shared with C")
            D.store.save(); S.set_editable(D.obj, D.store.theta(D.store.head), D.iface)
        else:
            od = generation(D, gen, env, model, space, v, cfg, seed); od["shared_with_C"] = False
        for a, o in ((C, oc), (D, od)):
            hist[a.name].append({"gen": gen, "out": o, "head": a.store.head, "report": rep_of(a)})
    for a in (C, D):
        R["arms"][a.name] = {"history": hist[a.name], "head": a.store.head, "head_theta": S.flat(a.store.theta(a.store.head)).tolist(),
                             "initial_report": rep_of(Arm(a.name, iface_name, space, seed, root=OUT / "tmp_init"))}
    for name in [x for x in arms if x in ("B", "G")]:
        a = Arm(name, iface_name, space, seed); h = []
        for gen in range(n_gens):
            o = generation(a, gen, env, model, space, v, cfg, seed)
            h.append({"gen": gen, "out": o, "head": a.store.head, "report": rep_of(a)})
        R["arms"][name] = {"history": h, "head": a.store.head, "head_theta": S.flat(a.store.theta(a.store.head)).tolist()}
    (OUT / f"run_{iface_name}_s{seed}.json").write_text(json.dumps(R, indent=1, default=float))


_LIVE = {"c0": None, "base": 0.0}


def exp_used_live():
    return _LIVE["base"] + (time.process_time() - _LIVE["c0"] if _LIVE["c0"] is not None else 0.0)


def stage_calibrate_gd_cli(iface_name):
    env, model, space = setup(); r = calibrate_gd(env, model, space, iface_name, S.FrozenVerifier())
    (OUT / f"calibrate_gd_{iface_name}.json").write_text(json.dumps(r, indent=1, default=float)); print(iface_name, r["selected_lr"], {k: (round(x["mean_gain"], 5), x["no_reversal"]) for k, x in r["per_lr"].items()})


def load_headroom(space, iface_name, seed):
    d = torch.load(OUT / "headroom" / f"{iface_name}_s{seed}.pt", weights_only=False); g = gen_for(space, iface_name)
    S.set_editable(g, S.unflat(d["theta"], S.IFACES[iface_name]), S.IFACES[iface_name]); return g


def stage_sensitivity():
    """S3: (a) perturbation sensitivity of self-proposals; (b) updater x object matrix per interface at matched FUNCTIONAL
    edit norm (immediate gains) and subsequent proposal ability (9E C measure). Identical cached starting gradients."""
    env, model, space = setup(); v = S.FrozenVerifier(); res = {"a": {}, "b": {}}
    for I in ("I0", "I1"):
        res["a"][I] = {"G1": proposal_sensitivity(env, model, space, I)}
        hv = load_headroom(space, I, 0)
        res["a"][I]["external_s0"] = _sens_for_gen(env, model, space, I, hv)
    target_fn = 0.01                                                        # matched functional norm: 1% relative change of induced solver edits
    for I in ("I0", "I1"):
        iface = S.IFACES[I]; updaters = {"G1": gen_for(space, I), **{f"ext_{I}_s{s}": load_headroom(space, I, s) for s in (0, 1, 2)}}
        objects = {"G1": gen_for(space, I), f"ext_{I}_s0": load_headroom(space, I, 0)}
        probe = mixed(env, (f"{NS}_fnprobe", I), 4); M = {}
        for oname, obj in objects.items():
            th = S.get_editable(obj, iface); ss = S.SelfSpace(th, iface, S.iface_ref_norms(obj, iface))
            cons = mixed(env, (f"{NS}_mx_con", I, oname), 16); ev = mixed(env, (f"{NS}_mx_ev", I, oname), 32); rt = orig(env, (f"{NS}_mx_rt", I, oname), 12)
            first = S.performance_gradient(env, model, space, obj, th, cons, iface=iface)
            base = {"m": v.metrics(env, model, space, obj, ev), "r": v.retention(env, model, space, obj, rt)}
            M[oname] = {}
            for uname, U in updaters.items():
                d, lg = S.propose_learned(env, model, space, U, obj, th, cons, 2, ss, first=first)
                dm, info = match_functional(env, model, space, obj, th, d, iface, probe, target_fn)
                S.set_editable(obj, [a + x for a, x in zip(th, dm)], iface)
                m = v.metrics(env, model, space, obj, ev); r = v.retention(env, model, space, obj, rt); S.set_editable(obj, th, iface)
                M[oname][uname] = {"raw_norm": float(S.flat(d).norm()), "cos_first_neg_grad": lg["cos_with_first_neg_grad"], "proposal_vec": lg["proposal_vec"],
                                   "functional_match": info, **{k: float(np.mean([a[k] - b[k] for a, b in zip(base["m"], m)])) for k in ("aulc", "k8", "k16")},
                                   "ret": float(np.mean(np.array(base["r"]) - np.array(r)))}
        res["b"][I] = M
        (OUT / "sensitivity.json").write_text(json.dumps(res, indent=1, default=float)); print("matrix", I, flush=True)
    (OUT / "sensitivity.json").write_text(json.dumps(res, indent=1, default=float))


def _sens_for_gen(env, model, space, I, U):
    """proposal_sensitivity with an arbitrary updater module (the externally trained interface version)."""
    out = {}
    iface = S.IFACES[I]; obj = gen_for(space, I); th = S.get_editable(obj, iface); ss = S.SelfSpace(th, iface, S.iface_ref_norms(obj, iface))
    cons = mixed(env, (f"{NS}_sens", I), 16); first = S.performance_gradient(env, model, space, obj, th, cons, iface=iface)
    d0, _ = S.propose_learned(env, model, space, U, obj, th, cons, 2, ss, first=first); base = S.flat(d0); rng = np.random.default_rng(7)
    for pname in [e[0] for e in iface]:
        Up = gen_for(space, I); Up.load_state_dict(U.state_dict()); p = dict(Up.named_parameters())[pname]
        with torch.no_grad():
            z = torch.tensor(rng.standard_normal(p.numel()), dtype=p.dtype).reshape(p.shape)
            ref = float(Up.coord2.base.weight.norm()) if pname == "coord2.lora_B" else max(float(p.norm()), 1e-3)
            if pname == "coord2.lora_B":
                p.copy_(p + z * (0.05 * ref / float((z @ Up.coord2.lora_A).norm())))
            else:
                p.add_(z * (0.05 * ref / float(z.norm())))
        d1, _ = S.propose_learned(env, model, space, Up, obj, th, cons, 2, ss, first=first)
        out[pname] = {"rel_change": float((S.flat(d1) - base).norm() / base.norm()), "cos_to_unperturbed": S._cos(S.flat(d1), base)}
    return out


def stage_recur9f():
    """S3 (subsequent proposal ability, the 9E C measure; run after the final evaluation if budget remains): for each updater U
    (G1, external interface versions, final C and D heads): U' = U + 0.03 x (U's self-proposal for itself, interface I); then U and
    U' propose for G1 on independent fresh tasks; gains at matched functional norm on 32 fresh tasks; C = gain(U') - gain(U).
    Also records cos(U's proposal, G1's proposal) on identical inputs: the measurable effect of U's modifications on proposals."""
    env, model, space = setup(); v = S.FrozenVerifier(); res = json.loads((OUT / "recur9f.json").read_text()) if (OUT / "recur9f.json").exists() else {}
    for I in ("I0", "I1"):
        iface = S.IFACES[I]; g1 = gen_for(space, I); th = S.get_editable(g1, iface); ss = S.SelfSpace(th, iface, S.iface_ref_norms(g1, iface))
        cons_self = mixed(env, (f"{NS}_rc_self", I), 16); cons_ref = mixed(env, (f"{NS}_rc_con", I), 16); ev = mixed(env, (f"{NS}_rc_ev", I), 32)
        probe = mixed(env, (f"{NS}_rc_probe", I), 4); first = S.performance_gradient(env, model, space, g1, th, cons_ref, iface=iface)
        S.set_editable(g1, th, iface); base = v.metrics(env, model, space, g1, ev)
        d_g1, _ = S.propose_learned(env, model, space, gen_for(space, I), g1, th, cons_ref, 2, ss, first=first)
        ups = {"G1": gen_for(space, I)}
        for s_ in (0, 1, 2):
            if (OUT / "headroom" / f"{I}_s{s_}.pt").exists():
                ups[f"ext_{I}_s{s_}"] = load_headroom(space, I, s_)
            rf = OUT / f"run_{I}_s{s_}.json"
            if rf.exists() and "arms" in json.loads(rf.read_text()):
                for arm in ("C", "D"):
                    u = gen_for(space, I); S.set_editable(u, S.unflat(torch.tensor(json.loads(rf.read_text())["arms"][arm]["head_theta"], dtype=torch.float64), iface), iface)
                    ups[f"{arm}_{I}_s{s_}"] = u
        def ref_gain(U):
            d, lg = S.propose_learned(env, model, space, U, g1, th, cons_ref, 2, ss, first=first)
            dm, info = match_functional(env, model, space, g1, th, d, iface, probe, 0.01)
            S.set_editable(g1, [a + x for a, x in zip(th, dm)], iface); m = v.metrics(env, model, space, g1, ev); S.set_editable(g1, th, iface)
            return float(np.mean([a["aulc"] - b["aulc"] for a, b in zip(base, m)])), d
        for uname, U in ups.items():
            key = f"{I}|{uname}"
            if key in res:
                continue
            if EXP_CAP - exp_used_live() < 15:
                res["_stopped_for_budget"] = True; break
            obj = gen_for(space, I); obj.load_state_dict(U.state_dict()); thu = S.get_editable(U, iface)
            d_self, _ = S.propose_learned(env, model, space, U, obj, thu, cons_self, 2, ss)
            Up = gen_for(space, I); Up.load_state_dict(U.state_dict()); S.set_editable(Up, [a + 0.03 * x for a, x in zip(thu, d_self)], iface)
            gU, dU = ref_gain(U); gUp, _ = ref_gain(Up)
            res[key] = {"gain_U": gU, "gain_Uprime": gUp, "C": gUp - gU, "cos_proposal_vs_G1": S._cos(S.flat(dU), S.flat(d_g1)),
                        "rel_diff_proposal_vs_G1": float((S.flat(dU) - S.flat(d_g1)).norm() / S.flat(d_g1).norm())}
            (OUT / "recur9f.json").write_text(json.dumps(res, indent=1, default=float))
    (OUT / "recur9f.json").write_text(json.dumps(res, indent=1, default=float)); print("recur9f done", len(res))


def stage_final():
    env, model, space = setup(); v = S.FrozenVerifier(); sets = final_sets_9f(env, FINAL_N); res = {}
    def ev(g):
        return {k: v.metrics(env, model, space, g, ts) for k, ts in sets.items()}
    res["A"] = ev(T9.load_g1(space))
    for I in ("I0", "I1"):
        for s_ in (0, 1, 2):
            if (OUT / "headroom" / f"{I}_s{s_}.pt").exists():
                res[f"ext_{I}_s{s_}"] = ev(load_headroom(space, I, s_))
            rf = OUT / f"run_{I}_s{s_}.json"
            if rf.exists():
                R = json.loads(rf.read_text())
                for arm, a in R.get("arms", {}).items():
                    g = gen_for(space, I); S.set_editable(g, S.unflat(torch.tensor(a["head_theta"], dtype=torch.float64), S.IFACES[I]), S.IFACES[I])
                    res[f"{arm}_{I}_s{s_}"] = ev(g)
            (OUT / "final_eval.json").write_text(json.dumps(res, indent=1, default=float))
    (OUT / "final_eval.json").write_text(json.dumps(res, indent=1, default=float)); print("final done", len(res))


# ---------------------------------------------------------------- stages run in THIS task
def stage_tests():
    import pytest
    rc = pytest.main(["-q", str(ROOT / "tests" / "test_task9f.py"), "-p", "no:cacheprovider"])
    (OUT / "tests.txt").write_text(f"pytest return code {rc}\n")
    if rc != 0:
        raise SystemExit(rc)


def stage_profile():
    env, model, space = setup(); v = S.FrozenVerifier(); res = {}
    for name in ("I0", "I1", "I2"):
        iface = S.IFACES[name]; g = gen_for(space, name); th = S.get_editable(g, iface); ts = mixed(env, (f"{NS}_profile",), 16)
        ss = S.SelfSpace(th, iface, S.iface_ref_norms(g, iface))
        S.performance_gradient(env, model, space, g, th, ts[:2], iface=iface)
        c0 = time.process_time(); first = S.performance_gradient(env, model, space, g, th, ts, iface=iface); r = {"perf_grad_16_s": time.process_time() - c0}
        U = gen_for(space, name)
        c0 = time.process_time(); S.propose_learned(env, model, space, U, g, th, ts, 2, ss); r["proposal_K2_s"] = time.process_time() - c0
        ev = mixed(env, (f"{NS}_profile_ev",), 8)
        c0 = time.process_time(); v.metrics(env, model, space, g, ev); r["eval_curve_per_task_s"] = (time.process_time() - c0) / 8
        gm = gen_for(space, name); fn = lambda s, j: T9D.mixed_task(env, (f"{NS}_profile_meta",), s * 8 + j)
        c0 = time.process_time(); external_meta_train(env, model, space, gm, iface, fn, 3, 1e-3); r["external_meta_step_s"] = (time.process_time() - c0) / 3
        r["n_params"] = int(S.flat(th).numel())
        res[name] = r
    (OUT / "profile.json").write_text(json.dumps(res, indent=1)); print(json.dumps(res, indent=1))


def stage_smoke():
    """Tiny end-to-end calls of every substantive component (results are NOT findings)."""
    env, model, space = setup(); v = S.FrozenVerifier(); res = {}
    for name in ("I0", "I1", "I2"):
        cfg = S.GenConfig(n_batches=1, n_construct=3, n_select=4, n_accept=6, n_retain=3, iface=name, gd_lrs=(1e-3,))
        r = {}
        for arm_name in ("B", "C", "D", "G"):
            arm = Arm(arm_name, name, space, 0, root=OUT / "smoke_versions" / f"{name}_{arm_name}")
            out = generation(arm, 0, env, model, space, v, cfg, 0)
            r[arm_name] = {"selected": out["selected"], "decision": out.get("decision"), "n_candidates": out["n_candidates"], "grad_task_evals": out["grad_task_evals"]}
        res[name] = r
    res["calibrate_gd_tiny"] = calibrate_gd(env, model, space, "I1", v, lrs=(1e-3, 1e-2), n_batches=1, n_con=3, n_ho=3)
    res["sensitivity_tiny_I1"] = proposal_sensitivity(env, model, space, "I1", n_con=3)
    (OUT / "smoke.json").write_text(json.dumps(res, indent=1, default=float)); print(json.dumps({k: v_ for k, v_ in res.items() if k.startswith("I")}, indent=1))


if __name__ == "__main__":
    torch.set_num_threads(1)
    OUT.mkdir(parents=True, exist_ok=True)
    st = sys.argv[1]
    if st in ("tests", "profile", "smoke"):
        with CPUBudget(LEDGER, CAP, f"task9f:{st}"):
            {"tests": stage_tests, "profile": stage_profile, "smoke": stage_smoke}[st]()
        sys.exit(0)
    with CPUBudget(EXP_LEDGER, EXP_CAP, "task9f-exp:" + ":".join(sys.argv[1:])):
        _LIVE["base"] = sum(r["cpu_s"] for r in json.loads(EXP_LEDGER.read_text())["runs"]); _LIVE["c0"] = time.process_time()
        if st == "analyze":
            from scripts import task9f_analyze as AN
            AN.main()
        else:
            {"calibrate_gd": lambda: stage_calibrate_gd_cli(sys.argv[2]), "headroom": lambda: stage_headroom(sys.argv[2], int(sys.argv[3])),
             "sensitivity": stage_sensitivity, "run": lambda: stage_run(sys.argv[2], int(sys.argv[3])), "final": stage_final,
             "recur9f": stage_recur9f}[st]()
