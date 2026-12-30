"""Task 7-PoC: can the learned generator reduce reasoning computation through weight modifications? (TASK7POC_PLAN.md,
TASK7POC_PREREG addendum in the same file). Base S0 (frozen); S1 = efficiency reference only.

    cache            CPU   five-family meta-training stream (R, SH, RM, DN + B = 5D-R base distribution, 20%)
    tune             GPU   conventional task-local baselines on S0 (val_in, K = 4; K = 8 diagnostic)
    overfit          GPU   Gate O on S0 (attainability checked first)
    pilot            GPU   G1 meta-lr pilot (first 150 steps of the 1,000-step schedule)
    -- Phase 2 (only if Gate O and pilot health pass) --
    train_g1         GPU   G1 to 1,000 meta-steps (continues the selected pilot run: identical schedule and stream)
    train_constant   GPU   C1: one rank-4 edit, the same episodes / query / retention experience and optimiser steps as G1
    train_metasgd    GPU   metasgd, 1,000 steps at G1's selected meta-lr (reported only; skipped if the budget would not
                           leave enough for select + final)
    select           GPU   validation: every method's deployment depth, best conventional method, correctness stop;
                           writes the frozen runs7poc/selection.json
    final            GPU   unseals the sealed targets ONCE (logged), evaluates every frozen method, controls, latency
    run              -     executes everything in order, stopping at the first failed gate / stop condition
    smoke            CPU   every stage at toy size into runs7poc/smoke/ (results are not findings)
"""
import hashlib
import json
import shutil
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from scripts import task7b as T  # noqa: E402
from srsi_env import flood_families as FF  # noqa: E402
from srsi_env.flood_store import FloodData, _dump, _load, _sha  # noqa: E402
from srsi_meta import flood_adapt as FA  # noqa: E402
from srsi_meta.adapt import Held  # noqa: E402
from srsi_meta.edits import EditSpace  # noqa: E402
from srsi_meta.meta_train import meta_train, train_external  # noqa: E402
from srsi_meta.rules import Adam  # noqa: E402
from srsi_meta.stats import paired_difference  # noqa: E402
from srsi_meta.transfer import health_6ct, select_meta_lr  # noqa: E402
from srsi_model.budget import CPUBudget, GPUBudget  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "runs7poc"
DATA_ROOT = ROOT / "runs7b" / "data"
S0_CKPT, S1_CKPT = T.S0_CKPT, ROOT / "runs7b" / "ckpt" / "S1.pt"
GPU_CAP, PHASE1_CAP, CPU_CAP = 4800, 1500, 300
FAM5 = ("R", "SH", "RM", "DN", "B")
P = {"meta_steps": 1000, "pilot_steps": 150, "pilot_lrs": [1e-3, 3e-3, 1e-2], "overfit_steps": 200, "overfit_lr": 1e-2, "meta_batch": 4,
     "offset": 300_000, "c1_lr": 1e-3, "c1_warm": 50, "c1_floor": 0.05, "ret_val_episodes": 32, "pilot_val_per_family": 16,
     "cross_per_family": 10, "monitor_every": 25, "acc_stop": 0.02, "pc_acc_tol": 0.01, "pc1_min_depth_gain": 2, "pc1_min_W": 1.0,
     "pc2_tol": 0.02, "pc3_tol": 0.02, "n_S": 16, "n_Q": 32, "n_R": 16}
EST = {"tune": 200, "overfit": 330, "pilot": 680, "train_g1": 1200, "train_constant": 330, "train_metasgd": 950, "select": 360, "final": 900}
PHASE1 = ("tune", "overfit", "pilot")
SMOKE = False


def dev():
    return torch.device("cpu") if SMOKE or not torch.backends.mps.is_available() else torch.device("mps")


def data():
    return FloodData(DATA_ROOT)


def excl():
    return frozenset(json.loads((DATA_ROOT / "train_exclusion_hashes.json").read_text()))


def ck(name):
    (OUT / "ckpt").mkdir(parents=True, exist_ok=True)
    return OUT / "ckpt" / name


def wjson(name, obj):
    (OUT / name).write_text(json.dumps(obj, indent=1))


def rjson(name):
    return json.loads((OUT / name).read_text())


def save_rows(name, rows):
    (OUT / "eval_arrays").mkdir(parents=True, exist_ok=True)
    np.savez_compressed(OUT / "eval_arrays" / f"{name}.npz", E=np.stack([r[0] for r in rows]), S=np.stack([r[1] for r in rows]))


def alpha0():
    """alpha0 = pooled val_in exact of S0 at loop 8 - 0.01, from the frozen Task 7B arrays (S0 only)."""
    if SMOKE:
        return float(np.concatenate([r[0] for r in T.eval_episodes(T.load_model(S0_CKPT, dev()), T.val(data(), "val_in")[0], dev())])[:, 7].mean() - 0.01)
    z = np.load(ROOT / "runs7b" / "eval_arrays" / "S0_val_in.npz")
    return float(z["E"][:, :, 7].mean() - 0.01)


# ---------------------------------------------------------------- five-family stream (family B = 20%)
def stream_uncached(step, j, ex):
    idx = (step - 1) * P["meta_batch"] + j
    f = FAM5[idx % len(FAM5)]; k = P["offset"] + idx // len(FAM5)
    ep = FF.base_episode(("poc", k), P["n_S"], P["n_Q"], ex) if f == "B" else FF.train_episode(f, k, P["n_S"], P["n_Q"], ex)
    r = FF.rng("poc_ret", step, j)
    return {"support": ep.support, "query": ep.query, "ret": [FF.base_instance(r, i % 5, exclude=ex)[:2] for i in range(P["n_R"])], "family": f}


_C = {}


def stream(ex):
    def fn(step, j):
        if "gen" not in _C:
            p = OUT / "cache" / "generator.pkl.gz"
            _C["gen"] = _load(p) if p.exists() else None
        c = _C["gen"]
        e = c[step - 1][j] if (c is not None and step - 1 < len(c)) else stream_uncached(step, j, ex)
        return {k: v for k, v in e.items() if k != "family"}           # the family label is research-only: never passed on
    return fn


def stage_cache():
    (OUT / "cache").mkdir(parents=True, exist_ok=True); ex = excl(); t = time.time()
    gen = [[stream_uncached(s, j, ex) for j in range(P["meta_batch"])] for s in range(1, P["meta_steps"] + 1)]
    _dump(gen, OUT / "cache" / "generator.pkl.gz")
    fams = [e["family"] for st in gen for e in st]
    three = [min(g.shape) == 3 for st in gen for e in st if e["family"] == "B" for g, _ in e["support"] + e["query"]]
    info = {"meta_steps": len(gen), "episodes": len(fams), "family_share": {f: fams.count(f) / len(fams) for f in FAM5},
            "three_sided_share_in_B": float(np.mean(three)) if three else None, "s": round(time.time() - t, 1),
            "sha256": _sha(OUT / "cache" / "generator.pkl.gz")}
    wjson("cache/cache_manifest.json", info); _C.clear(); print(json.dumps(info))


# ---------------------------------------------------------------- methods
def edit_space(m):
    return EditSpace(m)


def gen_load(space, path, lr0, variant="G1"):
    g = T.gen_new(space, lr0, variant); g.load_state_dict(torch.load(path, weights_only=False)["gen"]); return g


def stage_tune():
    d = dev(); D = data(); eps, fams = T.val(D, "val_in", per_family=T.TUNE["val_per_family"])
    m = T.load_model(S0_CKPT, d); sp = edit_space(m); a0 = alpha0()
    score = lambda cls, lr, K: float(np.mean(T.summarise(T.eval_episodes(m, eps, d, sp, T.adapt_edit(m, sp, lambda: cls(lr), K, d)))["W_per_episode"]))
    res = {"base": "S0", "alpha0": a0, "selection": f"mean val_in W ({T.TUNE['val_per_family']} episodes per family), K = 4; ties -> smaller lr", "by_method": {}}
    for name, cls in FA.CONV.items():
        sc = {lr: score(cls, lr, 4) for lr in T.TUNE["grids"][name]}; added = []
        for _ in range(T.TUNE["max_extensions"]):
            best = min(sc, key=lambda lr: (sc[lr], lr))
            if best not in (min(sc), max(sc)):
                break
            new = best / 10 ** 0.5 if best == min(sc) else best * 10 ** 0.5
            sc[new] = score(cls, new, 4); added.append(new)
        best = min(sc, key=lambda lr: (sc[lr], lr))
        k8 = T.summarise(T.eval_episodes(m, eps, d, sp, T.adapt_edit(m, sp, lambda: cls(best), 8, d)), None, a0)["pooled"]
        res["by_method"][name] = {"scores_K4": {str(k): v for k, v in sc.items()}, "extension_points": added, "selected": best,
                                  "still_at_edge": best in (min(sc), max(sc)), "K8_diagnostic": k8}
        print(name, best, round(sc[best], 3), flush=True)
    res["lr0_for_generator"] = res["by_method"]["LoRA_Adam"]["selected"]
    wjson("tune.json", res)


def attainable(W_base, threshold):
    """A W-reduction threshold is attainable only if the base's remaining W is at least the threshold (W >= 0)."""
    return bool(W_base >= threshold)


def stage_overfit():
    d = dev(); m = T.load_model(S0_CKPT, d); sp = edit_space(m); ex = excl()
    lr0 = rjson("tune.json")["lr0_for_generator"]
    fixed = T.overfit_episodes(ex)
    q_eps = [(e["support"], e["query"]) for e in fixed]; f_eps = [(e["support"], e["fresh"]) for e in fixed]
    base = {"query": T.summarise(T.eval_episodes(m, q_eps, d)), "fresh": T.summarise(T.eval_episodes(m, f_eps, d))}
    W0 = base["query"]["pooled"]["W"]
    res = {"base": "S0", "lr0": lr0, "S0": {k: v["pooled"] for k, v in base.items()}, "S0_remaining_W": W0,
           "criterion_loops": T.GATE["overfit_min_loops"], "attainable": attainable(W0, T.GATE["overfit_min_loops"])}
    if not res["attainable"]:
        res["passes"] = False; res["verdict"] = "UNATTAINABLE: stage not run"; wjson("overfit.json", res); return
    g = T.gen_new(sp, lr0); c = ck("overfit.pt")
    log = meta_train(g, lambda s, j: fixed[j], T.run_fn(m, sp, d, T.ret_base(m, d)), P["overfit_steps"], P["overfit_lr"], len(fixed),
                     ckpt=c, ckpt_every=50, resume=c if c.exists() else None, monitor_fn=T.gen_monitor(m, sp, d, q_eps[0]), monitor_every=P["monitor_every"])
    ae = T.adapt_edit(m, sp, lambda: g, 4, d)
    q, fr = T.summarise(T.eval_episodes(m, q_eps, d, sp, ae)), T.summarise(T.eval_episodes(m, f_eps, d, sp, ae))
    h = health_6ct(log, "G1")
    dW = W0 - q["pooled"]["W"]; dacc = q["pooled"]["acc_by_loop"]["8"] - base["query"]["pooled"]["acc_by_loop"]["8"]
    res.update({"query": q["pooled"], "fresh": fr["pooled"], "W_reduction_query": dW, "acc8_change_query": dacc, "health": h, "log": log,
                "passes": bool(dW >= T.GATE["overfit_min_loops"] and dacc >= -T.GATE["overfit_acc_tol"] and h["healthy"])})
    wjson("overfit.json", res); print("overfit", round(dW, 3), round(dacc, 3), h["healthy"], flush=True)


def stage_pilot():
    d = dev(); m = T.load_model(S0_CKPT, d); sp = edit_space(m); ex = excl(); D = data()
    lr0 = rjson("tune.json")["lr0_for_generator"]; a0 = alpha0()
    veps, vf = T.val(D, "val_in", per_family=P["pilot_val_per_family"])
    res = {"base": "S0", "lr0": lr0, "candidates": {}}
    for mlr in P["pilot_lrs"]:
        g = T.gen_new(sp, lr0); c = ck(f"pilot_{mlr}.pt")
        log = meta_train(g, stream(ex), T.run_fn(m, sp, d, T.ret_base(m, d)), P["meta_steps"], mlr, P["meta_batch"], total_steps=P["meta_steps"],
                         stop_at=P["pilot_steps"], ckpt=c, ckpt_every=50, resume=c if c.exists() else None,
                         monitor_fn=T.gen_monitor(m, sp, d, veps[0]), monitor_every=P["monitor_every"])
        s = T.summarise(T.eval_episodes(m, veps, d, sp, T.adapt_edit(m, sp, lambda: g, 4, d)), vf, a0)
        res["candidates"][str(mlr)] = {"val_W": s["pooled"]["W"], "val_acc8": s["pooled"]["acc_by_loop"]["8"], "val": s, **health_6ct(log, "G1"), "log": log}
        wjson("pilot.json", res); print("pilot", mlr, round(s["pooled"]["W"], 3), res["candidates"][str(mlr)]["healthy"], flush=True)
    lr, why = select_meta_lr({float(k): {"val_residual": v["val_W"], "healthy": v["healthy"]} for k, v in res["candidates"].items()})
    res["selection"] = {"meta_lr": lr, "reason": why}; res["passes"] = why == "healthy"
    wjson("pilot.json", res)


# ---------------------------------------------------------------- Phase 2
def stage_train_g1():
    d = dev(); m = T.load_model(S0_CKPT, d); sp = edit_space(m); ex = excl(); D = data()
    pil = rjson("pilot.json"); mlr = pil["selection"]["meta_lr"]; lr0 = pil["lr0"]
    c = ck("main_G1.pt")
    if not c.exists():
        shutil.copy(ck(f"pilot_{mlr}.pt"), c)                            # the pilot IS the first 150 steps of this run
    veps, _ = T.val(D, "val_in", per_family=P["pilot_val_per_family"])
    g = T.gen_new(sp, lr0)
    log = meta_train(g, stream(ex), T.run_fn(m, sp, d, T.ret_base(m, d)), P["meta_steps"], mlr, P["meta_batch"], total_steps=P["meta_steps"],
                     ckpt=c, ckpt_every=50, resume=c, monitor_fn=T.gen_monitor(m, sp, d, veps[0]), monitor_every=P["monitor_every"])
    h = health_6ct(log, "G1"); wjson("train_G1.json", {"meta_lr": mlr, "lr0": lr0, "log": log, "health": h})
    print("G1", log["meta_steps"], h["healthy"], flush=True)


def c1_loss(m, sp, st, d):
    """C1: one rank-4 edit (tau-projected) trained on the SAME episodes with the SAME query and retention experience as G1:
    per episode the generator's outer objective (reasoning + compute surrogate + retention hinge + magnitude) with the
    constant edit in place of the adapted edit, plus the multi-depth loss on the episode's support (G1 also uses the
    support labels, through its inner updates)."""
    rb = T.ret_base(m, d)

    def fn(eps):
        tot, parts = 0.0, {}
        for e in eps:
            p = sp.project(st, T.GEN["tau"])
            obj, pr = FA.flood_objective(m, sp, p, None, Held(e["query"]), Held(e["ret"]), rb(e["ret"]), d)
            sup = FA.multi_depth(FA.edit_losses(m, sp, p, e["support"], d))
            tot = tot + (obj + sup) / len(eps)
            for k, v in {**pr, "support": float(sup.detach())}.items():
                parts[k] = parts.get(k, 0.0) + v / len(eps)
        return tot, parts
    return fn


def stage_train_constant():
    d = dev(); m = T.load_model(S0_CKPT, d); sp = edit_space(m); ex = excl(); fn = stream(ex)
    st = {"A": [a.clone() for a in sp.A0], "B": [torch.zeros_like(b) for b in sp.zeros()["B"]]}
    c = ck("C1.train.pt")
    log = train_external(st["A"] + st["B"], c1_loss(m, sp, st, d), lambda s: [fn(s, j) for j in range(P["meta_batch"])], P["meta_steps"], P["c1_lr"],
                         warm=P["c1_warm"], floor=P["c1_floor"], ckpt=c, ckpt_every=50, resume=c if c.exists() else None, log_every=10)
    final = sp.project({k: [x.detach().cpu() for x in v] for k, v in st.items()}, T.GEN["tau"])
    torch.save({"edit": final, "steps": log["steps"]}, ck("C1.pt"))
    wjson("train_C1.json", {"log": log, "nonfinite": "nonfinite_at_step" in log}); print("C1", log["steps"], flush=True)


def stage_train_metasgd():
    d = dev(); m = T.load_model(S0_CKPT, d); sp = edit_space(m); ex = excl(); D = data()
    pil = rjson("pilot.json"); mlr = pil["selection"]["meta_lr"]; lr0 = pil["lr0"]
    veps, _ = T.val(D, "val_in", per_family=P["pilot_val_per_family"])
    g = T.gen_new(sp, lr0, "metasgd"); c = ck("main_metasgd.pt")
    log = meta_train(g, stream(ex), T.run_fn(m, sp, d, T.ret_base(m, d)), P["meta_steps"], mlr, P["meta_batch"], total_steps=P["meta_steps"],
                     ckpt=c, ckpt_every=50, resume=c if c.exists() else None, monitor_fn=T.gen_monitor(m, sp, d, veps[0]), monitor_every=P["monitor_every"])
    wjson("train_metasgd.json", {"meta_lr": mlr, "log": log, "health": health_6ct(log, "metasgd")})


def build_methods(d):
    """{name: (model, space, edit_fn or None)} for every evaluated method (frozen hyper-parameters)."""
    tune = rjson("tune.json"); lr0 = tune["lr0_for_generator"]
    m0 = T.load_model(S0_CKPT, d); sp0 = edit_space(m0)
    M = {"S0": (m0, sp0, None), "S1": (T.load_model(S1_CKPT, d), None, None)}
    for name, cls in FA.CONV.items():
        lr = tune["by_method"][name]["selected"]
        M[name] = (m0, sp0, T.adapt_edit(m0, sp0, lambda cls=cls, lr=lr: cls(lr), 4, d))
    g1 = gen_load(sp0, ck("main_G1.pt"), lr0)
    M["G1"] = (m0, sp0, T.adapt_edit(m0, sp0, lambda: g1, 4, d))
    if ck("main_metasgd.pt").exists() and (OUT / "train_metasgd.json").exists():
        ms = gen_load(sp0, ck("main_metasgd.pt"), lr0, "metasgd")
        M["metasgd"] = (m0, sp0, T.adapt_edit(m0, sp0, lambda: ms, 4, d))
    c1 = {k: [x.to(d) for x in v] for k, v in torch.load(ck("C1.pt"), weights_only=False)["edit"].items()}
    M["C1"] = (m0, sp0, lambda s: c1)
    mc = T.load_model(S0_CKPT, d)
    with torch.no_grad():
        for (_, mod), dW in zip(EditSpace(mc).mods, sp0.dense(c1)):
            mod.base.weight.add_(dW)                                        # C2 base: S0 with C1 merged permanently
    spc = edit_space(mc); lra = tune["by_method"]["LoRA_Adam"]["selected"]
    M["C2"] = (mc, spc, T.adapt_edit(mc, spc, lambda: Adam(lra), 4, d))
    return M, g1


def eval_method(M, name, eps, d, ret=None, n_ret=None, loops=FA.DIAG_LOOPS):
    """Per episode (E, S) on its queries; optionally the retention matrix of the SAME episode's edit on `ret` (loops 1-8)."""
    m, sp, ef = M[name]; rows, rrows, times = [], [], []
    for i, (sup, q) in enumerate(eps):
        t = time.time(); st = ef(sup) if ef is not None else None
        if d.type == "mps":
            torch.mps.synchronize()
        times.append(time.time() - t)
        E, S = FA.predict_matrix(m, [g for g, _ in q], [y for _, y in q], d, loops=loops, space=sp, st=st)
        rows.append((E, S))
        if ret is not None and (n_ret is None or i < n_ret):
            Er, Sr = FA.predict_matrix(m, [g for g, _ in ret], [y for _, y in ret], d, loops=FA.T_MAX, space=sp, st=st)
            rrows.append((Er, Sr))
    return rows, rrows, float(np.mean(times))


def per_ep_acc(rows, T_):
    return [float(r[0][:, T_ - 1].mean()) for r in rows]


def stage_select():
    d = dev(); D = data(); a0 = alpha0(); eps, fams = T.val(D, "val_in"); ret = D.episodes("val_ret")[0][1]
    M, _ = build_methods(d); res = {"alpha0": a0, "methods": {}}
    for name in M:
        rows, rrows, at = eval_method(M, name, eps, d, ret=ret, n_ret=P["ret_val_episodes"])
        save_rows(f"val_in_{name}", rows)
        s = T.summarise(rows, fams, a0)
        ret_acc8 = float(np.mean([r[0][:, 7].mean() for r in rrows])) if rrows else None
        res["methods"][name] = {"T_dep": s["common_target"]["depth"], "W": s["pooled"]["W"], "acc_by_loop": s["pooled"]["acc_by_loop"],
                                "W_by_family": {f: float(np.mean(v["W_per_episode"])) for f, v in s["by_family"].items()},
                                "val_ret_acc8_under_edits": ret_acc8, "adapt_s_per_episode": at, "stability_halt": s["stability_halt"]}
        print("select", name, s["common_target"]["depth"], round(s["pooled"]["W"], 3), round(s["pooled"]["acc_by_loop"]["8"], 4), ret_acc8, flush=True)
    conv = {k: res["methods"][k]["W"] for k in FA.CONV}
    res["best_conventional"] = min(conv, key=lambda k: (conv[k], k))
    g, s0 = res["methods"]["G1"], res["methods"]["S0"]
    res["correctness_stop"] = bool(s0["acc_by_loop"]["8"] - g["acc_by_loop"]["8"] > P["acc_stop"] or
                                   (g["val_ret_acc8_under_edits"] is not None and s0["val_ret_acc8_under_edits"] - g["val_ret_acc8_under_edits"] > P["acc_stop"]))
    res["checkpoints_sha256"] = {p.name: _sha(p) for p in sorted((OUT / "ckpt").glob("*.pt")) if not p.name.startswith(("pilot", "overfit"))}
    res["frozen_at"] = time.strftime("%Y-%m-%dT%H:%M:%S")
    wjson("selection.json", res)


def latency(M, g1_edit, T_list, d):
    m0, sp0, _ = M["S0"]; res = {}
    D = data(); grids = [g for _, q in D.episodes("val_in")[:8] for g, _ in q][:256]
    tg = [y for _, q in D.episodes("val_in")[:8] for _, y in q][:256]

    def timeit(fn, n=7):
        for _ in range(2):
            fn()
        ts = []
        for _ in range(n):
            if d.type == "mps":
                torch.mps.synchronize()
            t = time.time(); fn()
            if d.type == "mps":
                torch.mps.synchronize()
            ts.append(time.time() - t)
        return float(np.median(ts[1:]))
    with torch.no_grad():
        b = FA.batch_of(grids, tg, d)
        for Tt in T_list:
            res[f"{d.type}_batch256_T{Tt}_ms_per_example_S0"] = timeit(lambda: FA.run_loops(m0, b, Tt, [Tt])) / len(grids) * 1e3
            with FA.merged(sp0, g1_edit):
                res[f"{d.type}_batch256_T{Tt}_ms_per_example_G1_merged"] = timeit(lambda: FA.run_loops(m0, b, Tt, [Tt])) / len(grids) * 1e3
    cpu = torch.device("cpu"); mc = T.load_model(S0_CKPT, cpu); spc = EditSpace(mc); nt = torch.get_num_threads(); torch.set_num_threads(1)
    ec = {k: [x.detach().cpu() for x in v] for k, v in g1_edit.items()}
    with torch.no_grad():
        b1 = FA.batch_of(grids[:1], tg[:1], cpu)
        for Tt in T_list:
            res[f"cpu1thread_batch1_T{Tt}_ms_S0"] = timeit(lambda: FA.run_loops(mc, b1, Tt, [Tt]), 15) * 1e3
            with FA.merged(spc, ec):
                res[f"cpu1thread_batch1_T{Tt}_ms_G1_merged"] = timeit(lambda: FA.run_loops(mc, b1, Tt, [Tt]), 15) * 1e3
    torch.set_num_threads(nt)
    return res


def stage_final():
    sel_p = OUT / "selection.json"
    if not sel_p.exists():
        raise SystemExit("final evaluation refused: no frozen selection.json")
    sel = rjson("selection.json"); sel_sha = _sha(sel_p)
    if sel["correctness_stop"] and not SMOKE:
        raise SystemExit("final evaluation refused: correctness stop on validation")
    d = dev(); D = data(); a0 = sel["alpha0"]; res = {"selection_sha256": sel_sha, "alpha0": a0}
    tgt = {n: D.targets(n, unseal=True, reason=f"Task 7-PoC final evaluation; selection.json sha256 {sel_sha}") for n in ("test_in", "test_out", "test_hard", "test_ret")}
    X = {n: D.inputs(n) for n in tgt}
    E_ = lambda n: [(x["support"], list(zip(x["query_grids"], y))) for x, y in zip(X[n], tgt[n])]
    tests = {n: E_(n) for n in ("test_in", "test_out", "test_hard")}
    ret = E_("test_ret")[0][1]; fam = {n: [m["family"] for m in D.meta(n)] for n in tests}
    M, g1 = build_methods(d); out = {}
    for name in M:
        out[name] = {}
        for n, eps in tests.items():
            rows, rrows, at = eval_method(M, name, eps, d, ret=ret if n == "test_in" else None)
            save_rows(f"{n}_{name}", rows)
            if rrows:
                save_rows(f"test_ret_under_{name}", rrows)
            s = T.summarise(rows, fam[n], a0)
            Td = sel["methods"][name]["T_dep"]
            out[name][n] = {"summary": s, "adapt_s_per_episode": at, "T_dep_frozen": Td,
                            "acc_at_T_dep": float(np.concatenate([r[0] for r in rows])[:, Td - 1].mean()) if Td else None,
                            "per_episode_acc_at_T_dep": per_ep_acc(rows, Td) if Td else None, "per_episode_acc8": per_ep_acc(rows, 8)}
            if rrows:
                Er = np.concatenate([r[0] for r in rrows])
                three = np.array([min(g.shape) == 3 for g, _ in ret] * len(rrows))
                out[name][n]["retention"] = {"acc8": float(Er[:, 7].mean()), "W": float((1 - Er[:, :8].mean(0)).sum()),
                                             "acc8_three_sided": float(Er[three, 7].mean()), "acc8_side_ge4": float(Er[~three, 7].mean()),
                                             "per_episode_acc8": [float(r[0][:, 7].mean()) for r in rrows]}
            print("final", name, n, Td, round(s["pooled"]["W"], 3), flush=True)
        wjson("final_partial.json", out)
    res["methods"] = out
    res["controls"] = controls(M, tests["test_in"], fam["test_in"], d, a0)
    Ts = sorted({v["T_dep"] for v in sel["methods"].values() if v["T_dep"]} | {8})
    g1_edit = M["G1"][2](tests["test_in"][0][0])
    res["latency"] = latency(M, g1_edit, Ts, d)
    res["criteria"] = criteria(res, sel)
    wjson("final.json", res)
    print(json.dumps(res["criteria"], indent=1))


def controls(M, eps, fams, d, a0):
    """Support dependence: C1 (a constant edit, the same experience), shuffled-family support, cross-family matrix."""
    out = {}
    n = len(eps); per = n // 4
    shift = [(eps[(i + per) % n][0], eps[i][1]) for i in range(n)]        # support from the same position in the next family
    for name in ("G1", "LoRA_Adam"):
        rows, _, _ = eval_method(M, name, shift, d)
        out[f"{name}_shuffled_family_support"] = T.summarise(rows, fams, a0)["pooled"]
    K = min(P["cross_per_family"], per)
    for name in ("G1", "LoRA_Adam"):
        m, sp, ef = M[name]; Mx = {}
        edits = {f: [ef(eps[fi * per + k][0]) for k in range(K)] for fi, f in enumerate(FF.TRAIN_FAMILIES)}
        for fi, f in enumerate(FF.TRAIN_FAMILIES):
            for gi, g in enumerate(FF.TRAIN_FAMILIES):
                Ws = []
                for k in range(K):
                    q = eps[gi * per + k][1]
                    E, _ = FA.predict_matrix(m, [x for x, _ in q], [y for _, y in q], d, loops=FA.T_MAX, space=sp, st=edits[f][k])
                    Ws.append(float(FA.wrong_loops(E).mean()))
                Mx[f"{f}->{g}"] = float(np.mean(Ws))
        diag = [Mx[f"{f}->{f}"] for f in FF.TRAIN_FAMILIES]; off = [v for k, v in Mx.items() if k.split("->")[0] != k.split("->")[1]]
        out[f"{name}_cross_family_W"] = {"matrix": Mx, "matched_mean": float(np.mean(diag)), "mismatched_mean": float(np.mean(off)),
                                         "matched_better_rows": int(sum(Mx[f"{f}->{f}"] < np.mean([Mx[f"{f}->{g}"] for g in FF.TRAIN_FAMILIES if g != f]) for f in FF.TRAIN_FAMILIES))}
    return out


def criteria(res, sel):
    M = res["methods"]; a0 = res["alpha0"]; ti = lambda k: M[k]["test_in"]
    W = lambda k: ti(k)["summary"]["W_per_episode"]
    Tg, T0 = sel["methods"]["G1"]["T_dep"], sel["methods"]["S0"]["T_dep"]
    conv = sel["best_conventional"]; Tc = sel["methods"][conv]["T_dep"]
    c = {"alpha0": a0, "T_dep_frozen": {k: v["T_dep"] for k, v in sel["methods"].items()}, "best_conventional": conv}
    c["W_test_in"] = {k: ti(k)["summary"]["pooled"]["W"] for k in M}
    c["acc8_test_in"] = {k: ti(k)["summary"]["pooled"]["acc_by_loop"]["8"] for k in M}
    c["acc_at_T_dep_test_in"] = {k: ti(k)["acc_at_T_dep"] for k in M}
    dW = paired_difference([W("S0")], [W("G1")]); c["W_S0_minus_G1"] = dW
    if Tg and T0:
        c["acc_G1_at_Tdep_minus_S0_at_Tdep"] = paired_difference([ti("G1")["per_episode_acc_at_T_dep"]], [ti("S0")["per_episode_acc_at_T_dep"]])
    c["PC1_depth_reduction"] = bool(Tg is not None and T0 is not None and Tg <= T0 - P["pc1_min_depth_gain"] and ti("G1")["acc_at_T_dep"] >= a0 - P["pc_acc_tol"]
                                    and dW["mean"] >= P["pc1_min_W"] and dW["lo"] > 0)
    d8 = paired_difference([ti("G1")["per_episode_acc8"]], [ti("S0")["per_episode_acc8"]]); c["acc8_G1_minus_S0"] = d8
    c["PC2_correctness_at_8"] = bool(d8["lo"] >= -P["pc2_tol"])
    rg, r0 = ti("G1")["retention"], ti("S0")["retention"]
    dr = paired_difference([rg["per_episode_acc8"]], [r0["per_episode_acc8"]]); c["retention_acc8_G1_minus_S0"] = dr
    c["retention"] = {"G1": {k: rg[k] for k in ("acc8", "acc8_three_sided", "acc8_side_ge4")}, "S0": {k: r0[k] for k in ("acc8", "acc8_three_sided", "acc8_side_ge4")}}
    c["PC3_retention"] = bool(dr["lo"] >= -P["pc3_tol"])
    L = res["latency"]; dt = "mps" if any(k.startswith("mps") for k in L) else "cpu"
    if Tg and T0:
        c["latency"] = {"device_batch256_G1_at_Tdep_ms": L[f"{dt}_batch256_T{Tg}_ms_per_example_G1_merged"], "device_batch256_S0_at_Tdep_ms": L[f"{dt}_batch256_T{T0}_ms_per_example_S0"],
                        "cpu_batch1_G1_at_Tdep_ms": L[f"cpu1thread_batch1_T{Tg}_ms_G1_merged"], "cpu_batch1_S0_at_Tdep_ms": L[f"cpu1thread_batch1_T{T0}_ms_S0"]}
        lt = c["latency"]
        c["PC4_realised_acceleration"] = bool(lt["device_batch256_G1_at_Tdep_ms"] < lt["device_batch256_S0_at_Tdep_ms"] and lt["cpu_batch1_G1_at_Tdep_ms"] < lt["cpu_batch1_S0_at_Tdep_ms"])
    else:
        c["PC4_realised_acceleration"] = False
    dc = paired_difference([W(conv)], [W("G1")]); c["W_conv_minus_G1"] = dc
    c["PC5_beyond_conventional"] = bool(dc["lo"] > 0 and Tg is not None and (Tc is None or Tg <= Tc))
    c["PoC_A"] = all(c[k] for k in ("PC1_depth_reduction", "PC2_correctness_at_8", "PC3_retention", "PC4_realised_acceleration"))
    c["PoC_B"] = bool(c["PoC_A"] and c["PC5_beyond_conventional"])
    c["W_C1_minus_G1"] = paired_difference([W("C1")], [W("G1")])
    if "S1" in M:
        c["fraction_of_S1_efficiency"] = (c["W_test_in"]["S0"] - c["W_test_in"]["G1"]) / max(1e-9, c["W_test_in"]["S0"] - c["W_test_in"]["S1"])
    return c


# ---------------------------------------------------------------- orchestration
def power():
    b = subprocess.run(["pmset", "-g", "batt"], capture_output=True, text=True).stdout
    return "AC Power" in b, b.strip().splitlines()[0] if b.strip() else ""


def ledger_used(phase1_only=False):
    p = OUT / "gpu_ledger.json"
    if not p.exists():
        return 0.0
    runs = json.loads(p.read_text())["runs"]
    return sum(r["wall_s"] for r in runs if (not phase1_only or r["name"].split(":")[-1] in PHASE1))


def gpu_stage(name, fn):
    ac, line = power()
    if not ac:
        raise SystemExit(f"STOP: AC power required ({line})")
    if GPU_CAP - ledger_used() < EST[name] or (name in PHASE1 and PHASE1_CAP - ledger_used(True) < EST[name]):
        raise SystemExit(f"STOP: stage {name} estimate {EST[name]} s exceeds the remaining budget")
    with open(OUT / "power_log.jsonl", "a") as f:
        f.write(json.dumps({"time": time.strftime("%Y-%m-%dT%H:%M:%S"), "stage": name, "power": line}) + "\n")
    with GPUBudget(OUT / "gpu_ledger.json", GPU_CAP, f"task7poc:{name}"):
        fn()


STAGES = {"tune": stage_tune, "overfit": stage_overfit, "pilot": stage_pilot, "train_g1": stage_train_g1, "train_constant": stage_train_constant,
          "train_metasgd": stage_train_metasgd, "select": stage_select, "final": stage_final}


DONE = {"tune": "tune.json", "overfit": "overfit.json", "pilot": "pilot.json", "train_g1": "train_G1.json", "train_constant": "train_C1.json",
        "train_metasgd": "train_metasgd.json", "select": "selection.json", "final": "final.json"}


def run_all():
    def step(n):
        if not SMOKE and (OUT / DONE[n]).exists() and (n != "pilot" or "selection" in rjson("pilot.json")):
            print("skip (done)", n, flush=True); return                     # resumable: completed stages are not rerun
        if SMOKE:
            STAGES[n]()
        else:
            gpu_stage(n, STAGES[n])
    step("tune"); step("overfit")
    o = rjson("overfit.json")
    if not o["passes"] and not SMOKE:
        raise SystemExit(f"STOP: Gate O failed ({o.get('verdict', '')} W reduction {o.get('W_reduction_query')}, acc8 change {o.get('acc8_change_query')})")
    step("pilot")
    p = rjson("pilot.json")
    if not p["passes"] and not SMOKE:
        raise SystemExit("STOP: no healthy pilot candidate")
    step("train_g1")
    if not rjson("train_G1.json")["health"]["healthy"] and not SMOKE:
        raise SystemExit("STOP: main G1 run unhealthy (numerical)")
    step("train_constant")
    if rjson("train_C1.json")["nonfinite"] and not SMOKE:
        raise SystemExit("STOP: C1 non-finite")
    reserve = EST["select"] + EST["final"]
    if SMOKE or GPU_CAP - ledger_used() >= EST["train_metasgd"] + reserve:
        step("train_metasgd")
    else:
        wjson("metasgd_skipped.json", {"reason": "budget: metasgd would not leave enough for select + final", "remaining_s": GPU_CAP - ledger_used()})
    step("select")
    if rjson("selection.json")["correctness_stop"] and not SMOKE:
        raise SystemExit("STOP: correctness deteriorated beyond the permitted threshold on validation")
    step("final")


def stage_smoke():
    """Every stage at toy size on CPU (tiny data built into runs7poc/smoke/data; results are not findings)."""
    global OUT, DATA_ROOT, SMOKE
    OUT, SMOKE = ROOT / "runs7poc" / "smoke", True; DATA_ROOT = OUT / "data"
    (OUT / "ckpt").mkdir(parents=True, exist_ok=True)
    sizes = {**T.SIZES, "val_in": 2, "val_out": 1, "val_hard": 1, "val_ret": 6, "test_in": 2, "test_out": 1, "test_hard": 1, "test_ret": 6,
             "n_S": 4, "n_Q_eval": 4}
    man, ex = T.build_splits(DATA_ROOT, set(), sizes)
    (DATA_ROOT / "train_exclusion_hashes.json").write_text(json.dumps(sorted(ex))); (DATA_ROOT / "manifest.json").write_text(json.dumps(man))
    T.SIZES.update({"n_S": 4, "n_Q_train": 4, "n_R": 4}); T.TUNE.update({"grids": {k: v[:2] for k, v in T.TUNE["grids"].items()}, "val_per_family": 1, "max_extensions": 1})
    P.update({"meta_steps": 6, "pilot_steps": 2, "pilot_lrs": [1e-2], "overfit_steps": 2, "meta_batch": 5, "ret_val_episodes": 2, "pilot_val_per_family": 1,
              "cross_per_family": 1, "monitor_every": 1, "n_S": 4, "n_Q": 4, "n_R": 4, "c1_warm": 1})
    _C.clear(); stage_cache()
    run_all()
    assert len([a for a in FloodData(DATA_ROOT).sealed_accesses() if a["granted"]]) == 4, "final must unseal each of the 4 sealed splits exactly once"
    print("smoke complete")


if __name__ == "__main__":
    stage = sys.argv[1]
    OUT.mkdir(exist_ok=True)
    if stage in ("cache", "smoke"):
        torch.set_num_threads(4)
        with CPUBudget(OUT / "cpu_ledger.json", CPU_CAP, f"task7poc:{stage}"):
            {"cache": stage_cache, "smoke": stage_smoke}[stage]()
    elif stage == "run":
        run_all()
    else:
        gpu_stage(stage, STAGES[stage])
