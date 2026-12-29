"""Task 6C-T: transferable learned weight modification (linear environment; stabilised generator; CPU only).

Run order (TASK6CT_PREREG.md; nothing below except smoke / profile runs before review approval):
    tune                 conventional baselines: lr per method and K on val_in (bounded extension at grid edges)
    pilot VARIANT        meta-lr in {1e-3, 3e-3, 1e-2}: 300 meta-steps each, validation residual + health
    select               validation-only meta-lr selection per variant
    train VARIANT        1,500 meta-steps at the selected meta-lr (G1, metasgd, conv_blind, G0; fresh init)
    eval                 held-out evaluation, C1-C5, equal wall-clock, analytical methods
    diag                 task-dependence diagnostics: shuffle, cross-task transfer, directional diversity, ablations
    fo_so                first- vs exact second-order (K = 2): equal tasks and equal compute
Training stages charge the ORIGINAL Task 6C ledger runs6c/cpu_ledger.json (1,800 CPU-s, 1.31 used before 6C-T);
smoke / profile charge runs6ct/cpu_ledger_checks.json. Task 6C-R keeps its own ledger.
"""
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from scripts import task6c as T6  # noqa: E402
from srsi_meta import linear as L, transfer as X  # noqa: E402
from srsi_meta.generator import UpdateGenerator  # noqa: E402
from srsi_meta.rules import Adam, floor_steps  # noqa: E402
from srsi_meta.stats import hier_bootstrap, paired_difference  # noqa: E402
from srsi_model.budget import CPUBudget  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "runs6ct"
TRAIN_LEDGER, TRAIN_CAP = ROOT / "runs6c" / "cpu_ledger.json", 1800
CHECK_LEDGER, CHECK_CAP = OUT / "cpu_ledger_checks.json", 300
DEV = torch.device("cpu")
K, K_C, KS = 8, 2, [0, 1, 2, 4, 8, 16]
VARIANTS = ["G1", "metasgd", "conv_blind", "G0"]
META_LRS = [1e-3, 3e-3, 1e-2]
N = {"pilot_steps": 300, "train_steps": 1500, "meta_batch": 8, "val": 32, "test": 100, "cross": 30, "monitor_every": 25, "fo_so_steps": 1500}


CFG = None                                                                # None = the primary d = 8, r = 1 environment


def setup():
    return T6.setup(CFG)


def configure_rank4():
    """Preregistered secondary rank-4 extension (TASK6C_PREREG section 7: d = 16, r = 4, n_S = 32; every other EnvConfig field,
    the generator, the protocol and the selection rules unchanged). Results go to runs6ct/rank4/. Training stages charge the
    original Task 6C ledger with the cap lowered to (ledger used at rank-4 start + 400 CPU-s): the TASK6CT_PREREG reserve."""
    global CFG, OUT
    CFG, OUT = L.EnvConfig(d=16, rank=4, n_support=32), ROOT / "runs6ct" / "rank4"
    orig = T6.setup
    T6.setup = lambda cfg=None: orig(cfg or CFG)                          # T6.stage_B_tune / stage_validate build the rank-4 env
    T6.OUT = OUT


def trained_variants():
    return [v for v in VARIANTS if (OUT / "ckpt" / f"main_{v}.pt").exists() and (OUT / f"main_{v}.json").exists()]


def gen(space, variant, d, lr0):
    torch.manual_seed(0)                                                  # fresh, matched initialisation (never the 6C-R checkpoint)
    return UpdateGenerator(space, lr0, variant, rule_dim=d, stabilized=True)


def lr0():
    return json.loads((OUT / "B_tune.json").read_text())["by_method"]["LoRA_Adam"][str(K)]["selected"]


def task_stream(env, meta_batch):
    return lambda s, j: env.task("train", s * meta_batch + j)            # identical across variants and candidates


def val_residual(env, model, space, g, n):
    return float(np.mean(T6.per_task(L.evaluate_linear(env, model, space, lambda: g, T6.tasks(env, "val_in", n), [K], DEV, env.cfg.tau), K)))


def train(tag, variant, meta_lr, steps, Kin=K, mode="first", resume=True, stop_at=None):
    env, model, space = setup()
    g = gen(space, variant, env.cfg.d, lr0())
    ck = OUT / "ckpt" / f"{tag}.pt"
    probe = env.task("val_in", 0)                                         # monitor probe: a validation task (support only + its residual)
    lg = L.meta_train_linear(env, model, space, g, task_stream(env, N["meta_batch"]), steps, Kin, DEV, lr=meta_lr, meta_batch=N["meta_batch"],
                             mode=mode, tau=env.cfg.tau, log_every=10, ckpt=ck, ckpt_every=50, resume=ck if (resume and ck.exists()) else None,
                             stop_at=stop_at, monitor_task=probe, monitor_every=N["monitor_every"], eval_task=probe)
    return env, model, space, g, lg


# ---------------------------------------------------------------- stages
def stage_tune():
    T6.OUT = OUT; T6.SIZES = {"val": N["val"], "test": N["test"]}
    T6.stage_B_tune()


def stage_pilot(variant):
    res = {"variant": variant, "steps": N["pilot_steps"], "candidates": {}}
    for mlr in META_LRS:
        env, model, space, g, lg = train(f"pilot_{variant}_{mlr}", variant, mlr, N["pilot_steps"])
        res["candidates"][str(mlr)] = {"val_residual": val_residual(env, model, space, g, N["val"]), **X.health_6ct(lg, variant),
                                       "curve": lg["curve"], "monitor": lg.get("monitor", []), "wall_s": lg["wall_s"]}
        (OUT / f"pilot_{variant}.json").write_text(json.dumps(res, indent=1))
        print(variant, mlr, round(res["candidates"][str(mlr)]["val_residual"], 4), res["candidates"][str(mlr)]["healthy"], flush=True)


def stage_select():
    sel = {}
    for v in [v for v in VARIANTS if (OUT / f"pilot_{v}.json").exists()]:
        c = json.loads((OUT / f"pilot_{v}.json").read_text())["candidates"]
        lr, why = X.select_meta_lr({float(k): {"val_residual": x["val_residual"], "healthy": x["healthy"]} for k, x in c.items()})
        sel[v] = {"meta_lr": lr, "reason": why, "val_residuals": {k: x["val_residual"] for k, x in c.items()}}
    (OUT / "pilot_selection.json").write_text(json.dumps(sel, indent=1)); print(json.dumps(sel, indent=1))


def selected(v):
    return json.loads((OUT / "pilot_selection.json").read_text())[v]["meta_lr"]


def stage_train(variant):
    env, model, space, g, lg = train(f"main_{variant}", variant, selected(variant), N["train_steps"])
    out = {"variant": variant, "meta_lr": selected(variant), "lr0": lr0(), "log": lg, "health": X.health_6ct(lg, variant),
           "val_in_residual_K8": val_residual(env, model, space, g, N["val"])}
    (OUT / f"main_{variant}.json").write_text(json.dumps(out, indent=1))
    print(variant, lg["meta_steps"], round(lg["wall_s"], 1), out["val_in_residual_K8"], out["health"]["healthy"], flush=True)


def load(space, variant, d, tag="main"):
    g = gen(space, variant, d, lr0()); g.load_state_dict(torch.load(OUT / "ckpt" / f"{tag}_{variant}.pt", weights_only=False)["gen"])
    g.log_components = True
    return g


def stage_eval():
    env, model, space = setup(); tune = json.loads((OUT / "B_tune.json").read_text())["by_method"]
    gens = {v: load(space, v, env.cfg.d) for v in trained_variants()}
    prof = json.loads((OUT / "profile.json").read_text())
    res = {"n_tasks": N["test"], "splits": {}}
    for split in ("test_in", "test_out", "test_unstr"):
        ts = T6.tasks(env, split, N["test"]); R = {}
        R["frozen"] = L.evaluate_linear(env, model, space, None, ts, [0], DEV, env.cfg.tau)
        for name, cls in T6.CONV.items():
            R[name] = [r for k in KS[1:] for r in L.evaluate_linear(env, model, space, (lambda k=k, cls=cls, name=name: cls(tune[name][str(k)]["selected"])), ts, [k], DEV, env.cfg.tau)]
        conv = lambda: Adam(tune["LoRA_Adam"][str(K)]["selected"])
        for v, g in gens.items():
            R[v] = L.evaluate_linear(env, model, space, lambda g=g: g, ts, KS[1:], DEV, env.cfg.tau, conv_fn=conv)
        for name in ("LoRA_Adam", "Adam_dense"):                         # equal wall-clock (floor), lr tuned at the nearest K
            Kw = min(64, floor_steps(K, prof["G1_adapt_K8_cpu_ms"], prof[f"{name}_adapt_K8_cpu_ms"]))
            lr = tune[name][str(min(KS[1:], key=lambda k: abs(k - Kw)))]["selected"]
            R[f"{name}_equal_wall_K{Kw}"] = L.evaluate_linear(env, model, space, (lambda lr=lr, cls=T6.CONV[name]: cls(lr)), ts, [Kw], DEV, env.cfg.tau)
        R["oracle_ls"] = [dict(L.edit_metrics(env, t, L.ls_oracle(env, t["support"])), K=-1, task=t["i"]) for t in ts]
        R["oracle_ls_rank_r"] = [dict(L.edit_metrics(env, t, L.ls_oracle(env, t["support"], env.cfg.rank)), K=-1, task=t["i"]) for t in ts]
        R["projected_gradient_step"] = [dict(L.edit_metrics(env, t, L.projected_gradient_step(env, t["support"], env.cfg.rank)), K=1, task=t["i"]) for t in ts]
        if split == "test_in":
            R["G1_shuffled_support"] = [dict(L.edit_metrics(env, t, X.edit_of(model, space, gens["G1"], L.shuffled_support(t), K, DEV, env.cfg.tau)[0]), K=K, task=t["i"]) for t in ts]
        res["splits"][split] = {"rows": R, "summary": {m: T6.summarise(rows) for m, rows in R.items()}}
        (OUT / "eval.json").write_text(json.dumps(res, indent=1))       # saved before secondary computations
    res["criteria"] = T6.criteria(res, tune)
    (OUT / "eval.json").write_text(json.dumps(res, indent=1)); print(json.dumps(res["criteria"], indent=1))


def stage_diag():
    env, model, space = setup(); tune = json.loads((OUT / "B_tune.json").read_text())["by_method"]
    gens = {v: load(space, v, env.cfg.d) for v in trained_variants()}
    lra = lambda: Adam(tune["LoRA_Adam"][str(K)]["selected"])
    res = {}
    for split in ("test_in", "test_out", "test_unstr"):
        ts = T6.tasks(env, split, N["test"]); cs = ts[:N["cross"]]; d = {}
        d["shuffle"] = {"G1": X.shuffle_control(env, model, space, lambda: gens["G1"], ts, K, DEV, env.cfg.tau),
                        "LoRA_Adam": X.shuffle_control(env, model, space, lra, ts, K, DEV, env.cfg.tau)}
        d["cross_task"] = {m: X.cross_task(env, model, space, f, cs, K, DEV, env.cfg.tau)
                           for m, f in (("G1", lambda: gens["G1"]), ("metasgd", lambda: gens["metasgd"]), ("LoRA_Adam", lra))}
        d["diversity"] = {m: X.diversity(env, model, space, f, ts, K, DEV, env.cfg.tau) for m, f in (("G1", lambda: gens["G1"]), ("LoRA_Adam", lra))}
        d["ablations"] = {v: X.ablations(env, model, space, gens[v], ts, K, DEV, env.cfg.tau) for v in ("G1", "conv_blind", "G0") if v in gens}
        d["metasgd_reference"] = [L.edit_metrics(env, t, X.edit_of(model, space, gens["metasgd"], t["support"], K, DEV, env.cfg.tau)[0])["normalised_residual"] for t in ts]
        res[split] = d
        (OUT / "diag.json").write_text(json.dumps(res, indent=1))
        print(split, "cross matched/mismatched", {m: (round(v["matched_mean"], 3), round(v["mismatched_mean"], 3)) for m, v in d["cross_task"].items()}, flush=True)


def stage_fo_so():
    env, model, space = setup(); mlr = selected("G1"); res = {"K": K_C, "meta_lr": mlr}
    probe = T6.tasks(env, "val_in", 16)
    for mode in ("first", "second"):
        env, model, space, g, lg = train(f"foso_{mode}", "G1", mlr, N["fo_so_steps"], Kin=K_C, mode=mode)
        res[f"train_{mode}"] = lg; res[f"health_{mode}"] = X.health_6ct(lg, "G1")
        res[f"grad_comparison_at_end_{mode}"] = L.compare_meta_gradients(env, model, space, g, probe, K_C, DEV, env.cfg.tau)
        (OUT / "fo_so.json").write_text(json.dumps(res, indent=1))
    t_so = res["train_second"]["wall_s"] / max(1, res["train_second"]["meta_steps"])
    res["equal_compute_second_order_steps"] = int(res["train_first"]["wall_s"] / t_so)
    env, model, space, g, lg = train("foso_second_equal_compute", "G1", mlr, N["fo_so_steps"], Kin=K_C, mode="second",
                                     stop_at=res["equal_compute_second_order_steps"])
    res["train_second_equal_compute"] = lg
    ts = T6.tasks(env, "test_in", N["test"]); ev = {}
    for tag in ("foso_first", "foso_second", "foso_second_equal_compute"):
        gg = gen(space, "G1", env.cfg.d, lr0()); gg.load_state_dict(torch.load(OUT / "ckpt" / f"{tag}.pt", weights_only=False)["gen"])
        ev[tag] = L.evaluate_linear(env, model, space, lambda gg=gg: gg, ts, [K_C, K], DEV, env.cfg.tau)
    res["eval_summary"] = {k: T6.summarise(v) for k, v in ev.items()}
    for other in ("foso_second", "foso_second_equal_compute"):
        res[f"{other}_minus_first_K{K_C}"] = paired_difference([T6.per_task(ev[other], K_C)], [T6.per_task(ev["foso_first"], K_C)])
    res["eval_rows"] = ev
    (OUT / "fo_so.json").write_text(json.dumps(res, indent=1)); print(json.dumps(res["eval_summary"], indent=1))


def stage_profile():
    env, model, space = setup(); t = env.task("val_in", 0); res = {}
    rules = {"LoRA_Adam": lambda: Adam(1e-2), "Adam_dense": lambda: T6.DenseAdam(1e-2),
             **{v: (lambda v=v: gen(space, v, env.cfg.d, 1e-2)) for v in VARIANTS}}
    for name, mk in rules.items():
        r = mk(); L.adapt_linear(model, space, r, t["support"], 2, DEV); c0 = time.process_time()
        for _ in range(20):
            L.adapt_linear(model, space, r, t["support"], K, DEV)
        res[f"{name}_adapt_K8_cpu_ms"] = (time.process_time() - c0) / 20 * 1e3
    for mode, Kin in (("first", K), ("first", K_C), ("second", K_C)):
        g = gen(space, "G1", env.cfg.d, 1e-2); fn = task_stream(env, 8)
        L.meta_train_linear(env, model, space, g, fn, 2, Kin, DEV, meta_batch=8, mode=mode)
        c0 = time.process_time(); L.meta_train_linear(env, model, space, g, fn, 10, Kin, DEV, meta_batch=8, mode=mode)
        res[f"meta_step_{mode}_K{Kin}_cpu_ms"] = (time.process_time() - c0) / 10 * 1e3
    (OUT / "profile.json").write_text(json.dumps(res, indent=1)); print(json.dumps(res, indent=1))


def stage_smoke():
    """Every stage at tiny size into runs6ct/smoke/ (results are not findings)."""
    global OUT
    OUT = ROOT / "runs6ct" / "smoke"; (OUT / "ckpt").mkdir(parents=True, exist_ok=True)
    N.update({"pilot_steps": 3, "train_steps": 4, "meta_batch": 2, "val": 2, "test": 3, "cross": 3, "monitor_every": 2, "fo_so_steps": 3})
    (OUT / "profile.json").write_text((ROOT / "runs6ct" / "profile.json").read_text())
    stage_tune()
    for v in VARIANTS:
        stage_pilot(v)
    stage_select()
    for v in VARIANTS:
        stage_train(v)
    stage_eval(); stage_diag(); stage_fo_so()
    print("smoke complete")


if __name__ == "__main__":
    torch.set_num_threads(1)
    args, prefix, cap = sys.argv[1:], "task6ct", TRAIN_CAP
    if args[0] == "--rank4":
        args, prefix = args[1:], "task6ct:rank4"; configure_rank4()
    (OUT / "ckpt").mkdir(parents=True, exist_ok=True)
    stage = args[0]
    if stage in ("smoke", "profile"):
        with CPUBudget(CHECK_LEDGER, CHECK_CAP, f"{prefix}:{stage}"):
            {"smoke": stage_smoke, "profile": stage_profile}[stage]()
        sys.exit(0)
    if CFG is not None:                                                    # rank-4 reserve, fixed once at the first rank-4 training stage
        rf = OUT / "reserve.json"
        if not rf.exists():
            used = json.loads(TRAIN_LEDGER.read_text())["used_s"]
            rf.write_text(json.dumps({"train_ledger_used_at_rank4_start": used, "reserve_s": 400, "cap_s": min(TRAIN_CAP, used + 400)}, indent=1))
        cap = json.loads(rf.read_text())["cap_s"]
    fn = {"tune": stage_tune, "select": stage_select, "eval": stage_eval, "diag": stage_diag, "fo_so": stage_fo_so,
          "validate": T6.stage_validate, "pilot": lambda: stage_pilot(args[1]), "train": lambda: stage_train(args[1])}[stage]
    with CPUBudget(TRAIN_LEDGER, cap, f"{prefix}:{stage}" + "".join(f":{a}" for a in args[1:])):
        fn()
