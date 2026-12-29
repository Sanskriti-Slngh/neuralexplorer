"""Task 6C-R: repair generator optimisation stability (fixed-task linear environment; CPU only).

    reproduce            Phase 1: the original Task 6C overfit configuration, monitored at every meta-step
    overfit CONFIG       Phase 4 (after review): CONFIG in A B C D (+ reference E F), 200 meta-steps, monitored
    extend CONFIG        Phase 4 (after review): resume CONFIG to 1,000 total meta-steps if preregistered rule allows
Configurations (identical environment, task train/0, support / evaluation data, objective, K = 8, lr0 = 1e-2,
seed-0 initialisation): A original 1e-2, B original 1e-3, C stabilised 1e-2, D stabilised 1e-3,
reference E metasgd 1e-2, F metasgd 1e-3 (learned step sizes only; what step sizes alone achieve).
Training ledger runs6cr/cpu_ledger.json (120 CPU-s); tests / profiling: runs6cr/cpu_ledger_checks.json.
"""
import json
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from srsi_meta import linear as L  # noqa: E402
from srsi_meta.edits import EditSpace  # noqa: E402
from srsi_meta.generator import UpdateGenerator  # noqa: E402
from srsi_model.budget import CPUBudget  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "runs6cr"
LEDGER, CAP = OUT / "cpu_ledger.json", 120
DEV = torch.device("cpu")
K, LR0, STEPS, EXT_STEPS = 8, 1e-2, 200, 1000
CONFIGS = {"A": ("G1", False, 1e-2), "B": ("G1", False, 1e-3), "C": ("G1", True, 1e-2), "D": ("G1", True, 1e-3),
           "E": ("metasgd", False, 1e-2), "F": ("metasgd", False, 1e-3)}


def setup():
    env = L.LinearEnv(L.EnvConfig(), dtype=torch.float64)
    model = env.model(); space = EditSpace(model, rank=env.cfg.rank)
    return env, model, space, env.task("train", 0)


def build(space, variant, stabilized, d):
    torch.manual_seed(0)                                              # matched initialisation for every configuration
    return UpdateGenerator(space, LR0, variant, rule_dim=d, stabilized=stabilized)


def run(tag, variant, stabilized, meta_lr, n_steps, monitor_every, resume=None, stop_at=None):
    env, model, space, task = setup()
    gen = build(space, variant, stabilized, env.cfg.d)
    before = L.edit_metrics(env, task, L.dense_of(space, L.adapt_linear(model, space, gen, task["support"], K, DEV, tau=env.cfg.tau)[0]))
    ck = OUT / "ckpt" / f"{tag}.pt"
    lg = L.meta_train_linear(env, model, space, gen, lambda s, j: task, n_steps, K, DEV, lr=meta_lr, meta_batch=1, tau=env.cfg.tau,
                             log_every=1, ckpt=ck, ckpt_every=50, resume=resume, stop_at=stop_at,
                             monitor_task=task, monitor_every=monitor_every, eval_task=task)
    after = L.edit_metrics(env, task, L.dense_of(space, L.adapt_linear(model, space, gen, task["support"], K, DEV, tau=env.cfg.tau)[0]))
    return {"tag": tag, "variant": variant, "stabilized": stabilized, "meta_lr": meta_lr, "K": K, "lr0": LR0,
            "before": before, "after": after, "log": lg, "n_params": gen.n_params()}


MONITOR_EVERY = 10


def stage_overfit(cfg, out=None, n_total=EXT_STEPS, stop_at=STEPS):
    """Phase 4: first 200 meta-steps of the shared 1,000-step schedule (so an extension resumes it seamlessly)."""
    out = out or OUT
    variant, stab, mlr = CONFIGS[cfg]
    res = run(f"P4_{cfg}", variant, stab, mlr, n_total, MONITOR_EVERY, stop_at=stop_at)
    res["health"] = health(res, n_total)
    (out / f"P4_{cfg}.json").write_text(json.dumps(res, indent=1))
    print(cfg, json.dumps({"residual": res["after"]["normalised_residual"], **{k: v for k, v in res["health"].items() if k != "checks"}}))


REFERENCE = {"A": "E", "C": "E", "B": "F", "D": "F"}                   # matched learned-step-size-only reference


def stage_extend(cfg):
    """Resume a healthy, still-improving configuration to 1,000 total meta-steps (preregistered rule). A reference
    (E / F) is extended iff a matched G1 configuration was extended, so the step-size comparison stays matched."""
    first = json.loads((OUT / f"P4_{cfg}.json").read_text())
    if cfg in ("E", "F"):
        allowed = any((OUT / f"P4_{g}_extended.json").exists() for g, r in REFERENCE.items() if r == cfg)
        first["health"]["extension_allowed"] = allowed
        first["health"]["extension_reason"] = "matched G1 configuration extended" if allowed else "no matched G1 configuration extended"
    if not first["health"]["extension_allowed"]:
        print(cfg, "extension not allowed by the preregistered rule:", first["health"]["extension_reason"]); return
    variant, stab, mlr = CONFIGS[cfg]
    res = run(f"P4_{cfg}", variant, stab, mlr, EXT_STEPS, MONITOR_EVERY, resume=OUT / "ckpt" / f"P4_{cfg}.pt")
    res["health"] = health(res, EXT_STEPS)
    (OUT / f"P4_{cfg}_extended.json").write_text(json.dumps(res, indent=1))
    print(cfg, "extended", json.dumps({"residual": res["after"]["normalised_residual"], **{k: v for k, v in res["health"].items() if k != "checks"}}))


def health(res, n_total):
    """Preregistered health criteria H1-H4 and the extension rule (TASK6CR_PREREG.md section 4)."""
    M = res["log"].get("monitor", [])
    late = [m for m in M if m["step"] >= 10]
    solved = lambda m: m.get("eval_task_normalised_residual", 1.0) < 0.01
    def persistent(flags):                                            # >= 3 consecutive monitor checks
        run_ = 0
        for f in flags:
            run_ = run_ + 1 if f else 0
            if run_ >= 3:
                return True
        return False
    sat = [max(m.get("o1_saturated_share_max_over_inner_steps", 0), m.get("o2_saturated_share_max_over_inner_steps", 0)) for m in late]
    collapse = [m["network_grad_norm"] < 1e-6 and not solved(m) for m in late]
    fin = M[-1] if M else {}
    out = {"H1_finite": "nonfinite_at_step" not in res["log"] and all(m.get("all_finite", True) and m["params_finite"] for m in M),
           "H2_no_persistent_gradient_collapse": not persistent(collapse),
           "H3_no_persistent_widespread_saturation": (not persistent([x > 0.5 for x in sat])) and (sat[-1] <= 0.5 if sat else True),
           "H4_learned_correction_trainable": bool(fin) and res["variant"] == "G1" and (
               (fin["group_grad_norms"].get("coord_out", 0) > 1e-6 and fin["group_grad_norms"].get("coord1", 0) > 1e-6) or solved(fin))
               and fin.get("learned_component_norm_cv", 0) > 0.01,
           "residual": res["after"]["normalised_residual"], "residual_below_0.05": res["after"]["normalised_residual"] < 0.05,
           "checks": [{k: m.get(k) for k in ("step", "network_grad_norm", "eval_task_normalised_residual", "o1_saturated_share_max_over_inner_steps",
                                              "o2_saturated_share_max_over_inner_steps", "film_gain_min_max_over_inner_steps", "film_gain_max_max_over_inner_steps",
                                              "learned_component_norm_cv")} for m in M]}
    out["healthy"] = all(out[k] for k in ("H1_finite", "H2_no_persistent_gradient_collapse", "H3_no_persistent_widespread_saturation")) and (
        out["H4_learned_correction_trainable"] or res["variant"] != "G1")
    r = {m["step"]: m.get("eval_task_normalised_residual") for m in M}
    improving = r.get(200) is not None and r.get(150) is not None and r[200] <= 0.95 * r[150]
    done = res["log"]["meta_steps"] >= n_total
    out["still_improving_150_to_200"] = bool(improving)
    out["extension_allowed"] = bool(out["healthy"] and improving and not out["residual_below_0.05"] and res["log"]["meta_steps"] == STEPS)
    out["extension_reason"] = ("already passed" if out["residual_below_0.05"] else "unhealthy" if not out["healthy"] else
                               "not improving" if not improving else "already extended" if done else "allowed")
    return out


def stage_reproduce():
    res = run("phase1_original_lr1e-2", "G1", False, 1e-2, STEPS, monitor_every=1)
    (OUT / "phase1_reproduce.json").write_text(json.dumps(res, indent=1))
    print(json.dumps({"after_residual": res["after"]["normalised_residual"], "6C_reported": 0.41946372949903116}, indent=1))


def stage_smoke():
    """Every Phase 4 path at tiny size into runs6cr/smoke/ (not findings): overfit, health, extension rule, resume."""
    global OUT
    sm = ROOT / "runs6cr" / "smoke"; (sm / "ckpt").mkdir(parents=True, exist_ok=True); OUT = sm
    for cfg in CONFIGS:
        stage_overfit(cfg, out=sm, n_total=12, stop_at=6)
    first = json.loads((sm / "P4_C.json").read_text()); first["health"]["extension_allowed"] = True; first["log"]["meta_steps"] = STEPS
    (sm / "P4_C.json").write_text(json.dumps(first))
    variant, stab, mlr = CONFIGS["C"]
    res = run("P4_C", variant, stab, mlr, 12, MONITOR_EVERY, resume=sm / "ckpt" / "P4_C.pt")           # resume path
    assert res["log"]["meta_steps"] == 12
    print("smoke complete")


def stage_profile():
    import time
    env, model, space, task = setup(); res = {}
    for name, stab in (("original", False), ("stabilized", True)):
        g = build(space, "G1", stab, env.cfg.d)
        L.adapt_linear(model, space, g, task["support"], K, DEV)
        t0 = time.process_time()
        for _ in range(20):
            L.adapt_linear(model, space, g, task["support"], K, DEV)
        res[f"{name}_adapt_K8_cpu_ms"] = (time.process_time() - t0) / 20 * 1e3
        t0 = time.process_time()
        L.meta_train_linear(env, model, space, g, lambda s, j: task, 20, K, DEV, meta_batch=1)
        res[f"{name}_meta_step_cpu_ms"] = (time.process_time() - t0) / 20 * 1e3
        t0 = time.process_time(); L.probe_generator(model, space, g, task, K, DEV); res[f"{name}_monitor_probe_cpu_ms"] = (time.process_time() - t0) * 1e3
        res[f"{name}_params"] = g.n_params()
    (OUT / "profile.json").write_text(json.dumps(res, indent=1)); print(json.dumps(res, indent=1))


if __name__ == "__main__":
    torch.set_num_threads(1)
    (OUT / "ckpt").mkdir(parents=True, exist_ok=True)
    stage = sys.argv[1]
    if stage in ("smoke", "profile"):
        with CPUBudget(OUT / "cpu_ledger_checks.json", 300, f"task6cr:{stage}"):
            {"smoke": stage_smoke, "profile": stage_profile}[stage]()
        sys.exit(0)
    with CPUBudget(LEDGER, CAP, f"task6cr:{stage}" + "".join(f":{a}" for a in sys.argv[2:])):
        {"reproduce": stage_reproduce, "overfit": lambda: stage_overfit(sys.argv[2]), "extend": lambda: stage_extend(sys.argv[2])}[stage]()
