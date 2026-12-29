"""Task 6C: validate the learned update mechanism on an identifiable linear environment (CPU).

Stages (see reports/TASK6C_PREREG.md; only validate / smoke / profile may run before review approval):
    validate              Phase A environment validity (float64), information and penalty-bias checks
    smoke                 tiny end-to-end run of every training / evaluation stage incl. diagnostics and checkpoints
    profile               per-method adaptation cost, meta-step cost (FO / SO), peak memory
    -- after approval --
    B_overfit             fixed-task overfit check (G1)
    B_tune                conventional baselines: lr per K on validation tasks only
    B_train VARIANT       meta-train G1 / G0 / metasgd / conv_blind (first-order, K = 8)
    B_eval                held-out evaluation of every method, controls, equal-wall-clock comparison
    C_compare             first- vs exact second-order (K = 2): gradients, equal-task and equal-compute training, evaluation
All stages charge the shared CPU ledger runs6c/cpu_ledger.json (CPUBudget); no GPU is used.
"""
import json
import resource
import sys
import time
import tracemalloc
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from srsi_meta import linear as L  # noqa: E402
from srsi_meta.adapt import Capture  # noqa: E402
from srsi_meta.edits import EditSpace  # noqa: E402
from srsi_meta.generator import UpdateGenerator  # noqa: E402
from srsi_meta.rules import SGD, Adam, floor_steps  # noqa: E402
from srsi_meta.stats import hier_bootstrap, paired_difference  # noqa: E402
from srsi_model.budget import CPUBudget  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "runs6c"
CPU_LEDGER, CPU_CAP = OUT / "cpu_ledger.json", 1800          # preregistered TRAINING CPU budget (B_* and C_* stages)
CHECK_LEDGER, CHECK_CAP = OUT / "cpu_ledger_checks.json", 300 # validation, smoke test and profiling (accounted separately)
CHECK_STAGES = {"validate", "smoke", "profile"}
DEV = torch.device("cpu")
KS = [0, 1, 2, 4, 8, 16]
K_PRIMARY, K_C = 8, 2
VARIANTS = ["G1", "metasgd", "conv_blind", "G0"]
LR_GRID = {"SGD_dense": [1e-2, 3e-2, 0.1, 0.3, 1.0, 3.0], "Adam_dense": [1e-3, 3e-3, 1e-2, 3e-2, 0.1, 0.3],
           "LoRA_SGD": [1e-2, 3e-2, 0.1, 0.3, 1.0, 3.0], "LoRA_Adam": [1e-3, 3e-3, 1e-2, 3e-2, 0.1, 0.3]}
SIZES = {"val": 32, "test": 100}
MAX_EXTENSIONS = 2                                            # amendment 1: at most two extra points per method and K
SMOKE = False


class DenseSGD(SGD):
    dense = True


class DenseAdam(Adam):
    dense = True


CONV = {"SGD_dense": DenseSGD, "Adam_dense": DenseAdam, "LoRA_SGD": SGD, "LoRA_Adam": Adam}


def setup(cfg=None):
    env = L.LinearEnv(cfg or L.EnvConfig(), dtype=torch.float64)
    model = env.model(); space = EditSpace(model, rank=env.cfg.rank)
    return env, model, space


def tasks(env, split, n):
    return [env.task(split, i) for i in range(n)]


def summarise(rows, key="normalised_residual"):
    by = {}
    for r in rows:
        by.setdefault(r["K"], []).append(r[key])
    return {str(K): {"mean": float(np.mean(v)), "median": float(np.median(v))} for K, v in sorted(by.items())}


def per_task(rows, K, key="normalised_residual"):
    return [r[key] for r in rows if r["K"] == K]


# ---------------------------------------------------------------- Phase A
def stage_validate():
    env, model, space = setup(); res = {"config": env.cfg.key(), "per_split": {}}
    for split in env.SPLITS:
        ts = tasks(env, split, 200)
        dws = [t["hidden"].get()["dW"] for t in ts]
        orc = [float((L.ls_oracle(env, t["support"]) - dw).norm() / dw.norm()) for t, dw in zip(ts, dws)]
        ranks = [int(torch.linalg.matrix_rank(dw)) for dw in dws]
        rel = [float(dw.norm() / env.W0.norm()) for dw in dws]
        fz = [L.frozen_mse(env, t["eval"].get()) / float(t["eval"].get()["Y"].pow(2).mean()) for t in ts]
        cosmax = max(abs(L.cos(dws[i], dws[j])) for i in range(40) for j in range(i + 1, 40))
        G = []
        for t, dw in zip(ts[:50], dws[:50]):                       # information in the support gradient at dW = 0
            X, Y = t["support"]["X"], t["support"]["Y"]
            G.append(L.cos(-(X @ env.W0.T - Y).T @ X, dw))
        res["per_split"][split] = {
            "oracle_rel_error_max": max(orc), "support_rank_min": min(t["support_rank"] for t in ts),
            "support_condition": {"median": float(np.median([t["support_condition"] for t in ts])), "max": max(t["support_condition"] for t in ts)},
            "support_singular_values_example": ts[0]["support_singular_values"],
            "edit_rank_max": max(ranks), "edit_rel_norm": {"min": min(rel), "max": max(rel)}, "tau": env.cfg.tau,
            "frozen_relative_mse": {"min": min(fz), "median": float(np.median(fz))},
            "max_abs_cos_between_hidden_edits": cosmax,
            "cos_support_gradient_vs_true_edit": {"mean": float(np.mean(G)), "min": float(np.min(G))}}
        if env.SPLITS[split][0] == "structured":
            U, V = env.families[env.SPLITS[split][1]]
            U, V = torch.tensor(U), torch.tensor(V)
            res["per_split"][split]["family_span_residual_max"] = max(
                float(((torch.eye(env.cfg.d, dtype=torch.float64) - U @ U.T) @ dw).norm() + (dw @ (torch.eye(env.cfg.d, dtype=torch.float64) - V @ V.T)).norm()) for dw in dws)
    # amendment 3: singular values of U_a^T U_b (= cosines of the principal angles) for the OUTPUT (U) and INPUT (V) subspaces
    res["family_overlap"] = {}
    for a in env.families:
        for b in env.families:
            if a < b:
                row = {}
                for k, side in ((0, "output_U"), (1, "input_V")):
                    sv = np.linalg.svd(env.families[a][k].T @ env.families[b][k], compute_uv=False)
                    row[side] = {"singular_values": sv.tolist(), "principal_angles_deg": np.degrees(np.arccos(np.clip(sv, -1, 1))).tolist()}
                res["family_overlap"][f"{a}|{b}"] = row
    res["penalty_bias_at_rho_max"] = L.penalty_bias(env.cfg.rho[1])
    ok = all(v["oracle_rel_error_max"] < 1e-5 and v["support_rank_min"] == env.cfg.d and v["edit_rank_max"] <= env.cfg.rank
             and v["edit_rel_norm"]["max"] < env.cfg.tau and v["frozen_relative_mse"]["min"] > 1e-3 for v in res["per_split"].values())
    res["environment_valid"] = bool(ok)
    (OUT / "env_validity.json").write_text(json.dumps(res, indent=1)); print(json.dumps({"environment_valid": ok, **{k: {kk: vv for kk, vv in v.items() if kk != "support_singular_values_example"} for k, v in res["per_split"].items()}}, indent=1))


# ---------------------------------------------------------------- Phase B
def stage_B_overfit(steps=200):
    env, model, space = setup(); t = env.task("train", 0); lr0 = 1e-2
    torch.manual_seed(0); gen = UpdateGenerator(space, lr0, "G1", rule_dim=env.cfg.d)
    before = L.evaluate_linear(env, model, space, lambda: gen, [t], [K_PRIMARY], DEV, env.cfg.tau)[0]["normalised_residual"]
    lg = L.meta_train_linear(env, model, space, gen, lambda s, j: t, steps, K_PRIMARY, DEV, lr=1e-2, meta_batch=1, tau=env.cfg.tau,
                             ckpt=OUT / "ckpt" / "B_overfit.pt", ckpt_every=50)
    after = L.evaluate_linear(env, model, space, lambda: gen, [t], [K_PRIMARY], DEV, env.cfg.tau)[0]
    res = {"task": "train/0", "K": K_PRIMARY, "residual_before": before, "after": after, "passed": after["normalised_residual"] < 0.05, "log": lg}
    (OUT / "B_overfit.json").write_text(json.dumps(res, indent=1)); print(json.dumps({k: v for k, v in res.items() if k != "log"}, indent=1))


def stage_B_tune():
    env, model, space = setup(); val = tasks(env, "val_in", SIZES["val"]); res = {"selection": "mean normalised eval residual on val_in", "by_method": {}}
    score = lambda name, cls, lr, K: float(np.mean(per_task(L.evaluate_linear(env, model, space, (lambda: cls(lr)), val, [K], DEV, env.cfg.tau), K)))
    for name, cls in CONV.items():
        res["by_method"][name] = {}
        for K in KS[1:]:
            orig = {lr: score(name, cls, lr, K) for lr in LR_GRID[name]}
            best0 = min(orig, key=lambda lr: (orig[lr], lr))
            scores, added = dict(orig), []
            for _ in range(MAX_EXTENSIONS):                       # amendment 1: bounded half-decade extension at a boundary
                best = min(scores, key=lambda lr: (scores[lr], lr))
                if best == min(scores):
                    new = best / 10 ** 0.5
                elif best == max(scores):
                    new = best * 10 ** 0.5
                else:
                    break
                scores[new] = score(name, cls, new, K); added.append(new)
            best = min(scores, key=lambda lr: (scores[lr], lr))
            res["by_method"][name][str(K)] = {"original_grid_scores": orig, "original_selected": best0, "extension_points": added,
                                              "scores": scores, "selected": best, "selected_val_score": scores[best],
                                              "still_at_edge": best in (min(scores), max(scores))}
    (OUT / "B_tune.json").write_text(json.dumps(res, indent=1)); print(json.dumps({m: {K: v["selected"] for K, v in d.items()} for m, d in res["by_method"].items()}))


def lr0_primary():
    return json.loads((OUT / "B_tune.json").read_text())["by_method"]["LoRA_Adam"][str(K_PRIMARY)]["selected"]


def stage_B_train(variant, steps=1500, meta_batch=8):
    env, model, space = setup(); lr0 = lr0_primary()
    torch.manual_seed(0)                                              # identical initialisation for every variant
    gen = UpdateGenerator(space, lr0, variant, rule_dim=env.cfg.d)
    ck = OUT / "ckpt" / f"B_{variant}.pt"
    lg = L.meta_train_linear(env, model, space, gen, lambda s, j: env.task("train", s * meta_batch + j), steps, K_PRIMARY, DEV, lr=1e-3,
                             meta_batch=meta_batch, tau=env.cfg.tau, ckpt=ck, ckpt_every=50, resume=ck if ck.exists() else None)
    val = tasks(env, "val_in", SIZES["val"])
    lg["val_in_residual_K8"] = float(np.mean(per_task(L.evaluate_linear(env, model, space, lambda: gen, val, [K_PRIMARY], DEV, env.cfg.tau), K_PRIMARY)))
    (OUT / f"B_train_{variant}.json").write_text(json.dumps({"variant": variant, "lr0": lr0, "log": lg}, indent=1))
    print(variant, lg["meta_steps"], round(lg["wall_s"], 1), lg["val_in_residual_K8"])


def load_gen(space, variant, d):
    s = torch.load(OUT / "ckpt" / f"B_{variant}.pt", map_location="cpu", weights_only=False)
    g = UpdateGenerator(space, lr0_primary(), variant, rule_dim=d, log_components=True); g.load_state_dict(s["gen"])
    return g


def stage_B_eval():
    env, model, space = setup(); tune = json.loads((OUT / "B_tune.json").read_text())["by_method"]
    res = {"n_tasks": SIZES["test"], "splits": {}}
    gens = {v: load_gen(space, v, env.cfg.d) for v in VARIANTS if (OUT / "ckpt" / f"B_{v}.pt").exists()}
    for split in ("test_in", "test_out", "test_unstr"):
        ts = tasks(env, split, SIZES["test"]); R = {}
        R["frozen"] = L.evaluate_linear(env, model, space, None, ts, [0], DEV, env.cfg.tau)
        for name, cls in CONV.items():
            R[name] = [r for K in KS[1:] for r in L.evaluate_linear(env, model, space, (lambda K=K, cls=cls, name=name: cls(tune[name][str(K)]["selected"])), ts, [K], DEV, env.cfg.tau)]
        conv = lambda: Adam(tune["LoRA_Adam"][str(K_PRIMARY)]["selected"])
        for v, g in gens.items():
            R[v] = L.evaluate_linear(env, model, space, lambda g=g: g, ts, KS[1:], DEV, env.cfg.tau, conv_fn=conv)
        # equal wall-clock: conventional LoRA-Adam / dense Adam get floor(K * t_G1 / t_method) updates (profile.json)
        prof = json.loads((OUT / "profile.json").read_text())["methods"] if (OUT / "profile.json").exists() else None
        if prof and "G1" in gens:
            for name in ("LoRA_Adam", "Adam_dense"):
                Kw = min(64, floor_steps(K_PRIMARY, prof["G1"]["cpu_s"], prof[name]["cpu_s"]))
                lr = tune[name][str(min((k for k in KS[1:]), key=lambda k: abs(k - Kw)))]["selected"]
                R[f"{name}_equal_wall_K{Kw}"] = L.evaluate_linear(env, model, space, (lambda lr=lr, cls=CONV[name]: cls(lr)), ts, [Kw], DEV, env.cfg.tau)
        R["oracle_ls"] = [dict(L.edit_metrics(env, t, L.ls_oracle(env, t["support"])), K=-1, task=t["i"]) for t in ts]
        R["oracle_ls_rank_r"] = [dict(L.edit_metrics(env, t, L.ls_oracle(env, t["support"], env.cfg.rank)), K=-1, task=t["i"]) for t in ts]
        R["projected_gradient_step"] = [dict(L.edit_metrics(env, t, L.projected_gradient_step(env, t["support"], env.cfg.rank)), K=1, task=t["i"]) for t in ts]
        if "G1" in gens and split == "test_in":                      # support-target shuffle control
            sh = []
            for t in ts:
                st, _ = L.adapt_linear(model, space, gens["G1"], L.shuffled_support(t), K_PRIMARY, DEV, tau=env.cfg.tau)
                sh.append(dict(L.edit_metrics(env, t, L.dense_of(space, st)), K=K_PRIMARY, task=t["i"]))
            R["G1_shuffled_support"] = sh
        res["splits"][split] = {"rows": R, "summary": {m: summarise(rows) for m, rows in R.items()}}
        (OUT / "B_eval.json").write_text(json.dumps(res, indent=1))       # save before secondary diagnostics
    res["criteria"] = criteria(res, tune)
    (OUT / "B_eval.json").write_text(json.dumps(res, indent=1)); print(json.dumps(res["criteria"], indent=1))


def criteria(res, tune):
    R = res["splits"]["test_in"]["rows"]; K = K_PRIMARY
    g1 = per_task(R["G1"], K)
    # amendment 5: the primary comparator is chosen by VALIDATION score (val_in, K = 8), never by test performance
    val_score = {m: tune[m][str(K)]["selected_val_score"] for m in CONV}
    best = min(val_score, key=val_score.get); bv = per_task(R[best], K)
    conv_test = {m: float(np.mean(per_task(R[m], K))) for m in CONV}
    out = {"K": K, "G1_mean_residual": float(np.mean(g1)), "best_conventional": best, "best_conventional_selected_by": "val_in score at K = 8",
           "best_conventional_val_score": val_score[best], "best_conventional_residual": conv_test[best],
           "conventional_test_residuals_for_reference": conv_test, "C1_mse_reduction_ge_80pct": float(np.mean(g1)) <= 0.20}
    # amendment 4: analytical / closed-form methods, reported separately from iterative optimisers
    for name in ("projected_gradient_step", "oracle_ls_rank_r"):
        a = [r["normalised_residual"] for r in R[name]]
        out[f"analytical_{name}_mean_residual"] = float(np.mean(a))
        out[f"analytical_{name}_minus_G1"] = paired_difference([a], [g1])
    if conv_test[best] < 1e-6:
        out["ceiling"] = "best conventional baseline at numerical precision: C2 / C3 not applicable"
    else:
        out["C2_residual_le_0.8x_best_conventional"] = float(np.mean(g1)) <= 0.8 * conv_test[best]
        d = paired_difference([bv], [g1]); out["C3_paired_ci_best_conv_minus_G1"] = d; out["C3_ci_excludes_zero"] = d["lo"] > 0
    if "metasgd" in R:
        d = paired_difference([per_task(R["metasgd"], K)], [g1]); out["C4_paired_ci_metasgd_minus_G1"] = d; out["C4_learned_correction_beyond_step_sizes"] = d["lo"] > 0
    if "G1_shuffled_support" in R:
        sh = float(np.mean([r["normalised_residual"] for r in R["G1_shuffled_support"]]))
        out["C5_shuffled_improvement"] = 1 - sh; out["C5_G1_improvement"] = 1 - float(np.mean(g1))
        out["C5_shuffling_halves_improvement"] = (1 - sh) <= 0.5 * (1 - float(np.mean(g1)))
    out["single_seed_limitation"] = "one meta-training seed: task-level CIs only; seed variance unmeasured"
    return out


# ---------------------------------------------------------------- Phase C
def stage_C_compare(steps=1500, meta_batch=8):
    env, model, space = setup(); lr0 = lr0_primary(); res = {"K": K_C}
    probe = tasks(env, "val_in", 16)
    gens = {}
    for mode in ("first", "second"):
        torch.manual_seed(0)
        g = UpdateGenerator(space, lr0, "G1", rule_dim=env.cfg.d); gens[mode] = g
        ck = OUT / "ckpt" / f"C_{mode}.pt"
        res[f"train_{mode}"] = L.meta_train_linear(env, model, space, g, lambda s, j: env.task("train", s * meta_batch + j), steps, K_C, DEV, lr=1e-3,
                                                    meta_batch=meta_batch, mode=mode, tau=env.cfg.tau, ckpt=ck, ckpt_every=25, resume=ck if ck.exists() else None)
        res[f"grad_comparison_at_end_{mode}"] = L.compare_meta_gradients(env, model, space, g, probe, K_C, DEV, env.cfg.tau)
        (OUT / "C_compare.json").write_text(json.dumps(res, indent=1))
    # equal compute: the first-order run's wall time buys the second-order run fewer steps
    t_so = res["train_second"]["wall_s"] / max(1, res["train_second"]["meta_steps"])
    res["equal_compute_second_order_steps"] = int(res["train_first"]["wall_s"] / t_so)
    torch.manual_seed(0); g = UpdateGenerator(space, lr0, "G1", rule_dim=env.cfg.d)
    res["train_second_equal_compute"] = L.meta_train_linear(env, model, space, g, lambda s, j: env.task("train", s * meta_batch + j),
                                                            res["equal_compute_second_order_steps"], K_C, DEV, lr=1e-3, meta_batch=meta_batch,
                                                            mode="second", tau=env.cfg.tau, ckpt=OUT / "ckpt" / "C_second_equal_compute.pt", ckpt_every=25)
    gens["second_equal_compute"] = g
    ts = tasks(env, "test_in", SIZES["test"])
    res["eval"] = {m: summarise(L.evaluate_linear(env, model, space, lambda g=gg: g, ts, [K_C, K_PRIMARY], DEV, env.cfg.tau)) for m, gg in gens.items()}
    (OUT / "C_compare.json").write_text(json.dumps(res, indent=1)); print(json.dumps(res["eval"], indent=1))


# ---------------------------------------------------------------- smoke and profile
def stage_smoke():
    """Every later stage at tiny size, into runs6c/smoke/ (results are not reported as findings)."""
    global OUT, SIZES
    OUT = ROOT / "runs6c" / "smoke"; (OUT / "ckpt").mkdir(parents=True, exist_ok=True); SIZES = {"val": 2, "test": 2}
    stage_B_overfit(steps=3)
    stage_B_tune()
    for v in VARIANTS:
        stage_B_train(v, steps=4, meta_batch=2)
    stage_B_train("G1", steps=6, meta_batch=2)                       # resumes from the 4-step checkpoint
    stage_B_eval()
    stage_C_compare(steps=3, meta_batch=2)
    print("smoke complete")


def stage_profile():
    env, model, space = setup(); t = env.task("val_in", 0); res = {"threads": torch.get_num_threads(), "methods": {}}
    for _ in range(3):                                                  # warm-up
        L.adapt_linear(model, space, UpdateGenerator(space, 1e-2, "G1", rule_dim=env.cfg.d), t["support"], 4, DEV)
    rules = {"LoRA_SGD": lambda: SGD(0.1), "LoRA_Adam": lambda: Adam(1e-2), "SGD_dense": lambda: DenseSGD(0.1), "Adam_dense": lambda: DenseAdam(1e-2),
             **{v: (lambda v=v: UpdateGenerator(space, 1e-2, v, rule_dim=env.cfg.d)) for v in VARIANTS}}
    for name, mk in rules.items():
        r = mk(); L.adapt_linear(model, space, r, t["support"], 2, DEV)
        ts = []
        for _ in range(5):
            t0 = time.process_time(); w0 = time.time(); _, lg = L.adapt_linear(model, space, r, t["support"], K_PRIMARY, DEV); ts.append((time.time() - w0, time.process_time() - t0))
        res["methods"][name] = {"K": K_PRIMARY, "wall_s": float(np.median([a for a, _ in ts])), "cpu_s": float(np.median([b for _, b in ts])),
                                "t_fwd_bwd": lg["t_fwd_bwd"], "t_rule": lg["t_rule"], "fwd": lg["fwd"], "bwd": lg["bwd"]}
    g = UpdateGenerator(space, 1e-2, "G1", rule_dim=env.cfg.d)
    L.meta_train_linear(env, model, space, g, lambda s, j: env.task("train", 9_000 + s * 8 + j), 3, K_PRIMARY, DEV, meta_batch=8)   # warm-up
    for mode, K in (("first", K_PRIMARY), ("first", 4), ("first", K_C), ("second", K_C), ("first", 16)):
        g = UpdateGenerator(space, 1e-2, "G1", rule_dim=env.cfg.d)
        c0 = time.process_time(); w0 = time.time()                      # timing WITHOUT the memory tracer
        lg = L.meta_train_linear(env, model, space, g, lambda s, j: env.task("train", 10_000 + s * 8 + j), 10, K, DEV, meta_batch=8, mode=mode)
        row = {"wall_s": (time.time() - w0) / 10, "cpu_s": (time.process_time() - c0) / 10, "adapt_fwd_per_step": lg["adapt_fwd"] / 10}
        tracemalloc.start()                                             # memory in a separate, traced pass
        L.meta_train_linear(env, model, space, g, lambda s, j: env.task("train", 11_000 + s * 8 + j), 2, K, DEV, meta_batch=8, mode=mode)
        row["peak_python_heap_MB"] = tracemalloc.get_traced_memory()[1] / 2 ** 20; tracemalloc.stop()
        res[f"meta_step_{mode}_K{K}"] = row
    res["max_rss_MB"] = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 2 ** 20
    res["task_generation_s"] = (lambda t0: (sum(1 for i in range(100) if env.task("train", 50_000 + i)), time.time() - t0)[1] / 100)(time.time())
    (OUT / "profile.json").write_text(json.dumps(res, indent=1)); print(json.dumps(res, indent=1))


if __name__ == "__main__":
    torch.set_num_threads(1)
    (OUT / "ckpt").mkdir(parents=True, exist_ok=True)
    stage = sys.argv[1]
    fn = {"validate": stage_validate, "smoke": stage_smoke, "profile": stage_profile, "B_overfit": stage_B_overfit, "B_tune": stage_B_tune,
          "B_eval": stage_B_eval, "C_compare": stage_C_compare, "B_train": lambda: stage_B_train(sys.argv[2])}[stage]
    ledger, cap = (CHECK_LEDGER, CHECK_CAP) if stage in CHECK_STAGES else (CPU_LEDGER, CPU_CAP)
    with CPUBudget(ledger, cap, f"task6c:{stage}" + "".join(f":{a}" for a in sys.argv[2:])):
        fn()
