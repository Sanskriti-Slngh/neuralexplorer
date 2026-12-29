"""Task 6B verification runs (small; NOT meta-training). Ledgers in runs6b/.

    .venv/bin/python scripts/task6b.py gradcheck     # FD vs first- vs second-order numbers (CPU, float64 tiny model)
    .venv/bin/python scripts/task6b.py profile       # per-method adaptation time, fwd/bwd counts, generator overhead, peak memory
    .venv/bin/python scripts/task6b.py controlled    # positive-learning check on the known low-rank-solution task
    .venv/bin/python scripts/task6b.py overfit       # single-family (SHIFT) grid-learning overfit check
"""
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from scripts.task5e import build_inducer, file_sha, CKPT_5D, CKPT_5D_SHA  # noqa: E402
from scripts import task5f as F5  # noqa: E402
from srsi_meta import env as E  # noqa: E402
from srsi_meta.adapt import adapt, exact_rate, to_samples, edit_loss  # noqa: E402
from srsi_meta.controlled import Teacher, controlled_task  # noqa: E402
from srsi_meta.edits import EditSpace  # noqa: E402
from srsi_meta.generator import UpdateGenerator  # noqa: E402
from srsi_meta.meta import evaluate_rule, meta_train  # noqa: E402
from srsi_meta.rules import SGD, Adam  # noqa: E402
from srsi_meta.stats import hier_bootstrap, paired_difference  # noqa: E402
from srsi_model.budget import GPUBudget  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "runs6b"
ENC_5F = ROOT / "runs5f" / "ckpt" / "phaseB_final.pt"
CAPS = {"profile": 150, "controlled": 420, "controlled_v2": 420, "controlled_v3": 420, "overfit": 420, "controlled_v3_smoke": 60, "overfit_smoke": 60}
STAGE = sys.argv[1] if len(sys.argv) > 1 else ""
SMOKE = STAGE.endswith("_smoke")                                         # tiny end-to-end dry run of a stage
N = (lambda full, small: small if SMOKE else full)


def dev():
    return torch.device("mps" if torch.backends.mps.is_available() else "cpu")


def sync(d):
    if d.type == "mps":
        torch.mps.synchronize()


def mem(d):
    return torch.mps.driver_allocated_memory() / 2 ** 20 if d.type == "mps" else None


def model(d):
    assert file_sha(CKPT_5D) == CKPT_5D_SHA
    enc = torch.load(ENC_5F, map_location="cpu", weights_only=False)["encoder"]
    ind = build_inducer("5d", enc).to(d); ind.requires_grad_(False); ind.eval()
    return ind


class DenseSGD(SGD):
    dense = True


class DenseAdam(Adam):
    dense = True


def methods(sp, lr):
    return {"SGD_dense": DenseSGD(lr * 10), "Adam_dense": DenseAdam(lr), "LoRA_SGD": SGD(lr * 10), "LoRA_Adam": Adam(lr),
            "metasgd": UpdateGenerator(sp, lr, "metasgd"), "conv_blind": UpdateGenerator(sp, lr, "conv_blind"),
            "G0": UpdateGenerator(sp, lr, "G0"), "G1": UpdateGenerator(sp, lr, "G1")}


# ---------------------------------------------------------------- stages
def stage_gradcheck():
    from tests.tiny6b import tiny_inducer, tiny_task
    from tests.test_task6b_gradients import _J, _autograd, _fd, _probe_params
    cpu = torch.device("cpu"); ind = tiny_inducer(); sp = EditSpace(ind)
    gen = UpdateGenerator(sp, 1e-2, "G1", rule_dim=16).double(); task = tiny_task()
    res = {}
    meta_train(ind, sp, gen, lambda s, j: {**tiny_task(100 + s), "ret": []}, 2, 2, cpu, lr=5e-2, meta_batch=1)
    for K in (1, 2, 3):
        for name, p, idx in _probe_params(gen):
            fd = _fd(ind, sp, gen, task, K, p, idx)
            so = _autograd(ind, sp, gen, task, K, "second", p, idx)
            fo = _autograd(ind, sp, gen, task, K, "first", p, idx)
            res[f"K{K}|{name}{idx}"] = {"finite_difference": fd, "second_order": so, "first_order": fo,
                                         "rel_err_second": abs(so - fd) / max(1e-12, abs(fd)), "rel_err_first": abs(fo - fd) / max(1e-12, abs(fd))}
    (OUT / "gradcheck.json").write_text(json.dumps(res, indent=1)); print(json.dumps(res, indent=1))


def stage_profile():
    d = dev(); ind = model(d); sp = EditSpace(ind); L = E.Library(); rng = E._rng("6b-profile")
    t = time.time(); tasks = [E.make_task(L, L.classes["train"][i * 37 % 560], rng, 8, 16) for i in range(6)]
    res = {"task_generation_s_per_task": (time.time() - t) / 6, "mem_start_MB": mem(d), "methods": {}}
    for name, rule in methods(sp, 1e-3).items():
        adapt(ind, sp, rule, tasks[5]["support"], 2, d); sync(d)                 # warm-up (MPS kernel compilation)
        for K in (1, 4):
            ts, fb, ru = [], [], []
            for task in tasks[:3]:
                sync(d); t0 = time.time(); st, lg = adapt(ind, sp, rule, task["support"], K, d); sync(d)
                ts.append(time.time() - t0); fb.append(lg["t_fwd_bwd"]); ru.append(lg["t_rule"])
            res["methods"][f"{name}|K{K}"] = {"wall_s": float(np.median(ts)), "fwd_bwd_s": float(np.median(fb)), "rule_s": float(np.median(ru)),
                                             "fwd": lg["fwd"], "bwd": lg["bwd"], "support_episodes": lg["support_episodes"], "presentations": lg["presentations"],
                                             "mem_MB": mem(d)}
        print(name, json.dumps({k: round(v["wall_s"], 4) for k, v in res["methods"].items() if k.startswith(name + "|")}), flush=True)
    base = res["methods"]["LoRA_Adam|K4"]["wall_s"]
    res["generator_overhead_vs_LoRA_Adam_K4"] = {m: res["methods"][f"{m}|K4"]["wall_s"] / base for m in ("metasgd", "conv_blind", "G0", "G1")}
    for mode, K in (("first", 4), ("second", 2)):
        gen = UpdateGenerator(sp, 1e-3, "G1").to(d)
        task_fn = lambda s, j: {**tasks[(s + j) % 6], "ret": F5_ret(s, j)}
        try:
            meta_train(ind, sp, gen, task_fn, 1, K, d, meta_batch=4, mode=mode)       # warm-up
            sync(d); t0 = time.time(); m0 = mem(d)
            lg = meta_train(ind, sp, gen, task_fn, 3, K, d, meta_batch=4, mode=mode)
            sync(d); res[f"meta_step_{mode}_K{K}"] = {"s_per_meta_step": (time.time() - t0) / 3, "mem_before_MB": m0, "mem_after_MB": mem(d),
                                                      "adapt_fwd": lg["adapt_fwd"], "adapt_bwd": lg["adapt_bwd"], "outer_fwd": lg["outer_fwd"], "outer_bwd": lg["outer_bwd"]}
        except RuntimeError as e:
            res[f"meta_step_{mode}_K{K}"] = {"error": str(e)[:300]}
        print(mode, json.dumps(res[f"meta_step_{mode}_K{K}"]), flush=True)
    res["mem_end_MB"] = mem(d)
    (OUT / "profile.json").write_text(json.dumps(res, indent=1))


def F5_ret(s, j):
    rng = F5._rng("6b-ret", s, j)
    return [F5.make_single(rng, frozenset(), i % 4) for i in range(8)]


def stage_controlled():
    d = dev(); ind = model(d); sp = EditSpace(ind)
    from srsi_meta.controlled import TARGET
    res = {"target_matrix": TARGET, "teacher_rel_norm": 0.08, "trust_region_tau": 0.1}
    T = Teacher(sp, 0.08)
    val = [controlled_task(T, ind, d, 10_000 + i) for i in range(N(12, 2))]
    test = [controlled_task(T, ind, d, 20_000 + i) for i in range(N(40, 3))]
    K = 2
    res["known_solution_agreement"] = float(np.mean([np.mean(exact_rate(ind, sp, T.state(t["z"]), t["eval"], d)) for t in test[:8]]))
    res["known_solution_rel_norm"] = float(sp.rel_norms(T.state(test[0]["z"]))[T.l])
    res["known_solution_unchanged_by_projection"] = all(torch.equal(a, b) for a, b in zip(T.state(test[0]["z"])["B"], sp.project(T.state(test[0]["z"]), 0.1)["B"]))
    res["frozen_agreement_val"] = float(np.mean([np.mean(exact_rate(ind, sp, None, t["eval"], d)) for t in val]))
    lrs = {lr: float(np.mean(evaluate_rule(ind, sp, Adam(lr), val, K, d))) for lr in (1e-4, 1e-3, 3e-3, 1e-2, 3e-2)}
    lr0 = max(lrs, key=lambda x: (lrs[x], -x)); res["lora_adam_val"] = lrs; res["lr0"] = lr0
    gens = {v: UpdateGenerator(sp, lr0, v).to(d) for v in ("G1", "metasgd")}
    for v, g in gens.items():
        lg = meta_train(ind, sp, g, lambda s, j: controlled_task(T, ind, d, s * 8 + j), 600, K, d, lr=1e-3, meta_batch=4, log_every=25,
                        time_cap=N(150, 2))
        res[f"train_{v}"] = {k: lg[k] for k in ("meta_steps", "wall_s", "adapt_fwd", "adapt_bwd", "outer_fwd", "outer_bwd")} | {"curve": lg["curve"]}
        print(v, lg["meta_steps"], lg["wall_s"], lg["curve"][-1], flush=True)
        torch.save(g.state_dict(), OUT / f"{STAGE}_{v}_generator.pt")
    scores = {"frozen": evaluate_rule(ind, sp, None, test, 0, d), "LoRA_Adam": evaluate_rule(ind, sp, Adam(lr0), test, K, d)}
    for v, g in gens.items():
        scores[v] = evaluate_rule(ind, sp, g, test, K, d)
    res["test_exact_agreement"] = {k: hier_bootstrap([v]) for k, v in scores.items()}
    res["G1_minus_LoRA_Adam"] = paired_difference([scores["G1"]], [scores["LoRA_Adam"]])
    res["G1_minus_metasgd"] = paired_difference([scores["G1"]], [scores["metasgd"]])
    res["per_task_scores"] = scores
    torch.save({v: g.state_dict() for v, g in gens.items()}, OUT / f"{STAGE}_generators.pt")      # before any further diagnostic
    (OUT / f"{STAGE}.json").write_text(json.dumps(res, indent=1))
    l = T.l; cos = {}
    for name, rule in (("LoRA_Adam", Adam(lr0)), ("G1", gens["G1"])):
        cs = []
        for t in test[:16]:
            st, _ = adapt(ind, sp, rule, t["support"], K, d)
            dW = (st["B"][l] @ st["A"][l]).detach().flatten(); ts = T.dense(t["z"]).flatten()
            cs.append(float(torch.nn.functional.cosine_similarity(dW, ts, dim=0)))
        cos[name] = float(np.mean(cs))
    res["cos_edit_vs_true_delta"] = cos
    (OUT / f"{STAGE}.json").write_text(json.dumps(res, indent=1)); print(json.dumps({k: v for k, v in res.items() if not k.startswith("train_")}, indent=1))


def stage_overfit():
    d = dev(); ind = model(d); sp = EditSpace(ind); L = E.Library()
    fam = [c for c in L.classes["train"] if c.family == "SHIFT"]
    mk = lambda seed: {**E.make_task(L, fam[seed % len(fam)], E._rng("6b-overfit", seed), 8, 16), "ret": F5_ret(seed, 0)}
    val = [mk(50_000 + i) for i in range(N(8, 2))]; test = [mk(60_000 + i) for i in range(N(24, 3))]
    K = 4; res = {"family": [c.name for c in fam]}
    lrs = {lr: float(np.mean(evaluate_rule(ind, sp, Adam(lr), val, K, d))) for lr in (1e-4, 1e-3, 1e-2, 3e-2)}
    lr0 = max(lrs, key=lambda x: (lrs[x], -x)); res["lora_adam_val"] = lrs; res["lr0"] = lr0
    gen = UpdateGenerator(sp, lr0, "G1").to(d)
    lg = meta_train(ind, sp, gen, lambda s, j: mk(s * 4 + j), 600, K, d, lr=1e-3, meta_batch=4, log_every=25, time_cap=N(180, 2))
    res["train"] = {k: lg[k] for k in ("meta_steps", "wall_s", "adapt_fwd", "adapt_bwd", "outer_fwd", "outer_bwd")} | {"curve": lg["curve"]}
    scores = {"frozen": evaluate_rule(ind, sp, None, test, 0, d), "LoRA_Adam": evaluate_rule(ind, sp, Adam(lr0), test, K, d),
              "G1": evaluate_rule(ind, sp, gen, test, K, d)}
    res["test_exact"] = {k: hier_bootstrap([v]) for k, v in scores.items()}; res["per_task_scores"] = scores
    res["G1_minus_LoRA_Adam"] = paired_difference([scores["G1"]], [scores["LoRA_Adam"]])
    ret = [F5_ret(70_000 + i, 0) for i in range(N(8, 2))]
    res["retention_exact_after_edit"] = {}
    for name, rule in (("LoRA_Adam", Adam(lr0)), ("G1", gen)):
        r = []
        for t, R in zip(test[:N(8, 2)], ret):
            st, _ = adapt(ind, sp, rule, t["support"], K, d); st = {k: [x.detach() for x in v] for k, v in st.items()}
            r.append(np.mean(exact_rate(ind, sp, st, R, d)))
        res["retention_exact_after_edit"][name] = float(np.mean(r))
    res["retention_exact_unedited"] = float(np.mean([np.mean(exact_rate(ind, sp, None, R, d)) for R in ret]))
    torch.save(gen.state_dict(), OUT / f"{STAGE}_generator.pt")
    (OUT / f"{STAGE}.json").write_text(json.dumps(res, indent=1)); print(json.dumps({k: v for k, v in res.items() if k != "train"}, indent=1))


if __name__ == "__main__":
    OUT.mkdir(exist_ok=True)
    stage = sys.argv[1]
    if stage == "gradcheck":
        stage_gradcheck()
    else:
        with GPUBudget(OUT / f"gpu_ledger_{stage}.json", CAPS[stage], f"task6b:{stage}"):
            {"profile": stage_profile, "controlled": stage_controlled, "controlled_v2": stage_controlled, "controlled_v3": stage_controlled,
             "overfit": stage_overfit, "controlled_v3_smoke": stage_controlled, "overfit_smoke": stage_overfit}[stage]()
