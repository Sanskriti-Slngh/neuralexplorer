"""Task 6C-T POST-HOC checks (after all preregistered stages; reported as post hoc; no preregistered result is changed).

1. equal_wall_sensitivity  the preregistration text quoted G1 = 3.41 ms (first profile run); the committed profile the
                           evaluation used says 3.97 ms, giving 50 / 60 equal-wall-clock updates. Re-evaluate at the
                           quoted ~44 (LoRA-Adam) and ~51 (Adam_dense) updates, lr as in the evaluation (nearest tuned K).
2. g0_factor_norms         G0's learned factor updates are non-zero while its edit B.A is ~0: per-factor norms of A - A0
                           and B after K = 8 on test_in tasks (tests the hypothesis that G0 moves A but leaves B ~ 0).
3. pilot_checkpoint_sensitivity
                           metasgd and conv_blind's full meta-objective rose during the 1,500-step main runs. Their
                           300-step PILOT checkpoints are scored on test_in (K = 8) with paired CIs against main G1, as a
                           check of how much C4's margin depends on that degradation. Selection is not revisited.
Charges runs6ct/cpu_ledger_checks.json. Output: runs6ct/posthoc.json.
"""
import json
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from scripts import task6c as T6, task6ct as CT  # noqa: E402
from srsi_meta import linear as L, transfer as X  # noqa: E402
from srsi_meta.stats import paired_difference  # noqa: E402
from srsi_model.budget import CPUBudget  # noqa: E402

OUT = CT.OUT


def main():
    env, model, space = CT.setup(); tune = json.loads((OUT / "B_tune.json").read_text())["by_method"]; res = {}
    # 1
    res["equal_wall_sensitivity"] = {}
    for split in ("test_in", "test_out", "test_unstr"):
        ts = T6.tasks(env, split, CT.N["test"]); row = {}
        for name, Kw in (("LoRA_Adam", 44), ("Adam_dense", 51)):
            lr = tune[name][str(min(CT.KS[1:], key=lambda k: abs(k - Kw)))]["selected"]
            rows = L.evaluate_linear(env, model, space, (lambda lr=lr, cls=T6.CONV[name]: cls(lr)), ts, [Kw], CT.DEV, env.cfg.tau)
            row[f"{name}_K{Kw}"] = T6.summarise(rows)[str(Kw)] if str(Kw) in T6.summarise(rows) else T6.summarise(rows)
        res["equal_wall_sensitivity"][split] = row
    # 2
    g0 = CT.load(space, "G0", env.cfg.d); g0.log_components = False
    ts = T6.tasks(env, "test_in", 20); fn = []
    for t in ts:
        with torch.enable_grad():
            st, _ = L.adapt_linear(model, space, g0, t["support"], CT.K, CT.DEV, tau=env.cfg.tau)
        A, B = st["A"][0].detach(), st["B"][0].detach()
        fn.append({"task": t["i"], "A_minus_A0_norm": float((A - space.A0[0]).norm()), "A0_norm": float(space.A0[0].norm()),
                   "B_norm": float(B.norm()), "edit_rel_norm": float((B @ A).norm() / env.W0.norm())})
    res["g0_factor_norms"] = {"rows": fn, "mean": {k: float(np.mean([r[k] for r in fn])) for k in fn[0] if k != "task"}}
    # 3
    ts = T6.tasks(env, "test_in", CT.N["test"])
    g1 = CT.load(space, "G1", env.cfg.d)
    base = T6.per_task(L.evaluate_linear(env, model, space, lambda: g1, ts, [CT.K], CT.DEV, env.cfg.tau), CT.K)
    pc = {"G1_main_test_in_K8_mean": float(np.mean(base))}
    for v in ("metasgd", "conv_blind"):
        for mlr in CT.META_LRS:
            g = CT.gen(space, v, env.cfg.d, CT.lr0())
            g.load_state_dict(torch.load(OUT / "ckpt" / f"pilot_{v}_{mlr}.pt", weights_only=False)["gen"])
            r = T6.per_task(L.evaluate_linear(env, model, space, lambda g=g: g, ts, [CT.K], CT.DEV, env.cfg.tau), CT.K)
            pc[f"{v}_pilot_{mlr}"] = {"test_in_K8_mean": float(np.mean(r)), "minus_G1_main": paired_difference([r], [base])}
    res["pilot_checkpoint_sensitivity"] = pc
    (OUT / "posthoc.json").write_text(json.dumps(res, indent=1)); print(json.dumps(res, indent=1)[:4000])


if __name__ == "__main__":
    torch.set_num_threads(1)
    with CPUBudget(CT.CHECK_LEDGER, CT.CHECK_CAP, "task6ct:posthoc"):
        main()
