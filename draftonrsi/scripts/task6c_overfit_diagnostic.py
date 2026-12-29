"""Diagnostic (forward only, CPU): why the Task 6C fixed-task overfit check failed (runs6c/ckpt/B_overfit.pt)."""
import json, sys
from pathlib import Path
import torch
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from srsi_model.budget import CPUBudget
from scripts.task6c import setup, DEV
from srsi_meta import linear as L
from srsi_meta.generator import UpdateGenerator
with CPUBudget(Path("runs6c/cpu_ledger_checks.json"), 300, "task6c:overfit_diagnostic"):
    torch.set_num_threads(1); env, model, space = setup(); t = env.task("train", 0)
    g = UpdateGenerator(space, 1e-2, "G1", rule_dim=env.cfg.d, log_components=True)
    g.load_state_dict(torch.load("runs6c/ckpt/B_overfit.pt", weights_only=False)["gen"]); outs = []; pre = []
    h1 = g.coord_out.register_forward_hook(lambda m, i, o: outs.append(o.detach()))
    h2 = g.film.register_forward_hook(lambda m, i, o: pre.append(o.detach()))
    st, lg = L.adapt_linear(model, space, g, t["support"], 8, DEV); h1.remove(); h2.remove()
    o = torch.cat(outs).abs(); fm = torch.cat(pre)
    log = json.load(open("runs6c/B_overfit.json"))["log"]["curve"]
    res = {"output_abs": {n: {"median": float(o[:, j].median()), "max": float(o[:, j].max()), "share_gt_3": float((o[:, j] > 3).double().mean())}
                          for j, n in ((0, "o1_step_modulation"), (1, "o2_learned_residual"))},
           "film_gain_abs_max": float(fm.abs().max()), "film_weight_norm": float(g.film.weight.norm()),
           "log_alpha": g.log_alpha.tolist(), "log_sigma": g.log_sigma.tolist(),
           "per_step_components": lg["components"],
           "group_grad_norm_trajectory": [{"step": c["step"], **c["group_grad_norms"]} for c in log],
           "final_metrics": L.edit_metrics(env, t, L.dense_of(space, st))}
    json.dump(res, open("runs6c/overfit_diagnostic.json", "w"), indent=1)
    print(json.dumps({k: res[k] for k in ("output_abs", "film_gain_abs_max", "film_weight_norm")}, indent=1))
