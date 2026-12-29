"""Forward-only ablation of trained Phase 4 checkpoints (check ledger): how much of the fixed-task recovery comes from
the learned step sizes alone vs the internal network's outputs (o1 = step modulation, o2 = learned residual)."""
import json, sys
from pathlib import Path
import torch
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from srsi_model.budget import CPUBudget
from scripts.task6cr import CONFIGS, K, DEV, build, setup
from srsi_meta import linear as L
OUT = Path(__file__).resolve().parent.parent / "runs6cr"
with CPUBudget(OUT / "cpu_ledger_checks.json", 300, "task6cr:ablation_forward_only"):
    torch.set_num_threads(1); env, model, space, task = setup(); res = {}
    for cfg in "ABCD":
        variant, stab, _ = CONFIGS[cfg]
        g = build(space, variant, stab, env.cfg.d); g.load_state_dict(torch.load(OUT / "ckpt" / f"P4_{cfg}.pt", weights_only=False)["gen"])
        res[cfg] = {}
        for name, cols in (("full", ()), ("no_learned_residual_o2", (1,)), ("no_step_modulation_o1", (0,)), ("step_sizes_only", (0, 1))):
            h = g.coord_out.register_forward_hook(lambda m, i, o, cols=cols: o.index_fill(1, torch.tensor(list(cols), dtype=torch.long), 0.0) if cols else o)
            st, _ = L.adapt_linear(model, space, g, task["support"], K, DEV, tau=env.cfg.tau); h.remove()
            res[cfg][name] = L.edit_metrics(env, task, L.dense_of(space, st))
        print(cfg, {k: round(v["normalised_residual"], 4) for k, v in res[cfg].items()})
    json.dump(res, open(OUT / "ablation.json", "w"), indent=1)
