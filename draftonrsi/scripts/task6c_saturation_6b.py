"""Diagnostic (forward only, CPU): output saturation of the Task 6B grid generators (runs6b checkpoints)."""
import json, sys
from pathlib import Path
import torch
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from srsi_model.budget import CPUBudget
from srsi_meta import env as E
from srsi_meta.adapt import adapt
from srsi_meta.edits import EditSpace
from srsi_meta.generator import UpdateGenerator
from scripts.task6b import model
with CPUBudget(Path("runs6c/cpu_ledger_checks.json"), 300, "task6c:saturation_6b_diagnostic"):
    torch.set_num_threads(1); d = torch.device("cpu"); ind = model(d); sp = EditSpace(ind); L = E.Library(); res = {}
    fam = [c for c in L.classes["train"] if c.family == "SHIFT"]
    for name, path, lr0 in (("6b_overfit_G1", "runs6b/overfit_generator.pt", json.load(open("runs6b/overfit.json"))["lr0"]),
                            ("6b_controlled_v3_G1", "runs6b/controlled_v3_G1_generator.pt", json.load(open("runs6b/controlled_v3.json"))["lr0"])):
        g = UpdateGenerator(sp, lr0, "G1"); g.load_state_dict(torch.load(path, map_location="cpu", weights_only=False)); outs = []
        h = g.coord_out.register_forward_hook(lambda m, i, o: outs.append(o.detach()))
        adapt(ind, sp, g, E.make_task(L, fam[0], E._rng("6c-sat"), 4, 1)["support"], 2, d); h.remove()
        o = torch.cat(outs).abs()
        res[name] = {"median_abs_o1": float(o[:, 0].median()), "median_abs_o2": float(o[:, 1].median()),
                     "share_saturated_o1": float((o[:, 0] > 3).double().mean()), "share_saturated_o2": float((o[:, 1] > 3).double().mean()),
                     "film_weight_norm": float(g.film.weight.norm())}
    json.dump(res, open("runs6c/saturation_6b_diagnostic.json", "w"), indent=1); print(json.dumps(res, indent=1))
