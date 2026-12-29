import sys, json, torch, numpy as np
sys.path.insert(0, ".")
from scripts.task6b import model, dev, F5_ret
from srsi_meta.edits import EditSpace
from srsi_meta.adapt import exact_rate
from srsi_model.budget import GPUBudget
from pathlib import Path
with GPUBudget(Path("runs6b/gpu_ledger_probe.json"), 60, "task6b:sensitivity_probe"):
    d = dev(); ind = model(d); sp = EditSpace(ind)
    eps = [e for s in range(6) for e in F5_ret(80_000 + s, 0)]                  # 48 familiar episodes
    from srsi_meta.adapt import to_samples
    from srsi_model.model import decode
    base = exact_rate(ind, sp, None, eps, d)
    g = torch.Generator().manual_seed(7); res = {}
    for l, name in enumerate(sp.names):
        o, i = sp.shapes[l]
        for r in (0.05, 0.1, 0.2):
            ch = []
            for rep in range(3):
                a = torch.randn(4, i, generator=g); b = torch.randn(o, 4, generator=g); M = b @ a
                st = sp.zeros(); st["A"][l] = a.to(d); st["B"][l] = (b * (r * sp.wnorm[l] / float(M.norm()))).to(d)
                ok = exact_rate(ind, sp, st, eps, d)          # still correct on the familiar rule?
                ch.append(1 - np.mean(ok))
            res[f"{name}|{r}"] = float(np.mean(ch))
    print("base exact", np.mean(base))
    for k, v in sorted(res.items(), key=lambda x: -x[1])[:12]: print(k, round(v, 3))
    json.dump({"base_exact": float(np.mean(base)), "fraction_broken": res}, open("runs6b/sensitivity_probe.json", "w"), indent=1)
