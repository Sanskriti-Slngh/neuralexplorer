import sys, json, torch, numpy as np
sys.path.insert(0, ".")
from pathlib import Path
from scripts.task6b import model, dev, DenseAdam
from srsi_meta.edits import EditSpace
from srsi_meta.controlled import Teacher, controlled_task
from srsi_meta.adapt import adapt, exact_rate, edit_loss, to_samples
from srsi_meta.rules import Adam
from srsi_model.budget import GPUBudget
with GPUBudget(Path("runs6b/gpu_ledger_diag.json"), 120, "task6b:controlled_learnability"):
    d = dev(); ind = model(d); sp = EditSpace(ind); T = Teacher(sp, 0.08)
    tasks = [controlled_task(T, ind, d, 20_000 + i) for i in range(6)]          # = the first 6 controlled_v3 test tasks
    res = {}
    for name, mk in (("LoRA_Adam_1e-3", lambda: Adam(1e-3)), ("LoRA_Adam_1e-2", lambda: Adam(1e-2)), ("Dense_Adam_1e-3", lambda: DenseAdam(1e-3))):
        for K in (2, 16, 64, 256):
            sup, ev, cs = [], [], []
            for t in tasks:
                st, _ = adapt(ind, sp, mk(), t["support"], K, d)
                st = {k: [x.detach() for x in v] for k, v in st.items()}
                sup.append(np.mean(exact_rate(ind, sp, st, t["support"], d))); ev.append(np.mean(exact_rate(ind, sp, st, t["eval"], d)))
                dW = sp.dense(st)[T.l].flatten(); cs.append(float(torch.nn.functional.cosine_similarity(dW, T.dense(t["z"]).flatten(), dim=0)))
            res[f"{name}|K{K}"] = {"support_exact": float(np.mean(sup)), "eval_exact": float(np.mean(ev)), "cos_target": float(np.mean(cs))}
            print(name, K, {k: round(v, 3) for k, v in res[f"{name}|K{K}"].items()}, flush=True)
    res["frozen_eval"] = float(np.mean([np.mean(exact_rate(ind, sp, None, t["eval"], d)) for t in tasks]))
    res["oracle_eval"] = float(np.mean([np.mean(exact_rate(ind, sp, T.state(t["z"]), t["eval"], d)) for t in tasks]))
    json.dump(res, open("runs6b/controlled_learnability.json", "w"), indent=1); print("frozen", res["frozen_eval"], "oracle", res["oracle_eval"])
