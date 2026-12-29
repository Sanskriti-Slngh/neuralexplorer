"""Task 2B profiling on the selected hardware (counts against the aggregate GPU budget).

Measures, for the exact training configuration (configs/task2b.json): training step time
over real training batches, one instval validation pass, and memory. Writes
runs2b/profile.json with the planned step count for the learning-rate schedule.
"""
import json
import random
import sys
import time
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from srsi_data.loader import ARCData, V2_ROOT  # noqa: E402
from srsi_model.budget import GPUBudget  # noqa: E402
from srsi_model.data import collate, token_budget_batches  # noqa: E402
from srsi_model.model import LoopedReasoner, ModelConfig  # noqa: E402
from srsi_model.train import depth_weights, load_samples, loss_at  # noqa: E402
from srsi_model.train2b import mem_state, validate  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent


def main(n_steps=40):
    cfg = json.loads((ROOT / "configs/task2b.json").read_text())
    with GPUBudget(ROOT / cfg["ledger"], cfg["budget_cap_s"], "profile2b") as budget:
        t_start = time.time()
        dev = torch.device(cfg["device"])
        d = ARCData(V2_ROOT)
        split = ROOT / cfg["split_file"]
        train, _ = load_samples(d, split, "train")
        val, _ = load_samples(d, split, "instval")
        torch.manual_seed(123)
        model = LoopedReasoner(ModelConfig(**cfg["model"])).to(dev)
        opt = torch.optim.AdamW(model.parameters(), lr=1e-4, weight_decay=cfg["weight_decay"])
        w = depth_weights(cfg["depths"])
        batches = token_budget_batches(train, cfg["canvas"], cfg["max_tokens"], rng=random.Random(7))
        times, samples, toks = [], [], []
        mem0 = mem_state()
        for k, b in enumerate(batches[:n_steps]):
            torch.mps.synchronize(); ts = time.time()
            batch = collate([train[i] for i in b], cfg["canvas"], dev)
            outs = model(batch, 16, read_at=cfg["depths"])
            loss = sum(w[x] * loss_at(outs[x], batch)[0] for x in cfg["depths"])
            opt.zero_grad(); loss.backward(); torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0); opt.step()
            torch.mps.synchronize()
            if k >= 5:
                times.append(time.time() - ts); samples.append(len(b)); toks.append(batch["n_tokens"])
        driver = torch.mps.driver_allocated_memory() / 2 ** 20
        torch.mps.synchronize(); tv = time.time()
        validate(model, val, [s[0] for s in val], cfg["canvas"], dev, cfg["max_tokens"])
        torch.mps.synchronize(); val_s = time.time() - tv
        n_batches_epoch = len(batches)
        step_s = float(np.median(times))
        prof = {"device": "Apple M5 GPU (PyTorch MPS)", "torch": torch.__version__, "steps_timed": len(times),
                "median_step_s": step_s, "mean_step_s": float(np.mean(times)), "p90_step_s": float(np.percentile(times, 90)),
                "samples_per_s": float(sum(samples) / sum(times)), "tokens_per_s": float(sum(toks) / sum(times)),
                "batches_per_epoch": n_batches_epoch, "samples_per_epoch": len(train),
                "val_pass_s": val_s, "mps_driver_MB": driver, "memory_before": mem0, "memory_after": mem_state()}
        # plan: training wall = train_seconds; validation every val_every_min (+ step0 + final)
        T = cfg["train_seconds"]
        n_val = int(T // (cfg["val_every_min"] * 60)) + 2
        prof["planned_steps"] = int((T - n_val * (val_s + 1.0)) / float(np.mean(times)))
        prof["planned_epochs"] = prof["planned_steps"] / n_batches_epoch
        prof["wall_s"] = round(time.time() - t_start, 1)
        (ROOT / "runs2b/profile.json").write_text(json.dumps(prof, indent=1))
        print(json.dumps(prof, indent=1))


if __name__ == "__main__":
    main()
