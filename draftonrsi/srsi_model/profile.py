"""Profile memory, throughput and runtime at 1, 2, 4, 8, 16 loops (training step and inference).

    .venv/bin/python -m srsi_model.profile --device mps --out runs/profile.json --seconds 240
MPS exposes no peak-memory counter; 'alloc_after_fwd' (current allocation right after the
forward pass, before backward) approximates peak activation memory.
"""
import argparse
import json
import os
import random
import signal
import time
from pathlib import Path

import torch

from srsi_data.loader import ARCData, V2_ROOT
from srsi_model.data import collate, token_budget_batches
from srsi_model.model import LoopedReasoner, ModelConfig, count_parameters
from srsi_model.train import depth_weights, load_samples, loss_at

ROOT = Path(__file__).resolve().parent.parent


def sync(dev):
    if dev.type == "mps":
        torch.mps.synchronize()
    elif dev.type == "cuda":
        torch.cuda.synchronize()


def mem(dev):
    if dev.type == "mps":
        return torch.mps.current_allocated_memory(), torch.mps.driver_allocated_memory()
    if dev.type == "cuda":
        return torch.cuda.memory_allocated(), torch.cuda.max_memory_allocated()
    return 0, 0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--device", default="mps")
    ap.add_argument("--out", required=True)
    ap.add_argument("--seconds", type=int, default=240)
    ap.add_argument("--max-tokens", type=int, nargs="+", default=[8192, 16384])
    ap.add_argument("--reps", type=int, default=4)
    args = ap.parse_args()
    signal.signal(signal.SIGALRM, lambda *a: os._exit(3)); signal.alarm(args.seconds)
    t_start = time.time()
    dev = torch.device(args.device)
    d = ARCData(V2_ROOT)
    samples, _ = load_samples(d, ROOT / "configs/backbone_splits_v2.json", "train")
    model = LoopedReasoner(ModelConfig()).to(dev)
    opt = torch.optim.AdamW(model.parameters(), lr=1e-4)
    res = {"device": str(dev), "n_params": count_parameters(model), "rows": []}
    rng = random.Random(0)
    for mt in args.max_tokens:
        batches = token_budget_batches(samples, 10, mt, rng=rng)
        bs = [collate([samples[i] for i in b], 10, dev, dim_aware=model.cfg.dim_aware) for b in batches[:args.reps + 1]]
        for loops in (1, 2, 4, 8, 16):
            depths = [x for x in (1, 2, 4, 8, 16) if x <= loops]
            w = depth_weights(depths)
            times, inf_times, toks, a_fwd = [], [], [], []
            for k, b in enumerate(bs):
                sync(dev); t = time.time()
                outs = model(b, loops, read_at=depths)
                loss = sum(w[x] * loss_at(outs[x], b)[0] for x in depths)
                sync(dev); a_fwd.append(mem(dev)[0])
                opt.zero_grad(); loss.backward(); opt.step(); sync(dev)
                if k:  # first batch = warm-up
                    times.append(time.time() - t); toks.append(b["n_tokens"])
                with torch.no_grad():
                    sync(dev); t = time.time(); model(b, loops); sync(dev)
                    if k:
                        inf_times.append(time.time() - t)
                del outs, loss
            alloc, driver = mem(dev)
            row = {"max_tokens": mt, "loops": loops, "train_step_s": sum(times) / len(times),
                   "train_tokens_per_s": sum(toks) / sum(times), "train_samples_per_s": None,
                   "infer_s": sum(inf_times) / len(inf_times), "infer_tokens_per_s": sum(toks) / sum(inf_times),
                   "alloc_after_fwd_MB": max(a_fwd) / 2 ** 20, "driver_MB": driver / 2 ** 20,
                   "tokens_per_batch": sum(toks) / len(toks), "samples_per_batch": sum(len(x) for x in batches[1:args.reps + 1]) / args.reps}
            row["train_samples_per_s"] = row["samples_per_batch"] / row["train_step_s"]
            res["rows"].append(row)
            print(json.dumps({k: (round(v, 4) if isinstance(v, float) else v) for k, v in row.items()}), flush=True)
            if dev.type == "mps":
                torch.mps.empty_cache()
    res["wall_s"] = round(time.time() - t_start, 1)
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(res, indent=1))
    print("wall", res["wall_s"])


if __name__ == "__main__":
    main()
