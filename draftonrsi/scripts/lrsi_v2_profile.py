"""V1 step 1: measure the REAL V2 workload before training (ARC-Mini base, S1-initialised trunk, encoder + trunk trained jointly,
bf16 on CUDA): seconds per optimiser step, peak GPU memory and hold-one-pair-out examples drawn per second (dataset coverage),
per batch size; and the cost of one probe. Nothing is kept; writes <out>/profile.json. Ledger-guarded.

  python scripts/lrsi_v2_profile.py --out runs_lrsi/v2/v1 --device cuda --arcmini-root data/arcmini_v3 \
      --ledger runs_lrsi/v2/gpu_ledger.jsonl --cap-s 2700
"""
import argparse
import contextlib
import json
import sys
import time
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from srsi_lrsi import budget  # noqa: E402
from srsi_lrsi import v2 as V  # noqa: E402
from srsi_lrsi.sources import ARCMINI_ROOT  # noqa: E402


def sync(dev):
    if str(dev).startswith("cuda"):
        torch.cuda.synchronize()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--arcmini-root", default=str(ARCMINI_ROOT))
    ap.add_argument("--init-path", default=str(ROOT / "runs_lrsi" / "s1" / "base.pt"))
    ap.add_argument("--batches", default="64,128,256,512")
    ap.add_argument("--warm", type=int, default=20)
    ap.add_argument("--timed", type=int, default=40)
    ap.add_argument("--bf16", default="true")
    ap.add_argument("--ledger", default=None)
    ap.add_argument("--cap-s", type=float, default=None)
    ap.add_argument("--reserve-s", type=float, default=420.0)
    a = ap.parse_args()
    bf16 = a.bf16.lower() in ("1", "true", "yes")
    guard = budget.guarded("v2_v1_profile", a.ledger, a.cap_s, a.reserve_s, power_check=False) if a.ledger else contextlib.nullcontext({})
    with guard as extra:
        tasks = V.load_arcmini(a.arcmini_root, "base")
        val = V.load_arcmini(a.arcmini_root, "base_val")
        n_pairs = sum(len(t.pairs) for t in tasks)
        res = {"device": torch.cuda.get_device_name(0) if a.device == "cuda" else a.device, "torch": torch.__version__, "bf16": bf16,
               "n_train_tasks": len(tasks), "n_train_pairs": n_pairs, "runs": []}
        out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
        best = None
        for B in [int(x) for x in a.batches.split(",")]:
            cfg = V.V2Config(batch31=B, max_batch=B, bf16=bf16)
            if a.device == "cuda":
                torch.cuda.empty_cache(); torch.cuda.reset_peak_memory_stats()
            try:
                tr = V.V2Trainer(cfg, tasks, out / "_profile", device=a.device, init_from=a.init_path)
                for _ in range(a.warm):
                    tr.train_step()
                sync(a.device)
                d0, t0 = tr.n_drawn, time.perf_counter()
                for _ in range(a.timed):
                    tr.train_step()
                sync(a.device)
                dt = time.perf_counter() - t0
                r = {"batch": B, "s_per_step": round(dt / a.timed, 4), "examples_per_s": round((tr.n_drawn - d0) / dt, 1),
                     "examples_per_step": round((tr.n_drawn - d0) / a.timed, 2),
                     "passes_per_hour": round((tr.n_drawn - d0) / dt * 3600 / n_pairs, 3),
                     "peak_gb": round(torch.cuda.max_memory_allocated() / 2**30, 2) if a.device == "cuda" else None}
                ok = r["peak_gb"] is None or r["peak_gb"] <= 16.0          # preregistered: peak <= 16 GB of the 24 GB card
                if ok and (best is None or r["examples_per_s"] > best["examples_per_s"]):
                    best = r
                del tr
            except torch.cuda.OutOfMemoryError:
                r = {"batch": B, "oom": True}
            res["runs"].append(r); print(json.dumps(r), flush=True)
            if a.device == "cuda":
                torch.cuda.empty_cache()
        tr = V.V2Trainer(V.V2Config(batch31=best["batch"], max_batch=best["batch"], bf16=bf16), tasks, out / "_profile", device=a.device,
                         init_from=a.init_path)
        tr.train_step()
        fam = V.probe_items(tasks, 16, 20270101); hv = V.probe_items(val, 16, 20270102)
        t0 = time.perf_counter()
        V.make_probe_fn(fam, hv, tasks, 16)(tr)
        sync(a.device)
        res["probe_s_per_16_items_each_3_modes"] = round(time.perf_counter() - t0, 1)
        res["chosen_batch"] = best["batch"]
        (out / "profile.json").write_text(json.dumps(res, indent=1))
        print(json.dumps({k: res[k] for k in ("chosen_batch", "probe_s_per_16_items_each_3_modes")}), flush=True)
        extra.update(chosen_batch=res["chosen_batch"])


if __name__ == "__main__":
    main()
