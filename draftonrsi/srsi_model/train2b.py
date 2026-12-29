"""Task 2B training: same backbone and objective as Task 2, with a measured schedule.

    .venv/bin/python -m srsi_model.train2b --config configs/task2b.json --out runs2b/train [--resume ckpt]

Unchanged from Task 2: 409k-parameter LoopedReasoner (2 shared blocks, 16 loops), depth-
weighted deep supervision at 1, 2, 4, 8, 16, AdamW (0.9, 0.95), weight decay 0.05, gradient
clip 1.0, v2 train/instval split, training targets only from (base, train).
New: linear warm-up over 5% of the planned steps, cosine decay from peak to final lr;
episode-level validation about every 5 min (with validation loss); best checkpoint by
loop-16 exact episode accuracy, ties broken by loop-16 validation loss; resumable
checkpoints; stop rules (non-finite loss, sustained memory pressure, throughput stall, no
meaningful learning by 30 min); everything inside one aggregate GPU budget (budget.py).
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import random
import subprocess
import sys
import time
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch

from srsi_data.loader import ARCData, V2_ROOT
from srsi_model.budget import GPUBudget
from srsi_model.data import collate, token_budget_batches
from srsi_model.model import LoopedReasoner, ModelConfig, count_parameters
from srsi_model.train import (CREATED_BY, DATASET, batch_metrics, check_init, depth_weights, file_sha, load_samples,
                              loss_at)

ROOT = Path(__file__).resolve().parent.parent
VAL_DEPTHS = [1, 2, 4, 8, 16]


def mem_state():
    def sysctl(k):
        try:
            return subprocess.run(["sysctl", "-n", k], capture_output=True, text=True, timeout=5).stdout.strip()
        except Exception:
            return None
    lvl = sysctl("kern.memorystatus_vm_pressure_level")
    sw = sysctl("vm.swapusage") or ""
    used = None
    if "used =" in sw:
        used = float(sw.split("used =")[1].split("M")[0])
    return {"pressure_level": int(lvl) if lvl and lvl.isdigit() else None, "swap_used_MB": used}


def lr_at(step, cfg):
    P = cfg["planned_steps"]; warm = max(1, int(round(cfg["warmup_frac"] * P)))
    peak, final = cfg["lr"], cfg["final_lr"]
    if step < warm:
        return peak * (step + 1) / warm
    frac = min(1.0, (step - warm) / max(1, P - warm))
    return final + (peak - final) * 0.5 * (1 + math.cos(math.pi * frac))


@torch.no_grad()
def validate(model, val, val_uids_of_sample, canvas, device, max_tokens):
    """Episode-level validation on instval at loops 1, 2, 4, 8, 16 (shared metric definitions)."""
    model.eval()
    w = depth_weights(VAL_DEPTHS)
    per = {d: defaultdict(list) for d in VAL_DEPTHS}
    loss_sum = {d: 0.0 for d in VAL_DEPTHS}; cell_l = {d: 0.0 for d in VAL_DEPTHS}; size_l = {d: 0.0 for d in VAL_DEPTHS}
    n = 0
    for b in token_budget_batches(val, canvas, max_tokens):
        batch = collate([val[i] for i in b], canvas, device, dim_aware=model.cfg.dim_aware)
        outs = model(batch, 16, read_at=VAL_DEPTHS)
        for d in VAL_DEPTHS:
            l, lc, ls = loss_at(outs[d], batch)
            loss_sum[d] += l.item() * len(b); cell_l[d] += lc.item() * len(b); size_l[d] += ls.item() * len(b)
            m = batch_metrics(outs[d], batch)
            for j, i in enumerate(b):
                per[d][val_uids_of_sample[i]].append({k: float(v[j]) for k, v in m.items()})
        n += len(b)
    model.train()
    out = {}
    for d in VAL_DEPTHS:
        eps = per[d].values()
        out[f"exact_episode@{d}"] = float(np.mean([all(q["exact"] for q in e) for e in eps]))
        qs = [q for e in eps for q in e]
        for k in ("exact", "dims", "cell_pred", "cell_true_region", "exact_true_dims"):
            out[f"{k}_query@{d}"] = float(np.mean([q[k] for q in qs]))
        out[f"loss@{d}"] = loss_sum[d] / n; out[f"cell_loss@{d}"] = cell_l[d] / n; out[f"size_loss@{d}"] = size_l[d] / n
    out["loss_weighted"] = sum(w[d] * out[f"loss@{d}"] for d in VAL_DEPTHS)
    return out


def meaningful_learning(first, cur, rule):
    reasons = []
    if cur["exact_episode@16"] >= rule["min_exact_episode"]:
        reasons.append("exact_episode@16")
    if cur["exact_true_dims_query@16"] >= rule["min_exact_true_dims"]:
        reasons.append("exact_true_dims@16")
    if cur["dims_query@16"] - first["dims_query@16"] >= rule["min_dims_gain"]:
        reasons.append("dims gain")
    if cur["loss@16"] <= rule["max_loss_ratio"] * first["loss@16"]:
        reasons.append("loss@16 drop")
    return reasons


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--resume", default=None)
    args = ap.parse_args(argv)
    cfg = json.loads(Path(args.config).read_text())
    out = Path(args.out); out.mkdir(parents=True, exist_ok=True)
    with GPUBudget(ROOT / cfg["ledger"], cfg["budget_cap_s"], f"train2b:{out.name}") as budget:
        return run(cfg, out, args, budget)


def run(cfg, out, args, budget):
    t0 = time.time()
    deadline = t0 + min(cfg["train_seconds"], budget.remaining() - cfg["reserve_s"])
    torch.manual_seed(cfg["seed"]); random.seed(cfg["seed"]); np.random.seed(cfg["seed"])
    device = torch.device(cfg["device"])
    d = ARCData(V2_ROOT)
    assert d.manifest["dataset"] == DATASET
    split_file = ROOT / cfg["split_file"]
    train, _ = load_samples(d, split_file, "train")
    val, _ = load_samples(d, split_file, "instval")
    if cfg.get("subset"):  # tests only
        train, val = train[:cfg["subset"]], val[:cfg["subset"]]
    val_uid = [s[0] for s in val]
    canvas, depths = cfg["canvas"], cfg["depths"]
    mcfg = ModelConfig(**cfg["model"])
    model = LoopedReasoner(mcfg).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=cfg["lr"], weight_decay=cfg["weight_decay"], betas=(0.9, 0.95))
    w = depth_weights(depths)
    prov = {"dataset": DATASET, "manifest_sha256": file_sha(V2_ROOT / "manifest.json"), "created_by": CREATED_BY,
            "split_file_sha256": file_sha(split_file), "train_partition": ["base", "train"], "init": "scratch",
            "config": cfg, "script": "srsi_model.train2b"}
    state = {"step": 0, "epoch": 0, "batch_in_epoch": 0, "examples": 0, "tokens": 0, "best": None,
             "log": {"train": [], "val": [], "events": []}, "rng_epoch_state": None, "first_val": None,
             "learning_checked": False, "elapsed_before": 0.0}
    rng = random.Random(cfg["seed"])
    if args.resume:
        ck = torch.load(args.resume, map_location="cpu", weights_only=False)
        check_init(ck)
        model.load_state_dict(ck["model"]); opt.load_state_dict(ck["optimizer"])
        state = ck["train_state"]; rng.setstate(ck["rng_epoch_state"])
        torch.set_rng_state(ck["torch_rng"])
        prov["init"] = f"resume:{args.resume}"
        state["log"]["events"].append({"t": 0, "event": f"resumed from {args.resume} at step {state['step']}"})
    log = state["log"]
    log.setdefault("meta", {"n_params": count_parameters(model), "n_train_samples": len(train), "n_val_samples": len(val),
                            "n_val_episodes": len(set(val_uid)), "device": str(device)})

    def elapsed():
        return state["elapsed_before"] + time.time() - t0

    def save(path, with_opt=True):
        payload = {"model": model.state_dict(), "model_config": mcfg.__dict__, "provenance": prov, "step": state["step"]}
        if with_opt:
            payload.update(optimizer=opt.state_dict(), train_state={**state, "elapsed_before": elapsed()},
                           rng_epoch_state=state["rng_epoch_state"], torch_rng=torch.get_rng_state())
        torch.save(payload, path)

    def do_val(tag):
        v = validate(model, val, val_uid, canvas, device, cfg["max_tokens"])
        v.update({"step": state["step"], "t": round(elapsed(), 1), "examples": state["examples"], "tag": tag})
        log["val"].append(v)
        print("VAL", json.dumps({k: (round(x, 4) if isinstance(x, float) else x) for k, x in v.items()
                                 if "@16" in k or k in ("step", "t", "exact_episode@1", "loss_weighted")}), flush=True)
        key = (v["exact_episode@16"], -v["loss@16"])
        if state["best"] is None or key > tuple(state["best"]["key"]):
            state["best"] = {"key": list(key), "step": state["step"], "t": v["t"]}
            save(out / "best.pt", with_opt=False)
        save(out / "last.pt")
        for mark in cfg["snapshot_minutes"]:
            p = out / f"ckpt_{mark}min.pt"
            if elapsed() >= mark * 60 and not p.exists():
                save(p)
        budget.heartbeat()
        return v

    stop_reason = None
    step_times = []
    hi_pressure = 0
    next_val = (cfg["val_every_min"] * 60) if not log["val"] else log["val"][-1]["t"] + cfg["val_every_min"] * 60
    next_mem = 0.0
    if not log["val"]:
        do_val("step0")
    while stop_reason is None:
        if state["batch_in_epoch"] == 0:
            state["epoch"] += 1
            state["rng_epoch_state"] = rng.getstate()
        else:
            rng.setstate(state["rng_epoch_state"])
        batches = token_budget_batches(train, canvas, cfg["max_tokens"], rng=rng)
        for bi in range(state["batch_in_epoch"], len(batches)):
            if time.time() >= deadline:
                stop_reason = "deadline"; break
            ts = time.time()
            b = batches[bi]
            batch = collate([train[i] for i in b], canvas, device, dim_aware=model.cfg.dim_aware)
            for g in opt.param_groups:
                g["lr"] = lr_at(state["step"], cfg)
            outs = model(batch, max(depths), read_at=depths)
            loss = 0.0; parts = {}
            for dd in depths:
                l, lc, ls = loss_at(outs[dd], batch)
                loss = loss + w[dd] * l; parts[dd] = (lc, ls)
            if not torch.isfinite(loss):
                stop_reason = f"nonfinite loss at step {state['step']}"; break
            opt.zero_grad(set_to_none=True)
            loss.backward()
            gn = float(torch.nn.utils.clip_grad_norm_(model.parameters(), cfg["clip"]))
            if not math.isfinite(gn):
                stop_reason = f"nonfinite grad norm at step {state['step']}"; break
            opt.step()
            state["step"] += 1; state["batch_in_epoch"] = bi + 1
            state["examples"] += len(b); state["tokens"] += batch["n_tokens"]
            dt = time.time() - ts; step_times.append(dt)
            if state["step"] % cfg["log_every"] == 0 or state["step"] == 1:
                win = step_times[-cfg["log_every"]:]
                m = batch_metrics(outs[16], batch)
                row = {"step": state["step"], "epoch": state["epoch"], "t": round(elapsed(), 1),
                       "examples": state["examples"], "epochs_completed": round(state["examples"] / len(train), 3),
                       "loss": float(loss), "cell_loss@16": float(parts[16][0]), "size_loss@16": float(parts[16][1]),
                       "cell_loss": {k: float(v[0]) for k, v in parts.items()}, "size_loss": {k: float(v[1]) for k, v in parts.items()},
                       "lr": lr_at(state["step"] - 1, cfg), "grad_norm": gn,
                       "step_s": float(np.mean(win)), "samples_per_s": float(sum(len(batches[j]) for j in range(max(0, bi + 1 - len(win)), bi + 1)) / sum(win)),
                       "exact_batch@16": float(m["exact"].mean()), "mps_alloc_MB": torch.mps.current_allocated_memory() / 2 ** 20 if device.type == "mps" else None,
                       "mps_driver_MB": torch.mps.driver_allocated_memory() / 2 ** 20 if device.type == "mps" else None}
                log["train"].append(row)
                print(json.dumps({k: (round(x, 4) if isinstance(x, float) else x) for k, x in row.items() if not isinstance(x, dict)}), flush=True)
                # throughput stall: windowed mean far above the profiled step time
                if row["step_s"] > cfg["stall_factor"] * cfg["profiled_step_s"]:
                    log["events"].append({"t": row["t"], "event": f"slow window {row['step_s']:.2f}s"})
                    slow = [r for r in log["train"][-6:] if r["step_s"] > cfg["stall_factor"] * cfg["profiled_step_s"]]
                    if len(slow) >= 4:
                        stop_reason = "persistent throughput stall"; break
            if elapsed() >= next_mem:
                ms = mem_state(); ms["t"] = round(elapsed(), 1); log.setdefault("memory", []).append(ms)
                hi_pressure = hi_pressure + 1 if (ms["pressure_level"] or 1) >= 4 else 0
                if hi_pressure >= 3:
                    stop_reason = "severe sustained memory pressure"; break
                next_mem = elapsed() + 30
                budget.heartbeat()
            if elapsed() >= next_val:
                v = do_val("periodic")
                next_val = elapsed() + cfg["val_every_min"] * 60
                if state["first_val"] is None and v["t"] >= 4 * 60:
                    state["first_val"] = v
                if not state["learning_checked"] and v["t"] >= cfg["learning_check_min"] * 60 and state["first_val"]:
                    reasons = meaningful_learning(state["first_val"], v, cfg["learning_rule"])
                    state["learning_checked"] = True
                    log["events"].append({"t": v["t"], "event": "30-min learning check", "meaningful_by": reasons})
                    if not reasons:
                        stop_reason = "no meaningful learning by 30 min"; break
        else:
            state["batch_in_epoch"] = 0
            continue
        if stop_reason is None:
            break
    log["events"].append({"t": round(elapsed(), 1), "event": f"stop: {stop_reason}"})
    if not stop_reason.startswith("nonfinite"):
        do_val("final")
    log["summary"] = {"stop_reason": stop_reason, "steps": state["step"], "examples": state["examples"],
                      "epochs_completed": state["examples"] / len(train), "tokens": state["tokens"],
                      "train_wall_s": round(elapsed(), 1), "best": state["best"],
                      "median_step_s": float(np.median(step_times)) if step_times else None}
    (out / "log.json").write_text(json.dumps(log, indent=1))
    if (out / "best.pt").exists():
        log["summary"]["best_sha256"] = sha(out / "best.pt")
        (out / "log.json").write_text(json.dumps(log, indent=1))
    print("DONE", json.dumps(log["summary"]))
    return 0


if __name__ == "__main__":
    sys.exit(main())
