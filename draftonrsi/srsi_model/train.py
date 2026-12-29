"""Backbone training on the ARC-Mini base partition (Task 2 pilot). No halting, no RSI.

    .venv/bin/python -m srsi_model.train --config configs/pilot.json --out runs/pilot

Only ("base", "train") targets are used, through ARCData.training_targets(). The split of
base/train into a training subset and an instance-level validation subset comes from a
uid-list file made by scripts/make_backbone_splits.py.

Deep supervision: the loss is a weighted sum over read-out depths D (default 1,2,4,8,16)
with weights proportional to depth, so the deepest loop carries the largest weight (16/31)
and the later loops cannot be ignored because earlier read-outs are supervised.

Hard limits: --minutes is a wall-clock training deadline checked every step; a SIGALRM
watchdog kills the process 120 s after it. Checkpoints record their provenance; --init
refuses any checkpoint not produced by this pipeline on dataset srsi-arctgi-v2.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import random
import signal
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from srsi_data.loader import ARCData, V2_ROOT
from srsi_model.data import collate, episode_samples, token_budget_batches
from srsi_model.model import LoopedReasoner, ModelConfig, count_parameters, decode

ROOT = Path(__file__).resolve().parent.parent
DATASET = "srsi-arctgi-v2"
CREATED_BY = "srsi_model.train/v1"


# ---------------------------------------------------------------- loss + metrics
def depth_weights(depths):
    w = np.array(depths, float)
    return dict(zip(depths, w / w.sum()))


def loss_at(out, batch):
    cells, hl, wl = out
    cell = F.cross_entropy(cells.reshape(-1, cells.shape[-1]), batch["target_cells"].reshape(-1), ignore_index=-100)
    size = F.cross_entropy(hl, batch["target_h"]) + F.cross_entropy(wl, batch["target_w"])
    return cell + 0.5 * size, cell.detach(), size.detach()


@torch.no_grad()
def batch_metrics(out, batch):
    """Per-sample metrics with the srsi_data.metrics definitions (exact, dims, cell_pred,
    cell_true_region, exact_true_dims). True dimensions are used here only, at scoring."""
    cells, hl, wl = out
    C = batch["canvas_side"]
    H = hl[:, :C].argmax(-1); W = wl[:, :C].argmax(-1)          # predicted size - 1
    th, tw = batch["target_h"], batch["target_w"]
    dim_ok = (H == th) & (W == tw)
    t = batch["target_cells"]; m = t != -100
    eq = (cells.argmax(-1) == t) & m
    n = m.sum((1, 2)).float()
    r = torch.arange(C, device=t.device)
    inside = (r[None, :, None] <= torch.minimum(H, th)[:, None, None]) & (r[None, None, :] <= torch.minimum(W, tw)[:, None, None])
    region_exact = eq.sum((1, 2)) == m.sum((1, 2))
    return {"exact": (dim_ok & region_exact).float(), "dims": dim_ok.float(),
            "cell_pred": (eq & inside).sum((1, 2)).float() / n,
            "cell_true_region": eq.sum((1, 2)).float() / n, "exact_true_dims": region_exact.float()}


def evaluate(model, samples, depths, canvas, device, max_tokens):
    """Per-sample metrics at each depth on samples WITH training-side targets."""
    model.eval()
    res = {d: {k: [] for k in ("exact", "dims", "cell_pred", "cell_true_region", "exact_true_dims")} for d in depths}
    order = []
    for b in token_budget_batches(samples, canvas, max_tokens):
        batch = collate([samples[i] for i in b], canvas, device, dim_aware=model.cfg.dim_aware)
        outs = model(batch, max(depths), read_at=depths)
        for d in depths:
            m = batch_metrics(outs[d], batch)
            for k in res[d]:
                res[d][k].extend(m[k].cpu().tolist())
        order.extend(b)
    model.train()
    inv = np.argsort(order)
    return {d: {k: np.array(v)[inv] for k, v in r.items()} for d, r in res.items()}


@torch.no_grad()
def predict(model, samples, depths, canvas, device, max_tokens):
    """Predicted grids per sample and depth (no targets needed)."""
    model.eval()
    preds = [dict() for _ in samples]
    for b in token_budget_batches(samples, canvas, max_tokens):
        batch = collate([(*samples[i][:4], None) for i in b], canvas, device, dim_aware=model.cfg.dim_aware)
        outs = model(batch, max(depths), read_at=depths)
        for d in depths:
            grids, _, _ = decode(*outs[d], canvas)
            for i, g in zip(b, grids):
                preds[i][d] = g
    model.train()
    return preds


# ---------------------------------------------------------------- provenance
def file_sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def check_init(ckpt):
    prov = ckpt.get("provenance", {})
    if prov.get("dataset") != DATASET or prov.get("created_by") != CREATED_BY:
        raise PermissionError(f"refusing checkpoint with provenance {prov}: only {DATASET} checkpoints "
                              f"from {CREATED_BY} may initialise training (no v1-trained models)")


def load_samples(d, split_file, which):
    uids = json.loads(Path(split_file).read_text())[which]
    eps = d.episodes("base", uids=uids)
    tg = d.training_targets("base", "train")
    return [s for e in eps for s in episode_samples(e, tg[e.uid])], uids


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--init", default=None)
    args = ap.parse_args(argv)
    cfg = json.loads(Path(args.config).read_text())
    out = Path(args.out); out.mkdir(parents=True, exist_ok=True)
    minutes = float(cfg["minutes"])
    signal.signal(signal.SIGALRM, lambda *a: os._exit(3))
    signal.alarm(int(minutes * 60 + 120))  # hard watchdog
    torch.manual_seed(cfg["seed"]); random.seed(cfg["seed"]); np.random.seed(cfg["seed"])
    device = torch.device(cfg["device"])

    d = ARCData(V2_ROOT)
    assert d.manifest["dataset"] == DATASET
    split_file = ROOT / cfg["split_file"]
    train, train_uids = load_samples(d, split_file, "train")
    val, _ = load_samples(d, split_file, "instval")
    if cfg.get("subset"):
        rng = random.Random(cfg["seed"])
        train = rng.sample(train, cfg["subset"])
        val = train if cfg.get("val_on_train") else val
    canvas, depths = cfg["canvas"], cfg["depths"]
    mcfg = ModelConfig(**cfg["model"])
    model = LoopedReasoner(mcfg).to(device)
    if args.init:
        ck = torch.load(args.init, map_location="cpu")
        check_init(ck)
        model.load_state_dict(ck["model"])
    opt = torch.optim.AdamW(model.parameters(), lr=cfg["lr"], weight_decay=cfg["weight_decay"], betas=(0.9, 0.95))
    w = depth_weights(depths)
    total_steps_guess = cfg.get("lr_steps", 10 ** 9)

    def lr_at(step):
        warm = cfg.get("warmup", 200)
        if step < warm:
            return cfg["lr"] * (step + 1) / warm
        frac = min(1.0, (step - warm) / max(1, total_steps_guess - warm))
        return cfg["lr"] * (0.1 + 0.9 * 0.5 * (1 + np.cos(np.pi * frac)))

    prov = {"dataset": DATASET, "manifest_sha256": file_sha(V2_ROOT / "manifest.json"), "created_by": CREATED_BY,
            "split_file_sha256": file_sha(split_file), "train_partition": ["base", "train"],
            "init": args.init or "scratch", "config": cfg}
    log = {"provenance": prov, "n_params": count_parameters(model), "n_train_samples": len(train),
           "n_val_samples": len(val), "train": [], "val": []}
    rng = random.Random(cfg["seed"])
    t0 = time.time(); step = 0; epoch = 0; deadline = t0 + minutes * 60
    next_eval = t0 + cfg["eval_every_min"] * 60
    tokens_seen = 0
    done = False
    while not done:
        epoch += 1
        for b in token_budget_batches(train, canvas, cfg["max_tokens"], rng=rng):
            if time.time() >= deadline or step >= cfg.get("max_steps", 10 ** 9):
                done = True; break
            batch = collate([train[i] for i in b], canvas, device, dim_aware=model.cfg.dim_aware)
            for g in opt.param_groups:
                g["lr"] = lr_at(step)
            outs = model(batch, max(depths), read_at=depths)
            loss = 0.0; parts = {}
            for dd in depths:
                l, lc, ls = loss_at(outs[dd], batch)
                loss = loss + w[dd] * l
                parts[dd] = (lc.item(), ls.item()) if step % cfg["log_every"] == 0 else None
            opt.zero_grad(set_to_none=True)
            loss.backward()
            gn = torch.nn.utils.clip_grad_norm_(model.parameters(), cfg["clip"])
            opt.step()
            tokens_seen += batch["n_tokens"]
            if step % cfg["log_every"] == 0:
                m = batch_metrics(outs[max(depths)], batch)
                log["train"].append({"step": step, "epoch": epoch, "t": round(time.time() - t0, 1), "loss": loss.item(),
                                     "grad_norm": float(gn), "lr": lr_at(step), "tokens": tokens_seen,
                                     "cell_loss": {k: v[0] for k, v in parts.items()},
                                     "size_loss": {k: v[1] for k, v in parts.items()},
                                     "exact_final": m["exact"].mean().item(), "cell_final": m["cell_true_region"].mean().item(),
                                     "mps_alloc_MB": (torch.mps.current_allocated_memory() / 2 ** 20) if device.type == "mps" else None,
                                     "mps_driver_MB": (torch.mps.driver_allocated_memory() / 2 ** 20) if device.type == "mps" else None})
                print(json.dumps(log["train"][-1]), flush=True)
            step += 1
            if time.time() >= next_eval:
                ev = evaluate(model, val, depths, canvas, device, cfg["max_tokens"])
                log["val"].append({"step": step, "t": round(time.time() - t0, 1),
                                   **{f"{k}@{dd}": float(v[k].mean()) for dd, v in ev.items() for k in v}})
                print("VAL", json.dumps(log["val"][-1]), flush=True)
                next_eval = time.time() + cfg["eval_every_min"] * 60
                torch.save({"model": model.state_dict(), "model_config": mcfg.__dict__, "provenance": prov, "step": step},
                           out / "last.pt")
        if cfg.get("max_epochs") and epoch >= cfg["max_epochs"]:
            done = True
    train_time = time.time() - t0
    ev = evaluate(model, val, depths, canvas, device, cfg["max_tokens"])
    log["val"].append({"step": step, "t": round(time.time() - t0, 1),
                       **{f"{k}@{dd}": float(v[k].mean()) for dd, v in ev.items() for k in v}})
    log["summary"] = {"steps": step, "epochs": epoch, "train_seconds": round(train_time, 1),
                      "total_seconds": round(time.time() - t0, 1), "tokens_seen": tokens_seen}
    torch.save({"model": model.state_dict(), "model_config": mcfg.__dict__, "provenance": prov, "step": step},
               out / "final.pt")
    (out / "log.json").write_text(json.dumps(log, indent=1))
    print("DONE", json.dumps(log["summary"]), json.dumps(log["val"][-1]))
    signal.alarm(0)


if __name__ == "__main__":
    sys.exit(main())
