"""Task 7B: generic training loops.

meta_train       first-order meta-training of a generator (generalised from srsi_meta.linear.meta_train_linear:
                 AdamW (0.9, 0.95), warm-up + cosine to `floor` over `total_steps`, clip 1.0, non-finite stop,
                 resumable checkpoints, optional monitor). The schedule length (total_steps) and the stopping point
                 (stop_at) are separate, so a pilot can run the first steps of the main schedule.
train_external   ordinary (non-meta) training of a parameter list with the same multi-depth objective: either all
                 parameters of the reasoning network (S1, family specialists) or the rank-4 factors of one edit in the
                 generator's exact edit space (rank-4 specialists, shared rank-4 edit). Resumable, exact.
probe_flood      one monitored adaptation on a fixed validation episode (support only), for the health record.
"""
from __future__ import annotations

import math
import time

import numpy as np
import torch

from srsi_meta.linear import health_summary, param_groups


def _sched(step, total, warm, floor):
    w = max(1, int(warm * total)) if warm < 1 else int(warm)
    return step / w if step <= w else floor + (1 - floor) * 0.5 * (1 + math.cos(math.pi * (step - w) / max(1, total - w)))


def meta_train(gen, episode_fn, run_fn, n_steps, lr, meta_batch, total_steps=None, warm=0.05, floor=0.05, log_every=10,
               ckpt=None, ckpt_every=None, resume=None, stop_at=None, monitor_fn=None, monitor_every=None, time_cap=None):
    """episode_fn(step, j) -> episode; run_fn(gen, episode) -> (objective tensor, parts dict, adaptation log)."""
    total = total_steps or n_steps
    opt = torch.optim.AdamW(gen.parameters(), lr=lr, weight_decay=0.0, betas=(0.9, 0.95))
    log = {"curve": [], "meta_steps": 0, "adapt_fwd": 0, "adapt_bwd": 0, "wall_s": 0.0, "total_steps": total}
    start = 0
    if resume:
        s = torch.load(resume, map_location="cpu", weights_only=False)
        gen.load_state_dict(s["gen"]); opt.load_state_dict(s["opt"]); start = s["step"]; log = s["log"]
    t0 = time.time() - log["wall_s"]
    for step in range(start + 1, n_steps + 1):
        for g in opt.param_groups:
            g["lr"] = lr * _sched(step, total, warm, floor)
        opt.zero_grad(set_to_none=True); acc = {}
        for j in range(meta_batch):
            obj, parts, lg = run_fn(gen, episode_fn(step, j))
            (obj / meta_batch).backward()
            log["adapt_fwd"] += lg["fwd"]; log["adapt_bwd"] += lg["bwd"]
            for k, v in {"objective": float(obj.detach()), **parts}.items():
                acc[k] = acc.get(k, 0.0) + v / meta_batch
        gnorms = {k: float(torch.sqrt(sum(p.grad.pow(2).sum() for p in ps if p.grad is not None))) if any(p.grad is not None for p in ps) else 0.0
                  for k, ps in param_groups(gen).items()}
        if not np.isfinite(sum(acc.values())) or not all(np.isfinite(v) for v in gnorms.values()):
            log["nonfinite_at_step"] = step
            break
        gn = float(torch.nn.utils.clip_grad_norm_(gen.parameters(), 1.0))
        opt.step(); log["meta_steps"] = step; log["wall_s"] = time.time() - t0
        if step % log_every == 0 or step == 1:
            log["curve"].append({"step": step, "t": round(log["wall_s"], 2), "lr": opt.param_groups[0]["lr"], "grad_norm": gn, "group_grad_norms": gnorms, **acc})
        if monitor_fn is not None and monitor_every and (step % monitor_every == 0 or step == 1 or step == n_steps):
            t1 = time.time()
            log.setdefault("monitor", []).append({"step": step, "group_grad_norms": gnorms, **monitor_fn(gen, gnorms)})
            log["monitor_s"] = log.get("monitor_s", 0.0) + time.time() - t1
        stop = (time_cap is not None and log["wall_s"] > time_cap) or (stop_at is not None and step >= stop_at)
        if ckpt and ((ckpt_every and step % ckpt_every == 0) or step == n_steps or stop):
            torch.save({"gen": gen.state_dict(), "opt": opt.state_dict(), "step": step, "log": log}, ckpt)
        if stop:
            break
    return log


def train_external(params, loss_fn, batch_fn, n_steps, lr, warm=50, floor=0.1, clip=1.0, ckpt=None, ckpt_every=500, resume=None,
                   log_every=50, eval_fn=None, eval_every=None, stop_at=None, state=None, load=None):
    """params: list of tensors to train (requires_grad set here). loss_fn(batch_step) -> (loss, parts); batch_fn(step).
    state() -> dict to checkpoint (defaults to the parameter tensors); load(dict) restores it."""
    for p in params:
        p.requires_grad_(True)
    opt = torch.optim.AdamW(params, lr=lr, weight_decay=0.0, betas=(0.9, 0.95))
    state = state or (lambda: {"params": [p.detach().clone() for p in params]})
    load = load or (lambda d: [p.data.copy_(q) for p, q in zip(params, d["params"])])
    log = {"curve": [], "eval": [], "steps": 0, "wall_s": 0.0}
    start = 0
    if resume:
        s = torch.load(resume, map_location="cpu", weights_only=False)
        load(s["state"]); opt.load_state_dict(s["opt"]); start = s["step"]; log = s["log"]
    t0 = time.time() - log["wall_s"]
    for step in range(start + 1, n_steps + 1):
        for g in opt.param_groups:
            g["lr"] = lr * _sched(step, n_steps, warm, floor)
        loss, parts = loss_fn(batch_fn(step))
        opt.zero_grad(set_to_none=True); loss.backward()
        if not torch.isfinite(loss) or not all(torch.isfinite(p.grad).all() for p in params if p.grad is not None):
            log["nonfinite_at_step"] = step
            break
        gn = float(torch.nn.utils.clip_grad_norm_(params, clip)); opt.step()
        log["steps"] = step; log["wall_s"] = time.time() - t0
        if step % log_every == 0 or step == 1:
            log["curve"].append({"step": step, "t": round(log["wall_s"], 2), "loss": float(loss.detach()), "grad_norm": gn, **parts})
        if eval_fn is not None and eval_every and (step % eval_every == 0 or step == n_steps):
            log["eval"].append({"step": step, **eval_fn()})
        stop = stop_at is not None and step >= stop_at
        if ckpt and ((ckpt_every and step % ckpt_every == 0) or step == n_steps or stop):
            torch.save({"state": state(), "opt": opt.state_dict(), "step": step, "log": log}, ckpt)
        if stop:
            break
    for p in params:
        p.requires_grad_(False)
    return log


def probe_flood(model, space, gen, support, K, dev, tau, adapt_fn):
    """One monitored adaptation (support only): per-inner-step generator summaries for the health record."""
    gen.monitor_on, gen.last_monitor = True, None
    try:
        with torch.enable_grad():
            st, lg = adapt_fn(model, space, gen, support, K, dev, tau=tau)
    finally:
        gen.monitor_on = False
    mon = gen.last_monitor or []
    gen.last_monitor = None
    return {"inner_steps": mon, "saturated_steps": [any(x) for x in lg["saturated"]]}, st


def monitor_row(model, space, gen, gnorms, probe_support, K, dev, tau, adapt_fn, score_fn):
    """health_summary (Task 6C-R definitions) + eval_task_normalised_residual := probe-episode W / T_MAX after
    adaptation (the R2 'unsolved' condition of transfer.health_6ct then reads W >= 0.08 loops)."""
    pr, st = probe_flood(model, space, gen, probe_support, K, dev, tau, adapt_fn)
    row = health_summary(pr, gnorms, gen)
    row["eval_task_normalised_residual"] = score_fn(st)
    return row
