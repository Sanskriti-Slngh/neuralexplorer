"""Meta-training loop for update rules with learnable parameters (generator variants).

Per meta-step: meta_batch tasks; for each, adapt() on the support set, then the meta-objective on that
task's held evaluation and retention sets; backward per task (memory), clip, AdamW step on phi.
The frozen inducer never receives gradient (requires_grad False is asserted).
"""
from __future__ import annotations

import math
import time

import torch

from srsi_meta.adapt import Held, adapt, edit_loss, exact_rate, meta_objective, to_samples


def lr_mult(step, total, warm=0.05, floor=0.05):
    w = max(1, int(warm * total))
    if step <= w:
        return step / w
    f = (step - w) / max(1, total - w)
    return floor + (1 - floor) * 0.5 * (1 + math.cos(math.pi * f))


def meta_train(ind, space, gen, sample_task, n_steps, K, dev, lr=3e-4, meta_batch=4, mode="first", tau=0.1,
               lam_ret=1.0, log_every=25, eval_fn=None, eval_every=None, time_cap=None):
    assert not any(p.requires_grad for p in ind.parameters()), "the base model must be frozen"
    opt = torch.optim.AdamW(gen.parameters(), lr=lr, weight_decay=0.0, betas=(0.9, 0.95))
    log = {"curve": [], "evals": [], "meta_steps": 0, "adapt_fwd": 0, "adapt_bwd": 0, "outer_fwd": 0, "outer_bwd": 0, "wall_s": 0.0}
    t0 = time.time()
    for step in range(1, n_steps + 1):
        for g in opt.param_groups:
            g["lr"] = lr * lr_mult(step, n_steps)
        opt.zero_grad(set_to_none=True); acc = {}
        for j in range(meta_batch):
            task = sample_task(step, j)
            with torch.no_grad():
                ret_base = edit_loss(ind, space, None, to_samples(task["ret"]), dev) if task["ret"] else torch.zeros((), device=dev)
            st, lg = adapt(ind, space, gen, task["support"], K, dev, mode=mode, tau=tau)
            obj, parts = meta_objective(ind, space, st, lg["trace"][1], Held(task["eval"]), Held(task["ret"] or task["eval"][:1]),
                                        ret_base, dev, lam_ret=(lam_ret if task["ret"] else 0.0), trace=lg["trace"])
            (obj / meta_batch).backward()
            log["adapt_fwd"] += lg["fwd"]; log["adapt_bwd"] += lg["bwd"]; log["outer_fwd"] += 3; log["outer_bwd"] += 1
            for k, v in parts.items():
                acc[k] = acc.get(k, 0.0) + v / meta_batch
        gn = float(torch.nn.utils.clip_grad_norm_(gen.parameters(), 1.0))
        opt.step(); log["meta_steps"] = step
        if step % log_every == 0 or step == 1:
            log["curve"].append({"step": step, "grad_norm": gn, "t": round(time.time() - t0, 1), **acc})
        if eval_fn and eval_every and step % eval_every == 0:
            log["evals"].append({"step": step, **eval_fn(gen)})
        if time_cap and time.time() - t0 > time_cap:
            break
    log["wall_s"] = round(time.time() - t0, 2)
    return log


def evaluate_rule(ind, space, rule, tasks, K, dev, tau=0.1):
    """Per-task eval exact rate after K steps of `rule` (no meta-gradient)."""
    out = []
    for task in tasks:
        if K == 0:
            ok = exact_rate(ind, space, None, task["eval"], dev)
        else:
            with torch.enable_grad():
                st, _ = adapt(ind, space, rule, task["support"], K, dev, tau=tau)
            st = {k: [t.detach() for t in v] for k, v in st.items()}
            ok = exact_rate(ind, space, st, task["eval"], dev)
        out.append(sum(ok) / len(ok))
    return out
