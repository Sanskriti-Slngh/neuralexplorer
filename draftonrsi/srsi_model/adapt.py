"""Gradient-based weight adaptation of the frozen backbone (Task 4A). Learner-side only.

* LoRA: a rank-r delta on every shared block projection (qkv, proj, ff1, ff2 of both blocks)
  through AdaptableLinear.set_delta. A is Kaiming-uniform (nonzero), B = 0, so the adapted
  model starts exactly at the frozen weights. All backbone parameters stay frozen.
* Full: a deep copy of the backbone with every parameter trainable (diagnostic reference).
* TargetGate: an adaptation target is released only after a prediction for that query has
  been recorded (targets revealed only after prediction).
Each session starts from the same frozen weights and leaves them unchanged.
"""
from __future__ import annotations

import copy
import math
import time

import numpy as np
import torch

from srsi_model.data import collate
from srsi_model.model import decode
from srsi_model.train import depth_weights, loss_at

DEPTHS = [1, 2, 4, 8, 16]


class TargetGate:
    def __init__(self, targets):
        self._t = targets          # {(uid, k): target grid}
        self._predicted = set()
        self.online = []           # exact-at-16 of each prediction made before its target was revealed

    def record(self, key, pred):
        self._predicted.add(key)
        t = self._t[key]
        self.online.append(bool(pred.shape == t.shape and np.array_equal(pred, t)))

    def reveal(self, key):
        if key not in self._predicted:
            raise PermissionError(f"target {key} requested before a prediction was recorded")
        return self._t[key]


def attach_lora(model, rank=4, seed=0):
    g = torch.Generator().manual_seed(seed)
    params = []
    for name, lin in model.adaptable_linears().items():
        i, o = lin.base.in_features, lin.base.out_features
        bound = 1 / math.sqrt(i)
        A = (torch.rand(rank, i, generator=g) * 2 - 1).mul_(bound).to(lin.base.weight.device).requires_grad_(True)
        B = torch.zeros(o, rank, device=lin.base.weight.device, requires_grad=True)
        lin.set_delta(A, B, 1.0)
        params += [A, B]
    return params


def n_params(ps):
    return int(sum(p.numel() for p in ps))


def sync(dev):
    if dev.type == "mps":
        torch.mps.synchronize()


def mem(dev):
    return torch.mps.driver_allocated_memory() / 2 ** 20 if dev.type == "mps" else 0.0


@torch.no_grad()
def predict(model, samples, dev, max_tokens, read_at=tuple(range(1, 17)), batches=None):
    """{depth: grid} per sample (no targets)."""
    from srsi_model.data import token_budget_batches
    was = model.training; model.eval()
    out = [None] * len(samples)
    for b in (batches or token_budget_batches(samples, 10, max_tokens)):
        batch = collate([(*samples[i][:4], None) for i in b], 10, dev, dim_aware=model.cfg.dim_aware)
        outs = model(batch, 16, read_at=list(read_at))
        dec = {t: decode(*outs[t], 10)[0] for t in read_at}
        for j, i in enumerate(b):
            out[i] = {t: dec[t][j] for t in read_at}
    model.train(was)
    return out


def run_session(frozen, method, lr, adapt_batches, gate, dev, checkpoints, eval_fn, max_tokens, seed=0, rank=4):
    """method in {'lora_sgd', 'lora_adamw', 'full_adamw'}. adapt_batches: list (one per step) of samples
    (uid, k, demos, query). eval_fn(model, step) is called at each checkpoint (0 = before any update).
    Returns timing / memory / trainable-parameter info and the online accuracy of the adaptation stream."""
    torch.manual_seed(seed)
    if method.startswith("lora"):
        model = frozen
        params = attach_lora(model, rank, seed)
    else:
        model = copy.deepcopy(frozen)
        for p in model.parameters():
            p.requires_grad_(True)
        params = list(model.parameters())
    opt = torch.optim.SGD(params, lr=lr) if method == "lora_sgd" else torch.optim.AdamW(params, lr=lr, weight_decay=0.0)
    w = depth_weights(DEPTHS)
    info = {"method": method, "lr": lr, "trainable_params": n_params(params), "step_s": [], "eval_s": {}, "peak_driver_MB": 0.0}
    try:
        if 0 in checkpoints:
            sync(dev); t0 = time.time(); eval_fn(model, 0); sync(dev); info["eval_s"][0] = time.time() - t0
        for s, samples in enumerate(adapt_batches, start=1):
            sync(dev); t0 = time.time()
            model.train()
            batch = collate([(*x[:4], None) for x in samples], 10, dev, dim_aware=model.cfg.dim_aware)
            outs = model(batch, 16, read_at=DEPTHS)
            preds, _, _ = decode(*[o.detach() for o in outs[16]], 10)
            for x, p in zip(samples, preds):
                gate.record((x[0], x[1]), p)
            tb = collate([(*x[:4], gate.reveal((x[0], x[1]))) for x in samples], 10, dev, dim_aware=model.cfg.dim_aware)
            for k in ("target_cells", "target_h", "target_w"):
                batch[k] = tb[k]
            loss = sum(w[d] * loss_at(outs[d], batch)[0] for d in DEPTHS)
            info.setdefault("loss", []).append(float(loss))
            opt.zero_grad(set_to_none=True); loss.backward()
            torch.nn.utils.clip_grad_norm_(params, 1.0)
            opt.step()
            sync(dev); info["step_s"].append(time.time() - t0)
            info["peak_driver_MB"] = max(info["peak_driver_MB"], mem(dev))
            if s in checkpoints:
                sync(dev); t0 = time.time(); eval_fn(model, s); sync(dev); info["eval_s"][s] = time.time() - t0
    finally:
        if method.startswith("lora"):
            frozen.clear_deltas()
    info["online_exact16"] = float(np.mean(gate.online)) if gate.online else None
    return info
