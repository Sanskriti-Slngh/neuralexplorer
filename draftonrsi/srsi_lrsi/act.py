"""TRM-style deep supervision with the carry kept ACROSS optimiser steps (S1b), plus the ACT-style adaptation and solver used by
Gate B (S1c).

Ported from TinyRecursiveModels (models/recursive_reasoning/trm.py ACT wrapper, models/losses.py ACTLossHead), MIT licence (see
trm_lite.py for the notice).

A batch is B persistent SLOTS. At every optimiser step:
  1. every halted slot gets a new example and its carry (z_H, z_L) is reset to the initial states; steps = 0;
  2. ONE deep-supervision step runs for every slot (model.step: H_cycles - 1 cycles without gradient, the last with gradient);
     the carry it returns is detached, so gradient flows only within the current step;
  3. loss = stablemax cross-entropy over non-PAD label cells (normalised per sequence) + 0.5 * BCE(q_halt, sequence exactly
     correct), summed over slots, / B;
  4. steps += 1;
     halted = steps >= n_max;
     in training also: halted |= (q_halt > 0) & (steps >= min_halt),
     with exploration min_halt ~ U{2..n_max} with probability `explore`, else 0 (TRM: halt_exploration_prob 0.1, no ACT-continue).
At evaluation every slot runs n_max steps (TRM evaluates at halt_max_steps).
"""
from __future__ import annotations

import contextlib
from collections import Counter
from dataclasses import dataclass

import numpy as np
import torch
import torch.nn.functional as F

from srsi_lrsi.fast_state import apply_aug, invert_aug
from srsi_lrsi.trm_lite import PAD, decode_grid, encode_grid


def _s(x, eps=1e-30):
    return torch.where(x < 0, 1 / (1 - x + eps), x + 1)


def stablemax_ce(logits, labels):
    """Per-cell stablemax cross-entropy (TRM, ARC loss) in float64; PAD label cells are ignored (TRM ignore_label_id = 0).
    -> (per-cell loss [B, L], mask [B, L]). MPS has no float64: there the loss is computed on the CPU (autograd crosses devices)
    and returned as float32 on MPS; CPU and CUDA behaviour is unchanged."""
    if logits.device.type == "mps":
        ce, mask = stablemax_ce(logits.cpu(), labels.cpu())
        return ce.float().to(logits.device), mask.to(logits.device)
    sx = _s(logits.to(torch.float64))
    logp = torch.log(sx / sx.sum(-1, keepdim=True))
    mask = labels != PAD
    lab = torch.where(mask, labels, torch.zeros_like(labels))
    lp = torch.gather(logp, -1, lab.long().unsqueeze(-1)).squeeze(-1)
    return -torch.where(mask, lp, torch.zeros_like(lp)), mask


@dataclass
class Slots:
    zH: torch.Tensor          # [B, L, d]
    zL: torch.Tensor
    steps: torch.Tensor       # [B] long
    halted: torch.Tensor      # [B] bool
    x: torch.Tensor           # [B, seq] long
    y: torch.Tensor           # [B, seq] long
    pid: torch.Tensor         # [B] long (prefix / puzzle id)

    def state_dict(self):
        return {k: getattr(self, k).detach().cpu() for k in ("zH", "zL", "steps", "halted", "x", "y", "pid")}

    @classmethod
    def from_state(cls, st, device):
        return cls(**{k: v.to(device) for k, v in st.items()})


def init_slots(model, B, device):
    L, s = model.c.seq + model.c.emb_len, model.c.seq
    zH, zL = model.init_carry(B, device)
    z = torch.zeros(B, s, dtype=torch.long, device=device)
    return Slots(zH, zL, torch.zeros(B, dtype=torch.long, device=device), torch.ones(B, dtype=torch.bool, device=device),
                 z.clone(), z.clone(), torch.zeros(B, dtype=torch.long, device=device))


def refill(model, slots, draw):
    """Replace halted slots with new examples from draw(n) -> (x [n, seq], y [n, seq], pid [n]); reset their carry."""
    idx = torch.nonzero(slots.halted).flatten()
    if len(idx) == 0:
        return 0
    x, y, pid = draw(len(idx))
    dev = slots.x.device
    slots.x[idx], slots.y[idx], slots.pid[idx] = x.to(dev), y.to(dev), pid.to(dev)
    zH0, zL0 = model.init_carry(len(idx), dev)
    slots.zH[idx], slots.zL[idx] = zH0.to(slots.zH.dtype), zL0.to(slots.zL.dtype)
    slots.steps[idx] = 0
    slots.halted[idx] = False
    return len(idx)


def autocast_ctx(device, bf16):
    if not bf16:
        return contextlib.nullcontext()
    return torch.autocast(device_type="cuda" if str(device).startswith("cuda") else "cpu", dtype=torch.bfloat16)


def act_step(model, slots, prefix, n_max, train=True, explore=0.1, gen=None, bf16=False, cs=None, detach=True, weight=None,
             straight_through=False, inj_add=None):
    """One deep-supervision step for all slots. prefix: [B, emb_len, d] (differentiable). Returns (loss, metrics); updates slots
    in place (carry detached, steps, halted). cs: optional (cos, sin) at explicit positions (bucketed sequences, srsi_lrsi.v2).
    Loop-pilot options (defaults = unchanged behaviour): detach=False keeps the carry's graph; straight_through passes gradient
    across the step's no-gradient cycles (model.step); weight [B] weights each slot's loss (LM and Q terms), normalised by its sum."""
    with autocast_ctx(slots.x.device, bf16):
        inj = model.embed_inputs(slots.x, prefix)
        if inj_add is not None:                                   # experiments 4 / 5b: the memory read, added to the grid injection
            E = model.c.emb_len
            inj = torch.cat([inj[:, :E], inj[:, E:] + inj_add.to(inj.dtype)], 1)
        (zH, zL), rec = model.step((slots.zH, slots.zL), inj, cs, detach=detach, straight_through=straight_through)
        ce, mask = stablemax_ce(rec.logits.float(), slots.y)
    count = mask.sum(-1).clamp_min(1)
    lm = (ce.sum(-1) / count)                                            # per sequence
    with torch.no_grad():
        pred = rec.logits.argmax(-1)
        correct = ((pred == slots.y) | ~mask).all(-1)
    q = rec.q_halt.float()
    qloss = F.binary_cross_entropy_with_logits(q, correct.to(q.dtype), reduction="none")
    if weight is None:
        loss = (lm.sum() + 0.5 * qloss.sum()) / len(lm)
    else:
        w = weight.to(lm.dtype)
        loss = ((lm * w).sum() + 0.5 * (qloss * w.to(qloss.dtype)).sum()) / w.sum().clamp_min(1e-9)
    with torch.no_grad():
        was_running = ~slots.halted
        slots.zH, slots.zL = (zH.detach(), zL.detach()) if detach else (zH, zL)
        slots.steps = slots.steps + 1
        halted = slots.steps >= n_max
        if train and n_max > 1:
            r = torch.rand(len(q), generator=gen, device="cpu").to(q.device)
            mh = (r < explore).long() * torch.randint(2, n_max + 1, (len(q),), generator=gen, device="cpu").to(q.device)
            halted = halted | ((q > 0) & (slots.steps >= mh))
        newly = halted & was_running
        m = {"lm": float(lm.mean().detach()), "q_loss": float(qloss.mean()), "n_halted": int(newly.sum()),
             "exact_halted": int((correct & newly).sum()), "q_acc_halted": int((((q >= 0) == correct) & newly).sum()),
             "steps_halted": int((slots.steps * newly).sum())}
        slots.halted = halted
    return loss, m


# ---------------------------------------------------------------- ACT-style adaptation and solving (Gate B / S2 arms)
def task_pairs(demos, augs):
    """All (augmented input, augmented output) pairs of the given demonstrations."""
    return [(apply_aug(x, a), apply_aug(y, a)) for x, y in demos for a in augs]


def adapt_act(model, demos, augs, K, batch, lr, n_max, seed, device="cpu", bf16=False):
    """Task-local adaptation of the prefix only (trunk frozen): K optimiser steps of the same ACT carry loop as pretraining, on
    the given demonstrations (the caller passes only learner-visible ones). Returns (e [emb_len, d], log)."""
    pairs = task_pairs(demos, augs)
    s = model.c.side
    X = torch.tensor(np.stack([encode_grid(a, s) for a, _ in pairs]))
    Y = torch.tensor(np.stack([encode_grid(b, s) for _, b in pairs]))
    g = torch.Generator().manual_seed(seed)

    def draw(n):
        i = torch.randint(len(pairs), (n,), generator=g)
        return X[i], Y[i], torch.zeros(n, dtype=torch.long)
    e = model.phi0.value.detach().clone().to(device).requires_grad_(True)
    opt = torch.optim.AdamW([e], lr=lr, weight_decay=0.0)
    req = [p.requires_grad for p in model.parameters()]
    for p in model.parameters():
        p.requires_grad_(False)
    slots = init_slots(model, min(batch, max(1, len(pairs))), device)
    log = []
    try:
        for _ in range(K):
            refill(model, slots, draw)
            loss, m = act_step(model, slots, e[None].expand(len(slots.x), -1, -1), n_max, train=True, gen=g, bf16=bf16)
            opt.zero_grad(); loss.backward(); opt.step()
            log.append(m["lm"])
    finally:
        for p, r in zip(model.parameters(), req):
            p.requires_grad_(r)
    return e.detach(), {"lm": log}


@torch.no_grad()
def solve_act(model, prefix, test_inputs, augs, n_eval, device="cpu", bf16=False):
    """For each test input: run n_eval steps on every augmentation, decode the final step, invert, vote -> <= 2 distinct grids."""
    out = []
    for x in test_inputs:
        X = torch.tensor(np.stack([encode_grid(apply_aug(x, a), model.c.side) for a in augs]), device=device)
        with autocast_ctx(device, bf16):
            recs = model.run(X, prefix, n_steps=n_eval)
        toks = recs[-1].logits.float().argmax(-1).cpu().numpy()
        votes, keep = Counter(), {}
        for t, a in zip(toks, augs):
            p = decode_grid(t, model.c.side)
            if p is None:
                continue
            gg = invert_aug(p, a)
            k = (gg.shape, gg.tobytes()); votes[k] += 1; keep[k] = gg
        out.append([keep[k] for k, _ in votes.most_common(2)] or [None])
    return out
