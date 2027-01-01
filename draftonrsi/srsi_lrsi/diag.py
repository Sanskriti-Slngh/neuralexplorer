"""S1 diagnostic (reports/LOOPED_RSI_S1_DIAG_PREREG.md): adaptation variants and fixed-example evaluation.

`adapt_prefix` generalises `act.adapt_act` (same pair order, sampler, generator use, optimiser, loss and carry loop):
- mode "full": the whole [emb_len, d] prefix, as Gate B's A1 (bitwise identical to adapt_act: tested);
- mode "first": only prefix position 0, a d-vector added to phi0, the way pretraining's table rows enter the model;
- separate=True: one vector per augmentation (pretraining has one id per (task, augmentation)); vector j serves augmentation j.
`evaluate` runs n_eval supervision steps per (example, augmentation) and measures final-step loss, decoded-grid exactness,
valid-grid rate and the pass@2 vote, exactly like Gate B's solver for the vote."""
from __future__ import annotations

from collections import Counter

import numpy as np
import torch

from srsi_lrsi.act import Slots, act_step, autocast_ctx, init_slots, refill, stablemax_ce
from srsi_lrsi.fast_state import apply_aug, invert_aug
from srsi_lrsi.trm_lite import decode_grid, encode_grid


def first_prefix(phi0, v):
    """phi0 [E, d] + v [n, d] at position 0 -> [n, E, d]."""
    pad = torch.zeros(v.shape[0], phi0.shape[0] - 1, v.shape[1], device=v.device, dtype=v.dtype)
    return phi0[None] + torch.cat([v[:, None], pad], 1)


def _sub(slots, sl):
    return Slots(slots.zH[sl], slots.zL[sl], slots.steps[sl], slots.halted[sl], slots.x[sl], slots.y[sl], slots.pid[sl])


@torch.no_grad()
def _put(slots, sl, sub):
    for k in ("zH", "zL", "steps", "halted", "x", "y", "pid"):
        getattr(slots, k)[sl] = getattr(sub, k)


def adapt_prefix(model, demos, augs, K, batch, lr, n_max, seed, device="cpu", mode="full", separate=False, bf16=False, micro=None):
    """-> (params, log). full: params [E, d] (the prefix itself); first: params [n_vec, d] (deltas at position 0).
    micro: gradient accumulation (S1 diagnostic, task 6e02f1e3 only, user-approved): the B slots are processed in chunks of
    `micro`, each chunk's loss scaled by chunk/B and backpropagated, then ONE optimiser step -- the same loss and gradient as the
    full batch. Only the exploration random draws are taken per chunk, so the halting stream differs from the unsplit run."""
    if mode == "full" and separate:
        raise ValueError("separate vectors are defined for the first-position parametrisation only")
    pairs = [(apply_aug(x, a), apply_aug(y, a), j) for x, y in demos for j, a in enumerate(augs)]
    s = model.c.side
    X = torch.tensor(np.stack([encode_grid(a, s) for a, _, _ in pairs]))
    Y = torch.tensor(np.stack([encode_grid(b, s) for _, b, _ in pairs]))
    J = torch.tensor([j for _, _, j in pairs], dtype=torch.long)
    g = torch.Generator().manual_seed(seed)

    def draw(n):
        i = torch.randint(len(pairs), (n,), generator=g)
        return X[i], Y[i], J[i]
    phi0 = model.phi0.value.detach().clone().to(device)
    if mode == "full":
        p = phi0.clone().requires_grad_(True)
    elif mode == "first":
        p = torch.zeros(len(augs) if separate else 1, phi0.shape[1], device=device).requires_grad_(True)
    else:
        raise ValueError(mode)
    opt = torch.optim.AdamW([p], lr=lr, weight_decay=0.0)
    req = [q.requires_grad for q in model.parameters()]
    for q in model.parameters():
        q.requires_grad_(False)
    slots = init_slots(model, min(batch, max(1, len(pairs))), device)
    log = []
    try:
        for _ in range(K):
            refill(model, slots, draw)
            B = len(slots.x)

            def pref(sl_slots):
                n = len(sl_slots.x)
                if mode == "full":
                    return p[None].expand(n, -1, -1)
                idx = sl_slots.pid if separate else torch.zeros(n, dtype=torch.long, device=sl_slots.pid.device)
                return first_prefix(phi0, p[idx.to(p.device)])
            opt.zero_grad()
            if micro is None or micro >= B:
                loss, m = act_step(model, slots, pref(slots), n_max, train=True, gen=g, bf16=bf16)
                loss.backward()
                lm = m["lm"]
            else:
                lm = 0.0
                for a0 in range(0, B, micro):
                    sl = slice(a0, min(B, a0 + micro))
                    sub = _sub(slots, sl)
                    loss, m = act_step(model, sub, pref(sub), n_max, train=True, gen=g, bf16=bf16)
                    (loss * (len(sub.x) / B)).backward()
                    _put(slots, sl, sub)
                    lm += m["lm"] * len(sub.x) / B
            opt.step()
            log.append(lm)
    finally:
        for q, r in zip(model.parameters(), req):
            q.requires_grad_(r)
    return p.detach(), {"lm": log}


def prefixes_for(model, p, mode, separate, n_aug):
    """The prefix used under each evaluation augmentation j: list of [E, d]."""
    phi0 = model.phi0.value.detach().to(p.device)
    if mode == "full":
        return [p] * n_aug
    rows = first_prefix(phi0, p)
    return [rows[j] for j in range(n_aug)] if separate else [rows[0]] * n_aug


@torch.no_grad()
def evaluate(model, prefixes, pairs, augs, n_eval, device="cpu", bf16=False):
    """pairs: [(x, y)] original grids; prefixes[j] serves augs[j]. Per pair: final-step loss, exact and valid per augmentation,
    and the pass@2 vote (<= 2 most-voted distinct decoded grids, as act.solve_act)."""
    s = model.c.side
    P = torch.stack([q.to(device) for q in prefixes])
    out = []
    for x, y in pairs:
        X = torch.tensor(np.stack([encode_grid(apply_aug(x, a), s) for a in augs]), device=device)
        Yt = torch.tensor(np.stack([encode_grid(apply_aug(y, a), s) for a in augs]), device=device)
        with autocast_ctx(device, bf16):
            rec = model.run(X, P, n_steps=n_eval)[-1]
        ce, mask = stablemax_ce(rec.logits.float(), Yt)
        loss = (ce.sum(-1) / mask.sum(-1).clamp_min(1)).float().cpu().numpy()
        toks = rec.logits.float().argmax(-1).cpu().numpy()
        exact, valid, votes, keep = [], [], Counter(), {}
        yy = np.asarray(y, np.int8)
        for t, a in zip(toks, augs):
            g = decode_grid(t, s)
            valid.append(g is not None)
            if g is None:
                exact.append(False); continue
            gg = invert_aug(g, a)
            exact.append(bool(gg.shape == yy.shape and (gg == yy).all()))
            k = (gg.shape, gg.tobytes()); votes[k] += 1; keep[k] = gg
        top = [keep[k] for k, _ in votes.most_common(2)]
        out.append({"loss": loss.tolist(), "exact": exact, "valid": valid,
                    "pass2": any(g.shape == yy.shape and (g == yy).all() for g in top)})
    return out


def summarise(recs):
    """Aggregate evaluate() output: per-(example, augmentation) exact and valid rates, mean loss, pass@2 over examples."""
    if not recs:
        return None
    ex = [e for r in recs for e in r["exact"]]; va = [v for r in recs for v in r["valid"]]; lo = [l for r in recs for l in r["loss"]]
    return {"n_examples": len(recs), "n_seq": len(ex), "exact": float(np.mean(ex)), "valid": float(np.mean(va)),
            "loss": float(np.mean(lo)), "pass2": float(np.mean([r["pass2"] for r in recs])), "pass2_count": int(sum(r["pass2"] for r in recs))}


@torch.no_grad()
def evaluate_steps(model, prefixes, pairs, augs, n_eval, device="cpu", bf16=False):
    """Like evaluate, but scored at EVERY supervision step 1..n_eval, plus at the model's own halting step (the first step whose
    Q-head logit is > 0, else n_eval) -- training counted exactness where slots halted. Per pair: per-step lists over augs."""
    s = model.c.side
    P = torch.stack([q.to(device) for q in prefixes])
    yy_all = []
    out = []
    for x, y in pairs:
        X = torch.tensor(np.stack([encode_grid(apply_aug(x, a), s) for a in augs]), device=device)
        Yt = torch.tensor(np.stack([encode_grid(apply_aug(y, a), s) for a in augs]), device=device)
        with autocast_ctx(device, bf16):
            recs = model.run(X, P, n_steps=n_eval)
        yy = np.asarray(y, np.int8)
        steps = []
        for rec in recs:
            ce, mask = stablemax_ce(rec.logits.float(), Yt)
            loss = (ce.sum(-1) / mask.sum(-1).clamp_min(1)).float().cpu().numpy()
            toks = rec.logits.float().argmax(-1).cpu().numpy()
            ex, va = [], []
            for t, a in zip(toks, augs):
                g = decode_grid(t, s)
                va.append(g is not None)
                ex.append(bool(g is not None and (gg := invert_aug(g, a)).shape == yy.shape and (gg == yy).all()))
            steps.append({"exact": ex, "valid": va, "loss": loss.tolist(), "q": rec.q_halt.float().cpu().numpy().tolist()})
        halt = []
        for j in range(len(augs)):
            k = next((i for i, st in enumerate(steps) if st["q"][j] > 0), len(steps) - 1)
            halt.append({"step": k + 1, "exact": steps[k]["exact"][j], "valid": steps[k]["valid"][j]})
        out.append({"steps": steps, "halt": halt,
                    "any_step_exact": [any(st["exact"][j] for st in steps) for j in range(len(augs))]})
    return out


def summarise_steps(recs):
    """Per-step exact/valid/loss rates, exactness at the model's own halting step, and 'exact at any step'."""
    if not recs:
        return None
    n = len(recs[0]["steps"])
    per = []
    for i in range(n):
        ex = [e for r in recs for e in r["steps"][i]["exact"]]
        per.append({"step": i + 1, "exact": float(np.mean(ex)), "valid": float(np.mean([v for r in recs for v in r["steps"][i]["valid"]])),
                    "loss": float(np.mean([l for r in recs for l in r["steps"][i]["loss"]]))})
    h = [x for r in recs for x in r["halt"]]
    return {"n_seq": len(h), "per_step": per, "best_step_exact": max(p["exact"] for p in per),
            "halt_exact": float(np.mean([x["exact"] for x in h])), "halt_valid": float(np.mean([x["valid"] for x in h])),
            "halt_step_mean": float(np.mean([x["step"] for x in h])),
            "any_step_exact": float(np.mean([e for r in recs for e in r["any_step_exact"]]))}
