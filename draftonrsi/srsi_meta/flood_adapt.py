"""Task 7B: flood-fill adaptation interface, multi-depth objectives, merged-edit evaluation and frontier metrics
(TASK7A_DESIGN.md sections 3, 6, 7; TASK7B_PREREG.md).

Model-visible data are plain lists of (grid, target) numpy pairs (support) or grids (evaluation). Nothing here
accepts an Episode, a family label, a BFS distance or theta. Query and retention sets are passed to the outer
objective only inside srsi_meta.adapt.Held, which cannot be read while an adaptation runs.

Per-loop loss l_t(x) = mean cell CE + 0.5 (CE_H + CE_W) at loop t (the Task 5B per-example loss).
Multi-depth loss  L = mean_x l_T(x) + (1/T) sum_t mean_x l_t(x),  T = T_MAX = 8  (support inner loss; the outer
reasoning + compute-surrogate terms with lambda_c = 1; external training).
Frontier (exact match): acc(t); wrong-loop area W = sum_{t<=8} (1 - acc(t)); first-correct depth t*; sustained depth
t_s; common-target depth; stability halting simulated from cached per-loop predictions.
"""
from __future__ import annotations

import contextlib
import math

import numpy as np
import torch
import torch.nn.functional as F

from srsi_meta.adapt import Held, adapt_core, edit_penalties, loss_parts, task_stats
from srsi_meta.rules import SGD, Adam
from srsi_model.data import collate

T_MAX, CANVAS, DIAG_LOOPS = 8, 6, 16
REP_DIM = 2 * T_MAX + 128                 # per support instance: symlog l_t (8), exact_t (8), pooled ln_f(h_8) (128)


class DenseSGD(SGD):
    dense = True


class DenseAdam(Adam):
    dense = True


CONV = {"SGD_dense": DenseSGD, "Adam_dense": DenseAdam, "LoRA_SGD": SGD, "LoRA_Adam": Adam}


# ---------------------------------------------------------------- model-visible data
def check_pairs(pairs):
    if isinstance(pairs, Held) or not isinstance(pairs, list):
        raise TypeError("model-visible data must be a plain list of (grid, target) pairs")
    for p in pairs:
        if not (isinstance(p, tuple) and len(p) == 2 and all(isinstance(x, np.ndarray) for x in p)):
            raise TypeError("each item must be a (grid, target) pair of numpy arrays (no metadata)")
    return pairs


def batch_of(grids, targets, dev):
    """Collated batch: grids only enter the token inputs; targets (if given) only the loss fields."""
    return collate([(f"x{i}", 0, (), g, None if targets is None else targets[i]) for i, g in enumerate(grids)], CANVAS, dev)


def run_loops(model, batch, T, read_at):
    """Exactly LoopedReasoner.forward (tested), also returning the final state h_T."""
    x = model.embed(batch); mask = batch["valid"][:, None, None, :]
    h = torch.zeros_like(x); outs = {}
    for t in range(1, T + 1):
        h = model._loop(h, x, mask)
        if t in read_at:
            outs[t] = model.read(h, batch, batch["canvas_side"])
    return outs, h


def per_loop_losses(outs, batch, ts):
    """([len(ts), B] per-example loss l_t, [len(ts), B] exact-match negative log-likelihood)."""
    t_c = batch["target_cells"]; m = t_c != -100; n = m.sum((1, 2)).clamp_min(1)
    L, NLL = [], []
    for t in ts:
        cells, hl, wl = outs[t]
        ce = F.cross_entropy(cells.permute(0, 3, 1, 2), t_c, ignore_index=-100, reduction="none")
        sz = F.cross_entropy(hl, batch["target_h"], reduction="none") + F.cross_entropy(wl, batch["target_w"], reduction="none")
        L.append(ce.sum((1, 2)) / n + 0.5 * sz); NLL.append(ce.sum((1, 2)) + sz)
    return torch.stack(L), torch.stack(NLL)


def multi_depth(Ltb):
    """mean_x l_T + (1/T) sum_t mean_x l_t   (Ltb: [T, B], rows t = 1..T)."""
    return Ltb[-1].mean() + Ltb.mean()


def exact_rows(outs, batch, ts):
    """[len(ts), B] bool exact match (dims and every target cell) from head read-outs."""
    t_c = batch["target_cells"]; m = t_c != -100; C = batch["canvas_side"]; rows = []
    for t in ts:
        cells, hl, wl = outs[t]
        dims = (hl[:, :C].argmax(-1) == batch["target_h"]) & (wl[:, :C].argmax(-1) == batch["target_w"])
        rows.append(dims & ((cells.argmax(-1) == t_c) | ~m).all(-1).all(-1))
    return torch.stack(rows)


def symlog(x):
    return torch.sign(x) * torch.log1p(x.abs())


def support_rep(model, outs, batch, h, Ltb):
    """[B, REP_DIM] task-conditioned support feedback for the generator context."""
    B = h.shape[0]; C = batch["canvas_side"]
    pooled = model.ln_f(h)[batch["canvas_mask"]].view(B, C * C, -1).mean(1)
    ex = exact_rows(outs, batch, range(1, T_MAX + 1)).to(h.dtype)
    return torch.cat([symlog(Ltb.T), ex.T, pooled], -1)


# ---------------------------------------------------------------- task-local adaptation (support only)
def adapt_flood(model, space, rule, support, K, dev, mode="first", tau=0.1):
    """K inner updates of `rule` on the support pairs (the multi-depth support loss), through srsi_meta.adapt_core
    (Held lock active; per-step fwd/bwd counted). Returns (edit state, log)."""
    check_pairs(support)
    b = batch_of([g for g, _ in support], [y for _, y in support], dev)
    ts = list(range(1, T_MAX + 1))

    def forward():
        outs, h = run_loops(model, b, T_MAX, ts)
        Ltb, _ = per_loop_losses(outs, b, ts)
        _, lc, ls = loss_parts(outs[T_MAX], b)
        return {"loss": multi_depth(Ltb), "rep": support_rep(model, outs, b, h, Ltb), "outs": outs[T_MAX], "b": b, "lc": lc, "ls": ls}

    def stats(out, prev, keep_graph):
        return task_stats(out["outs"], out["b"], out["lc"], out["ls"], prev, keep_graph=keep_graph)

    return adapt_core(space, rule, K, dev, forward, stats, mode=mode, tau=tau, n_support=len(support))


# ---------------------------------------------------------------- outer objective
def edit_losses(model, space, st, pairs, dev, T=T_MAX):
    """[T, B] per-loop losses of the network with edit st applied (st None = unedited)."""
    b = batch_of([g for g, _ in pairs], [y for _, y in pairs], dev)
    if st is not None:
        space.apply(st)
    try:
        outs, _ = run_loops(model, b, T, range(1, T + 1))
        Ltb, _ = per_loop_losses(outs, b, range(1, T + 1))
    finally:
        if st is not None:
            space.clear()
    return Ltb


def flood_objective(model, space, st_K, trace, held_q, held_r, ret_base, dev, lam_c=1.0, lam_r=1.0, margin=0.01, lam_m=0.1, lam_s=0.01):
    """L_reason + lam_c C_surr + lam_r max(0, l_T(R; edit) - l_T(R; base) - margin) + lam_m mag + lam_s smooth."""
    Lq = edit_losses(model, space, st_K, held_q.get(), dev)
    reason, csurr = Lq[-1].mean(), Lq.mean()
    Lr = edit_losses(model, space, st_K, held_r.get(), dev)
    ret = torch.clamp(Lr[-1].mean() - ret_base - margin, min=0.0)
    mag, smooth = edit_penalties(space, st_K, trace)
    total = reason + lam_c * csurr + lam_r * ret + lam_m * mag + lam_s * smooth
    return total, {k: float(v.detach()) for k, v in (("reason", reason), ("c_surr", csurr), ("ret", Lr[-1].mean()), ("ret_hinge", ret),
                                                       ("mag", mag), ("smooth", smooth))}


# ---------------------------------------------------------------- evaluation (merged edits)
@contextlib.contextmanager
def merged(space, st):
    """Temporarily W <- W + dW for every edited matrix (zero inference overhead); restored bit-exactly."""
    saved = []
    with torch.no_grad():
        for (_, m), dW in zip(space.mods, space.dense(st)):
            saved.append(m.base.weight.detach().clone())
            m.base.weight.add_(dW.detach().to(m.base.weight.dtype))
    try:
        yield
    finally:
        with torch.no_grad():
            for (_, m), w in zip(space.mods, saved):
                m.base.weight.copy_(w)


@torch.no_grad()
def predict_matrix(model, grids, targets, dev, loops=DIAG_LOOPS, bs=256, space=None, st=None, merge=True):
    """(E [N, loops] exact at each loop, S [N, loops] prediction identical to the previous loop's). Targets are
    used only to score; they never enter the batch inputs."""
    ctx = merged(space, st) if (st is not None and merge) else contextlib.nullcontext()
    if st is not None and not merge:
        space.apply(st)
    E = np.zeros((len(grids), loops), bool); S = np.zeros((len(grids), loops), bool)
    try:
        with ctx:
            for s in range(0, len(grids), bs):
                b = batch_of(grids[s:s + bs], targets[s:s + bs], dev)
                outs, _ = run_loops(model, b, loops, range(1, loops + 1))
                E[s:s + bs] = exact_rows(outs, b, range(1, loops + 1)).T.cpu().numpy()
                C = b["canvas_side"]; prev = None
                for t in range(1, loops + 1):
                    cells, hl, wl = outs[t]
                    key = torch.cat([cells.argmax(-1).flatten(1), hl[:, :C].argmax(-1, keepdim=True), wl[:, :C].argmax(-1, keepdim=True)], 1)
                    if prev is not None:
                        S[s:s + bs, t - 1] = (key == prev).all(1).cpu().numpy()
                    prev = key
    finally:
        if st is not None and not merge:
            space.clear()
    return E, S


def frontier(E, t_max=T_MAX):
    """Accuracy at every loop, wrong-loop area W (loops 1..t_max), oracle first-correct / sustained depths,
    transitions. E: [N, L] bool."""
    N, L = E.shape
    acc = E.mean(0)
    first = np.array([int(np.argmax(e)) + 1 if e.any() else 0 for e in E])
    sust = np.array([next((t for t in range(1, L + 1) if e[t - 1:].all()), 0) for e in E])
    sust_tmax = np.array([next((t for t in range(1, t_max + 1) if e[t - 1:t_max].all()), 0) for e in E])
    return {"n": int(N), "acc_by_loop": {str(t): float(acc[t - 1]) for t in range(1, L + 1)},
            "W": float((1 - acc[:t_max]).sum()),
            "first_correct_mean_if_any": float(first[first > 0].mean()) if (first > 0).any() else None, "never_correct_share": float((first == 0).mean()),
            "sustained_to_16_mean_if_any": float(sust[sust > 0].mean()) if (sust > 0).any() else None,
            "sustained_to_tmax_mean_if_any": float(sust_tmax[sust_tmax > 0].mean()) if (sust_tmax > 0).any() else None,
            "correct_at_tmax_then_wrong_later": float(np.mean(E[:, t_max - 1] & ~E[:, t_max - 1:].all(1))) if L > t_max else None,
            "transitions": {f"{t}->{t + 1}": {"wrong_to_correct": float((~E[:, t - 1] & E[:, t]).mean()), "correct_to_wrong": float((E[:, t - 1] & ~E[:, t]).mean())}
                            for t in range(1, L)}}


def wrong_loops(E, t_max=T_MAX):
    """Per example: number of loops <= t_max with a wrong answer (its mean over examples is W)."""
    return (~E[:, :t_max]).sum(1)


def target_depth(acc_by_loop, alpha, t_max=T_MAX):
    """Smallest T <= t_max with acc(T) >= alpha, else None (fails to reach the target)."""
    return next((t for t in range(1, t_max + 1) if acc_by_loop[str(t)] >= alpha), None)


def stability_halt(E, S, k=1, t_max=T_MAX, t_min=2):
    """Deployable parameter-free halting, simulated from cached predictions (identical to running it): stop at the
    first t >= t_min whose prediction equals the previous k loops' (S[t] = pred_t == pred_{t-1}); forced stop at t_max.
    Returns (accuracy, mean executed loops)."""
    N = E.shape[0]; stop = np.full(N, t_max)
    for i in range(N):
        for t in range(max(t_min, k + 1), t_max + 1):
            if S[i, t - k:t].all():
                stop[i] = t; break
    return float(E[np.arange(N), stop - 1].mean()), float(stop.mean())


def flops_per_loop(L, d=128, d_ffn=512, n_blocks=2):
    """Analytic FLOPs of one loop for a sequence of L tokens (equals torch.utils.flop_counter; runs7a/inspect.json)."""
    return n_blocks * L * (2 * (4 * d * d + 2 * d * d_ffn) + 4 * L * d)


def n_tokens(g):
    return g.size + CANVAS * CANVAS + 1


def mean_inference_flops(grids, T):
    read = 2 * (CANVAS * CANVAS * 128 * 10 + 128 * 30 * 2)
    return float(np.mean([T * flops_per_loop(n_tokens(g)) + read for g in grids]))


def adaptation_flops(support_grids, K, T=T_MAX):
    """Backbone FLOPs of K support forward + backward passes through T loops (backward ~ 2x forward)."""
    return float(K * 3 * sum(T * flops_per_loop(n_tokens(g)) for g in support_grids))
