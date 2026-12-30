"""Flood-fill adapters for the persistent lifetime (integration environment only; nothing here is optimised).

Deployment policy (label-free adaptive computation): run loops until the prediction is identical to the previous
loop's (t >= 2), else stop at T_MAX; the answer is the prediction at the exit loop; cost = loops computed.
Wrong-loop area W (loops 1-8, fixed depth) is kept as a diagnostic.
"""
from __future__ import annotations

import contextlib

import numpy as np
import torch

from srsi_meta import flood_adapt as FA
from srsi_meta import hyperlora as HL
from srsi_meta import speculative as SP
from srsi_persist.psv import Selection
from srsi_persist.versioning import low_rank

T_MAX = 8


@torch.no_grad()
def outcomes(model, space, st, pairs, dev):
    """Per instance: exact [N, 8], loss [N, 8], stable [N, 8] (pred_t == pred_{t-1}), exit loop, correct at exit, W."""
    ctx = FA.merged(space, st) if st is not None else contextlib.nullcontext()
    with ctx:
        b = FA.batch_of([g for g, _ in pairs], [y for _, y in pairs], dev)
        outs, _ = FA.run_loops(model, b, T_MAX, range(1, T_MAX + 1))
        ex = FA.exact_rows(outs, b, range(1, T_MAX + 1)).T.cpu().numpy()
        L, _ = FA.per_loop_losses(outs, b, range(1, T_MAX + 1))
        C = b["canvas_side"]; prev = None; stab = []
        for t in range(1, T_MAX + 1):
            cells, hl, wl = outs[t]
            key = torch.cat([cells.argmax(-1).flatten(1), hl[:, :C].argmax(-1, keepdim=True), wl[:, :C].argmax(-1, keepdim=True)], 1)
            stab.append(torch.zeros(len(key), dtype=torch.bool, device=dev) if prev is None else (key == prev).all(1)); prev = key
    stab = torch.stack(stab, 1).cpu().numpy()
    first = np.array([next((t for t in range(2, T_MAX + 1) if s[t - 1]), T_MAX) for s in stab])
    correct = ex[np.arange(len(ex)), first - 1]
    return {"exact": ex, "loss": L.T.float().cpu().numpy(), "stable": stab, "exit": first, "correct": correct.astype(float),
            "W": (~ex).sum(1).astype(float)}


def refresh_generator(hyp, space):
    """The trainable decoders' gradient path scales by ||W_l||: use the CURRENT weights' norms (Task 8 B1)."""
    hyp.wnorm = list(space.wnorm)


def propose(model, space, H, hyp, support, dev, tau=0.1):
    """Generator candidates RELATIVE TO THE CURRENT WEIGHTS: the support pass runs at the live (persistent) base
    weights, so G, U, D and the context are those of theta_v; the trust region uses the current norms."""
    refresh_generator(hyp, space)
    feats = HL.support_features(model, space, support, dev)
    with torch.no_grad():
        cands, _ = SP.candidate_set_dec(H, hyp, feats, space, tau)
    return cands, feats


def task_local_select(model, space, cands, check, dev, delta=0.25):
    """T1 (UNVERIFIED): measured 4-instance check; candidates passing (a) W gain >= delta and (b) no loss of exact-at-8
    against c0; among those, the lowest continuous loss area (7V: better small-n selection). Else c0."""
    rows = [outcomes(model, space, st, check, dev) for st in cands]
    W = [r["W"].mean() for r in rows]; c8 = [r["exact"][:, -1].sum() for r in rows]; LW = [r["loss"].sum(1).mean() for r in rows]
    ok = [k for k in range(1, len(cands)) if W[0] - W[k] >= delta and c8[k] >= c8[0]]
    k = min(ok, key=lambda k: (LW[k], k)) if ok else 0
    return Selection(index=k), {"W_check": W, "LW_check": LW}


def consolidate(dense_list, rank, trust, wnorm, scales=(1.0, 0.5)):
    """Provisional candidate(s) from buffered task-local edits (all relative to the same head): mean dense edit,
    truncated to rank r, rescaled by the trust region (current norms); one candidate per scale factor."""
    mean = [torch.stack([d[l] for d in dense_list]).mean(0) for l in range(len(dense_list[0]))]
    A, B = low_rank(mean, rank)
    lr_dense = [b @ a for a, b in zip(A, B)]
    out = []
    for s in scales:
        Ds = trust.scale([x.to(torch.float64) for x in lr_dense], wnorm, s)
        out.append(low_rank(Ds, rank))
    return out


def conventional_edit(model, space, support, dev, lr=1e-3, K=4, tau=0.1):
    """Persistent conventional baseline: K dense-Adam steps on the support at the CURRENT weights (7-PoC frozen lr),
    projected to the trust region relative to the current norms."""
    st, lg = FA.adapt_flood(model, space, FA.CONV["Adam_dense"](lr), support, K, dev, tau=tau)
    return {k: [x.detach() for x in v] for k, v in st.items()}, lg
