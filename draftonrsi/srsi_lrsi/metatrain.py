"""First-order meta-training of the improvement head (design §4), ported from the HyperLoRA Stage 1-2 cotangent method.

The objective for a proposal Delta theta_tau = B(psi) A(psi), with the future-task losses L_sigma evaluated after adapting sigma
under theta + Delta theta, is:

    J = sum_sigma [L_sigma(theta + Delta theta) - L_sigma(theta)]

With the adaptation treated as fixed (first order, FOMAML), its gradient is:

    grad_psi J = grad_psi sum_l < c_l , B_l A_l >,   c_l = (1/k) sum_sigma dL_sigma / dW_l   at the edited weights

The phi0 row uses dL/de at the adapted prefix, the first-order proxy for dL/dphi0.

- J (meta-training): L_sigma is the TEST-output loss of training-partition tasks. Their targets are read only here, through
  `MetaTargets`, which refuses non-training partitions.
- J_dep (deployment, stage S4): L_sigma is the held-out-demonstration loss of role-E tasks, computed by
  verifier.HeadEvaluator.cotangent. The update rule `surrogate_step` is the same.
"""
from __future__ import annotations

import contextlib
import gzip
import json
from pathlib import Path

import numpy as np
import torch

from srsi_lrsi.fast_state import _batch, adapt, ds_loss, seed_of
from srsi_lrsi.sources import ARCMINI_ROOT

TRAINING_PARTITIONS = {"arcmini_v3/base", "arcmini_v3/metatrain", "arcagi1/training"}


class MetaTargets:
    """Test outputs of TRAINING partitions only (pretraining / meta-training). Never used by a deployed stream."""

    def __init__(self, source_name, root=ARCMINI_ROOT):
        if source_name not in TRAINING_PARTITIONS:
            raise PermissionError(f"{source_name} is not a training partition")
        part = source_name.split("/")[1]
        self._t = {}
        with gzip.open(Path(root) / "privileged" / f"{part}.jsonl.gz", "rt") as f:
            for line in f:
                r = json.loads(line)
                self._t[r["uid"]] = np.asarray(r["target"], dtype=np.int8)

    def __getitem__(self, uid):
        return self._t[uid]


@contextlib.contextmanager
def temp_edit(model, A, B):
    """Add B A to each editable matrix for the block, then restore the exact previous weights."""
    mats = model.editable()
    saved = [m.base.weight.detach().clone() for _, m in mats]
    with torch.no_grad():
        for (_, m), a, b in zip(mats, A, B):
            m.base.weight.add_((b.detach() @ a.detach()).to(m.base.weight.dtype))
    try:
        yield
    finally:
        with torch.no_grad():
            for (_, m), w in zip(mats, saved):
                m.base.weight.copy_(w)


def loss_grads(model, demos, pair, K, batch, seed, device):
    """Adapt on demos (no gradient through adaptation), then dL(pair)/d[editable trunk matrices + prefix]."""
    e, _ = adapt(model, demos, K=K, batch=batch, seed=seed, device=device)
    x, y = _batch(model, [pair], device)
    W = [m.base.weight for _, m in model.editable()[:-1]]
    req = [w.requires_grad for w in W]
    for w in W:
        w.requires_grad_(True)
    e = e.clone().requires_grad_(True)
    try:
        loss, _ = ds_loss(model, e, x, y)
        g = torch.autograd.grad(loss, W + [e])
    finally:
        for w, r in zip(W, req):
            w.requires_grad_(r)
    return float(loss), [t.detach() for t in g]


def surrogate(head, obs, history, cot):
    """sum_l <c_l, B_l A_l>; its psi-gradient is the first-order meta-gradient."""
    A, B, _ = head(obs, history)
    return sum((c.to(b.dtype) * (b @ a)).sum() for c, a, b in zip(cot, A, B))


def surrogate_step(head, opt, obs, history, cot, clip=1.0):
    s = surrogate(head, obs, history, cot)
    opt.zero_grad(); s.backward()
    gn = torch.nn.utils.clip_grad_norm_(head.parameters(), clip)
    opt.step()
    return float(s.detach()), float(gn)


def meta_train_smoke(model, head, source, targets, uids, steps, k=2, K=16, batch=8, lr=1e-3, device="cpu", log=print, deadline=None):
    """J on a training-partition stream: propose from task i, judge on the next k tasks' test outputs."""
    import time
    from srsi_lrsi.head import N_HIST, HIST_DIM, observe
    opt = torch.optim.Adam(head.parameters(), lr=lr)
    hist = torch.zeros(N_HIST, HIST_DIM, device=device)
    rec = []
    for s in range(steps):
        if deadline is not None and time.time() > deadline:
            log(f"meta-train smoke: deadline reached at step {s}"); break
        i = (s * (k + 1)) % (len(uids) - k)
        t = source.load_full(uids[i])
        _, _, obs = observe(model, t, K=K, seed=seed_of("meta", s), device=device)
        with torch.no_grad():
            A, B, _ = head(obs, hist)
        cot, losses = None, []
        with temp_edit(model, A, B):
            for j in range(1, k + 1):
                f = source.load_full(uids[i + j])
                pair = (f.test_inputs[0], targets[f.uid])
                L, g = loss_grads(model, f.demos, pair, K, batch, seed_of("meta", s, j), device)
                losses.append(L)
                cot = g if cot is None else [a + b for a, b in zip(cot, g)]
        cot = [c / k for c in cot]
        sv, gn = surrogate_step(head, opt, obs, hist, cot)
        nrm = float(sum(float((b @ a).norm() ** 2) for a, b in zip(A, B)) ** 0.5)
        rec.append({"step": s, "future_test_loss": float(np.mean(losses)), "surrogate": sv, "grad_norm": gn, "edit_norm": nrm})
        log(f"meta {s}: future test loss {np.mean(losses):.3f} edit norm {nrm:.2e} grad {gn:.2e}")
    return rec
