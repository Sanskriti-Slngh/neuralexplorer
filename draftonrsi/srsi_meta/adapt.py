"""Differentiable task-local adaptation loop and the meta-objective (TASK6A_DESIGN.md section 3, with the
Task 6B corrections).

adapt(inducer, space, rule, support, K) sees ONLY the support episodes (targets included). Evaluation and
retention data live in a Held container whose contents cannot be read while adapt() runs (Held.LOCK), and
adapt() refuses to receive Held objects at all. Every inner step does one forward and one backward pass on
the support set (counted separately), then one update-rule step and the trust-region projection.

mode = "first":  support gradients are taken w.r.t. stop-gradient copies of the edit factors; every feature
                 is stop-gradient; the generator's outputs and the accumulated edit stay differentiable in phi.
mode = "second": exact meta-gradient: create_graph=True through the support backward, features not stopped.
"""
from __future__ import annotations

import contextlib
import time

import numpy as np
import torch
import torch.nn.functional as F
from torch.nn.attention import SDPBackend, sdpa_kernel

from scripts.task5b_train import loss_per_example
from scripts.task5e import CANVAS, DEPTH

# ---------------------------------------------------------------- target isolation


class Held:
    """Evaluation / retention episodes. Their content cannot be read while an adaptation is running."""
    LOCK = False

    def __init__(self, episodes):
        self._eps = episodes if isinstance(episodes, dict) else list(episodes)     # dicts: Task 6C linear data

    def get(self):
        if Held.LOCK:
            raise PermissionError("evaluation / retention data are not readable during adaptation")
        return self._eps

    def __len__(self):
        return len(self._eps)


@contextlib.contextmanager
def adaptation_lock():
    prev = Held.LOCK; Held.LOCK = True
    try:
        yield
    finally:
        Held.LOCK = prev


def to_samples(eps):
    return [(f"e{i}", 0, e["demos"], e["query"], np.asarray(e["target"], np.int8)) for i, e in enumerate(eps)]


# ---------------------------------------------------------------- hooks: inputs and output gradients of editable matrices
class Capture:
    def __init__(self, space, keep_graph):
        self.space, self.keep_graph = space, keep_graph
        self.u = [[] for _ in range(space.n)]; self.y = [[] for _ in range(space.n)]; self.d = [[] for _ in range(space.n)]
        self.handles = []

    def __enter__(self):
        for l, (_, m) in enumerate(self.space.mods):
            def fwd(mod, inp, out, l=l):
                x = inp[0]
                self.u[l].append(x if self.keep_graph else x.detach())
                self.y[l].append(out if self.keep_graph else out.detach())
                if out.requires_grad:
                    out.register_hook(lambda gy, l=l: self.d[l].append(gy if self.keep_graph else gy.detach()))
            self.handles.append(m.register_forward_hook(fwd))
        return self

    def __exit__(self, *a):
        for h in self.handles:
            h.remove()

    def features(self, st):
        """Dense-gradient sketches (Psi^T G for A, G A~^T for B; G = sum_t delta_t u_t^T) and activation stats."""
        sk_A, sk_B, act = [], [], []
        dense = "D" in st
        for l in range(self.space.n):
            o, i = self.space.shapes[l]
            U = torch.cat([u.reshape(-1, i) for u in self.u[l]])
            Y = torch.cat([y.reshape(-1, o) for y in self.y[l]])
            # gradient hooks fire in REVERSE call order (backbone blocks run once per loop): reverse to align with U
            Dl = torch.cat([d.reshape(-1, o) for d in reversed(self.d[l])]) if self.d[l] else torch.zeros_like(Y)
            assert Dl.shape == Y.shape, (l, Dl.shape, Y.shape)
            act.append((U.abs().mean(0), Y.abs().mean(0)))
            if dense:
                sk_A.append(Dl.T @ U)                                    # full G for dense baselines (not used by rules)
                continue
            Psi = self.space.Psi[l]
            A = st["A"][l]; At = A / (A.norm(dim=1, keepdim=True) + 1e-12)
            if not self.keep_graph:
                At = At.detach()
            sk_A.append((Dl @ Psi).T @ U)                                # [4, in]
            sk_B.append(Dl.T @ (U @ At.T))                               # [out, 4]
        return (sk_A if dense else sk_A + sk_B), act


def loss_parts(out, batch):
    """The Task 5B per-example loss (scripts.task5b_train.loss_per_example) WITHOUT detaching its cell / size
    components, which feed the generator context (needed for an exact second-order meta-gradient)."""
    cells, hl, wl = out
    t = batch["target_cells"]
    ce = F.cross_entropy(cells.permute(0, 3, 1, 2), t, ignore_index=-100, reduction="none")
    n = (t != -100).sum((1, 2)).clamp_min(1)
    cell = ce.sum((1, 2)) / n
    size = F.cross_entropy(hl, batch["target_h"], reduction="none") + F.cross_entropy(wl, batch["target_w"], reduction="none")
    return (cell + 0.5 * size).mean(), cell.mean(), size.mean()


def task_stats(outs, batch, loss_cell, loss_size, prev_loss, keep_graph=False):
    """8 support statistics: cell CE, size CE, exact rate, mean max-prob, mean entropy, fg fraction, dims rate, loss change.
    keep_graph (exact second order): the continuous statistics stay differentiable; the discrete ones (exact
    rate, fg fraction, dims rate) have zero derivative anyway."""
    sg = (lambda x: x) if keep_graph else (lambda x: x.detach())
    cells, hl, wl = [sg(x) for x in outs]; loss_cell, loss_size = sg(loss_cell), sg(loss_size)
    C = batch["canvas_side"]; t = batch["target_cells"]; m = t != -100
    p = cells.softmax(-1); mx = p.max(-1).values; ent = -(p * p.clamp_min(1e-12).log()).sum(-1)
    pred = cells.argmax(-1)
    H = hl[:, :C].argmax(-1); W = wl[:, :C].argmax(-1)
    dims = (H == batch["target_h"]) & (W == batch["target_w"])
    exact = dims & ((pred == t) | ~m).all(-1).all(-1)
    tot = loss_cell + loss_size
    z = torch.zeros((), device=cells.device, dtype=cells.dtype)
    v = [loss_cell, loss_size, exact.to(cells.dtype).mean(), mx[m].mean(), ent[m].mean(),
         (pred[m] != 0).to(cells.dtype).mean(), dims.to(cells.dtype).mean(), z if prev_loss is None else tot - prev_loss]
    return torch.stack([x.to(cells.dtype) for x in v]), tot


# ---------------------------------------------------------------- the adaptation loop
def adapt_core(space, rule, K, dev, forward, stats, mode="first", tau=0.1, n_support=0):
    """Problem-independent adaptation loop (shared by the grid tasks and the Task 6C linear environment).

    forward()  -> dict with "loss" (support loss under the currently applied edit) and "rep" (a [n, rep_dim]
                  task representation for the generator context: grid = encoder rule vectors, linear =
                  support residuals), plus anything stats() needs.
    stats(out, prev, keep_graph) -> (8 task statistics, value carried to the next step).
    """
    dense = getattr(rule, "dense", False)
    st = space.dense_zeros() if dense else space.zeros()
    state = rule.init(space.tensors(st))
    layout = space.slot_layout(dense)
    log = {"fwd": 0, "bwd": 0, "support_episodes": n_support, "presentations": 0, "t_fwd_bwd": 0.0, "t_rule": 0.0,
           "trace": [st], "saturated": []}
    prev = None
    sync = (lambda: torch.mps.synchronize()) if dev.type == "mps" else (lambda: None)
    with adaptation_lock():
        for k in range(1, K + 1):
            ts = space.tensors(st)
            ts_in = [t.detach().requires_grad_() if (mode == "first" or not t.requires_grad) else t for t in ts]
            space.apply(space.from_tensors(st, ts_in))
            sync(); t0 = time.time()
            # exact second order needs double backward through attention: the fused SDPA kernels do not
            # implement it, the reference (MATH) backend does
            sdpa = sdpa_kernel([SDPBackend.MATH]) if mode == "second" else contextlib.nullcontext()
            with Capture(space, keep_graph=(mode == "second")) as cap, sdpa:
                out = forward()
                grads = torch.autograd.grad(out["loss"], ts_in, create_graph=(mode == "second"))
            sync(); log["t_fwd_bwd"] += time.time() - t0; log["fwd"] += 1; log["bwd"] += 1; log["presentations"] += n_support
            t0 = time.time()
            feats = None
            if hasattr(rule, "cfg"):
                sk, act = cap.features(space.from_tensors(st, ts_in))
                st_stats, prev = stats(out, prev, mode == "second")
                rv = out["rep"] if mode == "second" else out["rep"].detach()
                feats = {"sketch": sk, "act": act, "rule_vecs": rv, "task_stats": st_stats}
            new_ts, state = rule.step(ts, list(grads), state, feats=feats, k=k, K=K, space=space, st=st, layout=layout,
                                      fo=(mode == "first"))
            st = space.project(space.from_tensors(st, new_ts), tau)
            log["saturated"].append(list(getattr(space, "last_saturated", [])))
            sync(); log["t_rule"] += time.time() - t0
            log["trace"].append(st)
            if hasattr(rule, "last_components"):
                log.setdefault("components", []).append(rule.last_components)
    space.clear()
    return st, log


def adapt(ind, space, rule, support, K, dev, mode="first", tau=0.1):
    """Grid tasks (Task 6B): support episodes through the RuleInducer at loop 2."""
    if isinstance(support, Held) or not isinstance(support, list):
        raise TypeError("adapt() receives the support episodes only, as a plain list")
    samples = to_samples(support)

    def forward():
        outs, b = ind(samples, DEPTH, CANVAS, dev, read_at=[DEPTH])
        loss, lc, ls = loss_parts(outs[DEPTH], b)
        return {"loss": loss, "outs": outs[DEPTH], "b": b, "lc": lc, "ls": ls, "rep": b["rule_vec"]}

    def stats(out, prev, keep_graph):
        return task_stats(out["outs"], out["b"], out["lc"], out["ls"], prev, keep_graph=keep_graph)

    return adapt_core(space, rule, K, dev, forward, stats, mode=mode, tau=tau, n_support=len(samples))


# ---------------------------------------------------------------- outer (meta) objective
def edit_loss(ind, space, st, samples, dev):
    if st is not None:
        space.apply(st)
    outs, b = ind(samples, DEPTH, CANVAS, dev, read_at=[DEPTH])
    space.clear()
    return loss_per_example(outs[DEPTH], b)[0]


def edit_penalties(space, st_K, trace):
    """(update-magnitude, update-smoothness): sum_l (|dW_l| / |W_l|)^2 and
    sum_k sum_l |dW_l,k - dW_l,k-1|^2 / |W_l|^2 / K. Neither measures or reduces compute."""
    mag = sum(r ** 2 for r in space.rel_norms(st_K))
    smooth = torch.zeros((), device=mag.device, dtype=mag.dtype)
    if trace is not None and len(trace) > 1:
        dW = [space.dense(s) for s in trace]
        smooth = sum(sum((a - b).pow(2).sum() / (w ** 2) for a, b, w in zip(dW[k], dW[k - 1], space.wnorm)) for k in range(1, len(dW))) / (len(dW) - 1)
    return mag, smooth


def meta_objective(ind, space, st_K, st_1, held_eval, held_ret, ret_base, dev, lam_ret=1.0, margin=0.01, lam_mag=0.1,
                   lam_smooth=0.01, trace=None, w_any=0.25):
    """L_Q(K) + w_any L_Q(1) + lam_ret max(0, L_R(K) - L_R(base) - margin) + lam_mag sum (|dW|/|W|)^2
    + lam_smooth sum_k |dW_k - dW_{k-1}|^2 / K.  (The last two are update-MAGNITUDE and update-SMOOTHNESS
    penalties; they do not measure or reduce compute.)"""
    Q = to_samples(held_eval.get()); R = to_samples(held_ret.get())
    lq = edit_loss(ind, space, st_K, Q, dev)
    l1 = edit_loss(ind, space, st_1, Q, dev) if (w_any and st_1 is not None) else torch.zeros((), device=lq.device)
    lr = edit_loss(ind, space, st_K, R, dev)
    ret = torch.clamp(lr - ret_base - margin, min=0.0)
    mag, smooth = edit_penalties(space, st_K, trace)
    total = lq + w_any * l1 + lam_ret * ret + lam_mag * mag + lam_smooth * smooth
    return total, {k: float(v.detach()) for k, v in (("eval", lq), ("eval_k1", l1), ("ret", lr), ("ret_hinge", ret), ("mag", mag), ("smooth", smooth))}


@torch.no_grad()
def exact_rate(ind, space, st, eps, dev):
    from scripts.task5e import predict_inducer, score
    from srsi_model.model import decode
    if st is not None:
        space.apply(st)
    s = to_samples(eps)
    outs, _ = ind([(*x[:4], None) for x in s], DEPTH, CANVAS, dev, read_at=[DEPTH])
    grids, _, _ = decode(*outs[DEPTH], CANVAS)
    space.clear()
    return [bool(g.shape == np.asarray(e["target"]).shape and np.array_equal(g, e["target"])) for g, e in zip(grids, eps)]
