"""Learned structured weight-edit correction (docs/STEP5_LEARNED_GENERATOR.md §2.3), in the G1/H1 lineage: per LoRA module, a network
reads the module's numeric token and predicts coefficients over the conventional directions (system.BASIS: Adam step, gradient,
momentum, parameter). The edit is  delta_tensor = sum_j c_j D_j  per tensor.

  c = c_const + dc(state)      c_const: the mean hindsight coefficients (a learned CONSTANT edit, 7SF's C1); dc from the network,
                               last layer zero-initialised, so at the start the head is exactly the constant edit.
Training stage 1 (initialisation only): imitate what the next chunk of real training did, with the EXACT relative delta-space error
  e = (|d|^2 - 2 c.b + c^T G c) / |d|^2   per tensor   (G, b, |d|^2 stored at collection; no full tensors needed)
Reported against: the constant edit, and the best single-scale Adam step (oracle scale per tensor). State dependence must beat the
constant, or the head is not used. Stage 2: outcome comparison against conventional updates on practice (D2 / pilot)."""
import json
import random

import mlx.core as mx
import mlx.nn as nn
import mlx.optimizers as optim
import numpy as np

from .bridge import TOKEN_IN, symlog


class ResidualHead(nn.Module):
    def __init__(self, n_modules=84, d=128, d_cond=64, n_basis=4):
        super().__init__()
        self.emb = nn.Embedding(n_modules, d)
        self.inp = nn.Linear(TOKEN_IN, d)
        self.cond = nn.Linear(d_cond, 2 * d)
        self.mlp = nn.Sequential(nn.LayerNorm(d), nn.Linear(d, d), nn.GELU(), nn.Linear(d, d), nn.GELU())
        self.out = nn.Linear(d, 2 * n_basis)
        self.out.weight = mx.zeros_like(self.out.weight)
        self.out.bias = mx.zeros_like(self.out.bias)
        self.c_const = mx.zeros((n_modules, 2, n_basis))
        self.n_basis, self.d_cond = n_basis, d_cond

    def __call__(self, tokens, cond=None):
        """tokens [n_mod, TOKEN_IN] (symlog applied here) -> coefficients [n_mod, 2, n_basis]."""
        n = tokens.shape[0]
        h = self.inp(symlog(tokens)) + self.emb(mx.arange(n) % self.emb.weight.shape[0])
        if cond is not None:
            g, b = mx.split(self.cond(cond), 2, axis=-1)
            h = h * (1 + mx.tanh(g)) + b
        dc = self.out(self.mlp(h)).reshape(n, 2, self.n_basis)
        return self.c_const[:n] + dc


def tokens_of(numeric, s):
    sk, st = numeric["sketch"][s], numeric["stats"][s]
    return mx.array(np.concatenate([sk.reshape(sk.shape[0], -1), st], axis=1).astype(np.float32))


def transitions(streams):
    """[(learner, pool, numeric, record)] -> items: one per hindsight transition with the snapshot taken at its START."""
    out = []
    for learner, pool, num, _ in streams:
        if "hs_gram" not in num:
            continue
        where = [tuple(w[:2]) for w in num["where"]]
        for t, (c, k) in enumerate(num["hs_where"]):
            s = where.index((int(c), int(k) - 1))               # the transition k-1 -> k starts at the snapshot of chunk k-1
            out.append({"learner": learner, "pool": pool, "num": num, "s": s, "t": t})
    return out


def rel_error(c, G, b, dd):
    """Mean relative delta-space error over tensors with a real change. c, b: [n,2,J]; G: [n,2,J,J]; dd: [n,2]."""
    quad = mx.einsum("nkj,nkjl,nkl->nk", c, G, c)
    e = (dd - 2 * (c * b).sum(-1) + quad) / mx.maximum(dd, 1e-30)
    m = dd > 0
    return (e * m).sum() / mx.maximum(m.sum(), 1)


def _arrays(it):
    n = it["num"]
    return (mx.array(n["hs_gram"][it["t"]].astype(np.float64).astype(np.float32)), mx.array(n["hs_b"][it["t"]]), mx.array(n["hs_dd"][it["t"]]))


def references(items, C_train=None):
    """Errors of: the CONSTANT edit = mean coefficients of the TRAINING transitions (the head's own c_const; the gate baseline), the
    same constant fitted on the evaluated items themselves (an oracle constant; reported only), the best single-scale Adam step (oracle
    per tensor), and the per-transition least-squares fit (lower bound). Fix (2026-12-31): the gate used to compare against the oracle
    constant fitted on the test items, which leaks the evaluation data into the baseline."""
    C_eval = np.mean([it["num"]["hs_coef"][it["t"]] for it in items], axis=0)
    C = C_eval if C_train is None else C_train
    out = {"constant": [], "constant_fitted_on_eval (oracle)": [], "adam_oracle_scale": [], "hindsight_ls (lower bound)": []}
    for it in items:
        G, b, dd = _arrays(it)
        out["constant"].append(float(rel_error(mx.array(C), G, b, dd)))
        out["constant_fitted_on_eval (oracle)"].append(float(rel_error(mx.array(C_eval), G, b, dd)))
        a = mx.zeros_like(b)
        alpha = b[..., 0] / mx.maximum(G[..., 0, 0], 1e-30)
        a = mx.concatenate([alpha[..., None], mx.zeros_like(b[..., 1:])], axis=-1)
        out["adam_oracle_scale"].append(float(rel_error(a, G, b, dd)))
        out["hindsight_ls (lower bound)"].append(float(rel_error(mx.array(it["num"]["hs_coef"][it["t"]]), G, b, dd)))
    return {k: float(np.mean(v)) for k, v in out.items()}, C


def train(train_items, test_items, steps=2000, lr=1e-3, bs=16, seed=0, eval_every=250, log=print, out_path=None):
    ref_tr, C = references(train_items)
    head = ResidualHead(n_modules=train_items[0]["num"]["sketch"].shape[1])
    head.c_const = mx.array(C)
    head.freeze(keys=["c_const"])
    opt, rng = optim.Adam(learning_rate=lr), random.Random(seed)

    def loss_fn(h, batch):
        return sum(rel_error(h(tokens_of(it["num"], it["s"])), *_arrays(it)) for it in batch) / len(batch)
    vg = nn.value_and_grad(head, loss_fn)
    curve, best = [], None
    evaluate = lambda: float(np.mean([float(rel_error(head(tokens_of(it["num"], it["s"])), *_arrays(it))) for it in test_items]))
    for step in range(1, steps + 1):
        loss, g = vg(head, rng.sample(train_items, min(bs, len(train_items))))
        opt.update(head, g)
        mx.eval(head.parameters(), opt.state)
        if step % eval_every == 0 or step == steps:
            e = evaluate()
            curve.append({"step": step, "train_loss": float(loss), "heldout_rel_error": e})
            log(json.dumps(curve[-1]))
            if best is None or e < best[0]:
                best = (e, step)
                if out_path:
                    head.save_weights(out_path)
    if out_path and best:
        head.load_weights(out_path)
    ref_te, _ = references(test_items, C)
    return head, {"curve": curve, "best_step": best[1] if best else None, "heldout": {"learned": best[0] if best else None, **ref_te}, "train_refs": ref_tr,
                  "c_const_train": C.tolist()}
