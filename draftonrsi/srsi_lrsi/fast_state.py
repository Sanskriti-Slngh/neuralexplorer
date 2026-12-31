"""Task-local fast state, conventional adaptation on demonstrations, solving and held-out scoring (design §3.1, §4).

- `adapt(model, demos)`: AdamW on the per-task prefix e (initialised from phi0), K steps on augmented demonstrations with
  deep supervision. The trunk and phi0 are not changed (checked by tests).
- `solve(model, e, test_inputs)`: an augmentation vote. Returns the top-2 distinct candidates per test input.
- `heldout(model, demos, pair)`: adapt on `demos`, then score one held-out pair (loss and exact). Only verifier and head-evaluator
  code passes a reserved pair here.
"""
from __future__ import annotations

import contextlib
import hashlib
from collections import Counter

import numpy as np
import torch
import torch.nn.functional as F

from srsi_lrsi.trm_lite import decode_grid, encode_grid

# ---------------------------------------------------------------- invertible augmentations: D8 x colour permutation (0 fixed)
D8 = [(k, f) for f in (False, True) for k in range(4)]


def seed_of(*key):
    return int.from_bytes(hashlib.sha256("|".join(map(str, key)).encode()).digest()[:4], "little")


def augmentations(n, seed):
    """n augmentations [(rot k, flip, perm)]; the first is always the identity."""
    rng = np.random.default_rng(seed)
    out = [(0, False, np.arange(10))]
    while len(out) < n:
        k, f = D8[rng.integers(8)]
        perm = np.concatenate([[0], 1 + rng.permutation(9)])
        out.append((k, f, perm))
    return out


def apply_aug(g, a):
    k, f, perm = a
    g = np.rot90(np.asarray(g), k)
    if f:
        g = np.fliplr(g)
    return perm[g].astype(np.int8)


def invert_aug(g, a):
    k, f, perm = a
    inv = np.argsort(perm)
    g = inv[np.asarray(g)]
    if f:
        g = np.fliplr(g)
    return np.rot90(g, -k).astype(np.int8)


# ---------------------------------------------------------------- losses
@contextlib.contextmanager
def frozen(model):
    req = [p.requires_grad for p in model.parameters()]
    for p in model.parameters():
        p.requires_grad_(False)
    try:
        yield
    finally:
        for p, r in zip(model.parameters(), req):
            p.requires_grad_(r)


def _batch(model, pairs, device):
    s = model.c.side
    x = torch.tensor(np.stack([encode_grid(a, s) for a, _ in pairs]), device=device)
    y = torch.tensor(np.stack([encode_grid(b, s) for _, b in pairs]), device=device)
    return x, y


def ds_loss(model, prefix, x, y):
    """Deep-supervision loss: mean over steps of per-cell cross-entropy (all side x side cells, PAD/EOS included)."""
    recs = model.run(x, prefix)
    return torch.stack([F.cross_entropy(r.logits.reshape(-1, r.logits.shape[-1]), y.reshape(-1)) for r in recs]).mean(), recs


def adapt(model, demos, K=32, lr=3e-2, batch=16, n_aug=8, seed=0, device="cpu"):
    """-> (e [emb_len, d] detached, log). Gradients only w.r.t. e."""
    augs = augmentations(n_aug, seed)
    pairs = [(apply_aug(x, a), apply_aug(y, a)) for x, y in demos for a in augs]
    e = model.phi0.value.detach().clone().to(device).requires_grad_(True)
    opt = torch.optim.AdamW([e], lr=lr, weight_decay=0.0)
    g = torch.Generator().manual_seed(seed)
    log = []
    with frozen(model):
        for _ in range(K):
            idx = torch.randint(len(pairs), (min(batch, len(pairs)),), generator=g).tolist()
            x, y = _batch(model, [pairs[i] for i in idx], device)
            loss, _ = ds_loss(model, e, x, y)
            opt.zero_grad(); loss.backward(); opt.step()
            log.append(loss.item())
    return e.detach(), {"loss": log}


@torch.no_grad()
def predict(model, e, grids, device="cpu"):
    """Final-step argmax token maps -> decoded grids (None if no valid frame)."""
    x = torch.tensor(np.stack([encode_grid(g, model.c.side) for g in grids]), device=device)
    recs = model.run(x, e)
    toks = recs[-1].logits.argmax(-1).cpu().numpy()
    return [decode_grid(t, model.c.side) for t in toks], recs


def solve(model, e, test_inputs, n_aug=8, seed=0, device="cpu"):
    """Augmentation vote -> per test input, a list of <= 2 distinct candidate grids."""
    augs = augmentations(n_aug, seed)
    out = []
    for x in test_inputs:
        preds, _ = predict(model, e, [apply_aug(x, a) for a in augs], device)
        votes = Counter()
        keep = {}
        for p, a in zip(preds, augs):
            if p is None:
                continue
            g = invert_aug(p, a)
            k = (g.shape, g.tobytes())
            votes[k] += 1; keep[k] = g
        top = [keep[k] for k, _ in votes.most_common(2)]
        out.append(top or [None])
    return out


def heldout(model, demos, pair, K=32, seed=0, device="cpu"):
    """Adapt on `demos` (the held-out pair excluded), then score `pair`: (loss, exact). Verifier / head-evaluator use only."""
    e, _ = adapt(model, demos, K=K, seed=seed, device=device)
    x, y = _batch(model, [pair], device)
    with torch.no_grad():
        loss, recs = ds_loss(model, e, x, y)
        pred = decode_grid(recs[-1].logits.argmax(-1)[0].cpu().numpy(), model.c.side)
    exact = pred is not None and pred.shape == pair[1].shape and np.array_equal(pred, pair[1])
    return float(loss), bool(exact)
