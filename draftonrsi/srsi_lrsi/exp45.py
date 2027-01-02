"""Experiments 4 / 5 / 5b evaluation helpers (reports/LOOPED_RSI_V2_EXP45_PREREG.md). Frozen models; no target is used here.
gen_eval: V views x 2 loops with an optional memory read. mem_demos (optional) builds the MEMORY from different demonstrations
(shuffled or another task's) while the task PREFIX keeps the real ones -- the controls that test whether the cross-attention
actually uses the demonstrations."""
from __future__ import annotations

import numpy as np
import torch

from srsi_lrsi import v2 as V
from srsi_lrsi.fast_state import apply_aug, invert_aug
from srsi_lrsi.selector import gkey
from srsi_lrsi.trm_lite import decode_grid, encode_grid


@torch.no_grad()
def gen_eval(model, enc, mem, kind, demos, query, augs, s, dev, loops=2, mem_demos=None):
    E = model.c.emb_len
    cs = model.rope_at(V.seq_positions(s, E).to(dev))
    C = torch.cat([V._enc_ctx(demos, a, s) for a in augs]).to(dev)                       # [A, n, 2, L]
    M = torch.ones(C.shape[0], C.shape[1], dtype=torch.bool, device=dev)
    P = V.prefix_from(model, enc(model, C, M, s))
    X = torch.tensor(np.stack([encode_grid(apply_aug(query, a), s) for a in augs]), device=dev)
    inj = model.embed_inputs(X, P)
    if mem is not None:
        if mem_demos is not None:
            Cm = torch.cat([V._enc_ctx(mem_demos, a, s) for a in augs]).to(dev)
            Mm = torch.ones(Cm.shape[0], Cm.shape[1], dtype=torch.bool, device=dev)
        else:
            Cm, Mm = C, M
        add = V.memory_add(model, enc, mem, kind, X, Cm, Mm, s)
        inj = torch.cat([inj[:, :E], inj[:, E:] + add], 1)
    carry = model.init_carry(len(augs), dev, inj.shape[1])
    grids, pred, qs = [], [], []
    for _ in range(loops):
        carry, r = model.step(carry, inj, cs)
        toks = r.logits.float().argmax(-1).cpu().numpy()
        row = []
        for t, a in zip(toks, augs):
            g = decode_grid(t, s); k = gkey(None if g is None else invert_aug(g, a))
            if k is None:
                row.append(-1); continue
            if k not in grids:
                grids.append(k)
            row.append(grids.index(k))
        pred.append(row); qs.append(r.q_halt.float().cpu().numpy())
    return {"grids": grids, "pred": np.array(pred, np.int16), "q": np.stack(qs).astype(np.float32)}


def shuffled_outputs(demos):
    """Break input-output pairing: rotate the outputs across the pairs (a derangement for n >= 2)."""
    outs = [y for _, y in demos]
    return [(x, outs[(i + 1) % len(outs)]) for i, (x, _) in enumerate(demos)]
