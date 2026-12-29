"""Privileged target access: for the evaluator process and the dataset audit ONLY.

Learning code (srsi_model/, and any later generator/verifier/RSI code) must not import
this module; tests/test_separation.py checks that statically.
"""
from __future__ import annotations

import numpy as np

UNSEAL_PHRASE = "final-transfer-evaluation"
ALLOWED_PURPOSES = {"evaluator", "audit", "test", "setup"}  # setup: experimenter-side episode selection; writes no targets


def load_targets(d, split, unseal=None, purpose=None):
    """{uid: (target grid, ...)} for every episode of `split`."""
    if purpose not in ALLOWED_PURPOSES:
        raise PermissionError(f"privileged target access requires purpose in {sorted(ALLOWED_PURPOSES)}")
    sealed = split in d.C.SEALED_SPLITS
    if sealed and unseal != UNSEAL_PHRASE:
        raise PermissionError(f"'{split}' is sealed; pass unseal='{UNSEAL_PHRASE}'")
    p = d.root / ("sealed" if sealed else "targets") / (f"{split}_targets.npz" if sealed else f"{split}.npz")
    z = np.load(p, allow_pickle=False)
    grids, shapes, offsets = z["grids"], z["shapes"], z["offsets"]
    out = {}
    for i, u in enumerate(z["uid"]):
        ts = []
        for j in z["query_out"][i]:
            if j < 0:
                continue
            h, w = shapes[j]; o = offsets[j]
            ts.append(grids[o:o + h * w].reshape(h, w).copy())
        out[str(u)] = tuple(ts)
    return out
