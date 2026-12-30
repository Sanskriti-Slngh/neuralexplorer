"""Task 9C environment: the Task 6C-T rank-4 linear environment (d = 16, edit space rank 4, n_S = 32, tau = 0.5),
extended so that STRUCTURE and RANK vary independently, with fresh random namespaces.

Reused unchanged: srsi_meta.linear.LinearEnv (same W0, same original families F_train / F_val / F_test with m = 3),
adaptation, objective, oracle and metrics. Added:
  * new latent families of dimension m = 4 (so structured edits of every rank 1..4 exist), in a fresh namespace:
      construction families C0..C5 (stage groups, C-stream), validation families V0, V1, held-out families H0..H3
      (final evaluation only: held-out subspaces);
  * task(ns, kind, fam, rank, i, seed): hidden edit dW* of EXACT rank r, either structured (U_f a, V_f b with a, b in
    R^{m x r}) or unstructured (Gaussian u, v); relative norm rho ~ U(0.2, 0.4) < tau = 0.5, so every target is inside
    the trust region and representable by the rank-4 edit space.
Task RNG keys start with "srsi-9c" (6C/6C-T used "srsi-6c"), so no 9C task coincides with any earlier task.
The original-distribution tasks (retention, reproduction) use the ORIGINAL families with fresh 9C keys.
"""
from __future__ import annotations

import hashlib

import numpy as np
import torch

from srsi_meta import linear as L
from srsi_meta.adapt import Held

CFG9C = L.EnvConfig(d=16, rank=4, n_support=32)                 # identical to the 6C-T rank-4 configuration
M_NEW = 4
NEW_FAMILIES = {"construct": [f"C{i}" for i in range(6)], "val": ["V0", "V1"], "heldout": [f"H{i}" for i in range(4)]}


def rng9(*key):
    return np.random.default_rng(int.from_bytes(hashlib.sha256("|".join(map(str, ("srsi-9c",) + key)).encode()).digest()[:8], "little"))


class Env9C(L.LinearEnv):
    def __init__(self, cfg: L.EnvConfig = CFG9C, dtype=torch.float64, device="cpu"):
        super().__init__(cfg, dtype, device)                       # W0 and original families exactly as in 6C-T rank-4
        d = cfg.d
        for group in NEW_FAMILIES.values():
            for f in group:
                self.families[f] = (L._orth(rng9("fam", f, "U", d), d, M_NEW), L._orth(rng9("fam", f, "V", d), d, M_NEW))

    def edit(self, rng, kind, fam, rank):
        d = self.cfg.d
        if kind == "unstructured":
            U, V = rng.standard_normal((d, rank)), rng.standard_normal((d, rank))
        else:
            Uf, Vf = self.families[fam]
            m = Uf.shape[1]
            U, V = Uf @ rng.standard_normal((m, rank)), Vf @ rng.standard_normal((m, rank))
        M = U @ V.T
        rho = rng.uniform(*self.cfg.rho)
        return M * (rho * float(self.W0.norm()) / np.linalg.norm(M)), rho

    def task9(self, ns, kind, fam, rank, i, seed=0):
        """One task. ns = namespace (construct / cstream / val / final / repro / orig ...); seed = task-stream seed."""
        rng = rng9("task", ns, kind, fam, rank, i, seed)
        dW, rho = self.edit(rng, kind, fam, rank)
        Ws = self.W0.cpu().numpy() + dW
        XS = rng.standard_normal((self.cfg.n_support, self.cfg.d)); XQ = rng.standard_normal((self.cfg.n_eval, self.cfg.d))
        YS, YQ = XS @ Ws.T, XQ @ Ws.T
        T = lambda a: torch.tensor(a, dtype=self.dtype, device=self.dev)
        return {"split": f"{ns}:{kind}:{fam}:r{rank}:s{seed}", "i": i, "kind": kind, "family": fam, "rank": rank, "rho": float(rho),
                "support": {"X": T(XS), "Y": T(YS)}, "eval": Held({"X": T(XQ), "Y": T(YQ)}), "hidden": Held({"dW": T(dW)}),
                "support_rank": int(np.linalg.matrix_rank(XS)), "support_condition": float(np.linalg.cond(XS))}


# ---------------------------------------------------------------- task cells and groups (fixed before any run)
STRUCT = [("structured", r) for r in (1, 2, 3, 4)]
UNSTR = [("unstructured", r) for r in (1, 2, 3, 4)]
MIXED = STRUCT + UNSTR
STAGE_CELLS = {1: STRUCT, 2: [("unstructured", 1), ("unstructured", 2)], 3: [("unstructured", 3), ("unstructured", 4)]}
ORIG_RANK_PARAM = 4                                               # 6C-T rank-4 config: structured m = 3 -> intrinsic rank 3


def cell_task(env, ns, cell, j, seed, fams):
    """j-th task of a cell; structured tasks cycle through the given families, unstructured ignore them."""
    kind, r = cell
    fam = fams[j % len(fams)] if kind == "structured" else None
    return env.task9(ns, kind, fam, r, j, seed)


def group_tasks(env, ns, cells, n_per_cell, seed, fams):
    return [cell_task(env, ns, c, j, seed, fams) for c in cells for j in range(n_per_cell)]


def eval_sets(env, n):
    """Untouched final evaluation sets (fixed across stream seeds; namespace 'final').
    in-family new tasks (construction families), held-out subspaces, unstructured, original distribution, original unfamiliar."""
    S = {}
    for (kind, r) in STRUCT:
        S[f"S_in_r{r}"] = [env.task9("final", kind, NEW_FAMILIES["construct"][j % 6], r, j) for j in range(n)]
        S[f"S_held_r{r}"] = [env.task9("final", kind, NEW_FAMILIES["heldout"][j % 4], r, j) for j in range(n)]
    for (kind, r) in UNSTR:
        S[f"U_r{r}"] = [env.task9("final", kind, None, r, j) for j in range(n)]
    S["orig_in"] = [env.task9("final", "structured", "F_train", ORIG_RANK_PARAM, j) for j in range(n)]
    S["orig_out"] = [env.task9("final", "structured", "F_test", ORIG_RANK_PARAM, j) for j in range(n)]
    return S


def val_sets(env, n):
    """Validation (tuning / meta-lr selection only): validation families V0, V1 and fresh unstructured tasks."""
    S = {f"S_val_r{r}": [env.task9("val", "structured", NEW_FAMILIES["val"][j % 2], r, j) for j in range(n)] for (_, r) in STRUCT}
    S.update({f"U_val_r{r}": [env.task9("val", "unstructured", None, r, j) for j in range(n)] for (_, r) in UNSTR})
    return S
