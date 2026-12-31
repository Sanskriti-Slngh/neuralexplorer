"""Mixing-span probe: how much of an AdamW update lies in the row span the HyperLoRA MIXING head can combine.

This is NOT the full generator's capacity:
- the learned free head (a 128-dim subspace per module type) is excluded;
- the "previous update" rows are AdamW's OWN previous update, which a generator would only have if it had produced AdamW-like updates itself.

Each generated edit row (one A row or B row of one LoRA matrix) has the mixing part sum_k alpha_jk v_k, where the v_k are that
matrix side's own rows at this pass:
- Stage 1: the r parameter rows and the r gradient rows;
- Stage 2: also the r previous-edit rows.
The coefficients are per row, not per coordinate, so elementwise rescaling (e.g. Adam's m / sqrt(v)) generally lies outside the span.

AdamW (the evaluator baseline) trains one concept. At every pass, each matrix side of its update is projected onto the span, and the
norm-weighted fraction of the update's squared norm inside the span is reported.
- Rank detection: SVD (singular values > 1e-10 x the largest; also 1e-6, on the same trajectory, for threshold sensitivity).
- The unpivoted-QR version used first is reported alongside, on the same data, for comparison.
Span sets: stage1 (P, G); stage2_prev_own (P, G, AdamW's previous update); stage2_momentum (P, G, AdamW's first moment m).
"""
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import mlx.core as mx
from mlx.utils import tree_flatten

from mrsi import evaluate as E
from mrsi import tasks2 as T
from mrsi.learner import BASELINE, Learner
from mrsi.model import Reasoner

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import hyperlora_run as RUN  # noqa: E402


def rows(x, key):
    return np.array(x).T if key.endswith("lora_a") else np.array(x)          # [r, d]


def in_span(D, V, method="svd", tol=1e-10):
    """(fraction of ||D||^2 inside the row span of V, ||D||^2). svd: orthonormal basis from the right singular vectors with
    singular value > 1e-10 x the largest; qr: unpivoted QR with |diag R| > 1e-10 x max |R| (the first version; kept for comparison)."""
    D, V = D.astype(np.float64), V.astype(np.float64)
    if not np.any(D):
        return None
    if method == "svd":
        _, S, Vt = np.linalg.svd(V, full_matrices=False)
        Q = Vt[S > tol * max(S.max(), 1e-300)].T                                  # [d, rank]
    else:
        Q, Rr = np.linalg.qr(V.T)
        Q = Q[:, np.abs(np.diag(Rr)) > 1e-10 * max(1e-30, float(np.abs(Rr).max()))]
    P = D @ Q @ Q.T
    return float((P * P).sum() / (D * D).sum()), float((D * D).sum())


def main(out):
    R = Reasoner()
    R.reset(0)
    L = Learner(BASELINE, 0)
    fam, split, cs, kind = E.concepts_for("gen_zoo", 300)[2]                  # math/ops
    c = T.make_concept(fam, split, cs, kind, ())
    train, look, iid, ood = RUN.concept_data(c, 300)
    L.begin_concept()
    history, losses, prev, res, step = [[] for _ in train], [], None, [], 0
    for k in range(4):
        pool = train[:(k + 1) * 16]
        for u in range(6):
            idx, mem = L.select_examples(pool, history, 8)
            per, g = R.grads([pool[i] for i in idx], [1.0] * len(idx))
            th = dict(tree_flatten(R.adapter()))
            lr = L.adapt_learning_rate(step, losses)
            new, _ = L.update_weights(R.adapter(), g, lr)
            nw, gf = dict(tree_flatten(new)), dict(tree_flatten(g))
            m = dict(tree_flatten(L.opt["m"]))
            acc = {f"{n}_{m}": [] for n in ("stage1", "stage2_prev_own", "stage2_momentum") for m in ("svd", "svd1e-6", "qr")}
            for key in th:
                D = rows(nw[key] - th[key], key)
                P, G = rows(th[key], key), rows(gf[key], key)
                for name, V in (("stage1", np.concatenate([P, G])),
                                ("stage2_prev_own", np.concatenate([P, G] + ([rows(prev[key], key)] if prev else []))),
                                ("stage2_momentum", np.concatenate([P, G, rows(m[key], key)]))):
                    for meth, tol in (("svd", 1e-10), ("svd1e-6", 1e-6), ("qr", 1e-10)):     # threshold sensitivity on the same trajectory
                        r = in_span(D, V, meth[:3] if meth != "qr" else "qr", tol)
                        if r:
                            acc[f"{name}_{meth}"].append(r)
            res.append({"step": step, **{n: (sum(f * w for f, w in v) / sum(w for _, w in v)) if v else None for n, v in acc.items()}})
            print(res[-1], flush=True)
            prev = {kk: nw[kk] - th[kk] for kk in th}
            R.set_adapter(new)
            for i, l in zip(idx, per):
                history[i].append((step, l))
            losses.append(float(np.mean(per)))
            step += 1
    summary = {n: float(np.mean([r[n] for r in res if r[n] is not None])) for n in acc}
    json.dump({"concept": f"{fam}/{kind}", "per_pass": res, "mean_fraction_in_span": summary}, open(out, "w"), indent=1)
    print(json.dumps(summary))


if __name__ == "__main__":
    main(sys.argv[1])
