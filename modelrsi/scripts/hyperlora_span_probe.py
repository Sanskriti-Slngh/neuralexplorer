"""How much of a per-coordinate optimizer's update can the HyperLoRA edit express? (Mac, about one minute; no GPU rental.)

Each generated edit row (one A row or one B row of one LoRA matrix) is
    sum_k alpha_jk v_k + (free head)
where the v_k are that matrix side's own rows at this pass:
- Stage 1: the r parameter rows and the r gradient rows;
- Stage 2: also the r previous-edit rows.
The coefficients are per row, not per coordinate, so elementwise rescaling (e.g. Adam's m / sqrt(v)) lies outside this span.
The free head adds a learned 128-dim subspace per module type; it is not measured here.

AdamW (the evaluator baseline) trains one concept. At every pass, each matrix side of its update is projected onto the span of the
rows the generator could mix, and the fraction of the update's squared norm inside the span is reported (R^2, weighted by norm).

Two kinds of previous rows are tried for Stage 2:
- "prev_own": AdamW's own previous update rows, a lower bound on what a momentum-carrying generator would see;
- "momentum": AdamW's first moment m.
Normalised gradient (-g / RMS) is in the Stage 1 span by construction.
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


def in_span(D, V):
    """Fraction of ||D||^2 (rows of D) inside the row span of V."""
    if not np.any(D):
        return None
    Q, Rr = np.linalg.qr(V.T.astype(np.float64))                              # [d, k]; drop dependent / zero rows (B = 0 at start)
    Q = Q[:, np.abs(np.diag(Rr)) > 1e-10 * max(1e-30, float(np.abs(Rr).max()))]
    P = D.astype(np.float64) @ Q @ Q.T
    return float((P * P).sum() / (D.astype(np.float64) ** 2).sum()), float((D.astype(np.float64) ** 2).sum())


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
            acc = {"stage1": [], "stage2_prev_own": [], "stage2_momentum": []}
            for key in th:
                D = rows(nw[key] - th[key], key)
                P, G = rows(th[key], key), rows(gf[key], key)
                for name, V in (("stage1", np.concatenate([P, G])),
                                ("stage2_prev_own", np.concatenate([P, G] + ([rows(prev[key], key)] if prev else []))),
                                ("stage2_momentum", np.concatenate([P, G, rows(m[key], key)]))):
                    r = in_span(D, V)
                    if r:
                        acc[name].append(r)
            res.append({"step": step, **{n: (sum(f * w for f, w in v) / sum(w for _, w in v)) if v else None for n, v in acc.items()}})
            print(res[-1], flush=True)
            prev = {kk: nw[kk] - th[kk] for kk in th}
            R.set_adapter(new)
            for i, l in zip(idx, per):
                history[i].append((step, l))
            losses.append(float(np.mean(per)))
            step += 1
    summary = {n: float(np.mean([r[n] for r in res if r[n] is not None])) for n in ("stage1", "stage2_prev_own", "stage2_momentum")}
    json.dump({"concept": f"{fam}/{kind}", "per_pass": res, "mean_fraction_in_span": summary}, open(out, "w"), indent=1)
    print(json.dumps(summary))


if __name__ == "__main__":
    main(sys.argv[1])
