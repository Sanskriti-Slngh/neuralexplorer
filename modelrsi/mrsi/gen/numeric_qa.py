"""Numeric-reading data for the bridge (docs/STEP5_LEARNED_GENERATOR.md §2.1). Every label is computed from logged practice data, never
written by hand. One item = (snapshot of one learner at one chunk end, multiple-choice question, correct option).

  descriptive  where   which third of the network has the largest gradient (early / middle / late)
               part    attention or MLP gradients larger
  predictive   falls   will the training loss fall by more than a fifth during the next chunk            (from the run's own future)
               solves  will this concept end with at least half of its familiar problems solved
               keeps   will this concept still be at least half solved at the end of the stream (retention)
Options have distinct first tokens, so a multiple-choice score is the model's probability of each option's first token."""
import glob
import json
import os
from statistics import mean

import numpy as np

QUESTIONS = {
    "where": ("Where in the network is the gradient largest?", ("early", "middle", "late")),
    "part": ("Is the gradient larger in the attention layers or in the MLP layers?", ("attention", "MLP")),
    "falls": ("Will the training loss fall by more than a fifth during the next chunk of training?", ("yes", "no")),
    "solves": ("Will this concept end with at least half of its familiar problems solved?", ("yes", "no")),
    "keeps": ("Will this concept still be at least half solved at the end of the whole stream?", ("yes", "no")),
}
TEMPLATE = "Below is the numeric state of a learning model during training.\nQuestion: {q}\nAnswer:"


def _layer(name):
    return int(name.split("layers.")[1].split(".")[0]) if "layers." in name else 0


def _valid(g):
    return mean(float(x["valid"]) for x in g) if g else 0.0


def items_for(numeric, record, n_familiar):
    """numeric: numeric.npz contents; record: the Evaluator.run record of the same stream. -> [item]"""
    names, out = [str(n) for n in numeric["names"]], []
    thirds = [[i for i, n in enumerate(names) if _layer(n) in r] for r in (range(0, 10), range(10, 19), range(19, 1000))]
    parts = [[i for i, n in enumerate(names) if p in n] for p in ("self_attn", "mlp")]
    for s, (c, k, step) in enumerate(numeric["where"]):
        st = numeric["stats"][s]
        g = st[:, 0] + st[:, 1]
        if g.sum() == 0:
            continue
        row, loss = record["concepts"][c], record["losses"][c]
        m = lambda idx: float(g[idx].mean()) if idx else -1.0
        lab = {"where": ("early", "middle", "late")[int(np.argmax([m(t) for t in thirds]))],
               "part": ("attention", "MLP")[int(m(parts[1]) > m(parts[0]))],
               "solves": "yes" if _valid(row["plain_after"][:n_familiar]) >= 0.5 else "no"}
        per = len(loss) // 4 if loss else 0
        if per and k < 3:
            now, nxt = mean(loss[k * per:(k + 1) * per]), mean(loss[(k + 1) * per:(k + 2) * per])
            lab["falls"] = "yes" if nxt < 0.8 * now else "no"
        if row.get("end"):
            lab["keeps"] = "yes" if _valid(row["end"]) >= 0.5 else "no"
        for q, a in lab.items():
            out.append({"snapshot": s, "concept": int(c), "chunk": int(k), "question": q, "answer": a})
    return out


def text_of(numeric, s):
    """The same numbers as text, for the text-only control: per-third and per-part gradient norms, weight and moment norms."""
    names, st = [str(n) for n in numeric["names"]], numeric["stats"][s]
    g = st[:, 0] + st[:, 1]
    L = []
    for t, r in zip(("early", "middle", "late"), (range(0, 10), range(10, 19), range(19, 1000))):
        for p, key in (("attention", "self_attn"), ("MLP", "mlp")):
            sel = [i for i, n in enumerate(names) if _layer(n) in r and key in n]
            L.append(f"gradient norm, {t} {p}: {g[sel].mean() if sel else 0.0:.4g}")
    L.append(f"mean adapter norm: {st[:, 3].mean():.4g}; mean momentum norm: {st[:, 4].mean():.4g}; mean second moment: {st[:, 5].mean():.3g}")
    return "\n".join(L)


def stats_features(numeric, s):
    """Fixed features for the numbers-only baseline (logistic regression)."""
    st = numeric["stats"][s]
    names = [str(n) for n in numeric["names"]]
    f = []
    for r in (range(0, 10), range(10, 19), range(19, 1000)):
        for key in ("self_attn", "mlp"):
            sel = [i for i, n in enumerate(names) if _layer(n) in r and key in n]
            f += list(np.log1p(st[sel].mean(0)) if sel else np.zeros(st.shape[1]))
    return np.array(f, np.float32)


def load_streams(root, jsonl="d1_zoo.jsonl"):
    """D1 records -> [(learner, pool, numeric dict, run record)] for streams that have numeric state."""
    from ..evaluate import digest as record_digest, load_numeric
    out = []
    for r in (json.loads(l) for l in open(os.path.join(root, jsonl))):
        p = r.get("numeric_path")
        if p and not os.path.exists(p):              # records copied from another machine: same layout under this root's cache
            p = os.path.join(root, "cache", "adapters", os.path.basename(os.path.dirname(p)), "numeric.npz")
        num = load_numeric(p)
        recs = glob.glob(os.path.join(root, "cache", f"{r['pool']}_{r['unit']}_*.json"))
        recs = [p for p in recs if json.load(open(p)).get("system") == record_digest(r["system"])]   # the evaluator's own digest
        if num is not None and recs:
            out.append((r["learner"], r["pool"], num, json.load(open(recs[0]))))
    return out


def dataset(streams, n_familiar):
    """streams: load_streams output -> (train items from gen_zoo, held-out items from gen_select, nums by stream index)."""
    nums, tr, te = [], [], []
    for j, (learner, pool, num, rec) in enumerate(streams):
        nums.append(num)
        for it in items_for(num, rec, n_familiar):
            (te if pool == "gen_select" else tr).append({**it, "stream": j, "learner": learner})
    return tr, te, nums
