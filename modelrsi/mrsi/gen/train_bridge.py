"""Stage B1: train the numeric bridge so the frozen generator model READS numbers (docs/STEP5_LEARNED_GENERATOR.md §2.1).

Loss: cross-entropy over the options' first tokens of multiple-choice questions about a learner's numeric state (gen/numeric_qa.py),
the model frozen, only the bridge trained. Training items come from gen_zoo learners; held-out gen_select learners decide early stopping
and report. Controls on the same held-out items:
  majority      always the most frequent training answer per question
  shuffled      the trained bridge fed ANOTHER snapshot's numbers (tests that the specific numbers are used)
  text          the same numbers written as text, no bridge (tests the bridge against the model reading numbers as text)
  logreg        logistic regression on the same statistics (the numbers-only baseline)
The bridge counts as reading numbers only if it beats all four on held-out learners, per predictive question."""
import json
import random
import time

import mlx.core as mx
import mlx.nn as nn
import mlx.optimizers as optim
import numpy as np

from .bridge import NumericBridge, soft_tokens
from .numeric_qa import QUESTIONS, TEMPLATE, stats_features, text_of


def option_ids(tok):
    out = {}
    for q, (_, opts) in QUESTIONS.items():
        ids = [tok.encode(" " + o, add_special_tokens=False)[0] for o in opts]
        assert len(set(ids)) == len(ids), q
        out[q] = ids
    return out


def _logits_last(model, E, last):
    h = model.model(None, input_embeddings=E)
    h = mx.take_along_axis(h, last[:, None, None], axis=1)[:, 0]
    return model.model.embed_tokens.as_linear(h) if model.args.tie_word_embeddings else model.lm_head(h)


def _batch(model, tok, bridge, items, nums, text=False, shuffle=None):
    """Embeddings [B, L, d] = [soft tokens ; prompt] (right-padded) and the index of each prompt's last token."""
    emb = model.model.embed_tokens
    seqs, last = [], []
    for it in items:
        q = QUESTIONS[it["question"]][0]
        num = nums[it["stream"]]
        s = it["snapshot"]
        prompt = TEMPLATE.format(q=q)
        if text:
            prompt = prompt.replace("training.\n", "training.\n" + text_of(num, s) + "\n")
        ids = mx.array(tok.encode(prompt))
        parts = [emb(ids)]
        if not text:
            src = shuffle[id(it)] if shuffle else (it["stream"], s)
            parts.insert(0, soft_tokens(bridge, emb, tok, nums[src[0]], src[1]).astype(parts[0].dtype))
        x = mx.concatenate(parts, axis=0)
        seqs.append(x)
        last.append(x.shape[0] - 1)
    L = max(x.shape[0] for x in seqs)
    pad = emb(mx.array([tok.eos_token_id]))                              # padding = a real token embedding, never zeros (see bridge.BASE_TOKEN)
    E = mx.stack([mx.concatenate([x, mx.repeat(pad, L - x.shape[0], axis=0).astype(x.dtype)]) if x.shape[0] < L else x for x in seqs])
    return E, mx.array(last)


def _loss(bridge, model, tok, items, nums, opt_ids):
    E, last = _batch(model, tok, bridge, items, nums)
    lg = _logits_last(model, E, last).astype(mx.float32)
    loss = 0.0
    for b, it in enumerate(items):
        ids = opt_ids[it["question"]]
        z = lg[b][mx.array(ids)]
        loss = loss + (mx.logsumexp(z) - z[QUESTIONS[it["question"]][1].index(it["answer"])])
    return loss / len(items)


def accuracy(model, tok, bridge, items, nums, opt_ids, text=False, shuffle=None, bs=16):
    hit = {}
    for i in range(0, len(items), bs):
        chunk = items[i:i + bs]
        E, last = _batch(model, tok, bridge, chunk, nums, text=text, shuffle=shuffle)
        lg = _logits_last(model, E, last).astype(mx.float32)
        for b, it in enumerate(chunk):
            pred = int(mx.argmax(lg[b][mx.array(opt_ids[it["question"]])]))
            hit.setdefault(it["question"], []).append(pred == QUESTIONS[it["question"]][1].index(it["answer"]))
    return {q: float(np.mean(v)) for q, v in hit.items()}


def logreg_fit_predict(X, y, Xt, l2=1e-2, steps=3000, lr=0.5):
    """Multinomial logistic regression (numpy, standardised features, L2, full-batch gradient descent): the numbers-only baseline."""
    mu, sd = X.mean(0), X.std(0) + 1e-6
    X, Xt = (X - mu) / sd, (Xt - mu) / sd
    cls = sorted(set(y))
    Y = np.eye(len(cls))[[cls.index(v) for v in y]]
    W, b = np.zeros((X.shape[1], len(cls))), np.zeros(len(cls))
    for _ in range(steps):
        Z = X @ W + b
        P = np.exp(Z - Z.max(1, keepdims=True)); P /= P.sum(1, keepdims=True)
        W -= lr * (X.T @ (P - Y) / len(X) + l2 * W)
        b -= lr * (P - Y).mean(0)
    return np.array(cls)[np.argmax(Xt @ W + b, 1)]


def baselines(train, test, nums):
    out = {"majority": {}, "logreg": {}}
    for q in QUESTIONS:
        tr, te = [x for x in train if x["question"] == q], [x for x in test if x["question"] == q]
        if not tr or not te:
            continue
        maj = max(set(x["answer"] for x in tr), key=[x["answer"] for x in tr].count)
        out["majority"][q] = float(np.mean([x["answer"] == maj for x in te]))
        X = lambda xs: np.stack([stats_features(nums[x["stream"]], x["snapshot"]) for x in xs])
        y = lambda xs: np.array([x["answer"] for x in xs])
        if len(set(y(tr))) > 1:
            out["logreg"][q] = float(np.mean(logreg_fit_predict(X(tr), y(tr), X(te)) == y(te)))
        else:
            out["logreg"][q] = out["majority"][q]
    return out


def train(model, tok, train_items, test_items, nums, steps=1500, bs=16, lr=1e-3, eval_every=250, log=print, seed=0, d_model=None, out_path=None):
    # The language model stays frozen by construction: gradients are taken with respect to the bridge only (value_and_grad(bridge)).
    # It is NOT frozen in place, which would change a model the caller may still train.
    bridge = NumericBridge(d_model or model.model.embed_tokens.weight.shape[1])
    bridge.enabled = True
    opt_ids, rng = option_ids(tok), random.Random(seed)
    vg = nn.value_and_grad(bridge, lambda b, items: _loss(b, model, tok, items, nums, opt_ids))
    opt = optim.Adam(learning_rate=lr)
    best, curve, t0 = None, [], time.perf_counter()
    for step in range(1, steps + 1):
        items = rng.sample(train_items, min(bs, len(train_items)))
        loss, g = vg(bridge, items)
        opt.update(bridge, g)
        mx.eval(bridge.parameters(), opt.state, loss)
        if step % eval_every == 0 or step == steps:
            acc = accuracy(model, tok, bridge, test_items, nums, opt_ids)
            curve.append({"step": step, "loss": float(loss), "heldout": acc, "s": round(time.perf_counter() - t0, 1)})
            log(json.dumps(curve[-1]))
            score = np.mean(list(acc.values()))
            if best is None or score > best[0]:
                best = (score, step)
                if out_path:
                    bridge.save_weights(out_path)
    if out_path and best:
        bridge.load_weights(out_path)                 # the held-out best, not the last step
    return bridge, curve, best[1] if best else None


def controls(model, tok, bridge, train_items, test_items, nums, seed=0):
    """Held-out accuracy of the trained bridge and every control."""
    opt_ids, rng = option_ids(tok), random.Random(f"shuffle/{seed}")
    keys = sorted({(x["stream"], x["snapshot"]) for x in test_items})
    shuffle = {}
    for x in test_items:
        other = [k for k in keys if k[0] != x["stream"]]
        shuffle[id(x)] = rng.choice(other) if other else (x["stream"], x["snapshot"])
    return {"bridge": accuracy(model, tok, bridge, test_items, nums, opt_ids), "shuffled": accuracy(model, tok, bridge, test_items, nums, opt_ids, shuffle=shuffle),
            "text": accuracy(model, tok, bridge, test_items, nums, opt_ids, text=True), **baselines(train_items, test_items, nums)}
