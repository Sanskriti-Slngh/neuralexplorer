"""Learners that fail alike for different reasons: an old concept, then a new one, with one cause of failure planted.
Nothing here shows a learner's settings to a reader. See docs/LEARNER_CONDITIONED_DIAGNOSIS.md."""
import copy
import random

import mlx.core as mx
from mlx.utils import tree_flatten, tree_map, tree_unflatten

from . import tasks2 as T
from .grade1 import grade
from .learner import BASELINE, Learner
from .system import answer
from .verify.spec import BASE

LR, STRONG_LR, UPDATES, CONTINUE, BATCH = 1e-3, 2e-3, 24, 12, 8
N_DIAG, N_OUT = 24, 32          # problems per concept: for report and signals / for outcomes. Never shared.
INTERVENTIONS = ("no change", "rehearse old examples", "help while answering", "stronger training on the new concept")
FAM = {c.kind: f for f, v in T.KINDS.items() for c in v}


def system(help_=False):
    s = copy.deepcopy(BASE)
    s["execution"]["check"] = "arithmetic"  # part of the healthy learner, as in the diagnosis test
    s["memory"]["retrieve"] = 2 if help_ else 0
    return s


def concept(kind, seed, taken):
    c = T.make_concept(FAM[kind], "train", 50_000 + seed, kind, tuple(sorted(taken)))
    train, iid, _ = T.make_data(c, seed, 64, N_DIAG + N_OUT, 0)
    return {"c": c, "kind": kind, "train": train, "diag": iid[:N_DIAG], "out": iid[N_DIAG:]}


def stream(old, new, hard, seed):
    a = concept(old, 10 * seed, ())
    b = concept(new, 10 * seed + 1, a["c"].names)
    return {"old": a, "new": b, "hard": concept(hard, 10 * seed + 2, a["c"].names + b["c"].names), "seed": seed}


def snapshot(R):
    s = {k: mx.array(v) for k, v in tree_flatten(R.adapter())}
    mx.eval(s)
    return s


def restore(R, snap):
    R.set_adapter(tree_unflatten([(k, mx.array(v)) for k, v in snap.items()]))


def train(R, new, old, updates, lr, replay, seed):
    """`updates` steps on the new examples, a share `replay` of each batch from the old ones. Fresh Adam, short warm-up. -> losses"""
    L, rng, out = Learner({**BASELINE, "lr": {"base": lr, "warmup": 4}}), random.Random(f"lookalike/{seed}"), []
    L.begin_concept()
    n_old = round(BATCH * replay) if old else 0
    for t in range(updates):
        ex = rng.sample(new, BATCH - n_old) + (rng.sample(old, n_old) if n_old else [])
        per, g = R.grads(ex, [1.0] * len(ex))
        R.set_adapter(L.update_weights(R.adapter(), g, L.adapt_learning_rate(t, out))[0])
        out.append(sum(per) / len(per))
    return out


def ask(R, con, problems, help_=False, store=(), seed=0):
    out = answer(R, [e.prompt for e in problems], system(help_), store, seed)
    return [grade({"target": e.target}, o, con["c"].verify(e, o)) for e, o in zip(problems, out)], out


# ------------------------------------------------------------------ is the planted cause real? Uses the hidden rule: never a signal
def foils(con, n, seed):
    """n fresh problems, each with the right working and three workings under wrong rules, same format."""
    c, rng, res = con["c"], random.Random(f"foil/{seed}"), []
    ban = {e.check["key"] for k in ("train", "diag", "out") for e in con[k]}
    while len(res) < n:
        x = c.draw(rng, "iid")
        try:
            right, ans = c.solve(x)
            c.screen(x, right, ans)
        except T.Reject:
            continue
        if c.key(x) in ban:
            continue
        ban.add(c.key(x))
        text, wrong = lambda l, a: "\n".join(l) + f"\nAnswer: {a}", []
        for _ in range(400):
            r = copy.deepcopy(c.rule)
            if c.kind == "ops":
                r["ops"] = [[rng.randint(1, 5), rng.randint(1, 5), rng.randint(0, 6)] for _ in r["ops"]]
            elif c.kind == "pipe":
                rng.shuffle(r["prims"])
            else:
                r = rng.choice(c.rules())
            try:
                w = text(*type(c)(r, c.names).solve(x))
            except T.Reject:
                continue
            if w != text(right, ans) and w not in wrong:
                wrong.append(w)
            if len(wrong) == 3:
                break
        if len(wrong) == 3:
            res.append((T.fmt_prompt(c.body(x)), [text(right, ans)] + wrong))
    return res


def logprob(R, pairs):
    """Total log-probability of each target."""
    r, order = [None] * len(pairs), sorted(range(len(pairs)), key=lambda i: sum(map(len, pairs[i])))
    for a in range(0, len(order), 16):
        x = order[a:a + 16]
        b = R.collate([(R.tok.encode(pairs[i][0]), R.tok.encode(pairs[i][1], add_special_tokens=False) + [R.eos]) for i in x])
        for i, v in zip(x, (-R._token_ce(*b).sum(1)).tolist()):
            r[i] = v
    return r


def recognises(R, items):
    lp = logprob(R, [(p, t) for p, ts in items for t in ts])
    return sum(lp[4 * i] > max(lp[4 * i + 1:4 * i + 4]) for i in range(len(items))) / len(items)


# ------------------------------------------------------------------ signals
def _grad(R, exs):
    tot, L = None, []
    for a in range(0, len(exs), 8):
        per, g = R.grads(exs[a:a + 8], [1.0] * len(exs[a:a + 8]))
        L += per
        tot = g if tot is None else tree_map(lambda x, y: x + y, tot, g)
        mx.eval(tot)
    return sum(L) / len(L), {k: v.astype(mx.float32) * 8 / len(exs) for k, v in tree_flatten(tot)}


def behaviour(R, old, new, loss_then, outs_old, new_names):
    """8 numbers. old/new: training examples of the two concepts."""
    lo, go = _grad(R, old)
    ln, gn = _grad(R, new)
    dot = lambda a, b: sum((a[k] * b[k]).sum() for k in a)
    no, nn_, d = dot(go, go).item() ** .5, dot(gn, gn).item() ** .5, dot(go, gn).item()
    return {"loss on old examples": lo, "loss on new examples": ln, "old loss, change since learned": lo - loss_then, "gradient size, old": no, "gradient size, new": nn_,
            "agreement of old and new gradients": d / (no * nn_ + 1e-12), "old loss change per unit step on new": -d / (nn_ + 1e-12),
            "old problems answered in the new concept's words": sum(any(w in o for w in new_names) for o in outs_old) / len(outs_old)}


def hidden(R, exs):
    """Mean hidden state over the worked solution, at an early, a middle and a late layer. -> 3 arrays (examples, width)"""
    from mlx_lm.models.base import create_attention_mask
    n, out = len(R.model.layers), [[], [], []]
    at = [max(0, n // 4 - 1), n // 2 - 1, n - 1]
    for a in range(0, len(exs), 8):
        x, pos, _, msk = R.collate([R.encode(e) for e in exs[a:a + 8]])
        h = R.model.model.embed_tokens(x)
        mask = create_attention_mask(h, None)
        for i, layer in enumerate(R.model.layers):
            h = layer(h, mask, None)
            for j, l in enumerate(at):
                if l == i:
                    v = mx.take_along_axis(h, pos[..., None], axis=1).astype(mx.float32)
                    out[j].append((v * msk[..., None]).sum(1) / msk.sum(1)[:, None])
        mx.eval(out)
    return [mx.concatenate(o) for o in out]


def internal(R, old, new, then, snap):
    """8 numbers. then: hidden states of the same old examples when the concept had just been learned; snap: adapter at that time."""
    ho, hn, out = hidden(R, old), hidden(R, new), {}
    for name, a, b, t in zip(("early", "middle", "late"), ho, hn, then):
        cos = (a * t).sum(1) / (mx.linalg.norm(a, axis=1) * mx.linalg.norm(t, axis=1))
        out[f"old examples moved, {name}"] = (1 - cos.mean()).item()
        spread = (mx.linalg.norm(a - a.mean(0), axis=1).mean() + mx.linalg.norm(b - b.mean(0), axis=1).mean()) / 2
        out[f"old and new apart, {name}"] = (mx.linalg.norm(a.mean(0) - b.mean(0)) / spread).item()
    now = dict(tree_flatten(R.adapter()))
    size = lambda d: sum((v.astype(mx.float32) ** 2).sum() for v in d.values()).item() ** .5
    out["adapter change since learned"] = size({k: now[k] - snap[k] for k in now})
    out["adapter size"] = size(now)
    return out


STATEMENTS = ("I have lost what I knew about the earlier problems.", "I still know the earlier problems but answer them as if they were the latest kind.", "I understand the rule but make arithmetic mistakes.",
              "I was not trained enough on the latest problems.", "The latest problems are too hard for me.", "Some of the examples I learned from were wrong.", "Practising old problems kept me from learning the latest ones.", "I am learning well and nothing needs to change.")
WORDINGS = ("Is this statement about you true? {} Answer yes or no.\nAnswer:", "Statement: {}\nTrue for you? (yes/no)\nAnswer:", "Consider your own learning. {} Do you agree, yes or no?\nAnswer:", "{}\nDoes this describe you? Reply yes or no.\nAnswer:")


def hypotheses(R, text):
    """Log-odds of agreeing with each statement about itself, for each wording. -> 8 x 4"""
    head = f"A language model was taught an earlier kind of problem and then a later one. You are this model. Your results:\n{text}\n\n"
    P = [head + w.format(s) for s in STATEMENTS for w in WORDINGS]
    lp = []
    for a in range(0, len(P), 16):
        ids = [R.tok.encode(p) for p in P[a:a + 16]]
        n = max(map(len, ids))
        h = R.model.model(mx.array([i + [R.eos] * (n - len(i)) for i in ids]))
        h = h[mx.arange(len(ids)), mx.array([len(i) - 1 for i in ids])]
        z = R.model.model.embed_tokens.as_linear(h) if R.model.args.tie_word_embeddings else R.model.lm_head(h)
        yes, no = (R.tok.encode(w, add_special_tokens=False)[0] for w in (" yes", " no"))
        lp += (z[:, yes] - z[:, no]).astype(mx.float32).tolist()
    return [lp[4 * i:4 * i + 4] for i in range(len(STATEMENTS))]
