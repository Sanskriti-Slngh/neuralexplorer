"""Generator adapter phi (docs/STEP5_LEARNED_GENERATOR.md §2.4): LoRA on the generator's language model, trained on PRACTICE outcomes.

Pairs (better, worse) of proposals for the same learner state, from D2: ordered by the full practice outcome where both were measured,
otherwise by the short-run probe score (weight 0.5). Margins fixed in advance (MIN_FULL, MIN_PROBE).
Loss = DPO (beta) + lambda * NLL of the better proposal (filtered self-training). Reference = the untrained base (adapter at zero, so the
policy starts exactly at the reference). The long prompt is prefilled WITHOUT gradient through it (its key-value cache is a constant);
gradients flow through the response tokens only, an approximation that keeps 3k-token prompts within memory.
Held out: the D2 learners' pairs are split by learner; the report gives held-out preference accuracy of base and adapter."""
import copy
import json
import random
import time

import mlx.core as mx
import mlx.nn as nn
import mlx.optimizers as optim
import numpy as np

MIN_FULL, MIN_PROBE = 0.01, 0.002
LORA = {"rank": 8, "scale": 2.0, "dropout": 0.0, "keys": ["self_attn.q_proj", "self_attn.v_proj", "mlp.down_proj"]}


def response(c):
    return json.dumps({"proposals": [{"rationale": c.get("rationale", "")[:300], "changes": [{"op": k, "args": a} for k, a in c["changes"]]}], "gaps": []})


def pairs(generations, outcomes):
    """-> [{"learner", "prompt", "better", "worse", "weight", "fidelity"}]"""
    G = {g["learner"]: g for g in generations}
    rat = {(g["learner"], json.dumps(c["changes"], sort_keys=True)): c.get("rationale", "") for g in generations for c in g["candidates"]}
    by = {}
    for o in outcomes:
        by.setdefault(o["learner"], []).append({**o, "rationale": rat.get((o["learner"], json.dumps(o["changes"], sort_keys=True)), "")})
    out = []
    for l, os_ in by.items():
        if l not in G:
            continue
        for i, a in enumerate(os_):
            for b in os_[i + 1:]:
                if "full_change" in a and "full_change" in b and abs(a["full_change"] - b["full_change"]) >= MIN_FULL:
                    key, w, f = "full_change", 1.0, "full"
                elif abs(a["probe_score"] - b["probe_score"]) >= MIN_PROBE:
                    key, w, f = "probe_score", 0.5, "probe"
                else:
                    continue
                hi, lo = (a, b) if a[key] > b[key] else (b, a)
                out.append({"learner": l, "prompt": G[l]["prompt"], "better": response(hi), "worse": response(lo), "weight": w, "fidelity": f})
    return out


def _prompt_ids(tok, prompt):
    from ..llm import MARK
    return tok.apply_chat_template([{"role": "user", "content": prompt.replace(MARK, "")}], add_generation_prompt=True, enable_thinking=False)


def _prefix_cache(model, ids):
    from mlx_lm.models.cache import make_prompt_cache
    cache = make_prompt_cache(model)
    model.model(mx.array(ids[:-1])[None], cache=cache)
    mx.eval([c.state for c in cache])
    for c in cache:
        c.keys, c.values = mx.stop_gradient(c.keys), mx.stop_gradient(c.values)
    return cache


def logp(model, cache, last, resp_ids):
    """Sum log-probability of resp_ids after the cached prefix (last = the prompt's final token)."""
    x = mx.array([last] + resp_ids[:-1])[None]
    h = model.model(x, cache=copy.deepcopy(cache))
    lg = (model.model.embed_tokens.as_linear(h) if model.args.tie_word_embeddings else model.lm_head(h))[0].astype(mx.float32)
    lp = lg - mx.logsumexp(lg, axis=-1, keepdims=True)
    return mx.take_along_axis(lp, mx.array(resp_ids)[:, None], axis=1).sum()


def attach_lora(model, layers=28):
    from mlx_lm.tuner.utils import linear_to_lora_layers
    model.freeze()
    linear_to_lora_layers(model, layers, LORA)
    return model


def train(model, tok, train_pairs, test_pairs, steps=300, lr=2e-5, beta=0.1, lam=0.1, seed=0, log=print, out_path=None, eval_every=100):
    """model: the generator model with LoRA attached (attach_lora). -> report dict."""
    enc = lambda s: tok.encode(s, add_special_tokens=False) + [tok.eos_token_id]
    rng = random.Random(seed)
    lora_on = lambda on: [setattr(l, "scale", LORA["scale"] if on else 0.0) for _, l in model.named_modules() if hasattr(l, "lora_a")]

    def prep(p):
        ids = _prompt_ids(tok, p["prompt"])
        return ids, enc(p["better"]), enc(p["worse"])

    ref = {}
    lora_on(False)                                                     # reference = base model
    for p in train_pairs + test_pairs:
        ids, yb, yw = prep(p)
        cache = _prefix_cache(model, ids)
        ref[id(p)] = (float(logp(model, cache, ids[-1], yb)), float(logp(model, cache, ids[-1], yw)))
    lora_on(True)

    def pref_acc(ps):
        hits, base = [], []
        for p in ps:
            ids, yb, yw = prep(p)
            cache = _prefix_cache(model, ids)
            hits.append(float(logp(model, cache, ids[-1], yb)) - float(logp(model, cache, ids[-1], yw)) > 0)
            base.append(ref[id(p)][0] - ref[id(p)][1] > 0)
        return float(np.mean(hits)) if hits else None, float(np.mean(base)) if base else None

    def loss_fn(m, p, cache, ids, yb, yw):
        lb, lw = logp(m, cache, ids[-1], yb), logp(m, cache, ids[-1], yw)
        rb, rw = ref[id(p)]
        z = beta * ((lb - rb) - (lw - rw))
        return p["weight"] * (-nn.log_sigmoid(z) + lam * (-lb / len(yb)))

    vg = nn.value_and_grad(model, loss_fn)
    opt, curve, t0 = optim.Adam(learning_rate=lr), [], time.perf_counter()
    for step in range(1, steps + 1):
        p = rng.choice(train_pairs)
        ids, yb, yw = prep(p)
        cache = _prefix_cache(model, ids)                              # with the CURRENT adapter, no gradient through it
        loss, g = vg(model, p, cache, ids, yb, yw)
        opt.update(model, g)
        mx.eval(model.trainable_parameters(), opt.state)
        if step % eval_every == 0 or step == steps:
            acc, base = pref_acc(test_pairs)
            curve.append({"step": step, "loss": float(loss), "heldout_pref_acc": acc, "base_pref_acc": base, "s": round(time.perf_counter() - t0, 1)})
            log(json.dumps(curve[-1]))
    if out_path:
        from mlx.utils import tree_flatten
        mx.save_safetensors(out_path, dict(tree_flatten(model.trainable_parameters())))
        json.dump({"layers": 28, "lora": LORA}, open(out_path + ".json", "w"))
    return {"curve": curve, "pairs": {"train": len(train_pairs), "heldout": len(test_pairs)}}
