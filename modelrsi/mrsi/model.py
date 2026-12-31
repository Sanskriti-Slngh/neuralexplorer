"""Task reasoner: Qwen3-1.7B-Base with LoRA, on MLX."""
import math
import time

import mlx.core as mx
import mlx.nn as nn
from mlx.utils import tree_flatten, tree_unflatten
from mlx_lm import load
from mlx_lm.generate import batch_generate
from mlx_lm.tuner.trainer import grad_checkpoint
from mlx_lm.tuner.utils import linear_to_lora_layers

BASE = "Qwen/Qwen3-1.7B-Base"
BASE_REV = "ea980cb0a6c2ae4b936e82123acc929f1cec04c1"
LORA = {"rank": 8, "scale": 2.0, "dropout": 0.0,
        "keys": ["self_attn.q_proj", "self_attn.v_proj", "mlp.down_proj"]}


class Reasoner:
    def __init__(self, path=BASE, revision=BASE_REV, lora=LORA, layers=28, loaded=None):
        self.model, self.tok = loaded or load(path, revision=revision)
        self.model.freeze()
        linear_to_lora_layers(self.model, layers, lora)
        self.model.eval()
        # Memory only: both leave losses bit-identical (scripts/h1_memory.py). Without the cap, MLX's buffer cache grew
        # until a 16 GB machine swapped heavily.
        mx.set_cache_limit(512 << 20)
        layer = self.model.layers[0]
        if not getattr(type(layer), "_checkpointed", False):
            grad_checkpoint(layer)
            type(layer)._checkpointed = True
        self.eos = self.tok.eos_token_id
        self.reset(0)
        self._vg = nn.value_and_grad(self.model, self._loss)
        self.counters = {"train_tokens": 0, "updates": 0, "gen_tokens": 0, "train_s": 0.0, "eval_s": 0.0}

    # ---- adapter state
    def adapter(self):
        return self.model.trainable_parameters()

    def reset(self, seed):
        """Fresh adapter: A ~ U(-1/sqrt(d), 1/sqrt(d)), B = 0, so the model is exactly the base."""
        key, new = mx.random.key(seed), []
        for k, v in tree_flatten(self.adapter()):
            key, sub = mx.random.split(key)
            s = 1 / math.sqrt(v.shape[0])
            new.append((k, mx.random.uniform(-s, s, v.shape, key=sub) if k.endswith("lora_a") else mx.zeros(v.shape)))
        self.set_adapter(tree_unflatten(new))

    def set_adapter(self, tree):
        self.model.update(tree)
        mx.eval(self.adapter())

    # ---- training
    def encode(self, ex):
        p = self.tok.encode(ex.prompt)
        return p, self.tok.encode(ex.target, add_special_tokens=False) + [self.eos]

    def collate(self, pairs):
        """Right-padded inputs; `pos`/`lab`/`mask` address the target tokens only, so the
        vocabulary projection is computed just where it is needed."""
        L = 16 * math.ceil(max(len(p) + len(t) - 1 for p, t in pairs) / 16)
        M = 16 * math.ceil(max(len(t) for _, t in pairs) / 16)
        x, pos, lab, msk = [], [], [], []
        for p, t in pairs:
            s, n = (p + t)[:-1], len(t)
            x.append(s + [self.eos] * (L - len(s)))
            pos.append([min(len(p) - 1 + i, L - 1) for i in range(M)])
            lab.append(t + [0] * (M - n))
            msk.append([1.0] * n + [0.0] * (M - n))
        return mx.array(x), mx.array(pos), mx.array(lab), mx.array(msk)

    def _token_ce(self, x, pos, lab, msk):
        h = self.model.model(x)
        h = mx.take_along_axis(h, pos[..., None], axis=1)
        m = self.model
        logits = m.model.embed_tokens.as_linear(h) if m.args.tie_word_embeddings else m.lm_head(h)
        return nn.losses.cross_entropy(logits.astype(mx.float32), lab) * msk

    def _loss(self, x, pos, lab, msk, w):
        ce = self._token_ce(x, pos, lab, msk)
        per = ce.sum(1) / msk.sum(1)
        return (per * w).sum() / w.sum(), per

    def grads(self, examples, weights):
        """-> (per-example loss list, gradient tree). `weights` scale each example's loss."""
        t0 = time.perf_counter()
        batch = self.collate([self.encode(e) for e in examples])
        (_, per), g = self._vg(*batch, mx.array(weights, dtype=mx.float32))
        mx.eval(per, g)
        self.counters["train_tokens"] += int(batch[0].size)
        self.counters["updates"] += 1
        self.counters["train_s"] += time.perf_counter() - t0
        return per.tolist(), g

    # ---- evaluation
    def generate(self, prompts, max_tokens=224, batch=48, temperature=0.0, seed=0):
        """Greedy unless a temperature is given."""
        t0, out = time.perf_counter(), []
        order = sorted(range(len(prompts)), key=lambda i: len(prompts[i]))
        ids = [self.tok.encode(prompts[i]) for i in order]
        more = {}
        if temperature:
            mx.random.seed(seed)
            more["fallback_sampler"] = lambda lp: mx.random.categorical(lp / temperature)
        for i in range(0, len(ids), batch):
            r = batch_generate(self.model, self.tok, ids[i:i + batch], max_tokens=max_tokens,
                               completion_batch_size=batch, prefill_batch_size=min(batch, 16), **more)
            out += r.texts
            self.counters["gen_tokens"] += r.stats.generation_tokens
        res = [None] * len(prompts)
        for i, t in zip(order, out):
            res[i] = t
        self.counters["eval_s"] += time.perf_counter() - t0
        return res

    def accuracy(self, concept, examples, prefix="", max_tokens=224):
        # long prompts: 48 at once exceeds this machine's GPU memory
        outs = self.generate([prefix + e.prompt for e in examples], max_tokens, batch=12 if prefix else 48)
        if prefix:  # in-context: the base model tends to run on into a new problem
            outs = [o.split("### Problem")[0] for o in outs]
        ok = [bool(concept.verify(e, o)) for e, o in zip(examples, outs)]
        return sum(ok) / len(ok), ok, outs
