"""Numeric bridge (docs/UNIFIED_GENERATOR_DESIGN.md §4.3): gradients and learner statistics -> L soft tokens in the backbone's embedding
space, so the language model attends to numeric structure instead of reading rounded numbers (H1 HyperLoRA's design: per-module tokens,
Perceiver cross-attention from learned queries; 6C-R's stabilisation: symlog, LayerNorm).

Interface only at this stage: the output scale is initialised to ZERO, so the soft tokens are exactly zero until the bridge is trained
(step 5, on practice outcomes). `enabled` is False by default; the generator then does not pass soft tokens at all."""
import mlx.core as mx
import mlx.nn as nn
import numpy as np

TOKEN_IN = 2 * 64 + 6          # per module: A and B gradient sketches + 6 statistics (system.numeric_snapshot)


def symlog(x):
    return mx.sign(x) * mx.log1p(mx.abs(x))


class NumericBridge(nn.Module):
    def __init__(self, d_model, n_queries=16, d=256, n_modules=84, heads=4):
        super().__init__()
        self.tok = nn.Sequential(nn.Linear(TOKEN_IN, d), nn.GELU(), nn.Linear(d, d))
        self.pos = nn.Embedding(n_modules, d)
        self.norm_in, self.norm_q = nn.LayerNorm(d), nn.LayerNorm(d)
        self.queries = mx.random.normal((n_queries, d), key=mx.random.key(0)) * 0.02
        self.attn = nn.MultiHeadAttention(d, heads)
        self.mlp = nn.Sequential(nn.LayerNorm(d), nn.Linear(d, d), nn.GELU(), nn.Linear(d, d))
        self.out = nn.Linear(d, d_model)
        self.scale = mx.zeros((1,))                      # zero output at initialisation
        self.enabled = False

    def tokens(self, numeric, snapshot=-1):
        """numeric (gen.state.State.numeric) -> [n_modules, TOKEN_IN] for one snapshot (default: the last)."""
        sk, st = numeric["sketch"][snapshot], numeric["stats"][snapshot]
        x = np.concatenate([sk.reshape(sk.shape[0], -1), st], axis=1).astype(np.float32)
        return symlog(mx.array(x))

    def __call__(self, numeric, snapshot=-1):
        """-> [n_queries, d_model] soft tokens."""
        t = self.tokens(numeric, snapshot)
        h = self.norm_in(self.tok(t) + self.pos(mx.arange(t.shape[0]) % self.pos.weight.shape[0]))
        q = self.norm_q(self.queries)
        z = q + self.attn(q[None], h[None], h[None])[0]
        z = z + self.mlp(z)
        return self.scale * self.out(z)


BASE_TOKEN = "\n"        # soft tokens = this token's embedding + the bridge's output: never an all-zero input vector (at initialisation
                         # they are exactly this token), which the CUDA backend's normalisation backward turns into NaN


def soft_tokens(bridge, embed_tokens, tok, numeric, snapshot=0):
    base = embed_tokens(mx.array(tok.encode(BASE_TOKEN, add_special_tokens=False)[:1]))       # [1, d]
    return base + bridge(numeric, snapshot).astype(base.dtype)


def with_soft_tokens(embed_tokens, ids, soft):
    """Input embeddings for generation: [soft tokens ; token embeddings of the prompt] (mlx-lm generate_step(input_embeddings=...))."""
    return mx.concatenate([soft.astype(embed_tokens.weight.dtype), embed_tokens(mx.array(ids))], axis=0)
