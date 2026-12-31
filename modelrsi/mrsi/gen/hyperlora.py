"""HyperLoRA as the learner's optimizer (docs/PERSISTENT_HYPERLORA_DESIGN.md). One architecture for Stage 1 and Stage 2.

Ported to MLX from draftonrsi/srsi_meta/hyperlora.py (Task 7H-B):
- one latent per (LoRA matrix, rank component);
- Perceiver cross-attention from the latents to that matrix's input tokens, then one self-attention over all latents;
- a residual-MLP pre-head with L2-normalised latents;
- a head mapping each latent to one A row and one B column, with the free head's scales at zero at init.

Added here:
- each edit row is also a learned mix of the learner's own rows at this pass (gradient, parameter, optionally the previous edit);
- a state-dependent step scale per matrix;
- a safety cap on each edit's RMS;
- the latents can be carried as state from pass to pass.

The output is an additive edit to the learner's LoRA factors (lora_a, lora_b). Every input is a detached number from the learner.

state modes (one code path):
  none     Stage 1. Every pass starts from the learned Z0; no previous-edit or loss-change input. A one-shot generator.
  reset    Stage 2 control. Z0 every pass; previous-edit and loss-change inputs kept.
  persist  Stage 2. Z carried across passes.
           Its learned initial state Z0 stays effectively UNTRAINED, for two reasons:
           - it is used only in the first meta-window, and truncated BPTT detaches the carried state at every later window;
           - in that first window every edit is still exactly zero (zero-initialised output heads), so Z0 receives no gradient.
           In 'reset' Z0 is used at every pass and is trained.
mode "const": the learner is never read. The edit comes from learned constant tokens through the same network (constant-edit control).
"""
from __future__ import annotations

import math

import mlx.core as mx
import mlx.nn as nn
from mlx.utils import tree_flatten

TYPES = ("self_attn.q_proj", "self_attn.v_proj", "mlp.down_proj")
STATES = ("none", "reset", "persist")
N_CTX = 12
EPS = 1e-12


class Layout:
    """The learner's LoRA matrices, ordered by (layer, type); plain Python (not a parameter)."""

    def __init__(self, adapter):
        flat = dict(tree_flatten(adapter))
        mats = []
        for k in flat:
            if k.endswith(".lora_a"):
                p = k[:-len(".lora_a")]
                t = next(i for i, s in enumerate(TYPES) if p.endswith(s))
                d_in, r = flat[k].shape
                mats.append((p, int(p.split("layers.")[1].split(".")[0]), t, d_in, flat[p + ".lora_b"].shape[1], r))
        mats.sort(key=lambda m: (m[1], m[2]))
        self.mats, self.r = mats, mats[0][5]
        self.n_layers = max(m[1] for m in mats) + 1
        self.types = sorted({m[2] for m in mats})
        self.by_type = {t: [i for i, m in enumerate(mats) if m[2] == t] for t in self.types}
        self.dims = {t: (mats[self.by_type[t][0]][3], mats[self.by_type[t][0]][4]) for t in self.types}
        self.keys = [k for m in mats for k in (m[0] + ".lora_a", m[0] + ".lora_b")]


def _rms(x, axes):
    """RMS with a finite gradient at exactly zero (the first edit is exactly zero; sqrt'(0) would make the gradient NaN)."""
    return mx.sqrt(mx.mean(x * x, axis=axes, keepdims=True) + 1e-30)


def _norm(x):
    """Per-matrix RMS normalisation of a stacked [n, r, d] block: (x / rms, log rms)."""
    s = _rms(x, (1, 2))
    return x / (s + EPS), mx.log(s + 1e-8)


def features(lay, adapter, grads, prev=None, detach=True):
    """Detached inputs, stacked by type: {t: {"P": (A rows, B rows), "G": (...), "E": (...) or None, "s": [n, 1, k] log-RMS scalars}}.
    Rows: A rows are lora_a's columns [n, r, d_in]; B rows are lora_b's rows [n, r, d_out].
    detach=False only for the exact (second-order) meta-gradient check in the tests."""
    sg = mx.stop_gradient if detach else (lambda x: x)
    fa, fg = dict(tree_flatten(adapter)), dict(tree_flatten(grads))
    fe = dict(tree_flatten(prev)) if prev is not None else None
    out = {}
    for t, idx in lay.by_type.items():
        ps = [lay.mats[i][0] for i in idx]
        st = lambda f, side: sg(mx.stack([f[p + ".lora_a"].T if side == 0 else f[p + ".lora_b"] for p in ps]))
        blk, scal = {}, []
        for name, f in (("P", fa), ("G", fg)) + ((("E", fe),) if fe is not None else ()):
            pair = []
            for side in (0, 1):
                v, s = _norm(st(f, side))
                pair.append(v); scal.append(s)
            blk[name] = tuple(pair)
        blk.setdefault("E", None)
        blk["s"] = mx.concatenate(scal, axis=2).reshape(len(idx), 1, -1)      # [n_t, 1, 2 * kinds]: (A, B) per kind
        out[t] = blk
    return out


def apply_edit(adapter, edit):
    """Adapter tree + additive edit {key: array} -> flat list for reasoner.set_adapter (via tree_unflatten)."""
    return [(k, v + edit[k]) if k in edit else (k, v) for k, v in tree_flatten(adapter)]


# ---------------------------------------------------------------- network pieces (ported from 7H-B)
class XAttn(nn.Module):
    """Pre-LN cross-attention plus MLP; batched over matrices. x [n, q, d] latents; ctx [n, k, d] tokens."""

    def __init__(self, d, heads):
        super().__init__()
        self.h = heads
        self.lq, self.lk, self.ln2 = nn.LayerNorm(d), nn.LayerNorm(d), nn.LayerNorm(d)
        self.q, self.kv, self.o = nn.Linear(d, d), nn.Linear(d, 2 * d), nn.Linear(d, d)
        self.f1, self.f2 = nn.Linear(d, 4 * d), nn.Linear(4 * d, d)

    def __call__(self, x, ctx):
        n, q, d = x.shape
        hd = d // self.h
        Q = self.q(self.lq(x)).reshape(n, q, self.h, hd).transpose(0, 2, 1, 3)
        kv = self.kv(self.lk(ctx)).reshape(n, ctx.shape[1], 2, self.h, hd)
        K, V = kv[:, :, 0].transpose(0, 2, 1, 3), kv[:, :, 1].transpose(0, 2, 1, 3)
        a = mx.softmax((Q @ K.transpose(0, 1, 3, 2)) / math.sqrt(hd), axis=-1) @ V   # plain ops: differentiable to any order
        x = x + self.o(a.transpose(0, 2, 1, 3).reshape(n, q, d))
        return x + self.f2(nn.gelu(self.f1(self.ln2(x))))


class ResMLP(nn.Module):
    def __init__(self, d):
        super().__init__()
        self.ln, self.f1, self.f2 = nn.LayerNorm(d), nn.Linear(d, 2 * d), nn.Linear(2 * d, d)

    def __call__(self, x):
        return x + self.f2(nn.gelu(self.f1(self.ln(x))))


def _zero(lin):
    lin.weight = mx.zeros_like(lin.weight)
    if "bias" in lin:
        lin.bias = mx.zeros_like(lin.bias)
    return lin


class HyperLoRA(nn.Module):
    # per-type modules live in dicts keyed "t0", "t1", "t2" (not "0"...): MLX's tree_unflatten turns digit keys into list
    # indices, which made a saved generator impossible to load back (boundary-checkpoint resume)
    def __init__(self, adapter, state="none", mode="full", d=128, heads=4, n_cross=2, cap=1e-2, step0=1e-3, seed=0):
        super().__init__()
        assert state in STATES and mode in ("full", "const")
        mx.random.seed(seed)
        self._lay = lay = Layout(adapter)
        self._state, self._mode, self._cap = state, mode, cap
        n, r = len(lay.mats), lay.r
        self._prev = state != "none"                                       # previous-edit rows are inputs only in Stage 2
        nv = 3 if self._prev else 2                                        # value kinds per side: parameter, gradient (, previous edit)
        self.Z0 = mx.random.normal((n, r, d)) * 0.02
        self.e_layer = mx.random.normal((lay.n_layers, d)) * 0.02
        self.e_type = mx.random.normal((len(TYPES), d)) * 0.02
        self.e_side = mx.random.normal((2, r, d)) * 0.02                  # side (A/B) x rank-component embedding
        self.ctx = [nn.Linear(N_CTX, d), nn.Linear(d, d)]
        if mode == "const":
            self.const_tok = mx.random.normal((n, 1, d)) * 0.02
        else:
            # input projections per type and side, one per value kind; log-RMS scalars per side and kind
            self.proj = {f"t{t}": [[nn.Linear(lay.dims[t][side], d, bias=False) for _ in range(nv)] for side in (0, 1)] for t in lay.types}
            self.scal = nn.Linear(2 * nv, d)
            self.mix = {f"t{t}": [_zero(nn.Linear(d, nv * r)) for side in (0, 1)] for t in lay.types}    # zero: no mixing at init
        self.tok_ln = nn.LayerNorm(d)
        self.cross = [XAttn(d, heads) for _ in range(n_cross)]
        self.gate, self.upd = nn.Linear(2 * d, d), nn.Linear(d, d)
        self.gate.bias = mx.full((d,), math.log(0.1 / 0.9))               # g ~ 0.1 at init: a carried state changes slowly
        self.sa_ln = nn.LayerNorm(d)
        self.sa = nn.MultiHeadAttention(d, heads)
        self.pre = [ResMLP(d), ResMLP(d)]
        self.head = {f"t{t}": [nn.Linear(d, lay.dims[t][side], bias=False) for side in (0, 1)] for t in lay.types}
        for t in lay.types:
            for side in (0, 1):                                            # 7H-B / D2L-style small head init
                h = self.head[f"t{t}"][side]
                h.weight = mx.random.normal(h.weight.shape) * (0.5 / math.sqrt(d + lay.dims[t][side] * r))
        self.s_free = mx.zeros((n, 2))                                     # free-head scales: zero at init (D2L scaler_B = 0, both sides)
        self.log_step = mx.full((n, 2), math.log(step0))
        self.step_ro = _zero(nn.Linear(d, 2))

    # ------------------------------------------------------------ pieces
    def n_params(self):
        return sum(v.size for _, v in tree_flatten(self.parameters()))

    def initial_state(self):
        """None: the network uses its own learned Z0 (passing self.Z0 as an argument would cut its gradient)."""
        return None

    def _tokens(self, feats, ctx):
        lay, r = self._lay, self._lay.r
        n = len(lay.mats)
        if self._mode == "const":
            return self.const_tok
        c = mx.sign(ctx) * mx.log1p(mx.abs(ctx))
        c = self.ctx[1](nn.gelu(self.ctx[0](c)))
        parts, order = [], []
        for t in lay.types:
            f, P = feats[t], self.proj[f"t{t}"]
            kinds = [f["P"], f["G"]] + ([f["E"]] if self._prev else [])
            side_tok = []
            for side in (0, 1):
                x = sum(P[side][j](kinds[j][side]) for j in range(len(kinds)))           # [n_t, r, d]
                side_tok.append(x + self.e_side[side])
            s = f["s"][:, :, :2 * len(kinds)] * 0.1                                         # log RMS per side and kind
            tok = mx.concatenate(side_tok, axis=1) + self.scal(s)                           # [n_t, 2r, d]
            parts.append(tok)
            order += lay.by_type[t]
        tok = mx.concatenate(parts, axis=0)
        inv = [0] * n
        for pos, i in enumerate(order):
            inv[i] = pos
        tok = tok[mx.array(inv)]                                                             # back to layout order
        tok = mx.concatenate([tok, mx.broadcast_to(c[None, None, :], (n, 1, c.shape[-1]))], axis=1)
        return tok

    def _emb(self):
        lay = self._lay
        li = mx.array([m[1] for m in lay.mats]); ti = mx.array([m[2] for m in lay.mats])
        return self.e_layer[li] + self.e_type[ti]                                           # [n, d]

    # ------------------------------------------------------------ one pass
    def __call__(self, feats, ctx, Z_prev=None):
        """-> (edit {key: array}, new state Z, info). Z_prev is used only in state 'persist'; otherwise Z0."""
        lay, r = self._lay, self._lay.r
        n = len(lay.mats)
        Zp = Z_prev if (self._state == "persist" and Z_prev is not None) else self.Z0
        E = self._emb()
        tok = self.tok_ln(self._tokens(feats, ctx) + E[:, None, :])
        x = Zp + E[:, None, :]
        for blk in self.cross:
            x = blk(x, tok)
        g = mx.sigmoid(self.gate(mx.concatenate([Zp, x], axis=-1)))
        Z = (1 - g) * Zp + g * mx.tanh(self.upd(x))
        y = self.sa_ln(Z.reshape(1, n * r, -1))
        Z = Z + self.sa(y, y, y).reshape(Z.shape)
        h = Z
        for blk in self.pre:
            h = blk(h)
        h = h / (mx.linalg.norm(h, axis=-1, keepdims=True) + EPS)                         # [n, r, d]
        step = mx.exp(self.log_step + self.step_ro(mx.mean(h, axis=1)))                   # [n, 2]
        edit, bound, diag = {}, [], []
        for t in lay.types:
            idx = lay.by_type[t]
            ia = mx.array(idx)
            ht = h[ia]                                                                     # [n_t, r, d]
            for side in (0, 1):
                free = self.head[f"t{t}"][side](ht) * self.s_free[ia, side][:, None, None]   # [n_t, r, d_side]
                if self._mode == "const":
                    rows = free
                else:
                    f = feats[t]
                    vals = mx.concatenate([f["P"][side], f["G"][side]] + ([f["E"][side]] if self._prev else []), axis=1)   # [n_t, nv*r, d_side]
                    a = self.mix[f"t{t}"][side](ht)                                                 # [n_t, r, nv*r]
                    rows = a @ vals + free
                    nvk = a.shape[-1] // r                                                         # diagnostics: each row's coefficient on its own
                    ar = mx.arange(r)                                                              # parameter / gradient / previous-edit row
                    diag.append(mx.stack([mx.mean(a[:, ar, q * r + ar]) for q in range(nvk)]))
                rows = rows * step[ia, side][:, None, None]
                rms = _rms(rows, (1, 2))
                scale = mx.minimum(1.0, self._cap / (rms + EPS))                          # safety cap only; binding is logged
                rows = rows * scale
                bound.append(scale < 1.0)
                for j, i in enumerate(idx):
                    p = lay.mats[i][0]
                    if side == 0:
                        edit[p + ".lora_a"] = rows[j].T
                    else:
                        edit[p + ".lora_b"] = rows[j]
        info = {"bound": mx.concatenate([b.reshape(-1) for b in bound])}
        if diag:
            info["mix_diag"] = mx.stop_gradient(mx.mean(mx.stack(diag), axis=0))            # [kinds]: P, G (, E)
        return edit, Z, info


# ---------------------------------------------------------------- meta-gradient over a window of passes
def window_meta_loss(G, window, Z_start):
    """First-order meta-objective over a window of passes. Features are detached, so
        theta_{t+k} = theta_t + sum_{j<k} edit_j(phi)
    and the exact gradient of (1/K) sum_k L_look(theta_{t+k}) with features held fixed is the gradient of
        sum_j < c_j , edit_j(phi) >,   c_j = (1/K) sum_{k>j} g_look(theta_{t+k}).
    window: list of {"feats", "ctx", "cot"}, with cot = c_j as {key: array}. The state recurrence is differentiated through the window.
    Z_start: the carried (detached) state, or None at the start of the stream, so that the learned Z0 itself is trained."""
    Z, tot = Z_start, 0.0
    for w in window:
        edit, Z, _ = G(w["feats"], w["ctx"], Z)
        tot = tot + sum((mx.stop_gradient(w["cot"][k]) * edit[k]).sum() for k in edit)
    return tot


def cotangents(look_grads):
    """c_j = (1/K) sum_{k>j} g_look(theta_{t+k}); look_grads[j] is the lookahead gradient after edit j (at the post-edit weights)."""
    K = len(look_grads)
    flat = [dict(tree_flatten(g)) for g in look_grads]
    out, run = [None] * K, None
    for j in reversed(range(K)):
        run = {k: v / K for k, v in flat[j].items()} if run is None else {k: run[k] + flat[j][k] / K for k in run}
        out[j] = run
    return out
