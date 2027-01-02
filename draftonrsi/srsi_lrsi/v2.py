"""Base learner v2 (reports/LOOPED_RSI_BASE_V2_PROPOSAL.md; V0 = implementation only, no training).

What changes against S1, and what does not:
- KEPT: the TRM-lite recursive trunk (srsi_lrsi.trm_lite: weight-shared block, H/L cycles, deep supervision with the ACT carry
  across optimiser steps, Q-halt head, EMA, stablemax loss; act.act_step is reused unchanged), the prefix as the task-conditioning
  interface (phi0 + a position-0 vector: the object the RSI improvement head edits and the verifier keeps or reverts), Editable
  matrices everywhere (the encoder's blocks are trunk-type Blocks, so they are editable and ledgerable too).
- NEW 1, shared demonstration encoder (DemoEncoder): the position-0 vector is computed from the task's context pairs by one shared
  network, instead of a per-(task, augmentation) lookup table. Every draw trains the same weights; new tasks are conditioned on
  by construction (D1: no development data is ever seen in training).
- NEW 2, hold-one-pair-out objective (V2Sampler): a training example is (task, augmentation, target pair); the context is the
  task's OTHER pairs under the same augmentation; the target pair is never in its own context.
- NEW 3, fixed embedding within each example: the prefix depends only on the context and the shared weights; there is no per-example
  or per-task trainable parameter, so the prefix does not change across an example's supervision steps except through the shared
  optimiser step (S1 updated the example's own table row at every step; the hypothesis that this caused loop drift is UNVERIFIED).
- NEW 4, bucketed grids: a task is encoded at the smallest side in BUCKETS that holds all its grids plus the EOS border; cells keep
  the position ids they have on the 31 x 31 canvas (TRMLite.rope_at), so a trunk trained on the full canvas (S1) can be loaded
  as the initialisation and sees the same positional relations; only PAD-only cells are dropped.
- Augmentations are drawn on the fly (D8 x colour permutation, colour 0 fixed), no augmentation ids.
"""
from __future__ import annotations

import copy
import hashlib
import json
import math
import os
import time
from collections import Counter
from dataclasses import asdict, dataclass, field
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn

from srsi_lrsi.act import Slots, act_step, autocast_ctx, stablemax_ce
from srsi_lrsi.fast_state import D8, apply_aug, invert_aug
from srsi_lrsi.trm_lite import PAD, Block, TRMConfig, TRMLite, decode_grid, encode_grid, rms_norm

BUCKETS = (11, 16, 21, 31)
CANVAS = 31


# ---------------------------------------------------------------- buckets and positions
def bucket_for(grids, buckets=BUCKETS):
    """Smallest bucket side s with every grid's height and width < s (the EOS row/column needs one more cell)."""
    m = max(max(np.asarray(g).shape) for g in grids)
    for s in buckets:
        if m < s:
            return s
    raise ValueError(f"grid side {m} exceeds the largest bucket")


def grid_positions(s, canvas=CANVAS):
    """Canvas position (row * canvas + col) of each cell of an s x s bucket, in row-major order."""
    r, c = np.divmod(np.arange(s * s), s)
    return torch.tensor(r * canvas + c, dtype=torch.long)


def seq_positions(s, emb_len, canvas=CANVAS):
    """Position ids of [prefix (emb_len), grid cells]: the prefix at 0..emb_len-1, cells at emb_len + canvas position."""
    return torch.cat([torch.arange(emb_len), emb_len + grid_positions(s, canvas)])


def random_aug(rng):
    k, f = D8[rng.integers(8)]
    return (k, f, np.concatenate([[0], 1 + rng.permutation(9)]))


IDENTITY = (0, False, np.arange(10))


# ---------------------------------------------------------------- the shared demonstration encoder
class DemoEncoder(nn.Module):
    """Context pairs -> one d-vector (added at prefix position 0). Per pair: each cell's input and output token embeddings
    (the trunk's token embedding, shared) are fused by a linear map, then n_layers trunk-type Blocks at the cells' canvas
    positions; masked mean over non-PAD cells, then a masked mean over the context pairs (order-invariant), then a linear output
    initialised to zero, so that at initialisation the prefix equals phi0 (an S1-initialised model starts exactly at its A0)."""

    def __init__(self, c: TRMConfig, n_layers=2, seed=1):
        super().__init__()
        g = torch.random.fork_rng(); g.__enter__()
        try:
            torch.manual_seed(seed)
            self.c = c
            self.fuse = nn.Linear(2 * c.d, c.d, bias=False)
            self.blocks = nn.ModuleList([Block(c) for _ in range(n_layers)])
            self.out = nn.Linear(c.d, c.d, bias=False)
            with torch.no_grad():
                self.out.weight.zero_()
        finally:
            g.__exit__(None, None, None)

    def tokens(self, model: TRMLite, ctx, s):
        """Per-pair, per-cell encoder outputs: ctx [B, n, 2, s*s] -> (x [B*n, L, d], cell mask [B*n, L, 1])."""
        B, n, _, L = ctx.shape
        e = model.embed(ctx) * math.sqrt(self.c.d)                           # [B, n, 2, L, d]
        x = self.fuse(torch.cat([e[:, :, 0], e[:, :, 1]], -1)).reshape(B * n, L, self.c.d)
        cs = model.rope_at(grid_positions(s).to(ctx.device) + self.c.emb_len)
        for b in self.blocks:
            x = b(x, model.rot, cs)
        cell = ((ctx[:, :, 0] != PAD) | (ctx[:, :, 1] != PAD)).reshape(B * n, L, 1).to(x.dtype)
        return x, cell

    def forward(self, model: TRMLite, ctx, mask, s):
        """ctx [B, n, 2, s*s] long (input, output tokens); mask [B, n] bool (real pairs) -> [B, d]."""
        B, n, _, L = ctx.shape
        x, cell = self.tokens(model, ctx, s)
        pair = (x * cell).sum(1) / cell.sum(1).clamp_min(1)                  # [B*n, d]
        pair = pair.view(B, n, -1)
        m = mask.to(pair.dtype)[..., None]
        task = (pair * m).sum(1) / m.sum(1).clamp_min(1)
        return self.out(task)


class MemoryRead(nn.Module):
    """Experiments 4 / 5b: one cross-attention read from the query grid's tokens to a memory of encoder tokens (per pair and
    cell, with a learned pair-index embedding). Its output projection is ZERO-INITIALISED, so a model with a fresh MemoryRead
    computes exactly what it computed without one (training starts at the loaded checkpoint)."""

    def __init__(self, c: TRMConfig, max_pairs=8, seed=3):
        super().__init__()
        g = torch.random.fork_rng(); g.__enter__()
        try:
            torch.manual_seed(seed)
            self.c = c
            self.pair = nn.Embedding(max_pairs, c.d)
            self.attn = nn.MultiheadAttention(c.d, c.heads, batch_first=True)
            self.out = nn.Linear(c.d, c.d, bias=False)
            with torch.no_grad():
                self.out.weight.zero_()
        finally:
            g.__exit__(None, None, None)

    def forward(self, q, mem, valid):
        """q [B, L, d] (query-grid token embeddings), mem [B, M, d], valid [B, M] bool -> [B, L, d]."""
        qn, mn = rms_norm(q, self.c.eps), rms_norm(mem, self.c.eps)
        a, _ = self.attn(qn, mn, mn, key_padding_mask=~valid)
        return self.out(a)


def memory_tokens(model, enc, mem, ctx, mask, s):
    """Memory for experiment 4: the encoder's per-pair, per-cell outputs of the context pairs (+ pair index) and validity."""
    B, n, _, L = ctx.shape
    x, cell = enc.tokens(model, ctx, s)
    x = x.view(B, n, L, -1) + mem.pair(torch.arange(n, device=ctx.device))[None, :, None, :]
    valid = (cell.view(B, n, L) > 0) & mask[:, :, None]
    return x.reshape(B, n * L, -1), valid.reshape(B, n * L)


def memory_add(model, enc, mem, kind, x_tokens, ctx, mask, s):
    """The injection addition [B, L, d] for the query tokens x_tokens [B, L]: kind 'demos' (experiment 4) reads the context pairs;
    kind 'query' (5b, parameter- and compute-matched control) reads a memory built the same way from the pair (query, query), so
    it has the same parameters and cost but no demonstration content."""
    if kind == "query":
        ctx = torch.stack([x_tokens, x_tokens], 1)[:, None]                    # [B, 1, 2, L]
        mask = torch.ones(x_tokens.shape[0], 1, dtype=torch.bool, device=x_tokens.device)
    M, valid = memory_tokens(model, enc, mem, ctx, mask, s)
    q = model.embed(x_tokens) * math.sqrt(model.c.d)
    return mem(q, M, valid)


def prefix_from(model, v):
    """phi0 [E, d] + v [B, d] at position 0 -> [B, E, d] (S1's table-row format; the first-vector layout of the S1 diagnostic)."""
    phi0 = model.phi0.value
    pad = torch.zeros(v.shape[0], phi0.shape[0] - 1, v.shape[1], device=v.device, dtype=v.dtype)
    return phi0[None] + torch.cat([v[:, None], pad], 1)


# ---------------------------------------------------------------- data
@dataclass
class Task:
    uid: str
    source: str            # "arcagi1" | "arcmini" | "arcmini_val"
    pairs: list            # [(x, y)] int8 grids; for training tasks every pair (demonstrations and test pairs)
    bucket: int


class LeakError(RuntimeError):
    pass


def _jl(path):
    import gzip
    with gzip.open(path, "rt") as f:
        return [json.loads(l) for l in f if l.strip()]


def _g(x):
    return np.asarray(x, np.int8)


def load_arcagi1_training(root, split_path):
    """ARC-AGI-1 TRAINING tasks with every pair; refuses any development or confirmation id (D1)."""
    sp = json.loads(Path(split_path).read_text())
    forbidden = set(sp["dev"]) | set(sp["confirm"])
    root = Path(root)
    vis = _jl(root / "visible" / "training.jsonl.gz")
    outs = {r["uid"]: r["test_outputs"] for r in _jl(root / "privileged" / "training.jsonl.gz")}
    tasks = []
    for r in vis:
        if r["uid"] in forbidden:
            raise LeakError(f"ARC-AGI-1 evaluation task {r['uid']} in the training store")
        pairs = [(_g(a), _g(b)) for a, b in r["demos"]] + [(_g(a), _g(b)) for a, b in zip(r["test_inputs"], outs[r["uid"]])]
        tasks.append(Task(r["uid"], "arcagi1", pairs, bucket_for([g for p in pairs for g in p])))
    return tasks


def load_arcmini(root, split="base"):
    """ARC-Mini v3 `base` (training) or `base_val` (probe only: new instances of familiar rules). Only the target is read from the
    privileged record: generator ids, programs and other research metadata never enter the model's input."""
    if split not in ("base", "base_val"):
        raise PermissionError(f"ARC-Mini split {split!r} is not approved for V2")
    root = Path(root)
    vis = _jl(root / "visible" / f"{split}.jsonl.gz")
    tg = {r["uid"]: r["target"] for r in _jl(root / "privileged" / f"{split}.jsonl.gz")}
    src = "arcmini" if split == "base" else "arcmini_val"
    out = []
    for r in vis:
        pairs = [(_g(a), _g(b)) for a, b in r["demos"]] + [(_g(r["query"]), _g(tg[r["uid"]]))]
        out.append(Task(r["uid"], src, pairs, bucket_for([g for p in pairs for g in p])))
    return out


class V2Sampler:
    """Hold-one-pair-out examples. draw(bucket, n) -> (x [n, s*s], y [n, s*s], ctx [n, max_ctx, 2, s*s], mask [n, max_ctx]).
    Source mixture p_arcagi1 (ARC-AGI-1 training vs ARC-Mini base) within the bucket; uniform task; fresh random augmentation;
    uniform target pair; context = up to max_ctx of the OTHER pairs, same augmentation. Probe tasks are refused."""

    def __init__(self, tasks, p_arcagi1=0.5, max_ctx=4, seed=0):
        if any(t.source == "arcmini_val" for t in tasks):
            raise LeakError("base_val tasks are probes only and never enter training")
        self.by = {}
        for t in tasks:
            if len(t.pairs) < 2:
                continue
            self.by.setdefault(t.bucket, {}).setdefault(t.source, []).append(t)
        self.p, self.max_ctx = p_arcagi1, max_ctx
        self.rng = np.random.default_rng(seed)
        self.last_draw = []                                                   # (uid, target index, context indices): for tests

    def bucket_weights(self):
        """Probability of each bucket, proportional to its share of the source-weighted task mixture."""
        w = {}
        for s, d in self.by.items():
            w[s] = sum((self.p if src == "arcagi1" else 1 - self.p) * len(ts) / max(1, self._n_src(src)) for src, ts in d.items())
        tot = sum(w.values())
        return {s: v / tot for s, v in sorted(w.items())}

    def _n_src(self, src):
        return sum(len(d.get(src, [])) for d in self.by.values())

    def draw(self, s, n):
        L = s * s
        X = np.zeros((n, L), np.int64); Y = np.zeros((n, L), np.int64)
        C = np.zeros((n, self.max_ctx, 2, L), np.int64); M = np.zeros((n, self.max_ctx), bool)
        d = self.by[s]
        srcs = list(d)
        self.last_draw = []
        for i in range(n):
            if len(srcs) == 1:
                src = srcs[0]
            else:
                src = "arcagi1" if self.rng.random() < self.p else next(x for x in srcs if x != "arcagi1")
            t = d[src][self.rng.integers(len(d[src]))]
            a = random_aug(self.rng)
            j = int(self.rng.integers(len(t.pairs)))
            others = [k for k in range(len(t.pairs)) if k != j]
            if len(others) > self.max_ctx:
                others = sorted(self.rng.choice(others, self.max_ctx, replace=False).tolist())
            x, y = t.pairs[j]
            X[i] = encode_grid(apply_aug(x, a), s); Y[i] = encode_grid(apply_aug(y, a), s)
            for q, k in enumerate(others):
                cx, cy = t.pairs[k]
                C[i, q, 0] = encode_grid(apply_aug(cx, a), s); C[i, q, 1] = encode_grid(apply_aug(cy, a), s)
                M[i, q] = True
            self.last_draw.append((t.uid, j, others))
        return torch.tensor(X), torch.tensor(Y), torch.tensor(C), torch.tensor(M)

    def state(self):
        return self.rng.bit_generator.state

    def set_state(self, st):
        self.rng.bit_generator.state = st


# ---------------------------------------------------------------- initialisation from S1
def load_s1_trunk(model: TRMLite, path, which="ema"):
    """Initialise the trunk from an S1 checkpoint: pretrain/last.pt (which = 'ema' or 'model') or an exported base.pt.
    The configuration must match exactly; every trunk tensor is loaded (strict)."""
    st = torch.load(path, map_location="cpu", weights_only=False)
    sd = st["state"] if "state" in st else st[which]
    cfg = TRMConfig(**st["cfg"])
    mc = {k: v for k, v in asdict(model.c).items()}
    if {k: v for k, v in asdict(cfg).items() if k != "n_sup"} != {k: v for k, v in mc.items() if k != "n_sup"}:
        raise ValueError(f"S1 checkpoint config {cfg} differs from the model's {model.c}")
    model.load_state_dict({k: v for k, v in sd.items()}, strict=True)
    return {"path": str(path), "which": "state" if "state" in st else which, "step": st.get("step")}


# ---------------------------------------------------------------- trainer
@dataclass
class V2Config:
    d: int = 256
    heads: int = 4
    H_cycles: int = 3
    L_cycles: int = 6
    enc_layers: int = 2
    batch31: int = 16                   # sequences per step at side 31; smaller buckets scale by (31/s)^2, capped at max_batch
    max_batch: int = 128
    n_max: int = 16
    max_ctx: int = 4
    p_arcagi1: float = 0.5
    lr: float = 1e-4
    warmup: int = 2000
    wd: float = 0.1
    ema: float = 0.999
    explore: float = 0.1
    bf16: bool = False
    seed: int = 0
    objective: str = "base"             # loop pilot: "base" (A0), "two_loop" (A1), "late_weight" (A2)
    memory: str = "none"                # experiments 4 / 5b: "none" (5, control), "demos" (4), "query" (5b)
    micro: int = 0                      # two_loop: slots per micro-batch (0 = whole batch); same loss and gradient

    def trm(self):
        return TRMConfig(side=CANVAS, d=self.d, heads=self.heads, H_cycles=self.H_cycles, L_cycles=self.L_cycles, n_sup=1)


def batch_for(cfg: V2Config, s):
    return int(max(1, min(cfg.max_batch, round(cfg.batch31 * (CANVAS / s) ** 2))))


class V2Trainer:
    """Deep supervision with the ACT carry across optimiser steps (as S1), one slot group per bucket. Each optimiser step picks a
    bucket (sampler weights), refills that group's halted slots with new hold-one-pair-out examples, recomputes every slot's prefix
    from its context through the shared encoder (so gradient reaches the encoder at every step; no per-example parameter exists),
    runs ONE supervision step (act.act_step, unchanged), and updates trunk + encoder with AdamW (TRM settings) and EMA."""

    def __init__(self, cfg: V2Config, tasks, out, device="cpu", init_from=None, init_which="ema"):
        self.cfg, self.out, self.device = cfg, Path(out), device
        self.out.mkdir(parents=True, exist_ok=True)
        torch.manual_seed(cfg.seed)
        self.model = TRMLite(cfg.trm(), seed=cfg.seed)
        self.init = {"from": "scratch"}
        if init_from is not None:
            self.init = {"from": "s1", **load_s1_trunk(self.model, init_from, init_which)}
        self.model.to(device)
        self.enc = DemoEncoder(cfg.trm(), cfg.enc_layers, seed=cfg.seed + 1).to(device)
        self.params = list(self.model.parameters()) + list(self.enc.parameters())
        self.opt = torch.optim.AdamW(self.params, lr=cfg.lr, betas=(0.9, 0.95), weight_decay=cfg.wd)
        self.mem, self.opt_mem = None, None
        if cfg.memory != "none":                             # new parameters get their own optimiser, so the loaded one is intact
            self.mem = MemoryRead(cfg.trm()).to(device)
            self.opt_mem = torch.optim.AdamW(self.mem.parameters(), lr=cfg.lr, betas=(0.9, 0.95), weight_decay=cfg.wd)
        self.ema = {"model": {k: v.detach().clone().float() for k, v in self.model.state_dict().items()},
                    "enc": {k: v.detach().clone().float() for k, v in self.enc.state_dict().items()}}
        if self.mem is not None:
            self.ema["mem"] = {k: v.detach().clone().float() for k, v in self.mem.state_dict().items()}
        self.sampler = V2Sampler(tasks, cfg.p_arcagi1, cfg.max_ctx, cfg.seed)
        self.weights = self.sampler.bucket_weights()
        self.brng = np.random.default_rng(cfg.seed + 2)
        self.gen = torch.Generator().manual_seed(cfg.seed + 3)
        self.groups = {}
        self.step, self.log, self.t_compute = 0, [], 0.0
        self.n_drawn = 0                                   # hold-one-pair-out examples drawn (training exposure)
        self.n_pairs = sum(len(t.pairs) for t in tasks)   # one "pass" = n_pairs examples drawn
        self.data_sha = hashlib.sha256(json.dumps(sorted((t.source, t.uid) for t in tasks)).encode()).hexdigest()

    def _group(self, s):
        if s not in self.groups:
            B, E = batch_for(self.cfg, s), self.cfg.trm().emb_len
            zH, zL = self.model.init_carry(B, self.device, E + s * s)
            z = torch.zeros(B, s * s, dtype=torch.long, device=self.device)
            sl = Slots(zH, zL, torch.zeros(B, dtype=torch.long, device=self.device), torch.ones(B, dtype=torch.bool, device=self.device),
                       z.clone(), z.clone(), torch.zeros(B, dtype=torch.long, device=self.device))
            ctx = torch.zeros(B, self.cfg.max_ctx, 2, s * s, dtype=torch.long, device=self.device)
            mask = torch.zeros(B, self.cfg.max_ctx, dtype=torch.bool, device=self.device)
            self.groups[s] = {"slots": sl, "ctx": ctx, "mask": mask}
        return self.groups[s]

    def _refill(self, s, g):
        sl = g["slots"]
        idx = torch.nonzero(sl.halted).flatten()
        if len(idx) == 0:
            return 0
        x, y, c, m = self.sampler.draw(s, len(idx))
        self.n_drawn += len(idx)
        dev = self.device
        sl.x[idx], sl.y[idx] = x.to(dev), y.to(dev)
        g["ctx"][idx], g["mask"][idx] = c.to(dev), m.to(dev)
        zH0, zL0 = self.model.init_carry(len(idx), dev, sl.zH.shape[1])
        sl.zH[idx], sl.zL[idx] = zH0, zL0
        sl.steps[idx] = 0; sl.halted[idx] = False
        return len(idx)

    def lr_at(self, step):
        return self.cfg.lr * min(1.0, (step + 1) / self.cfg.warmup)

    def _loss_base(self, g, s, cs, weighted):
        with autocast_ctx(self.device, self.cfg.bf16):
            v = self.enc(self.model, g["ctx"], g["mask"], s)
        prefix = prefix_from(self.model, v.float())
        w = None
        if weighted:                                             # A2: loop t (1-based) weighted min(1, 0.25 t), normalised
            w = torch.clamp(0.25 * (g["slots"].steps.float() + 1), max=1.0)
        add = None
        if self.mem is not None:
            with autocast_ctx(self.device, self.cfg.bf16):
                add = memory_add(self.model, self.enc, self.mem, self.cfg.memory, g["slots"].x, g["ctx"], g["mask"], s)
        loss, m = act_step(self.model, g["slots"], prefix, self.cfg.n_max, train=True, explore=self.cfg.explore, gen=self.gen,
                           bf16=self.cfg.bf16, cs=cs, weight=w, inj_add=add)
        loss.backward()
        m["cross_loop_grad"] = 0.0
        return m

    def _loss_two_loop(self, g, s, cs):
        """A1: two consecutive supervision steps per optimiser step; step 1's carry keeps its graph and step 2 passes gradient
        across its no-gradient cycles (straight-through), so step 2's loss trains step 1's computation. A slot that halted after
        step 1 contributes no step-2 loss (its example is finished). Loss = mean of the two steps' (normalised) losses."""
        sl = g["slots"]; B = len(sl.x)
        chunk = self.cfg.micro if self.cfg.micro and self.cfg.micro < B else B
        ms, cross = [], 0.0
        for a0 in range(0, B, chunk):
            idx = slice(a0, min(B, a0 + chunk)); n = idx.stop - idx.start
            sub = Slots(sl.zH[idx], sl.zL[idx], sl.steps[idx], sl.halted[idx], sl.x[idx], sl.y[idx], sl.pid[idx])
            with autocast_ctx(self.device, self.cfg.bf16):
                v = self.enc(self.model, g["ctx"][idx], g["mask"][idx], s)
            prefix = prefix_from(self.model, v.float())
            l1, m1 = act_step(self.model, sub, prefix, self.cfg.n_max, train=True, explore=self.cfg.explore, gen=self.gen,
                              bf16=self.cfg.bf16, cs=cs, detach=False)
            zH_in = sub.zH + 0.0                                  # a separate node: its gradient comes from step 2 only
            zH_in.retain_grad(); sub.zH = zH_in
            alive = (~sub.halted).float()
            if alive.sum() > 0:
                l2, m2 = act_step(self.model, sub, prefix, self.cfg.n_max, train=True, explore=self.cfg.explore, gen=self.gen,
                                  bf16=self.cfg.bf16, cs=cs, detach=True, weight=alive, straight_through=True)
                loss = 0.5 * (l1 + l2)
            else:
                m2 = None; loss = l1
            (loss * (n / B)).backward()
            if zH_in.grad is not None:
                cross += float(zH_in.grad.norm()) * n / B
            with torch.no_grad():
                sub.zH, sub.zL = sub.zH.detach(), sub.zL.detach()
                for k in ("zH", "zL", "steps", "halted", "x", "y", "pid"):
                    getattr(sl, k)[idx] = getattr(sub, k)
            ms.append((n, m1, m2))
        m = {k: sum(x[1][k] * x[0] for x in ms) / B for k in ("lm", "q_loss")}
        for k in ("n_halted", "exact_halted", "q_acc_halted", "steps_halted"):
            m[k] = sum(x[1][k] + (x[2][k] if x[2] else 0) for x in ms)
        m["cross_loop_grad"] = cross
        return m

    def train_step(self):
        t0 = time.perf_counter()
        ss = list(self.weights); s = int(ss[self.brng.choice(len(ss), p=[self.weights[k] for k in ss])])
        g = self._group(s)
        self._refill(s, g)
        cs = self.model.rope_at(seq_positions(s, self.cfg.trm().emb_len).to(self.device))
        for o in (self.opt, self.opt_mem):
            if o is not None:
                for gr in o.param_groups:
                    gr["lr"] = self.lr_at(self.step)
                o.zero_grad(set_to_none=True)
        if self.cfg.objective == "two_loop":
            m = self._loss_two_loop(g, s, cs)
        elif self.cfg.objective in ("base", "late_weight"):
            m = self._loss_base(g, s, cs, self.cfg.objective == "late_weight")
        else:
            raise ValueError(self.cfg.objective)
        loss = torch.tensor(m["lm"] + 0.5 * m["q_loss"])
        m["grad_norm_trunk"] = float(torch.nn.utils.clip_grad_norm_(list(self.model.parameters()), float("inf")))
        m["grad_norm_encoder"] = float(torch.nn.utils.clip_grad_norm_(list(self.enc.parameters()), float("inf")))
        allp = self.params + ([] if self.mem is None else list(self.mem.parameters()))
        if self.mem is not None:
            m["grad_norm_memory"] = float(torch.nn.utils.clip_grad_norm_(list(self.mem.parameters()), float("inf")))
        torch.nn.utils.clip_grad_norm_(allp, 1.0)
        self.opt.step()
        if self.opt_mem is not None:
            self.opt_mem.step()
        with torch.no_grad():
            for name, mod in (("model", self.model), ("enc", self.enc)) + ((("mem", self.mem),) if self.mem is not None else ()):
                for k, val in mod.state_dict().items():
                    if val.dtype.is_floating_point:
                        self.ema[name][k].mul_(self.cfg.ema).add_(val.float(), alpha=1 - self.cfg.ema)
                    else:
                        self.ema[name][k].copy_(val)
        if str(self.device).startswith("cuda"):
            torch.cuda.synchronize()
        self.t_compute += time.perf_counter() - t0
        self.step += 1
        m.update(step=self.step, bucket=s, loss=float(loss.detach()), lr=self.lr_at(self.step - 1), examples_drawn=self.n_drawn,
                 passes=round(self.n_drawn / max(1, self.n_pairs), 4))
        return m

    # ------------------------------------------------------------ checkpoints
    def state(self):
        return {"step": self.step, "cfg": asdict(self.cfg), "init": self.init, "model": self.model.state_dict(),
                "enc": self.enc.state_dict(), "ema": self.ema, "opt": self.opt.state_dict(), "sampler": self.sampler.state(),
                "brng": self.brng.bit_generator.state, "gen": self.gen.get_state(), "torch_rng": torch.get_rng_state(),
                "groups": {s: {"slots": g["slots"].state_dict(), "ctx": g["ctx"].cpu(), "mask": g["mask"].cpu()} for s, g in self.groups.items()},
                "log": self.log, "t_compute": self.t_compute, "data_sha256": self.data_sha, "n_drawn": self.n_drawn,
                "mem": None if self.mem is None else self.mem.state_dict(), "opt_mem": None if self.opt_mem is None else self.opt_mem.state_dict()}

    def save(self, name="last.pt"):
        tmp = self.out / (name + ".tmp")
        torch.save(self.state(), tmp)
        os.replace(tmp, self.out / name)

    def load(self, path):
        # load on the CPU, then place each piece explicitly: RNG states must stay CPU ByteTensors (a CUDA map_location broke the
        # first continuation resume), and the EMA must live on the training device like the parameters it tracks
        st = torch.load(path, map_location="cpu", weights_only=False)
        if st["data_sha256"] != self.data_sha:
            raise RuntimeError("checkpoint was trained on a different task set")
        self.step = st["step"]; self.model.load_state_dict(st["model"]); self.enc.load_state_dict(st["enc"])
        self.ema = {name: {k: v.to(self.device) for k, v in d.items()} for name, d in st["ema"].items() if name != "mem" or self.mem is not None}
        if self.mem is not None:                              # a checkpoint without memory (the 5-pass base): keep the fresh zero-init
            if st.get("mem") is not None:
                self.mem.load_state_dict(st["mem"]); self.opt_mem.load_state_dict(st["opt_mem"])
            if "mem" not in self.ema:
                self.ema["mem"] = {k: v.detach().clone().float() for k, v in self.mem.state_dict().items()}
        self.opt.load_state_dict(st["opt"]); self.sampler.set_state(st["sampler"]); self.brng.bit_generator.state = st["brng"]
        self.gen.set_state(st["gen"].cpu()); torch.set_rng_state(st["torch_rng"].cpu()); self.init = st["init"]
        self.groups = {}
        for s, g in st["groups"].items():
            self.groups[int(s)] = {"slots": Slots.from_state(g["slots"], self.device), "ctx": g["ctx"].to(self.device),
                                   "mask": g["mask"].to(self.device)}
        self.log, self.t_compute = st["log"], st["t_compute"]
        self.n_drawn = st.get("n_drawn", 0)

    def export(self, path):
        torch.save({"cfg": asdict(self.cfg), "init": self.init, "step": self.step, "data_sha256": self.data_sha,
                    "model": {k: v.cpu() for k, v in self.ema["model"].items()}, "enc": {k: v.cpu() for k, v in self.ema["enc"].items()},
                    "mem": None if self.mem is None else {k: v.cpu() for k, v in self.ema["mem"].items()}}, path)

    def run(self, steps, seconds=None, ckpt_every=1000, log_every=100, probe_every=None, probe_fn=None, gate=None, log=print,
            max_draws=None, probe_at_start=False):
        """Train to `steps` or the wall cap. probe_fn(trainer) -> dict, every probe_every steps; gate(step, probes) -> 'continue'
        or 'stop' (the V1 kill rule) ends training early, recorded in the log."""
        t0 = time.time()
        if probe_at_start and probe_fn is not None:        # the resumed checkpoint itself, on the same fixed items (baseline)
            tp = time.time(); pr = probe_fn(self)
            pr.update(step=self.step, examples_drawn=self.n_drawn, passes=round(self.n_drawn / max(1, self.n_pairs), 4), elapsed_s=0.0,
                      probe_s=round(time.time() - tp, 1), at_start=True)
            self.log.append({"probe": pr}); log(json.dumps({"probe": pr}))
        while self.step < steps:
            if max_draws is not None and self.n_drawn >= max_draws:
                log(f"exposure target reached at step {self.step} ({self.n_drawn} examples drawn)"); break
            m = self.train_step()
            if self.step % log_every == 0:
                self.log.append(m); log(json.dumps(m))
            if probe_fn is not None and probe_every and self.step % probe_every == 0:
                tp = time.time()
                pr = probe_fn(self)
                pr.update(step=self.step, examples_drawn=self.n_drawn, passes=round(self.n_drawn / max(1, self.n_pairs), 4),
                          elapsed_s=round(time.time() - t0, 1), probe_s=round(time.time() - tp, 1))
                self.log.append({"probe": pr}); log(json.dumps({"probe": pr}))
                if gate is not None and gate(self.step, pr) == "stop":
                    self.log.append({"stopped_by_gate": self.step}); log(f"stopped by gate at step {self.step}"); self.save(); break
            if self.step % ckpt_every == 0:
                self.save()
            if seconds is not None and time.time() - t0 > seconds:
                log(f"time cap reached at step {self.step}"); break
        self.save()
        return time.time() - t0


def load_v2(path, device="cpu"):
    """An exported v2 base (EMA weights): (model, encoder, checkpoint dict)."""
    ck = torch.load(path, map_location="cpu", weights_only=False)
    cfg = V2Config(**ck["cfg"])
    m = TRMLite(cfg.trm()); m.load_state_dict(ck["model"])
    e = DemoEncoder(cfg.trm(), cfg.enc_layers); e.load_state_dict(ck["enc"])
    return m.to(device).eval(), e.to(device).eval(), ck


# ---------------------------------------------------------------- prediction
def _enc_ctx(pairs, a, s):
    C = np.stack([np.stack([encode_grid(apply_aug(x, a), s), encode_grid(apply_aug(y, a), s)]) for x, y in pairs])
    return torch.tensor(C)[None]


@torch.no_grad()
def predict_steps(model, enc, context, queries, augs, s, n_eval, device="cpu", delta=None):
    """For each query grid x: run n_eval supervision steps under every augmentation (prefix = phi0 + enc(context under that
    augmentation) [+ delta[j]]) and return per step the decoded (inverted) grids, the Q-halt logits and the token logits' argmax.
    -> list over queries of {"steps": [[grid or None per aug] per step], "q": [[float per aug] per step]}."""
    E = model.c.emb_len
    pos = seq_positions(s, E).to(device)
    cs = model.rope_at(pos)
    out = []
    vs = []
    for j, a in enumerate(augs):
        C = _enc_ctx(context, a, s).to(device)
        v = enc(model, C, torch.ones(1, C.shape[1], dtype=torch.bool, device=device), s)
        if delta is not None:
            v = v + delta[j:j + 1].to(device)
        vs.append(v)
    P = prefix_from(model, torch.cat(vs))                                    # [n_aug, E, d]
    for x in queries:
        X = torch.tensor(np.stack([encode_grid(apply_aug(x, a), s) for a in augs]), device=device)
        inj = model.embed_inputs(X, P)
        carry = model.init_carry(len(augs), device, inj.shape[1])
        steps, qs, logits = [], [], []
        for _ in range(n_eval):
            carry, r = model.step(carry, inj, cs)
            toks = r.logits.float().argmax(-1).cpu().numpy()
            grids = []
            for t, a in zip(toks, augs):
                g = decode_grid(t, s)
                grids.append(None if g is None else invert_aug(g, a))
            steps.append(grids); qs.append(r.q_halt.float().cpu().tolist()); logits.append(r.logits.float())
        out.append({"steps": steps, "q": qs, "logits": logits})
    return out


def halting_index(qs):
    """Per augmentation: the first step whose Q-halt logit is > 0, else the last step (the model's own, deployable choice)."""
    n = len(qs)
    return [next((i for i in range(n) if qs[i][j] > 0), n - 1) for j in range(len(qs[0]))]


def vote(grids, k=2):
    c, keep = Counter(), {}
    for g in grids:
        if g is None:
            continue
        key = (g.shape, g.tobytes()); c[key] += 1; keep[key] = g
    return [keep[key] for key, _ in c.most_common(k)]


def _eq(g, y):
    return g is not None and g.shape == y.shape and bool((g == y).all())


def refine(model, enc, demos, augs, s, K, lr=1e-2, n_max=16, seed=0, device="cpu"):
    """Optional test-time refinement (A1 of Gate B under v2): per-augmentation position-0 deltas on top of the encoder's vector,
    K AdamW steps of the same hold-one-pair-out loss on the visible demonstrations (each demonstration is a target with the other
    demonstrations as context; the same augmentations are then used for prediction). Trunk and encoder frozen. -> delta [n_aug, d]."""
    if len(demos) < 2 or K <= 0:
        return torch.zeros(len(augs), model.c.d)
    E = model.c.emb_len
    cs = model.rope_at(seq_positions(s, E).to(device))
    items = []
    for j, a in enumerate(augs):
        for t in range(len(demos)):
            ctx = [demos[k] for k in range(len(demos)) if k != t]
            items.append((j, encode_grid(apply_aug(demos[t][0], a), s), encode_grid(apply_aug(demos[t][1], a), s), _enc_ctx(ctx, a, s)))
    with torch.no_grad():
        base = torch.cat([enc(model, C.to(device), torch.ones(1, C.shape[1], dtype=torch.bool, device=device), s) for _, _, _, C in items])
    J = torch.tensor([j for j, *_ in items], device=device)
    X = torch.tensor(np.stack([x for _, x, _, _ in items]), device=device); Y = torch.tensor(np.stack([y for _, _, y, _ in items]), device=device)
    delta = torch.zeros(len(augs), model.c.d, device=device, requires_grad=True)
    opt = torch.optim.AdamW([delta], lr=lr, weight_decay=0.0)
    req = [p.requires_grad for p in list(model.parameters()) + list(enc.parameters())]
    for p in list(model.parameters()) + list(enc.parameters()):
        p.requires_grad_(False)
    g = torch.Generator().manual_seed(seed)
    B = len(items)
    zH, zL = model.init_carry(B, device, E + s * s)
    sl = Slots(zH, zL, torch.zeros(B, dtype=torch.long, device=device), torch.zeros(B, dtype=torch.bool, device=device), X, Y,
               torch.zeros(B, dtype=torch.long, device=device))
    try:
        for _ in range(K):
            done = torch.nonzero(sl.halted).flatten()
            if len(done):
                z0, z1 = model.init_carry(len(done), device, E + s * s)
                sl.zH[done], sl.zL[done] = z0, z1; sl.steps[done] = 0; sl.halted[done] = False
            loss, _ = act_step(model, sl, prefix_from(model, base + delta[J]), n_max, train=True, gen=g, cs=cs)
            opt.zero_grad(); loss.backward(); opt.step()
    finally:
        for p, r in zip(list(model.parameters()) + list(enc.parameters()), req):
            p.requires_grad_(r)
    return delta.detach().cpu()


def solve(model, enc, demos, test_inputs, augs, n_eval=16, K=0, device="cpu", seed=0):
    """Deployment solver: the bucket from the VISIBLE grids only (demonstrations and test inputs); context = all demonstrations;
    optional refinement (K > 0); prediction at the model's own halting step, vote over augmentations -> <= 2 grids per input."""
    s = bucket_for([g for p in demos for g in p] + list(test_inputs))
    delta = refine(model, enc, demos, augs, s, K, device=device, seed=seed) if K > 0 else None
    res = predict_steps(model, enc, demos, test_inputs, augs, s, n_eval, device, delta)
    out = []
    for r in res:
        h = halting_index(r["q"])
        out.append(vote([r["steps"][h[j]][j] for j in range(len(augs))]) or [None])
    return out, s


# ---------------------------------------------------------------- probes and checks (V1 measurement; cheap, no gradient)
def probe_items(tasks, n_items, seed, holdout="last"):
    """Fixed probe items (task, target index): holdout 'last' = the last pair (base_val: the query); 'random' = a seeded pair."""
    rng = np.random.default_rng(seed)
    idx = rng.permutation(len(tasks))[:n_items]
    items = []
    for i in idx:
        t = tasks[i]
        j = len(t.pairs) - 1 if holdout == "last" else int(rng.integers(len(t.pairs)))
        items.append((t, j))
    return items


def _context(t, j, mode, rng, all_tasks):
    others = [t.pairs[k] for k in range(len(t.pairs)) if k != j]
    if mode == "correct":
        return others
    if mode == "shuffled_outputs":                     # break input-output pairing: rotate the outputs across the context pairs
        if len(others) < 2:
            return None
        outs = [y for _, y in others]
        return [(x, outs[(q + 1) % len(outs)]) for q, (x, _) in enumerate(others)]
    if mode == "other_task":                           # context from a different task in the same bucket
        cands = [u for u in all_tasks if u.uid != t.uid and u.bucket == t.bucket and len(u.pairs) >= 2]
        if not cands:
            return None
        u = cands[int(rng.integers(len(cands)))]
        return u.pairs[:-1]
    raise ValueError(mode)


@torch.no_grad()
def probe(model, enc, items, all_tasks, n_eval=16, device="cpu", modes=("correct",), augs=None, seed=0):
    """Exact accuracy of each item's target pair from its context, per supervision step and at the model's halting step, and
    valid-grid rate and loss per step; modes add the pairing controls ('shuffled_outputs', 'other_task'). Single augmentation
    (identity) by default: a cheap training-time probe, not the Gate B protocol."""
    augs = augs or [IDENTITY]
    rng = np.random.default_rng(seed)
    out = {}
    for mode in modes:
        ex_steps, va_steps, lo_steps, halt_ex, n = None, None, None, [], 0
        per_item = []
        for t, j in items:
            ctx = _context(t, j, mode, rng, all_tasks)
            if ctx is None:
                per_item.append(None)
                continue
            x, y = t.pairs[j]
            r = predict_steps(model, enc, ctx, [x], augs, t.bucket, n_eval, device)[0]
            Yt = torch.tensor(np.stack([encode_grid(apply_aug(y, a), t.bucket) for a in augs]), device=device)
            e = [[_eq(g, y) for g in st] for st in r["steps"]]
            v = [[g is not None for g in st] for st in r["steps"]]
            lo = []
            for lg in r["logits"]:
                ce, mask = stablemax_ce(lg, Yt)
                lo.append(float((ce.sum(-1) / mask.sum(-1).clamp_min(1)).mean()))
            h = halting_index(r["q"])
            halt_ex += [e[h[k]][k] for k in range(len(augs))]
            per_item.append(float(np.mean([e[h[k]][k] for k in range(len(augs))])))
            ex_steps = np.zeros(n_eval) if ex_steps is None else ex_steps
            va_steps = np.zeros(n_eval) if va_steps is None else va_steps
            lo_steps = np.zeros(n_eval) if lo_steps is None else lo_steps
            ex_steps += np.array([np.mean(st) for st in e]); va_steps += np.array([np.mean(st) for st in v]); lo_steps += np.array(lo)
            n += 1
        if n == 0:
            out[mode] = None; continue
        out[mode] = {"n_items": n, "exact_per_step": (ex_steps / n).round(4).tolist(), "valid_per_step": (va_steps / n).round(4).tolist(),
                     "loss_per_step": (lo_steps / n).round(4).tolist(), "exact_at_halt": float(np.mean(halt_ex)),
                     "halt_exact_per_item": per_item}
    c = out.get("correct")
    if c:
        out["loop_benefit"] = {"exact_last_minus_first": c["exact_per_step"][-1] - c["exact_per_step"][0],
                               "exact_last_minus_step2": c["exact_per_step"][-1] - c["exact_per_step"][min(1, n_eval - 1)],
                               "loss_last_minus_first": c["loss_per_step"][-1] - c["loss_per_step"][0]}
        for mode in ("shuffled_outputs", "other_task"):
            if out.get(mode):
                out.setdefault("pairing_gap", {})[mode] = c["exact_at_halt"] - out[mode]["exact_at_halt"]
    return out


# V1 targets set by the user (2027-01-01): 80% exact on familiar training examples, 50% on held-out familiar-rule instances
# (ARC-Mini base_val; NOT evidence of unfamiliar-rule generalisation), 30% minimum to continue past the pilot checkpoint.
V1_TARGETS = {"familiar": 0.80, "heldout_familiar_rule": 0.50, "pilot_min": 0.30}


def v1_gate(pilot_step=0, targets=V1_TARGETS, min_passes=None, min_elapsed_s=None):
    """Kill rule for V1: once the minimum training exposure is reached -- step >= pilot_step and, if given, passes >= min_passes
    (examples drawn / pairs in the training set) OR elapsed >= min_elapsed_s, whichever comes first -- stop unless BOTH probes
    are >= pilot_min exact at the model's halting step."""
    def gate(step, pr):
        if step < pilot_step:
            return "continue"
        if min_passes is not None or min_elapsed_s is not None:
            reached = (min_passes is not None and pr.get("passes", 0.0) >= min_passes) or \
                      (min_elapsed_s is not None and pr.get("elapsed_s", 0.0) >= min_elapsed_s)
            if not reached:
                return "continue"
        f = (pr.get("familiar") or {}).get("correct") or {}
        h = (pr.get("heldout_familiar_rule") or {}).get("correct") or {}
        ok = f.get("exact_at_halt", 0.0) >= targets["pilot_min"] and h.get("exact_at_halt", 0.0) >= targets["pilot_min"]
        return "continue" if ok else "stop"
    return gate


def v1_verdict(pr, targets=V1_TARGETS):
    f = (pr.get("familiar") or {}).get("correct") or {}
    h = (pr.get("heldout_familiar_rule") or {}).get("correct") or {}
    return {"familiar_exact_at_halt": f.get("exact_at_halt"), "heldout_familiar_rule_exact_at_halt": h.get("exact_at_halt"),
            "familiar_target_met": f.get("exact_at_halt", 0.0) >= targets["familiar"],
            "heldout_target_met": h.get("exact_at_halt", 0.0) >= targets["heldout_familiar_rule"]}


def gateb_solver(model, enc, cfg=None, device="cpu"):
    """Gate B solver for a v2 base, same protocol as S1 (srsi_lrsi.gateb.GateB(..., solver=...)): A0 = the encoder alone (no
    test-time change), A1 = encoder + K-step refinement on the visible demonstrations; both vote over the SAME fixed augmentations
    (seeded per task, identical for A0 and A1), prediction at the model's halting step."""
    from srsi_lrsi.fast_state import augmentations, seed_of
    c = {"K": 100, "n_aug": 8, "n_eval": 16, **(cfg or {})}

    def run(task):
        augs = augmentations(c["n_aug"], seed_of("gateb-vote", task.uid))
        a0, s = solve(model, enc, task.demos, task.test_inputs, augs, c["n_eval"], K=0, device=device)
        a1, _ = solve(model, enc, task.demos, task.test_inputs, augs, c["n_eval"], K=c["K"], device=device,
                      seed=seed_of("gateb-sampler", task.uid))
        return a0, a1, {"bucket": s}
    run.name = f"v2:K={c['K']},n_aug={c['n_aug']},n_eval={c['n_eval']}"
    return run


def ema_copies(trainer: V2Trainer):
    """Evaluation copies of the model and encoder with the EMA weights (what would be exported)."""
    m = copy.deepcopy(trainer.model); m.load_state_dict({k: v.to(trainer.device) for k, v in trainer.ema["model"].items()}); m.eval()
    e = copy.deepcopy(trainer.enc); e.load_state_dict({k: v.to(trainer.device) for k, v in trainer.ema["enc"].items()}); e.eval()
    return m, e


def make_probe_fn(familiar_items, val_items, train_tasks, n_eval=16, modes=("correct", "shuffled_outputs", "other_task")):
    """Training-time probe: familiar = training tasks' own pairs (seen in training) from their other pairs; heldout_familiar_rule
    = ARC-Mini base_val queries (new instances of familiar rules; NOT unfamiliar-rule generalisation). EMA weights."""
    def fn(tr):
        m, e = ema_copies(tr)
        return {"familiar": probe(m, e, familiar_items, train_tasks, n_eval, tr.device, modes),
                "heldout_familiar_rule": probe(m, e, val_items, train_tasks, n_eval, tr.device, modes)}
    return fn



def continuation_gate(min_passes=3.0, floor=0.20):
    """Stopping rule of the V1 continuation (reports/LOOPED_RSI_V2_V1C_PREREG.md): at a probe with cumulative passes >= min_passes,
    stop if BOTH probes are below `floor` exact at the halting step ("substantially below 30% after sufficient exposure");
    otherwise continue to the exposure target. The V1 one-pass kill rule is not used."""
    def gate(step, pr):
        if pr.get("passes", 0.0) < min_passes:
            return "continue"
        f = (pr.get("familiar") or {}).get("correct") or {}
        h = (pr.get("heldout_familiar_rule") or {}).get("correct") or {}
        return "stop" if (f.get("exact_at_halt", 0.0) < floor and h.get("exact_at_halt", 0.0) < floor) else "continue"
    return gate


def paired_change(before, after):
    """Same fixed items at two checkpoints (halting-step exact per item, 0/1): gained, lost, and the exact two-sided McNemar
    (binomial) p-value on the discordant items -- distinguishes a real change from sampling noise."""
    from math import comb
    g = sum(1 for a, b in zip(before, after) if a is not None and b is not None and a < 0.5 <= b)
    l = sum(1 for a, b in zip(before, after) if a is not None and b is not None and b < 0.5 <= a)
    n = g + l
    p = 1.0 if n == 0 else min(1.0, 2 * sum(comb(n, k) for k in range(0, min(g, l) + 1)) / 2 ** n)
    return {"gained": g, "lost": l, "p_mcnemar": round(p, 4)}



def load_v2_mem(path, device="cpu"):
    """An exported v2 base with its (optional) memory read: (model, encoder, memory or None, memory kind, checkpoint dict)."""
    ck = torch.load(path, map_location="cpu", weights_only=False)
    cfg = V2Config(**{k: v for k, v in ck["cfg"].items() if k in V2Config.__dataclass_fields__})
    m = TRMLite(cfg.trm()); m.load_state_dict(ck["model"])
    e = DemoEncoder(cfg.trm(), cfg.enc_layers); e.load_state_dict(ck["enc"])
    mem = None
    if ck.get("mem") is not None:
        mem = MemoryRead(cfg.trm()); mem.load_state_dict(ck["mem"]); mem = mem.to(device).eval()
    return m.to(device).eval(), e.to(device).eval(), mem, cfg.memory, ck
