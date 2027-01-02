"""Learned candidate selector over the frozen v2 base (reports/LOOPED_RSI_V2_SELECTOR_PREREG.md). The base model is never updated.

gen_candidates: V views x 2 loops of the frozen model on (context demonstrations, query input): decoded grids, unrounded q, the
  pooled grid-token z_H per view and loop, and the encoder's task vector per view. It never sees a target.
features: per candidate (the distinct loop-2 answers of the first N views)
  B (always): vote share, q-weighted vote share
  F (candidate): q statistics at loop 2, geometric diversity, identity-view flag, distance to / identity with the q-weighted
                 winner, rank, number of colours, shape and colour consistency with the visible demonstrations
  R (representation): mean over the candidate's views of z_H at loop 2 and of the task vector (512 -> learned 32)
  T (trajectory): loop-1 q, q change, loop-1 -> loop-2 stability, mean z_H change (256 -> learned 16)
  context (task level, for the gate): vote entropy, candidate count, q distribution, q-weighted margin, winner confidence.
SetSelector: per-candidate MLP, one self-attention layer across candidates, a candidate score and a task-level override gate.
Decision modes: "both" (gate decides whether to override the q-weighted winner; the score picks the replacement among the
  other candidates), "rank" (score over all candidates), "gate" (gate + the rule replacement max-q non-winner)."""
from __future__ import annotations

import math
from collections import defaultdict

import numpy as np
import torch
import torch.nn.functional as Fn
from torch import nn

from srsi_lrsi import v2 as V
from srsi_lrsi.fast_state import D8, apply_aug, invert_aug
from srsi_lrsi.trm_lite import decode_grid, encode_grid

D8IDX = {tuple(x): i for i, x in enumerate(D8)}


def gkey(g):
    return None if g is None else f"{g.shape[0]}x{g.shape[1]}:" + "".join(str(int(v)) for v in np.asarray(g).ravel())


def parse(k):
    shp, digits = k.split(":"); h, w = map(int, shp.split("x"))
    return np.array([int(c) for c in digits], np.int8).reshape(h, w)


@torch.no_grad()
def gen_candidates(model, enc, demos, query, augs, s, dev, loops=2):
    E = model.c.emb_len
    cs = model.rope_at(V.seq_positions(s, E).to(dev))
    vs = [enc(model, V._enc_ctx(demos, a, s).to(dev), torch.ones(1, len(demos), dtype=torch.bool, device=dev), s) for a in augs]
    tv = torch.cat(vs)
    P = V.prefix_from(model, tv)
    X = torch.tensor(np.stack([encode_grid(apply_aug(query, a), s) for a in augs]), device=dev)
    inj = model.embed_inputs(X, P)
    carry = model.init_carry(len(augs), dev, inj.shape[1])
    grids, pred, qs, zh = [], [], [], []
    for _ in range(loops):
        carry, r = model.step(carry, inj, cs)
        toks = r.logits.float().argmax(-1).cpu().numpy()
        row = []
        for t, a in zip(toks, augs):
            g = decode_grid(t, s); k = gkey(None if g is None else invert_aug(g, a))
            if k is None:
                row.append(-1); continue
            if k not in grids:
                grids.append(k)
            row.append(grids.index(k))
        pred.append(row); qs.append(r.q_halt.float().cpu().numpy()); zh.append(r.zH.float().cpu().numpy().astype(np.float16))
    return {"grids": grids, "pred": np.array(pred, np.int16), "q": np.stack(qs).astype(np.float32), "zH": np.stack(zh),
            "tv": tv.float().cpu().numpy().astype(np.float16), "d8": np.array([D8IDX[(a[0], a[1])] for a in augs], np.int8)}


def expected_shape(demos, x):
    if all(a.shape == b.shape for a, b in demos):
        return x.shape
    outs = {b.shape for _, b in demos}
    if len(outs) == 1:
        return next(iter(outs))
    rat = {(b.shape[0] / a.shape[0], b.shape[1] / a.shape[1]) for a, b in demos}
    if len(rat) == 1:
        r = next(iter(rat)); return (round(x.shape[0] * r[0]), round(x.shape[1] * r[1]))
    return None


def sig(x):
    return 1 / (1 + np.exp(-x))


N_F, N_T, N_CTX = 14, 3, 6


def features(rec, demos, query, N):
    """Candidate set of the first N views: dict of arrays (no target used)."""
    pred2, pred1, q1, q2 = rec["pred"][1][:N], rec["pred"][0][:N], rec["q"][0][:N], rec["q"][1][:N]
    by = defaultdict(list)
    for v in range(N):
        if pred2[v] >= 0:
            by[int(pred2[v])].append(v)
    if not by:
        return None
    es = expected_shape(demos, query)
    allowed = set(np.unique(np.concatenate([b.ravel() for _, b in demos] + [query.ravel()])).tolist())
    gids = list(by)
    qv = {g: float(sig(q2[by[g]]).sum()) for g in gids}
    win = max(gids, key=lambda g: (qv[g], -gids.index(g)))
    order = sorted(gids, key=lambda g: -qv[g]); rank = {g: i for i, g in enumerate(order)}
    W = parse(rec["grids"][win])
    Bm, Fm, Tm, R, Tz = [], [], [], [], []
    for g in gids:
        vs = by[g]; arr = parse(rec["grids"][g])
        ham = float((arr != W).mean()) if arr.shape == W.shape else 1.0
        Bm.append([len(vs) / N, qv[g] / N])
        Fm.append([q2[vs].mean() / 5, q2[vs].max() / 5, q2[vs].min() / 5, len({int(rec["d8"][v]) for v in vs}) / 8, float(0 in vs),
                   ham, float(g == win), rank[g] / N, len(np.unique(arr)) / 10, float(es is not None), float(es is not None and arr.shape == tuple(es)),
                   float(set(np.unique(arr).tolist()) <= allowed), float(len(vs) == 1), float(len(vs) == max(len(by[h]) for h in gids))])
        Tm.append([q1[vs].mean() / 5, (q2[vs] - q1[vs]).mean() / 5, float(np.mean([pred1[v] == g for v in vs]))])
        R.append(np.concatenate([rec["zH"][1][vs].astype(np.float32).mean(0), rec["tv"][vs].astype(np.float32).mean(0)]))
        Tz.append((rec["zH"][1][vs].astype(np.float32) - rec["zH"][0][vs].astype(np.float32)).mean(0))
    shares = np.array([len(by[g]) for g in gids], float) / N
    qvs = sorted(qv.values(), reverse=True) + [0.0]
    ctx = [float(-(shares * np.log(shares)).sum()), len(gids) / N, float(q2.mean()) / 5, float((q2 > 0).mean()), (qvs[0] - qvs[1]) / N,
           float(q2[by[win]].mean()) / 5]
    return {"gids": gids, "win": gids.index(win), "B": np.array(Bm, np.float32), "F": np.array(Fm, np.float32), "T": np.array(Tm, np.float32),
            "R": np.stack(R).astype(np.float32), "Tz": np.stack(Tz).astype(np.float32), "ctx": np.array(ctx, np.float32),
            "maxq": np.array([q2[by[g]].max() for g in gids], np.float32), "winner_mean_q": float(q2[by[win]].mean())}


def collate(items, cmax=35):
    B = len(items)
    def pad(key, dim):
        out = np.zeros((B, cmax, dim), np.float32)
        for i, it in enumerate(items):
            a = it[key]; out[i, :len(a)] = a
        return torch.tensor(out)
    mask = torch.zeros(B, cmax, dtype=torch.bool)
    for i, it in enumerate(items):
        mask[i, :len(it["gids"])] = True
    batch = {"B": pad("B", 2), "F": pad("F", N_F), "T": pad("T", N_T), "R": pad("R", 512), "Tz": pad("Tz", 256),
             "ctx": torch.tensor(np.stack([it["ctx"] for it in items])), "mask": mask,
             "win": torch.tensor([it["win"] for it in items])}
    if "label" in items[0]:
        lab = np.zeros((B, cmax), np.float32)
        for i, it in enumerate(items):
            lab[i, :len(it["label"])] = it["label"]
        batch["label"] = torch.tensor(lab)
    return batch


class SetSelector(nn.Module):
    def __init__(self, use_F=True, use_R=True, use_T=True, d=64, linear=False, seed=0):
        super().__init__()
        torch.manual_seed(seed)
        self.use_F, self.use_R, self.use_T, self.linear = use_F, use_R, use_T, linear
        nin = 2 + (N_F if use_F else 0) + (32 if use_R else 0) + ((N_T + 16) if use_T else 0)
        self.proj_R = nn.Linear(512, 32) if use_R else None
        self.proj_T = nn.Linear(256, 16) if use_T else None
        if linear:
            self.score = nn.Linear(nin, 1); self.gate = None
            return
        self.cand = nn.Sequential(nn.Linear(nin, d), nn.GELU(), nn.Linear(d, d))
        self.attn = nn.MultiheadAttention(d, 4, batch_first=True)
        self.score = nn.Linear(d, 1)
        self.gate = nn.Sequential(nn.Linear(2 * d + N_CTX, 32), nn.GELU(), nn.Linear(32, 1))

    def inputs(self, b):
        xs = [b["B"]]
        if self.use_F:
            xs.append(b["F"])
        if self.use_R:
            xs.append(self.proj_R(b["R"]))
        if self.use_T:
            xs += [b["T"], self.proj_T(b["Tz"])]
        return torch.cat(xs, -1)

    def forward(self, b):
        x = self.inputs(b); m = b["mask"]
        if self.linear:
            s = self.score(x).squeeze(-1).masked_fill(~m, -1e9)
            return s, None
        h = self.cand(x)
        a, _ = self.attn(h, h, h, key_padding_mask=~m)
        h = h + a
        s = self.score(h).squeeze(-1).masked_fill(~m, -1e9)
        mf = m.float()[..., None]
        mean = (h * mf).sum(1) / mf.sum(1).clamp_min(1); mx = h.masked_fill(~m[..., None], -1e9).max(1).values
        g = self.gate(torch.cat([mean, mx, b["ctx"]], -1)).squeeze(-1)
        return s, g


def losses(model, b):
    s, g = model(b)
    lab = b["label"]; has = lab.sum(1) > 0
    target = lab / lab.sum(1, keepdim=True).clamp_min(1)
    ce = -(target * Fn.log_softmax(s, -1)).sum(1)
    loss = ce[has].mean() if has.any() else s.sum() * 0
    if g is not None:
        win_ok = lab.gather(1, b["win"][:, None]).squeeze(1) > 0
        fixable = (~win_ok) & has
        keep = win_ok | fixable                                              # unfixable failures: either choice is wrong; ignored
        if keep.any():
            loss = loss + Fn.binary_cross_entropy_with_logits(g[keep], fixable[keep].float())
    return loss


@torch.no_grad()
def decide(models, b, mode, tau=0.5, maxq=None):
    """Ensemble over models (mean score / mean gate probability). Returns chosen candidate indices [B] and gate probabilities."""
    ss, gs = [], []
    for m in models:
        m.eval(); s, g = m(b); ss.append(Fn.log_softmax(s, -1)); gs.append(None if g is None else torch.sigmoid(g))
    s = torch.stack(ss).mean(0); gp = None if gs[0] is None else torch.stack(gs).mean(0)
    win = b["win"]
    if mode == "rank" or gp is None:
        return s.argmax(-1), gp
    others = s.clone(); others[torch.arange(len(win)), win] = -1e9
    if mode == "both":
        rep = others.argmax(-1)
    elif mode == "gate":
        mq = maxq.clone(); mq[torch.arange(len(win)), win] = -1e9
        rep = mq.argmax(-1)
    else:
        raise ValueError(mode)
    single = b["mask"].sum(1) <= 1
    over = (gp > tau) & ~single
    return torch.where(over, rep, win), gp


def train(items, val_items, spec, seeds=(0, 1, 2), epochs=30, lr=1e-3, wd=1e-4, bs=64, log=print):
    """Train one configuration (3 seeds); early stopping on the validation loss. Returns the list of models."""
    out = []
    for sd in seeds:
        m = SetSelector(seed=sd, **spec)
        opt = torch.optim.AdamW(m.parameters(), lr=lr, weight_decay=wd)
        rng = np.random.default_rng(sd)
        vb = collate(val_items); best, best_state, bad = math.inf, None, 0
        for ep in range(epochs):
            m.train()
            idx = rng.permutation(len(items))
            for i in range(0, len(idx), bs):
                b = collate([items[j] for j in idx[i:i + bs]])
                loss = losses(m, b); opt.zero_grad(); loss.backward(); opt.step()
            m.eval()
            with torch.no_grad():
                vl = float(losses(m, vb))
            if vl < best - 1e-4:
                best, best_state, bad = vl, {k: v.clone() for k, v in m.state_dict().items()}, 0
            else:
                bad += 1
                if bad >= 4:
                    break
        m.load_state_dict(best_state); out.append(m)
        log(f"  seed {sd}: best val loss {best:.4f} after {ep + 1} epochs")
    return out
