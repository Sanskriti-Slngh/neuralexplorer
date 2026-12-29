"""Learned update generator U_phi (TASK6A_DESIGN.md section 1.4-1.6, with the Task 6B corrections).

One network shared by all 32 slots (16 matrices x factors A / B), applied per coordinate, FiLM-conditioned
on a 64-d slot context. Update of a coordinate p of slot s at inner step t:

    conventional term:  addcdiv(p, m * exp(log_alpha_s) * (1 + tanh o1), denom, value = -lr0 / bc1)
    learned residual:   + lr0 * exp(log_alpha_s) * sigma0 * exp(log_sigma_s) * tanh o2

with m, denom, bc1 EXACTLY the LoRA-Adam quantities (srsi_meta.rules: same clipping, betas (0.9, 0.95),
eps 1e-8, bias correction, operation order). At initialisation log_alpha = log_sigma = 0 and the output
layer and FiLM generator are zero, so (1 + tanh o1) = 1.0 and tanh o2 = 0 exactly: the update is
bit-identical to LoRA-Adam at the same lr0 (tested over several steps).

Variants (identical network and parameter count; corrections 2 and 3):
  G1          gradient features + learned step sizes + modulation o1 + residual o2
  metasgd     learned per-slot step sizes only (o1 = o2 = 0): "learned learning rates"
  conv_blind  conventional LoRA-Adam step at the FIXED lr0 + residual o2 from a network that sees NO gradients
  G0          fully gradient-free: no conventional term, residual only, no gradient features
"""
from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F

from srsi_meta.rules import BETAS, CLIP, EPS, adam_denom, adam_moments, clip

VARIANTS = {
    "G1": {"grad_feats": True, "base": "learned", "residual": True, "modulate": True},
    "metasgd": {"grad_feats": False, "base": "learned", "residual": False, "modulate": False},
    "conv_blind": {"grad_feats": False, "base": "fixed", "residual": True, "modulate": False},
    "G0": {"grad_feats": False, "base": None, "residual": True, "modulate": False},
}
N_FEAT, H, C, E_SLOT, CTX_IN = 12, 32, 64, 16, 107
GRAD_FEATS = slice(0, 7)                           # features 1-7 use gradients
FEAT_EMA = (0.5, 0.9, 0.99)
MOD_TYPES = {"qkv": (0, 0), "proj": (0, 1), "ff1": (1, 0), "ff2": (1, 1)}


class UpdateGenerator(nn.Module):
    dense = False

    def __init__(self, space, lr0, variant="G1", sigma0=1.0, n_slots=None, rule_dim=128, log_components=False):
        super().__init__()
        n_slots = 2 * space.n if n_slots is None else n_slots           # one slot per (matrix, factor); 32 for the grid model
        self.log_components = log_components
        assert variant in VARIANTS
        self.variant, self.cfg, self.lr0, self.sigma0 = variant, VARIANTS[variant], float(lr0), float(sigma0)
        self.log_alpha = nn.Parameter(torch.zeros(n_slots))
        self.log_sigma = nn.Parameter(torch.zeros(n_slots))
        self.enc_summary = nn.Linear(2 * rule_dim, C)
        self.ctx1, self.ctx2 = nn.Linear(CTX_IN, C), nn.Linear(C, C)
        self.slot_emb = nn.Embedding(n_slots, E_SLOT)
        self.coord1, self.coord2, self.coord_out = nn.Linear(N_FEAT, H), nn.Linear(H, H), nn.Linear(H, 2)
        self.film = nn.Linear(C, 4 * H)
        for m in (self.coord_out, self.film):
            nn.init.zeros_(m.weight); nn.init.zeros_(m.bias)
        # static slot descriptors (6 dims): log in, log out, network, block, module-type bits
        desc = []
        for l, (name, (o, i)) in enumerate(zip(space.names, space.shapes)):
            parts = name.split(".")
            mt = MOD_TYPES.get(parts[-1], (0, 0))                               # neutral for non-grid models (Task 6C)
            blk = int(parts[2]) if len(parts) > 2 and parts[2].isdigit() else 0
            net = 1.0 if name.startswith("encoder") else 0.0
            d = [math.log(i) / math.log(512), math.log(o) / math.log(512), net, float(blk), float(mt[0]), float(mt[1])]
            desc.append(d)
        self.register_buffer("slot_desc", torch.tensor([desc[s // 2] for s in range(n_slots)], dtype=torch.float32))
        self.to(device=space.dev, dtype=space.dtype)                       # follow the edited model

    # ------------------------------------------------------------ helpers
    def n_params(self):
        return sum(p.numel() for p in self.parameters())

    def init(self, ts):
        z = lambda: [torch.zeros_like(p) for p in ts]
        return {"t": 0, "m": z(), "v": z(), "e": [z() for _ in FEAT_EMA], "s2": z(), "du": z(), "prev_loss": None}

    def _context(self, feats, state, layout, ts_grads_rms, cos_prev, rel, k, K):
        rv = feats["rule_vecs"]
        enc = self.enc_summary(torch.cat([rv.mean(0), rv.std(0, unbiased=False)]))          # 64
        stats = feats["task_stats"]                                                       # 8
        step = torch.zeros(9, device=enc.device, dtype=enc.dtype); step[0] = k / K; step[min(k, 8)] = 1.0
        stats = stats.to(enc.dtype)
        rows = []
        for i, (slot, l, fac, _) in enumerate(layout):
            prev = torch.stack([rel[l], state["du"][i].pow(2).mean().sqrt(),
                                cos_prev[i] if self.cfg["grad_feats"] else torch.zeros((), device=enc.device, dtype=enc.dtype),
                                ts_grads_rms[i] if self.cfg["grad_feats"] else torch.zeros((), device=enc.device, dtype=enc.dtype)]).to(enc.dtype)
            rows.append(torch.cat([enc, stats, self.slot_emb.weight[slot], self.slot_desc[slot], step, prev]))
        c = self.ctx2(F.gelu(self.ctx1(torch.stack(rows))))
        return c                                                                          # [n_tensors, 64]

    @staticmethod
    def _norm(x):
        return x / (x.pow(2).mean().sqrt() + 1e-12)

    # ------------------------------------------------------------ one inner step
    def step(self, ts, grads, state, feats=None, k=1, K=1, space=None, st=None, layout=None, fo=True):
        """fo = first-order meta-gradient: every FEATURE is stop-gradient; phi still receives gradient through
        its outputs (o1, o2, alpha, sigma) and through the accumulated edit."""
        sg = (lambda x: x.detach()) if fo else (lambda x: x)
        g, _ = clip(grads, CLIP)
        t = state["t"] + 1
        new_state = {"t": t, "m": [], "v": [], "e": [[] for _ in FEAT_EMA], "s2": [], "du": []}
        ms, ds, bcs = [], [], []
        for gi, m, v in zip(g, state["m"], state["v"]):
            m, v = adam_moments(m, v, gi, t, BETAS)
            denom, bc1 = adam_denom(v, t, BETAS, EPS)
            new_state["m"].append(m); new_state["v"].append(v); ms.append(m); ds.append(denom); bcs.append(bc1)
        use_net = self.cfg["residual"] or self.cfg["modulate"]
        o1 = o2 = None
        if use_net:
            sk = feats["sketch"]; act = feats["act"]
            rel = [sg(r) for r in space.rel_norms(st)]
            rms_g = [torch.log(gi.pow(2).mean().sqrt() + 1e-12) for gi in g]
            cos_prev = [F.cosine_similarity(du.reshape(1, -1), m.reshape(1, -1) + 0.0, eps=1e-12)[0] for du, m in zip(state["du"], ms)]
            c = self._context(feats, state, layout, rms_g, cos_prev, rel, k, K)
            fm = self.film(c)                                                             # [n, 4H]
            fs, sizes = [], []
            for i, ((slot, l, fac, shape), p, gi, ski) in enumerate(zip(layout, ts, g, sk)):
                ema = []
                for j, b in enumerate(FEAT_EMA):
                    e = torch.lerp(state["e"][j][i], ski, 1 - b); ema.append(e); new_state["e"][j].append(e)
                s2 = torch.lerp(state["s2"][i], ski * ski, 1 - 0.99); new_state["s2"].append(s2)
                p0 = space.A0[l] if fac == "A" else torch.zeros_like(p)
                a = act[l][0] if fac == "A" else act[l][1]                               # input / output activation statistic
                a = a.expand(shape[0], -1) if fac == "A" else a[:, None].expand(-1, shape[1])
                du_prev = sg(state["du"][i])
                cols = [self._norm(gi), self._norm(ski), self._norm(ema[0]), self._norm(ema[1]), self._norm(ema[2]),
                        ski / (s2.sqrt() + 1e-8), torch.sign(ski) * torch.sign(du_prev),
                        self._norm(sg(p)), self._norm(p0) if fac == "A" else p0, self._norm(du_prev), self._norm(a),
                        torch.full_like(p, 0.0 if fac == "A" else 1.0)]
                fs.append(torch.stack([x.reshape(-1) for x in cols], -1)); sizes.append(p.numel())
            f = torch.cat(fs)                                                             # [all coordinates, 12]
            if not self.cfg["grad_feats"]:
                f = torch.cat([torch.zeros_like(f[:, GRAD_FEATS]), f[:, 7:]], -1)
            idx = torch.repeat_interleave(torch.arange(len(sizes), device=f.device), torch.tensor(sizes, device=f.device))
            g1, b1, g2, b2 = fm[idx].split(H, dim=-1)                                     # per-coordinate FiLM (gathered by tensor)
            h = F.gelu((1 + g1) * self.coord1(f) + b1)
            h = F.gelu((1 + g2) * self.coord2(h) + b2)
            o = self.coord_out(h)                                                         # one batched call per step
            o1 = [x.reshape(sh[3]) for x, sh in zip(o[:, 0].split(sizes), layout)]
            o2 = [x.reshape(sh[3]) for x, sh in zip(o[:, 1].split(sizes), layout)]
        else:
            for i in range(len(ts)):
                for j in range(len(FEAT_EMA)):
                    new_state["e"][j].append(state["e"][j][i])
                new_state["s2"].append(state["s2"][i])
        out, comps = [], []
        for i, ((slot, l, fac, shape), p, m, denom, bc1) in enumerate(zip(layout, ts, ms, ds, bcs)):
            alpha_scale = torch.exp(self.log_alpha[slot])
            if self.cfg["base"] is not None:
                scale = alpha_scale if self.cfg["base"] == "learned" else torch.ones((), device=p.device, dtype=p.dtype)
                if self.cfg["modulate"]:
                    scale = scale * (1 + torch.tanh(o1[i]))
                q = torch.addcdiv(p, m * scale, denom, value=-(self.lr0 / bc1))
            else:
                q = p
            q_base = q
            if self.cfg["residual"]:
                amp = (alpha_scale if self.cfg["base"] != "fixed" else 1.0) * self.sigma0 * torch.exp(self.log_sigma[slot])
                q = q + self.lr0 * amp * torch.tanh(o2[i])
            if self.log_components:                                             # diagnostics only; no effect on q
                comps.append({"conventional": float((q_base - p).detach().norm()), "learned": float((q - q_base).detach().norm()),
                              "cos": float(F.cosine_similarity((q_base - p).detach().reshape(1, -1), (q - q_base).detach().reshape(1, -1), eps=1e-30)[0])})
            new_state["du"].append(sg(q - p))
            out.append(q)
        if self.log_components:
            self.last_components = comps
        return out, new_state
