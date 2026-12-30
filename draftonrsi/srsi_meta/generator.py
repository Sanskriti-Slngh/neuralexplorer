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
LOG_MULT_MAX = math.log(10.0)                      # stabilised: step-size / residual multipliers in [0.1, 10]
SAT_DERIV = 0.01                                   # an output is "saturated" when its bound's derivative is below this
def _sqrt0(x):
    """sqrt with a zero (not NaN) derivative at exactly x = 0; the forward value is bit-identical to torch.sqrt for every x >= 0.
    Needed for exact second-order meta-gradients: at initialisation several features are identically zero, and
    d sqrt / dx = inf there made the double-backward NaN (Task 6C-T finding)."""
    pos = x > 0
    return torch.where(pos, torch.sqrt(torch.where(pos, x, torch.ones_like(x))), torch.zeros_like(x))
FEAT_EMA = (0.5, 0.9, 0.99)
MOD_TYPES = {"qkv": (0, 0), "proj": (0, 1), "ff1": (1, 0), "ff2": (1, 1)}


class UpdateGenerator(nn.Module):
    dense = False

    def __init__(self, space, lr0, variant="G1", sigma0=1.0, n_slots=None, rule_dim=128, log_components=False, stabilized=False):
        """stabilized=False reproduces the Task 6B / 6C generator exactly. stabilized=True (Task 6C-R): symlog
        of raw context statistics and LayerNorm on learned context representations; FiLM gain 1 + 0.5 tanh,
        bias tanh; softsign instead of tanh for the update modulation and residual bounds; step-size and
        residual multipliers exp(L tanh(raw / L)) with L = ln 10. Every change is the identity at initialisation."""
        super().__init__()
        self.stabilized, self.monitor_on, self.last_monitor = bool(stabilized), False, None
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
        if self.stabilized:                                                  # deterministic init: no RNG consumed
            self.ln_enc, self.ln_c1, self.ln_c2 = nn.LayerNorm(C), nn.LayerNorm(C), nn.LayerNorm(C)
        # static slot descriptors (6 dims): log in, log out, network, block, module-type bits
        desc = []
        for l, (name, (o, i)) in enumerate(zip(space.names, space.shapes)):
            parts = name.split(".")
            mt = MOD_TYPES.get(parts[-1], (0, 0))                               # neutral for non-grid models (Task 6C)
            # block index = the integer after a "blocks" segment (Task 7B fix: the flood model's names are blocks.i.*;
            # identical to the former parts[2] for the grid inducer's backbone/encoder.blocks.i.* and 0 for the linear model)
            bi = [k + 1 for k, s in enumerate(parts[:-1]) if s == "blocks"]
            blk = int(parts[bi[0]]) if bi and parts[bi[0]].isdigit() else 0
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
        summ = torch.cat([rv.mean(0), rv.std(0, unbiased=False)])
        if self.stabilized:
            summ = self.symlog(summ)
        enc = self.enc_summary(summ)                                                      # 64
        if self.stabilized:
            enc = self.ln_enc(enc)
        stats = feats["task_stats"]                                                       # 8
        step = torch.zeros(9, device=enc.device, dtype=enc.dtype); step[0] = k / K; step[min(k, 8)] = 1.0
        stats = stats.to(enc.dtype)
        raw_stats = stats
        if self.stabilized:
            stats = self.symlog(stats)
        prevs = []
        rows = []
        for i, (slot, l, fac, _) in enumerate(layout):
            prev = torch.stack([rel[l], _sqrt0(state["du"][i].pow(2).mean()),
                                cos_prev[i] if self.cfg["grad_feats"] else torch.zeros((), device=enc.device, dtype=enc.dtype),
                                ts_grads_rms[i] if self.cfg["grad_feats"] else torch.zeros((), device=enc.device, dtype=enc.dtype)]).to(enc.dtype)
            prevs.append(prev)
            if self.stabilized:
                prev = self.symlog(prev)
            rows.append(torch.cat([enc, stats, self.slot_emb.weight[slot], self.slot_desc[slot], step, prev]))
        h = self.ctx1(torch.stack(rows))
        if self.stabilized:
            h = self.ln_c1(h)
        c = self.ctx2(F.gelu(h))
        if self.stabilized:
            c = self.ln_c2(c)
        if self.monitor_on:
            P = torch.stack(prevs).detach()
            self._mon.update({"ctx_raw_residual_summary_absmax": float(torch.cat([rv.mean(0), rv.std(0, unbiased=False)]).detach().abs().max()),
                              "ctx_raw_task_stats_absmax": float(raw_stats.detach().abs().max()), "ctx_raw_task_stats": raw_stats.detach().tolist(),
                              "ctx_raw_prev_absmax": float(P.abs().max()),
                              "ctx_enc_norm": float(enc.detach().norm()), "ctx_h1_rms": float(h.detach().pow(2).mean().sqrt()),
                              "ctx_out_rms": float(c.detach().pow(2).mean().sqrt()), "ctx_out_absmax": float(c.detach().abs().max())})
        return c                                                                          # [n_tensors, 64]

    # ------------------------------------------------------------ bounded maps (original vs stabilised)
    @staticmethod
    def symlog(x):
        return torch.sign(x) * torch.log1p(x.abs())

    def _mult(self, raw):
        return torch.exp(LOG_MULT_MAX * torch.tanh(raw / LOG_MULT_MAX)) if self.stabilized else torch.exp(raw)

    def _bound(self, o):
        return F.softsign(o) if self.stabilized else torch.tanh(o)

    def _bound_deriv(self, o):
        return 1.0 / (1.0 + o.abs()) ** 2 if self.stabilized else 1.0 - torch.tanh(o) ** 2

    def _film(self, g, b):
        return ((1 + 0.5 * torch.tanh(g)), torch.tanh(b)) if self.stabilized else ((1 + g), b)

    def multipliers(self):
        """Step-size (alpha) and residual (sigma) multipliers, their product (the residual amplitude actually applied,
        up to 100 when both are bounded) and - stabilised only - whether their tanh bound is saturated."""
        a, sg = self._mult(self.log_alpha).detach(), self._mult(self.log_sigma).detach()
        out = {"alpha": a.tolist(), "sigma": sg.tolist(), "alpha_x_sigma": (a * sg).tolist(), "alpha_x_sigma_max": float((a * sg).max())}
        if self.stabilized:
            d = lambda raw: 1.0 - torch.tanh(raw.detach() / LOG_MULT_MAX) ** 2
            out["alpha_bound_saturated_share"] = float((d(self.log_alpha) < SAT_DERIV).detach().cpu().double().mean())
            out["sigma_bound_saturated_share"] = float((d(self.log_sigma) < SAT_DERIV).detach().cpu().double().mean())
        return out

    @staticmethod
    def _norm(x):
        return x / (_sqrt0(x.pow(2).mean()) + 1e-12)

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
        if self.monitor_on:
            self._mon = {"step": k}
        if use_net:
            sk = feats["sketch"]; act = feats["act"]
            rel = [sg(r) for r in space.rel_norms(st)]
            rms_g = [torch.log(_sqrt0(gi.pow(2).mean()) + 1e-12) for gi in g]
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
                        ski / (_sqrt0(s2) + 1e-8), torch.sign(ski) * torch.sign(du_prev),
                        self._norm(sg(p)), self._norm(p0) if fac == "A" else p0, self._norm(du_prev), self._norm(a),
                        torch.full_like(p, 0.0 if fac == "A" else 1.0)]
                fs.append(torch.stack([x.reshape(-1) for x in cols], -1)); sizes.append(p.numel())
            f = torch.cat(fs)                                                             # [all coordinates, 12]
            if not self.cfg["grad_feats"]:
                f = torch.cat([torch.zeros_like(f[:, GRAD_FEATS]), f[:, 7:]], -1)
            idx = torch.repeat_interleave(torch.arange(len(sizes), device=f.device), torch.tensor(sizes, device=f.device))
            g1, b1, g2, b2 = fm[idx].split(H, dim=-1)                                     # per-coordinate FiLM (gathered by tensor)
            G1_, B1_ = self._film(g1, b1); G2_, B2_ = self._film(g2, b2)
            h1 = F.gelu(G1_ * self.coord1(f) + B1_)
            h2 = F.gelu(G2_ * self.coord2(h1) + B2_)
            o = self.coord_out(h2)                                                        # one batched call per step
            if self.monitor_on:
                d = self._bound_deriv(o.detach())
                G = torch.cat([G1_, G2_], -1).detach(); Bb = torch.cat([B1_, B2_], -1).detach()
                rawg = torch.cat([g1, g2], -1).detach(); rawb = torch.cat([b1, b2], -1).detach()
                self._mon.update({"film_raw_gain_absmax": float(rawg.abs().max()), "film_raw_bias_absmax": float(rawb.abs().max()),
                                  # saturation of the FiLM bounding tanh (stabilised); the original FiLM is unbounded (share 0)
                                  "film_gain_bound_saturated_share": float(((1 - torch.tanh(rawg) ** 2) < SAT_DERIV).detach().cpu().double().mean()) if self.stabilized else 0.0,
                                  "film_bias_bound_saturated_share": float(((1 - torch.tanh(rawb) ** 2) < SAT_DERIV).detach().cpu().double().mean()) if self.stabilized else 0.0})
                self._mon.update({"film_gain_min": float(G.min()), "film_gain_max": float(G.max()), "film_gain_absdev_mean": float((G - 1).abs().mean()),
                                  "film_bias_absmax": float(Bb.abs().max()), "film_bias_absmean": float(Bb.abs().mean()),
                                  "coord_h1_rms": float(h1.detach().pow(2).mean().sqrt()), "coord_h2_rms": float(h2.detach().pow(2).mean().sqrt()),
                                  "coord_h2_absmax": float(h2.detach().abs().max()),
                                  **{f"{n}_abs_{q}": float(o.detach()[:, j].abs().quantile(qq)) for j, n in ((0, "o1"), (1, "o2")) for q, qq in (("median", 0.5), ("p99", 0.99))},
                                  **{f"{n}_abs_max": float(o.detach()[:, j].abs().max()) for j, n in ((0, "o1"), (1, "o2"))},
                                  **{f"{n}_deriv_mean": float(d[:, j].mean()) for j, n in ((0, "o1"), (1, "o2"))},
                                  **{f"{n}_saturated_share": float((d[:, j] < SAT_DERIV).detach().cpu().double().mean()) for j, n in ((0, "o1"), (1, "o2"))},
                                  "features_absmax": float(f.detach().abs().max()), "features_rms": float(f.detach().pow(2).mean().sqrt())})
            o1 = [x.reshape(sh[3]) for x, sh in zip(o[:, 0].split(sizes), layout)]
            o2 = [x.reshape(sh[3]) for x, sh in zip(o[:, 1].split(sizes), layout)]
        else:
            for i in range(len(ts)):
                for j in range(len(FEAT_EMA)):
                    new_state["e"][j].append(state["e"][j][i])
                new_state["s2"].append(state["s2"][i])
        out, comps = [], []
        log_comp = self.log_components or self.monitor_on
        for i, ((slot, l, fac, shape), p, m, denom, bc1) in enumerate(zip(layout, ts, ms, ds, bcs)):
            alpha_scale = self._mult(self.log_alpha[slot])
            if self.cfg["base"] is not None:
                scale = alpha_scale if self.cfg["base"] == "learned" else torch.ones((), device=p.device, dtype=p.dtype)
                if self.cfg["modulate"]:
                    scale = scale * (1 + self._bound(o1[i]))
                q = torch.addcdiv(p, m * scale, denom, value=-(self.lr0 / bc1))
            else:
                q = p
            q_base = q
            if self.cfg["residual"]:
                amp = (alpha_scale if self.cfg["base"] != "fixed" else 1.0) * self.sigma0 * self._mult(self.log_sigma[slot])
                q = q + self.lr0 * amp * self._bound(o2[i])
            if log_comp:                                                        # diagnostics only; no effect on q
                comps.append({"conventional": float((q_base - p).detach().norm()), "learned": float((q - q_base).detach().norm()),
                              "cos": float(F.cosine_similarity((q_base - p).detach().reshape(1, -1), (q - q_base).detach().reshape(1, -1), eps=1e-30)[0])})
                if getattr(self, "log_component_tensors", False):               # Task 6C-T task-dependence diagnostics
                    comps[-1]["learned_vec"] = (q - q_base).detach().reshape(-1).cpu()
                    comps[-1]["conventional_vec"] = (q_base - p).detach().reshape(-1).cpu()
            new_state["du"].append(sg(q - p))
            out.append(q)
        if self.log_components:
            self.last_components = comps
        if self.monitor_on:
            self._mon.update({"alpha_mult": self._mult(self.log_alpha).detach().tolist(), "sigma_mult": self._mult(self.log_sigma).detach().tolist(),
                              "multipliers": self.multipliers(), "components": comps})
            self.last_monitor = (self.last_monitor or []) + [self._mon]
        return out, new_state
