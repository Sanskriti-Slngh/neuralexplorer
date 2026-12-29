"""Experimenter-side diagnostics added after the independent review of Task 5B (commit 0dd8120).

  per_sample_metrics  metrics for every sample IN THE ORIGINAL ORDER of `samples`, although batches
                      are formed in length order (the review's exact_on() bug). Uses the shared
                      srsi_data.metrics definitions, extended with the execution (fg/bg) metrics.
  loop_trace          an instrumented copy of LoopedReasoner's recurrence h_t = B2(B1(h_{t-1} + x))
                      that records, per loop, input / hidden-state norms, hidden-state change, and the
                      size of each residual update inside the blocks. It reproduces the model's own
                      hidden states exactly (tested), and changes nothing in the model.

Targets are used only for scoring, never in a forward pass.
"""
from __future__ import annotations

import numpy as np
import torch
import torch.nn.functional as F

from srsi_data.metrics import query_metrics
from srsi_model.data import collate, token_budget_batches
from srsi_model.model import ROLE_CANVAS, ROLE_DEMO_IN, ROLE_DEMO_OUT, ROLE_QUERY_IN, ROLE_SIZE, decode


@torch.no_grad()
def per_sample_metrics(model, samples, device, depths, max_tokens, canvas_side=10):
    """{depth: [metrics dict per sample]}, index i <-> samples[i]. samples carry targets at [4]."""
    was = model.training; model.eval()
    out = {t: [None] * len(samples) for t in depths}
    for b in token_budget_batches(samples, canvas_side, max_tokens):
        batch = collate([(*samples[i][:4], None) for i in b], canvas_side, device, dim_aware=model.cfg.dim_aware)   # no target in the batch
        outs = model(batch, max(depths), read_at=list(depths))
        for t in depths:
            grids, _, _ = decode(*outs[t], canvas_side)
            canv = outs[t][0].argmax(-1).cpu().numpy().astype(np.int8)
            for j, i in enumerate(b):
                out[t][i] = query_metrics(grids[j], samples[i][4], canv[j], extended=True)
    model.train(was)
    return out


def mean_metric(rows, key):
    v = [r[key] for r in rows if r[key] is not None]
    return float(np.mean(v)) if v else None


# ---------------------------------------------------------------- recurrent-state audit
ROLE_GROUPS = {"demo": (ROLE_DEMO_IN, ROLE_DEMO_OUT), "query": (ROLE_QUERY_IN,), "canvas": (ROLE_CANVAS,), "size": (ROLE_SIZE,)}


def _block_parts(blk, z, attn_mask):
    """Block.forward split into its two residual updates (identical arithmetic)."""
    B, L, D = z.shape
    q, k, v = blk.qkv(blk.ln1(z)).view(B, L, 3, blk.h, D // blk.h).permute(2, 0, 3, 1, 4)
    a = F.scaled_dot_product_attention(q, k, v, attn_mask=attn_mask)
    ua = blk.drop(blk.proj(a.transpose(1, 2).reshape(B, L, D)))
    z = z + ua
    uf = blk.drop(blk.ff2(F.gelu(blk.ff1(blk.ln2(z)))))
    return z + uf, ua, uf


@torch.no_grad()
def loop_trace(model, batch, n_loops=None):
    """Per-loop statistics (means over valid tokens, overall and per role group) and the hidden states.

    Returned per loop t (h_0 = 0, u_t = h_{t-1} + x, h_t = B2(B1(u_t))):
      x_norm, h_prev_norm, u_norm, h_norm         mean L2 norm per token
      dh_norm, dh_rel                             ||h_t - h_{t-1}||, and / ||h_{t-1}|| (t >= 2)
      x_over_hprev                                ||x|| / ||h_{t-1}||: weight of the re-injected input (t >= 2)
      input_over_state                            ||g_t x|| / ||h_{t-1}|| (= x_over_hprev unless gated)
      u_rms                                       RMS of the block input u_t (~ RMSNorm weight for B, C)
      gate_mean / std / min / max / saturated     variant C only; saturated = share of g < 0.1 or > 1.9
      cos_h_x, cos_h_hprev                        cosine of h_t with x and with h_{t-1}
      h_over_tx                                   ||h_t|| / (t ||x||): 1 if h_t were pure accumulation t * x
      block{k}_attn, block{k}_ffn                 mean norm of each residual update inside the blocks
      readout_change                              ||ln_f(h_t) - ln_f(h_{t-1})|| / ||ln_f(h_{t-1})|| (t >= 2)
    """
    was = model.training; model.eval()
    n_loops = n_loops or model.cfg.max_loops
    x = model.embed(batch)
    valid = batch["valid"]; attn_mask = valid[:, None, None, :]
    groups = {"all": valid}
    for g, roles in ROLE_GROUPS.items():
        m = torch.zeros_like(valid)
        for r in roles:
            m |= batch["role"] == r
        groups[g] = m & valid

    def nm(v, m):
        return float(v.norm(dim=-1)[m].mean()) if m.any() else None

    def cos(a, b, m):
        return float(F.cosine_similarity(a, b, dim=-1)[m].mean()) if m.any() else None

    h = torch.zeros_like(x); z_prev = None
    rows, states = [], []
    for t in range(1, n_loops + 1):
        u, gate = model.block_input(h, x)                  # the model's own recurrence (A / B / C)
        gx = x if gate is None else gate * x               # input actually re-injected this loop
        z = u; parts = {}
        for k, blk in enumerate(model.blocks):
            z, ua, uf = _block_parts(blk, z, attn_mask)
            parts[f"block{k}_attn"], parts[f"block{k}_ffn"] = ua, uf
        hn = z
        r = {"loop": t}
        for g, m in groups.items():
            s = {"x_norm": nm(x, m), "h_prev_norm": nm(h, m), "u_norm": nm(u, m), "h_norm": nm(hn, m),
                 "dh_norm": nm(hn - h, m), "cos_h_x": cos(hn, x, m)}
            s["u_rms"] = float((u.pow(2).mean(-1).sqrt())[m].mean()) if m.any() else None
            if t >= 2:
                hp = h.norm(dim=-1).clamp_min(1e-8)
                s["dh_rel"] = float(((hn - h).norm(dim=-1) / hp)[m].mean()) if m.any() else None
                s["x_over_hprev"] = float((x.norm(dim=-1) / hp)[m].mean()) if m.any() else None
                s["input_over_state"] = float((gx.norm(dim=-1) / hp)[m].mean()) if m.any() else None
                s["cos_h_hprev"] = cos(hn, h, m)
            if gate is not None and m.any():
                gv = gate[..., 0][m]
                s["gate_mean"] = float(gv.mean()); s["gate_std"] = float(gv.std()) if gv.numel() > 1 else 0.0
                s["gate_min"] = float(gv.min()); s["gate_max"] = float(gv.max())
                s["gate_saturated"] = float(((gv < 0.1) | (gv > 1.9)).float().mean())
            s["h_over_tx"] = float((hn.norm(dim=-1) / (t * x.norm(dim=-1).clamp_min(1e-8)))[m].mean()) if m.any() else None
            for name, v in parts.items():
                s[name] = nm(v, m)
            r[g] = s
        zf = model.ln_f(hn)
        if z_prev is not None:
            r["readout_change"] = float(((zf - z_prev).norm(dim=-1) / z_prev.norm(dim=-1).clamp_min(1e-8))[valid].mean())
        z_prev = zf
        rows.append(r); states.append(hn)
        h = hn
    model.train(was)
    return rows, states
