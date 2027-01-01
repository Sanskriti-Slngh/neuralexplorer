"""Read-only loop analysis of the preserved 5-pass v2 checkpoint (runs_lrsi/v2/v1/base_v2_c.pt, EMA weights). No training.
Fixed probe items = runs_lrsi/v2/v1/probe_items.json (64 familiar + 64 base_val). Per item and loop t = 1..16:
  predictions  : decoded grid, exact, valid, cells changed vs loop t-1, flips right<->wrong
  hidden states: z_H / z_L on grid tokens: cosine(t, t-1), relative change ||z_t - z_{t-1}|| / ||z_{t-1}||, cosine(t, 16)
  Q-head       : q_halt logit, halting step, AUROC of q_t for exact_t, P(exact | q > 0) vs P(exact | q <= 0)
  confidence   : mean max stablemax probability and entropy on target cells; margin (top1 - top2)
  consistency  : (subset) agreement of the 8 augmentations' inverted predictions with their modal grid, vote exact per loop
Writes runs_lrsi/v2/loop_analysis.json.
"""
import json
import sys
from collections import Counter
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from srsi_lrsi import v2 as V  # noqa: E402
from srsi_lrsi.act import _s  # noqa: E402
from srsi_lrsi.fast_state import apply_aug, augmentations, invert_aug  # noqa: E402
from srsi_lrsi.sources import ARCMINI_ROOT  # noqa: E402
from srsi_lrsi.trm_lite import PAD, decode_grid, encode_grid  # noqa: E402

DEV = "mps" if torch.backends.mps.is_available() else "cpu"
N_STEPS = 16


def auroc(scores, labels):
    s, y = np.asarray(scores, float), np.asarray(labels, bool)
    if y.all() or (~y).all():
        return None
    order = np.argsort(s); ranks = np.empty(len(s)); ranks[order] = np.arange(1, len(s) + 1)
    return float((ranks[y].sum() - y.sum() * (y.sum() + 1) / 2) / (y.sum() * (~y).sum()))


@torch.no_grad()
def trace(model, enc, t, j, augs):
    """16 loops for item (task t, target j) under augs; returns per-aug per-loop records."""
    ctx = [t.pairs[k] for k in range(len(t.pairs)) if k != j]
    x, y = t.pairs[j]
    s, E = t.bucket, model.c.emb_len
    cs = model.rope_at(V.seq_positions(s, E).to(DEV))
    vs = [enc(model, V._enc_ctx(ctx, a, s).to(DEV), torch.ones(1, len(ctx), dtype=torch.bool, device=DEV), s) for a in augs]
    P = V.prefix_from(model, torch.cat(vs))
    X = torch.tensor(np.stack([encode_grid(apply_aug(x, a), s) for a in augs]), device=DEV)
    Y = torch.tensor(np.stack([encode_grid(apply_aug(y, a), s) for a in augs]), device=DEV)
    mask = (Y != PAD)
    inj = model.embed_inputs(X, P)
    carry = model.init_carry(len(augs), DEV, inj.shape[1])
    out = {"exact": [], "valid": [], "grid": [], "tok": [], "q": [], "conf": [], "ent": [], "margin": [], "loss": [], "zH": [], "zL": []}
    for _ in range(N_STEPS):
        carry, r = model.step(carry, inj, cs)
        lg = r.logits.float()
        sx = _s(lg.cpu().double()); p = (sx / sx.sum(-1, keepdim=True)).float()
        m = mask.cpu()
        top = p.topk(2, -1).values
        ent = -(p.clamp_min(1e-12).log() * p).sum(-1)
        lab = torch.where(m, Y.cpu(), torch.zeros_like(Y.cpu()))
        nll = -p.clamp_min(1e-12).log().gather(-1, lab.long().unsqueeze(-1)).squeeze(-1)
        cnt = m.sum(-1).clamp_min(1)
        out["conf"].append(((top[..., 0] * m).sum(-1) / cnt).tolist()); out["margin"].append((((top[..., 0] - top[..., 1]) * m).sum(-1) / cnt).tolist())
        out["ent"].append(((ent * m).sum(-1) / cnt).tolist()); out["loss"].append(((nll * m).sum(-1) / cnt).tolist())
        toks = lg.argmax(-1).cpu().numpy()
        out["tok"].append(toks)
        grids = []
        for tk, a in zip(toks, augs):
            g = decode_grid(tk, s); grids.append(None if g is None else invert_aug(g, a))
        out["grid"].append(grids)
        out["exact"].append([g is not None and g.shape == y.shape and bool((g == y).all()) for g in grids])
        out["valid"].append([g is not None for g in grids])
        out["q"].append(r.q_halt.float().cpu().tolist())
        out["zH"].append(carry[0][:, E:].float().cpu()); out["zL"].append(carry[1][:, E:].float().cpu())
    return out


def cos(a, b):
    return torch.nn.functional.cosine_similarity(a, b, dim=-1).mean(-1)          # mean over grid tokens, per aug


def analyse(model, enc, items, n_cons, aug_seed):
    R = {"per_loop": {}, "items": []}
    acc = {k: [[] for _ in range(N_STEPS)] for k in ("exact", "valid", "changed_cells", "grid_changed", "cosH_prev", "cosL_prev",
                                                       "relH_prev", "relL_prev", "cosH_last", "q", "conf", "ent", "margin", "loss",
                                                       "aug_agree", "vote_exact")}
    q_all, ex_all = [[] for _ in range(N_STEPS)], [[] for _ in range(N_STEPS)]
    cats = Counter()
    for i, (t, j) in enumerate(items):
        augs = augmentations(8, aug_seed + i) if i < n_cons else [V.IDENTITY]
        o = trace(model, enc, t, j, augs)
        y = t.pairs[j][1]
        e0 = [o["exact"][k][0] for k in range(N_STEPS)]                             # identity augmentation (first) for per-item traces
        first = next((k for k, v in enumerate(e0) if v), None)
        last_right = e0[-1]
        cats["always_wrong" if first is None else ("right_by_loop2" if first <= 1 and all(e0[1:]) else
              ("becomes_right_after_loop2" if first > 1 and last_right else ("right_then_lost" if not last_right else "fluctuates")))] += 1
        h = next((k for k in range(N_STEPS) if o["q"][k][0] > 0), N_STEPS - 1)
        R["items"].append({"uid": t.uid, "exact_per_loop": e0, "halt_loop": h + 1, "exact_at_halt": e0[h]})
        for k in range(N_STEPS):
            acc["exact"][k].append(o["exact"][k][0]); acc["valid"][k].append(o["valid"][k][0])
            acc["q"][k].append(o["q"][k][0]); acc["conf"][k].append(o["conf"][k][0]); acc["ent"][k].append(o["ent"][k][0])
            acc["margin"][k].append(o["margin"][k][0]); acc["loss"][k].append(o["loss"][k][0])
            q_all[k].append(o["q"][k][0]); ex_all[k].append(o["exact"][k][0])
            acc["cosH_last"][k].append(float(cos(o["zH"][k], o["zH"][-1])[0]))
            if k > 0:
                acc["changed_cells"][k].append(float((o["tok"][k][0] != o["tok"][k - 1][0]).mean()))
                g1, g0 = o["grid"][k][0], o["grid"][k - 1][0]
                acc["grid_changed"][k].append(not (g1 is not None and g0 is not None and g1.shape == g0.shape and (g1 == g0).all()))
                acc["cosH_prev"][k].append(float(cos(o["zH"][k], o["zH"][k - 1])[0])); acc["cosL_prev"][k].append(float(cos(o["zL"][k], o["zL"][k - 1])[0]))
                acc["relH_prev"][k].append(float(((o["zH"][k] - o["zH"][k - 1]).norm(dim=-1) / o["zH"][k - 1].norm(dim=-1).clamp_min(1e-9)).mean(-1)[0]))
                acc["relL_prev"][k].append(float(((o["zL"][k] - o["zL"][k - 1]).norm(dim=-1) / o["zL"][k - 1].norm(dim=-1).clamp_min(1e-9)).mean(-1)[0]))
            if len(augs) > 1:
                keys = [None if g is None else (g.shape, g.tobytes()) for g in o["grid"][k]]
                c = Counter(x for x in keys if x is not None)
                top = c.most_common(1)
                acc["aug_agree"][k].append(top[0][1] / len(augs) if top else 0.0)
                vote = [g for g in o["grid"][k] if g is not None and (g.shape, g.tobytes()) == top[0][0]] if top else []
                acc["vote_exact"][k].append(bool(vote) and vote[0].shape == y.shape and bool((vote[0] == y).all()))
    for key, rows in acc.items():
        R["per_loop"][key] = [None if not r else round(float(np.mean(r)), 4) for r in rows]
    R["q_auroc_per_loop"] = [None if (a := auroc(q_all[k], ex_all[k])) is None else round(a, 3) for k in range(N_STEPS)]
    qa, ea = np.array(q_all).ravel(), np.array(ex_all).ravel()
    R["p_exact_given_q_pos"] = None if (qa > 0).sum() == 0 else round(float(ea[qa > 0].mean()), 3)
    R["p_exact_given_q_nonpos"] = None if (qa <= 0).sum() == 0 else round(float(ea[qa <= 0].mean()), 3)
    R["frac_q_pos_per_loop"] = [round(float((np.array(q_all[k]) > 0).mean()), 3) for k in range(N_STEPS)]
    R["halt_loop_hist"] = dict(Counter(it["halt_loop"] for it in R["items"]))
    R["item_categories"] = dict(cats)
    R["n_items"], R["n_consistency_items"] = len(items), n_cons
    return R


def main():
    model, enc, ck = V.load_v2(ROOT / "runs_lrsi/v2/v1/base_v2_c.pt", DEV)
    pi = json.loads((ROOT / "runs_lrsi/v2/v1/probe_items.json").read_text())
    base = {t.uid: t for t in V.load_arcmini(ARCMINI_ROOT, "base")}
    val = {t.uid: t for t in V.load_arcmini(ARCMINI_ROOT, "base_val")}
    fam = [(base[u], j) for u, j in pi["familiar"]]; hv = [(val[u], j) for u, j in pi["heldout_familiar_rule"]]
    out = {"checkpoint": {"path": "runs_lrsi/v2/v1/base_v2_c.pt", "step": ck["step"]}, "device": DEV,
           "familiar": analyse(model, enc, fam, 32, 9100), "heldout_familiar_rule": analyse(model, enc, hv, 32, 9200)}
    (ROOT / "runs_lrsi" / "v2" / "loop_analysis.json").write_text(json.dumps(out, indent=1))
    for k in ("familiar", "heldout_familiar_rule"):
        r = out[k]; pl = r["per_loop"]
        print(k, json.dumps({"exact": pl["exact"][:4] + ["..."] + pl["exact"][-1:], "grid_changed": pl["grid_changed"][1:5],
                             "changed_cells": pl["changed_cells"][1:5], "cosH_prev": pl["cosH_prev"][1:5] + ["..."] + pl["cosH_prev"][-1:],
                             "relH_prev": pl["relH_prev"][1:5] + ["..."] + pl["relH_prev"][-1:], "conf": pl["conf"][:3] + ["..."] + pl["conf"][-1:],
                             "aug_agree": pl["aug_agree"][:3] + ["..."] + pl["aug_agree"][-1:], "vote_exact": pl["vote_exact"][:3] + ["..."] + pl["vote_exact"][-1:],
                             "q_auroc": r["q_auroc_per_loop"][:3] + ["..."] + r["q_auroc_per_loop"][-1:], "frac_q_pos": r["frac_q_pos_per_loop"][:3] + ["..."] + r["frac_q_pos_per_loop"][-1:],
                             "p_exact|q>0": r["p_exact_given_q_pos"], "p_exact|q<=0": r["p_exact_given_q_nonpos"], "categories": r["item_categories"]}))


if __name__ == "__main__":
    main()
