"""S0 smoke pretraining of TRM-lite on ARC-Mini v3 `base` (training partition: its targets may be used here).

TRM-style:
- one learned prefix per (task, augmentation); trunk, embeddings and heads trained jointly;
- deep-supervision loss plus the Q-halt BCE (target: the step's prediction is exactly right).

At the end phi0 is set to phi0 + the mean task prefix, so new tasks start from the average task state.
Hard cap: --seconds (charged to the S0 Mac ledger, cap 3,600 s overall). Output: runs_lrsi/s0/base_smoke.pt
"""
import argparse
import gzip
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from srsi_lrsi import budget  # noqa: E402
from srsi_lrsi.fast_state import _batch, apply_aug, augmentations, seed_of  # noqa: E402
from srsi_lrsi.sources import ARCMINI_ROOT, TaskSource  # noqa: E402
from srsi_lrsi.trm_lite import TRMConfig, TRMLite, decode_grid  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--tasks", type=int, default=2000)
ap.add_argument("--augs", type=int, default=8)
ap.add_argument("--batch", type=int, default=32)
ap.add_argument("--seconds", type=float, default=900)
ap.add_argument("--device", default="mps")
ap.add_argument("--out", default=str(Path(__file__).resolve().parents[1] / "runs_lrsi" / "s0" / "base_smoke.pt"))
a = ap.parse_args()
budget.check(a.seconds)
t_start = time.time()

src = TaskSource.arcmini("base")
tg = {}
with gzip.open(ARCMINI_ROOT / "privileged" / "base.jsonl.gz", "rt") as f:            # training partition: targets allowed
    for line in f:
        r = json.loads(line); tg[r["uid"]] = np.asarray(r["target"], dtype=np.int8)
uids = sorted(src.uids())
uids = [uids[i] for i in np.random.default_rng(20261231).permutation(len(uids))[: a.tasks]]
examples = []                                                                       # (id, x, y)
for ti, u in enumerate(uids):
    t = src.load_full(u)
    pairs = list(t.demos) + [(t.test_inputs[0], tg[u])]
    for ai, aug in enumerate(augmentations(a.augs, seed_of("pre", u))):
        for x, y in pairs:
            examples.append((ti * a.augs + ai, apply_aug(x, aug), apply_aug(y, aug)))
dev = a.device
cfg = TRMConfig()
model = TRMLite(cfg).to(dev)
n_ids = len(uids) * a.augs
emb = torch.nn.Embedding(n_ids, cfg.emb_len * cfg.d).to(dev)
torch.nn.init.zeros_(emb.weight)
opt = torch.optim.AdamW([p for n, p in model.named_parameters() if not n.startswith("phi0")], lr=1e-3, weight_decay=0.1, betas=(0.9, 0.95))
opt_e = torch.optim.Adam(list(emb.parameters()) + list(model.phi0.parameters()), lr=1e-2)
rng = np.random.default_rng(0)
log, step = [], 0
print(f"{len(uids)} tasks x {a.augs} augs = {len(examples)} examples; {sum(p.numel() for p in model.parameters())} parameters")
while time.time() - t_start < a.seconds - 30:
    idx = rng.integers(len(examples), size=a.batch)
    ids = torch.tensor([examples[i][0] for i in idx], device=dev)
    x, y = _batch(model, [(examples[i][1], examples[i][2]) for i in idx], dev)
    prefix = model.phi0.value[None] + emb(ids).view(-1, cfg.emb_len, cfg.d)
    recs = model.run(x, prefix)
    ce = torch.stack([F.cross_entropy(r.logits.reshape(-1, r.logits.shape[-1]), y.reshape(-1)) for r in recs]).mean()
    correct = [(r.logits.argmax(-1) == y).all(-1).float() for r in recs]
    q = torch.stack([F.binary_cross_entropy_with_logits(r.q_halt, c) for r, c in zip(recs, correct)]).mean()
    loss = ce + 0.5 * q
    opt.zero_grad(); opt_e.zero_grad(); loss.backward()
    torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
    opt.step(); opt_e.step(); step += 1
    if step % 100 == 0:
        cell = float((recs[-1].logits.argmax(-1) == y).float().mean())
        log.append({"step": step, "ce": float(ce), "q": float(q), "cell_acc": cell, "exact": float(correct[-1].mean()), "t": round(time.time() - t_start, 1)})
        print(log[-1], flush=True)
with torch.no_grad():
    model.phi0.base.weight.add_(emb.weight.mean(0).view(cfg.emb_len, cfg.d))
model = model.cpu()
torch.save({"config": cfg.__dict__, "state": model.state_dict(), "log": log, "tasks": uids, "steps": step}, a.out)
used = time.time() - t_start
budget.charge("pretrain_smoke", used, steps=step, tasks=len(uids))
print(f"saved {a.out}: {step} steps in {used:.0f} s")
