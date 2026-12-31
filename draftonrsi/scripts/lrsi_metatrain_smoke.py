"""S0 smoke meta-training of the improvement head (objective J on ARC-Mini `metatrain`, a training partition) for every mode.
It only proves the meta-gradient path works and yields non-zero proposals; no claim. Output: runs_lrsi/s0/head_smoke.pt"""
import argparse
import sys
import time
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from srsi_lrsi import budget  # noqa: E402
from srsi_lrsi.head import ImprovementHead  # noqa: E402
from srsi_lrsi.metatrain import MetaTargets, meta_train_smoke  # noqa: E402
from srsi_lrsi.sources import TaskSource  # noqa: E402
from srsi_lrsi.trm_lite import TRMConfig, TRMLite  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--seconds", type=float, default=300)
ap.add_argument("--device", default="mps")
a = ap.parse_args()
budget.check(a.seconds)
t0 = time.time()
R = Path(__file__).resolve().parents[1] / "runs_lrsi" / "s0"
ck = torch.load(R / "base_smoke.pt", weights_only=False)
model = TRMLite(TRMConfig(**ck["config"])); model.load_state_dict(ck["state"]); model = model.to(a.device)
src = TaskSource.arcmini("metatrain"); tg = MetaTargets("arcmini_v3/metatrain")
uids = sorted(src.uids())[:200]
out = {}
for mode, steps in (("traj", 20), ("notraj", 5), ("final", 5), ("const", 5)):
    head = ImprovementHead(model, mode=mode).to(a.device); head.set_weight_norms(model)
    log = meta_train_smoke(model, head, src, tg, uids, steps, k=2, K=16, batch=8, device=a.device,
                           deadline=t0 + a.seconds - 20, log=lambda s, m=mode: print(m, s, flush=True))
    out[mode] = {"state": {k: v.cpu() for k, v in head.state_dict().items()}, "log": log}
torch.save(out, R / "head_smoke.pt")
used = time.time() - t0
budget.charge("metatrain_smoke", used, steps={m: len(v["log"]) for m, v in out.items()})
print(f"saved head_smoke.pt in {used:.0f} s")
