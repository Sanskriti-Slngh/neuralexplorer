"""S1 cost inputs the GPU profile did not cover, measured on the Mac with the ACTUAL implementation and the REAL stores
(training partitions only):
- PretrainData build time and memory at the full 100 / 8 augmentations;
- sampler cost per refill;
- full-size checkpoint bytes and write time (d = 256, real prefix-table size);
- per-step overhead of the training loop beyond the bare model step (refill, table gather and sign-SGD, EMA, loss), on CPU at
  d = 256, batch 8, relative to the bare model step.
Writes runs_lrsi/s1/overheads.json; charges the S0 Mac ledger."""
import json
import resource
import sys
import time
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from srsi_lrsi import budget  # noqa: E402
from srsi_lrsi.pretrain import PretrainData, Trainer  # noqa: E402
from srsi_lrsi.trm_lite import TRMConfig  # noqa: E402

budget.check(400)
torch.set_num_threads(4)
t0 = time.time(); out = {}
r0 = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
s = time.time(); data = PretrainData(aug_arcagi1=100, aug_arcmini=8)
out["data_build_s"] = round(time.time() - s, 1)
out["data_rss_gb"] = round((resource.getrusage(resource.RUSAGE_SELF).ru_maxrss - r0) / 1e9, 2)     # macOS: bytes
out["n_examples"], out["n_pids"] = data.manifest["n_examples"], data.n_pids
cfg = TRMConfig(side=31, d=256, heads=4, H_cycles=3, L_cycles=6, n_sup=1)
tr = Trainer(cfg, data, Path(__file__).resolve().parents[1] / "runs_lrsi" / "s1" / "measure_tmp", batch=8, n_max=16)
s = time.time()
for _ in range(50):
    tr.sampler(4)
out["sampler_ms_per_4_examples"] = round((time.time() - s) / 50 * 1e3, 2)
tr.train_step()                                                                   # warm-up
s = time.time(); n = 5
for _ in range(n):
    tr.train_step()
full = (time.time() - s) / n
x = tr.slots.x; pre = tr.model.phi0.value[None].expand(8, -1, -1)
s = time.time()
for _ in range(n):
    inj = tr.model.embed_inputs(x, pre)
    (_, _), rec = tr.model.step((tr.slots.zH, tr.slots.zL), inj)
    rec.logits.float().sum().backward()
bare = (time.time() - s) / n
out["cpu_step_full_s"], out["cpu_step_bare_model_s"] = round(full, 3), round(bare, 3)
out["loop_overhead_fraction_cpu"] = round(full / bare - 1, 3)
s = time.time(); tr.save("measure.pt")
out["checkpoint_write_s"] = round(time.time() - s, 2)
out["checkpoint_mb"] = round((tr.out / "measure.pt").stat().st_size / 1e6, 1)
import shutil; shutil.rmtree(tr.out, ignore_errors=True)
out["wall_s"] = round(time.time() - t0, 1)
(Path(__file__).resolve().parents[1] / "runs_lrsi" / "s1" / "overheads.json").write_text(json.dumps(out, indent=1))
budget.charge("s1_measure_overheads", time.time() - t0)
print(json.dumps(out, indent=1))
