"""S0: Mac (MPS) step times at S1 sizes for the S1 compute request. One TRM training step = one deep-supervision step (forward
plus backward of the last H-cycle), as in TRM. 31x31 grids (ARC-AGI-1), n = L_cycles = 6, T = H_cycles = 3. Charged to the
S0 ledger."""
import json
import sys
import time
from pathlib import Path

import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from srsi_lrsi import budget  # noqa: E402
from srsi_lrsi.trm_lite import VOCAB, TRMConfig, TRMLite  # noqa: E402

budget.check(300)
t0 = time.time()
out = []
for d, heads, batch in ((256, 4, 16), (512, 8, 8)):
    c = TRMConfig(side=31, d=d, heads=heads, H_cycles=3, L_cycles=6, n_sup=1)
    m = TRMLite(c).to("mps")
    opt = torch.optim.AdamW(m.parameters(), lr=1e-4)
    x = torch.randint(0, VOCAB, (batch, c.seq), device="mps"); y = torch.randint(0, VOCAB, (batch, c.seq), device="mps")
    pre = m.phi0.value[None].expand(batch, -1, -1)
    ts = []
    for i in range(22):
        torch.mps.synchronize(); s = time.time()
        r = m.run(x, pre)[-1]
        loss = F.cross_entropy(r.logits.reshape(-1, VOCAB), y.reshape(-1))
        opt.zero_grad(); loss.backward(); opt.step()
        torch.mps.synchronize(); ts.append(time.time() - s)
    ts = ts[2:]
    rec = {"d": d, "params": sum(p.numel() for p in m.parameters()), "batch": batch, "tokens_per_step": batch * (c.seq + c.emb_len),
           "s_per_step_mean": sum(ts) / len(ts), "s_per_step_min": min(ts), "mps_driver_gb": torch.mps.driver_allocated_memory() / 1e9}
    out.append(rec); print(json.dumps(rec), flush=True)
    del m, opt; torch.mps.empty_cache()
R = Path(__file__).resolve().parents[1] / "runs_lrsi" / "s0" / "profile_s1.json"
R.write_text(json.dumps(out, indent=1))
budget.charge("profile_s1", time.time() - t0)
print("spent", budget.spent())
