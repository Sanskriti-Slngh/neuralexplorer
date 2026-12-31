"""S1a: RTX 4090 profiling of TRM-lite at S1 sizes (reports/LOOPED_RSI_S1_PLAN.md §2). Random tokens, no ARC data, no training run.

For d in {256, 512} and precision in {fp32 (TF32 matmul), bf16 autocast}, it measures:
- pretraining step: all parameters, one deep-supervision step (TRM style), batch {16, 32, 64};
- adaptation step: prefix only, deep supervision over n_sup = 4 steps (as fast_state.adapt), batch 32;
- inference: n_sup = 4 steps, batch 8 (one augmentation vote);
- peak memory for each;
- numerics: bf16 vs fp32 loss difference; CUDA vs CPU fp32 difference on a small batch.

Hard GPU cap: --cap-s (default 480 s of measured work). Charged to runs_lrsi/s1/gpu_ledger.jsonl. Writes runs_lrsi/s1/profile_4090.json.
"""
import argparse
import json
import sys
import time
from pathlib import Path

import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from srsi_lrsi.trm_lite import VOCAB, TRMConfig, TRMLite  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--cap-s", type=float, default=480)
ap.add_argument("--dims", type=int, nargs="*", default=[256, 512])
ap.add_argument("--out", default="profile_4090.json")
a = ap.parse_args()
R = Path(__file__).resolve().parents[1] / "runs_lrsi" / "s1"
R.mkdir(parents=True, exist_ok=True)
LED = R / "gpu_ledger.jsonl"
spent = sum(json.loads(l)["s"] for l in LED.read_text().splitlines()) if LED.exists() else 0.0
if spent + a.cap_s > 900:
    raise SystemExit(f"S1a GPU ledger: {spent:.0f} + {a.cap_s:.0f} > 900 s")
assert torch.cuda.is_available(), "CUDA required"
dev = "cuda"
torch.backends.cuda.matmul.allow_tf32 = True; torch.backends.cudnn.allow_tf32 = True
t_start = time.time()
out = {"device": torch.cuda.get_device_name(0), "torch": torch.__version__, "runs": []}


def timed(fn, n=8, warm=3):
    for _ in range(warm):
        fn()
    torch.cuda.synchronize(); torch.cuda.reset_peak_memory_stats()
    s = time.time()
    for _ in range(n):
        fn()
    torch.cuda.synchronize()
    return (time.time() - s) / n, torch.cuda.max_memory_allocated() / 1e9


def over():
    return time.time() - t_start > a.cap_s


for d, heads in [(x, 4 if x == 256 else 8) for x in a.dims]:
    for prec in ("fp32", "bf16"):
        if over():
            break
        c = TRMConfig(side=31, d=d, heads=heads, H_cycles=3, L_cycles=6, n_sup=1)
        m = TRMLite(c).to(dev)
        opt = torch.optim.AdamW(m.parameters(), lr=1e-4)
        ctx = (lambda: torch.autocast("cuda", dtype=torch.bfloat16)) if prec == "bf16" else (lambda: torch.autocast("cuda", enabled=False))
        for batch in (16, 32, 64):
            if over():
                break
            x = torch.randint(0, VOCAB, (batch, c.seq), device=dev); y = torch.randint(0, VOCAB, (batch, c.seq), device=dev)
            pre = m.phi0.value[None].expand(batch, -1, -1)

            def train_step():
                with ctx():
                    r = m.run(x, pre)[-1]
                    loss = F.cross_entropy(r.logits.float().reshape(-1, VOCAB), y.reshape(-1))
                opt.zero_grad(); loss.backward(); opt.step()
            try:
                s, mem = timed(train_step)
                out["runs"].append({"kind": "pretrain_step", "d": d, "prec": prec, "batch": batch, "s": s, "peak_gb": mem,
                                    "tokens": batch * (c.seq + c.emb_len)})
            except torch.cuda.OutOfMemoryError:
                out["runs"].append({"kind": "pretrain_step", "d": d, "prec": prec, "batch": batch, "oom": True}); torch.cuda.empty_cache()
            print(out["runs"][-1], flush=True)
        if over():
            break
        # adaptation step: prefix only, deep supervision over 4 steps, batch 32 (pretraining model freed first)
        del m, opt; torch.cuda.empty_cache()
        c4 = TRMConfig(side=31, d=d, heads=heads, H_cycles=3, L_cycles=6, n_sup=4)
        m4 = TRMLite(c4).to(dev)
        for p in m4.parameters():
            p.requires_grad_(False)
        x = torch.randint(0, VOCAB, (32, c4.seq), device=dev); y = torch.randint(0, VOCAB, (32, c4.seq), device=dev)
        e = m4.phi0.value.detach().clone().requires_grad_(True)
        aopt = torch.optim.AdamW([e], lr=3e-2)

        def adapt_step():
            with ctx():
                recs = m4.run(x, e)
                loss = torch.stack([F.cross_entropy(r.logits.float().reshape(-1, VOCAB), y.reshape(-1)) for r in recs]).mean()
            aopt.zero_grad(); loss.backward(); aopt.step()

        @torch.no_grad()
        def infer():
            with ctx():
                m4.run(x[:8], e.detach())
        try:
            s, mem = timed(adapt_step)
            out["runs"].append({"kind": "adapt_step", "d": d, "prec": prec, "batch": 32, "n_sup": 4, "s": s, "peak_gb": mem})
        except torch.cuda.OutOfMemoryError:
            out["runs"].append({"kind": "adapt_step", "d": d, "prec": prec, "batch": 32, "n_sup": 4, "oom": True}); aopt.zero_grad(); torch.cuda.empty_cache()
        print(out["runs"][-1], flush=True)
        s, mem = timed(infer)
        out["runs"].append({"kind": "inference", "d": d, "prec": prec, "batch": 8, "n_sup": 4, "s": s, "peak_gb": mem}); print(out["runs"][-1], flush=True)
        del m4, aopt; torch.cuda.empty_cache()

# numerics: bf16 vs fp32 and CUDA vs CPU (fp32, TF32 off)
torch.backends.cuda.matmul.allow_tf32 = False
c = TRMConfig(side=31, d=256, heads=4, H_cycles=3, L_cycles=6, n_sup=2)
mc, mg = TRMLite(c, seed=1), TRMLite(c, seed=1).to(dev)
g = torch.Generator().manual_seed(0)
x = torch.randint(0, VOCAB, (4, c.seq), generator=g); y = torch.randint(0, VOCAB, (4, c.seq), generator=g)
with torch.no_grad():
    lc = F.cross_entropy(mc.run(x, mc.phi0.value)[-1].logits.reshape(-1, VOCAB), y.reshape(-1)).item()
    lg = F.cross_entropy(mg.run(x.to(dev), mg.phi0.value)[-1].logits.reshape(-1, VOCAB), y.to(dev).reshape(-1)).item()
    with torch.autocast("cuda", dtype=torch.bfloat16):
        lb = F.cross_entropy(mg.run(x.to(dev), mg.phi0.value)[-1].logits.float().reshape(-1, VOCAB), y.to(dev).reshape(-1)).item()
out["numerics"] = {"loss_cpu_fp32": lc, "loss_cuda_fp32": lg, "loss_cuda_bf16": lb, "rel_cuda_vs_cpu": abs(lg - lc) / abs(lc),
                   "rel_bf16_vs_fp32": abs(lb - lg) / abs(lg)}
used = time.time() - t_start
out["measured_s"] = round(used, 1)
(R / a.out).write_text(json.dumps(out, indent=1))
with open(LED, "a") as f:
    f.write(json.dumps({"t": time.strftime("%Y-%m-%dT%H:%M:%S"), "stage": "S1a_profile", "s": round(used, 1)}) + "\n")
print(json.dumps(out["numerics"]), f"measured {used:.0f} s", flush=True)
