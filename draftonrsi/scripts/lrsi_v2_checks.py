"""V0 real-data checks (no training run): data counts, buckets and deployment coverage; initialisation from the real S1 trunk;
how much bucketing (dropping PAD-only canvas cells) changes the S1 trunk's output; step time and memory for the V1 estimate.
Writes runs_lrsi/v2/v0_checks.json."""
import json
import sys
import time
from collections import Counter
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from srsi_lrsi import v2 as V  # noqa: E402
from srsi_lrsi.fast_state import apply_aug  # noqa: E402
from srsi_lrsi.pretrain import SPLIT  # noqa: E402
from srsi_lrsi.sources import ARCAGI1_ROOT, ARCMINI_ROOT  # noqa: E402
from srsi_lrsi.trm_lite import TRMLite, decode_grid, encode_grid  # noqa: E402

DEV = "mps" if torch.backends.mps.is_available() else "cpu"


def main():
    out = {"device": DEV}
    a1 = V.load_arcagi1_training(ARCAGI1_ROOT, SPLIT)
    mb, mv = V.load_arcmini(ARCMINI_ROOT, "base"), V.load_arcmini(ARCMINI_ROOT, "base_val")
    cov = []
    for t in a1:                                   # deployment bucket from visible grids only (all pairs but the last = "test")
        vis = [g for p in t.pairs[:-1] for g in p] + [t.pairs[-1][0]]
        s = V.bucket_for(vis); y = t.pairs[-1][1]
        cov.append(max(y.shape) < s)
    out["data"] = {"arcagi1_training": len(a1), "arcmini_base": len(mb), "arcmini_base_val": len(mv),
                   "arcagi1_buckets": dict(Counter(t.bucket for t in a1)), "arcmini_buckets": dict(Counter(t.bucket for t in mb + mv)),
                   "arcagi1_last_output_fits_visible_bucket": float(np.mean(cov)),
                   "sequence_tokens_vs_canvas": {s: round((s * s + 16) / (31 * 31 + 16), 3) for s in V.BUCKETS}}
    cfg = V.V2Config()
    m = TRMLite(cfg.trm())
    out["init_base_pt"] = V.load_s1_trunk(m, ROOT / "runs_lrsi/s1/base.pt")
    m2 = TRMLite(cfg.trm())
    out["init_last_pt_ema"] = V.load_s1_trunk(m2, ROOT / "runs_lrsi/s1/pretrain/last.pt", "ema")
    m = m.to(DEV).eval(); e = V.DemoEncoder(cfg.trm(), cfg.enc_layers).to(DEV).eval()
    # S1 trunk, zero-initialised encoder: prefix = phi0 (A0); bucketed vs full-canvas prediction on 16 base_val items
    items = V.probe_items(mv, 16, 7)
    agree, exact_b, exact_f = [], [], []
    with torch.no_grad():
        for t, j in items:
            ctx = [t.pairs[k] for k in range(len(t.pairs)) if k != j]
            x, y = t.pairs[j]
            C = V._enc_ctx(ctx, V.IDENTITY, t.bucket).to(DEV)
            v = e(m, C, torch.ones(1, C.shape[1], dtype=torch.bool, device=DEV), t.bucket)
            assert float(v.abs().max()) == 0.0
            P = V.prefix_from(m, v)
            rb = m.run(torch.tensor(encode_grid(x, t.bucket))[None].to(DEV), P, n_steps=16, pos=V.seq_positions(t.bucket, 16).to(DEV))[-1]
            rf = m.run(torch.tensor(encode_grid(x, 31))[None].to(DEV), P, n_steps=16)[-1]
            tb = rb.logits.argmax(-1).cpu().numpy()[0]; tf = rf.logits.argmax(-1).cpu().numpy()[0].reshape(31, 31)
            s = t.bucket
            agree.append(float((tb.reshape(s, s) == tf[:s, :s]).mean()))
            gb, gf = decode_grid(tb, s), decode_grid(tf.reshape(-1), 31)
            exact_b.append(gb is not None and gb.shape == y.shape and bool((gb == y).all()))
            exact_f.append(gf is not None and gf.shape == y.shape and bool((gf == y).all()))
    out["s1_trunk_bucketed_vs_canvas"] = {"n_items": len(items), "token_agreement_in_bucket": float(np.mean(agree)),
                                          "exact_bucketed": float(np.mean(exact_b)), "exact_full_canvas": float(np.mean(exact_f)),
                                          "note": "S1 trunk + zero encoder (= A0 prefix), base_val items, step 16; informational"}
    # V1 step time and memory: ARC-Mini base only, S1-initialised, bucket 11
    timing = {}
    for B in (64, 128):
        c = V.V2Config(batch31=B, max_batch=B)       # batch at bucket 11 = max_batch (cap)
        tr = V.V2Trainer(c, mb, ROOT / "runs_lrsi/v2/_timing", device=DEV, init_from=ROOT / "runs_lrsi/s1/base.pt")
        tr.train_step()
        if DEV == "mps":
            torch.mps.synchronize()
        t0 = time.perf_counter()
        for _ in range(3):
            tr.train_step()
        if DEV == "mps":
            torch.mps.synchronize()
        dt = (time.perf_counter() - t0) / 3
        mem = torch.mps.driver_allocated_memory() / 2**30 if DEV == "mps" else None
        timing[B] = {"s_per_step": round(dt, 3), "mps_driver_gb": None if mem is None else round(mem, 2)}
        del tr
        if DEV == "mps":
            torch.mps.empty_cache()
    out["v1_timing_bucket11"] = timing
    (ROOT / "runs_lrsi" / "v2" / "v0_checks.json").write_text(json.dumps(out, indent=1, default=str))
    print(json.dumps(out, indent=1, default=str))


if __name__ == "__main__":
    main()
