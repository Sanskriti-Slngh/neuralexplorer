"""S1b launch: TRM-style pretraining of the looped base (srsi_lrsi.pretrain). Resumable; time-capped; ledger-charged.

Example (GPU session; see reports/LOOPED_RSI_S1_PLAN.md §8):
  python scripts/lrsi_s1_pretrain.py --out runs_lrsi/s1/pretrain --device cuda --bf16 --steps 40000 --seconds 13500 \
      --arcagi1-root data/arcagi1 --arcmini-root data/arcmini_v3 --ledger runs_lrsi/s1/gpu_ledger.jsonl --cap-s 14400
"""
import argparse
import contextlib
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from srsi_lrsi.pretrain import SPLIT, PretrainData, Trainer  # noqa: E402
from srsi_lrsi.sources import ARCAGI1_ROOT, ARCMINI_ROOT  # noqa: E402
from srsi_lrsi.trm_lite import TRMConfig  # noqa: E402
from srsi_lrsi import budget  # noqa: E402

EXPORT_MARGIN_S = 60.0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--bf16", action="store_true")
    ap.add_argument("--steps", type=int, default=40000)
    ap.add_argument("--seconds", type=float, default=None, help="wall-clock cap for this invocation")
    ap.add_argument("--batch", type=int, default=64)
    ap.add_argument("--d", type=int, default=256)
    ap.add_argument("--heads", type=int, default=4)
    ap.add_argument("--side", type=int, default=31)
    ap.add_argument("--n-max", type=int, default=16)
    ap.add_argument("--aug-arcagi1", type=int, default=100)
    ap.add_argument("--aug-arcmini", type=int, default=8)
    ap.add_argument("--max-arcmini", type=int, default=None)
    ap.add_argument("--p-arcagi1", type=float, default=0.5)
    ap.add_argument("--warmup", type=int, default=2000)
    ap.add_argument("--ckpt-every", type=int, default=2000)
    ap.add_argument("--log-every", type=int, default=100)
    ap.add_argument("--arcagi1-root", default=str(ARCAGI1_ROOT))
    ap.add_argument("--arcmini-root", default=str(ARCMINI_ROOT))
    ap.add_argument("--split", default=str(SPLIT))
    ap.add_argument("--ledger", default=None)
    ap.add_argument("--cap-s", type=float, default=None, help="cumulative ledger cap: refuse to start if ledger spent + --seconds exceeds it")
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--export", default=None, help="write the EMA base for Gate B here at the end")
    a = ap.parse_args()
    t0 = time.time()
    guard = (budget.guarded("S1b_pretrain", a.ledger, a.cap_s, a.seconds or 0.0) if a.ledger
             else contextlib.nullcontext({}))
    with guard as extra:
        data = PretrainData(a.arcagi1_root, a.arcmini_root, a.split, a.aug_arcagi1, a.aug_arcmini, a.max_arcmini)
        out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
        (out / "data_manifest.json").write_text(json.dumps(data.manifest, indent=1))
        print(f"data: {data.manifest['n_examples']} examples, {data.n_pids} prefix ids, built in {time.time() - t0:.1f}s", flush=True)
        cfg = TRMConfig(side=a.side, d=a.d, heads=a.heads, H_cycles=3, L_cycles=6, n_sup=1)
        tr = Trainer(cfg, data, out, device=a.device, batch=a.batch, n_max=a.n_max, bf16=a.bf16, warmup=a.warmup, p_arcagi1=a.p_arcagi1)
        if a.resume and (out / "last.pt").exists():
            tr.load(out / "last.pt"); print(f"resumed at step {tr.step}", flush=True)
        # the wall cap covers the whole invocation: data building before, and the final save + export after (EXPORT_MARGIN_S)
        left = None if a.seconds is None else max(0.0, a.seconds - (time.time() - t0) - EXPORT_MARGIN_S)
        tr.run(a.steps, seconds=left, ckpt_every=a.ckpt_every, log_every=a.log_every)
        if a.export:                               # export whenever training stops (steps reached or time cap); steps are recorded
            tr.export(a.export); print(f"exported {a.export} at step {tr.step} of {a.steps}", flush=True)
        extra.update(steps_done=tr.step, data_s=round(tr.t_data, 1), compute_s=round(tr.t_compute, 1))
    print(json.dumps({"step": tr.step, "wall_s": round(time.time() - t0, 1), "data_s": round(tr.t_data, 1), "compute_s": round(tr.t_compute, 1)}), flush=True)


if __name__ == "__main__":      # required: the evaluator uses a spawn-context process
    main()
