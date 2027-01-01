"""V1/V2 launch: train the v2 base learner (srsi_lrsi.v2). Resumable; wall-capped; ledger-guarded; probe-gated. NOT run in V0.

V1 (Mac, ARC-Mini base only, needs approval), for example:
  python scripts/lrsi_v2_train.py --out runs_lrsi/v2/v1 --data arcmini --init s1 --device mps --steps 20000 --seconds 5400 \
      --probe-every 1000 --pilot-step 4000 --ledger runs_lrsi/v2/mac_ledger.jsonl --cap-s <approved> --export runs_lrsi/v2/v1/base_v2.pt

Probes (EMA weights, fixed items written to <out>/probe_items.json): familiar = training tasks' own last pair from their other
pairs; heldout_familiar_rule = ARC-Mini base_val queries (new instances of familiar rules; NOT unfamiliar-rule evidence).
Pairing controls (shuffled outputs, other task's context) and the per-loop curve are reported with every probe. The V1 kill rule
(srsi_lrsi.v2.v1_gate) stops training at/after --pilot-step unless both probes are >= 30% exact at the halting step.
"""
import argparse
import contextlib
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from srsi_lrsi import budget  # noqa: E402
from srsi_lrsi import v2 as V  # noqa: E402
from srsi_lrsi.pretrain import SPLIT  # noqa: E402
from srsi_lrsi.sources import ARCAGI1_ROOT, ARCMINI_ROOT  # noqa: E402

S1_BASE = Path(__file__).resolve().parents[1] / "runs_lrsi" / "s1" / "base.pt"


def build(a):
    tasks = V.load_arcmini(a.arcmini_root, "base")
    if a.data == "mixed":
        tasks = V.load_arcagi1_training(a.arcagi1_root, a.split) + tasks
    val = V.load_arcmini(a.arcmini_root, "base_val")
    fam_pool = [t for t in tasks if t.source == ("arcagi1" if a.data == "mixed" else "arcmini")]
    fam = V.probe_items(fam_pool, a.n_probe, 20270101)
    hv = V.probe_items(val, a.n_probe, 20270102)
    return tasks, val, fam, hv


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--data", choices=["arcmini", "mixed"], default="arcmini")
    ap.add_argument("--init", choices=["scratch", "s1"], default="scratch")
    ap.add_argument("--init-path", default=str(S1_BASE))
    ap.add_argument("--init-which", default="ema")
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--steps", type=int, default=20000)
    ap.add_argument("--seconds", type=float, default=None)
    ap.add_argument("--probe-every", type=int, default=1000)
    ap.add_argument("--pilot-step", type=int, default=0)
    ap.add_argument("--pilot-passes", type=float, default=None, help="minimum exposure (passes over the training pairs) before the kill rule")
    ap.add_argument("--pilot-seconds", type=float, default=None, help="... or this much training wall time, whichever first")
    ap.add_argument("--gate", choices=["v1", "continuation"], default="v1")
    ap.add_argument("--cont-min-passes", type=float, default=3.0)
    ap.add_argument("--cont-floor", type=float, default=0.20)
    ap.add_argument("--target-passes", type=float, default=None, help="stop when cumulative examples drawn reach this many passes")
    ap.add_argument("--probe-at-start", action="store_true", help="probe the (resumed) checkpoint before training")
    ap.add_argument("--n-probe", type=int, default=64)
    ap.add_argument("--final-n-probe", type=int, default=None, help="probe size for the final verdict (default: --n-probe)")
    ap.add_argument("--final-reserve-s", type=float, default=60.0, help="wall time kept for the final probe and export")
    ap.add_argument("--probe-n-eval", type=int, default=16)
    ap.add_argument("--ckpt-every", type=int, default=1000)
    ap.add_argument("--log-every", type=int, default=100)
    for k, v in V.V2Config().__dict__.items():
        ap.add_argument("--" + k.replace("_", "-"), type=type(v) if not isinstance(v, bool) else (lambda s: s.lower() in ("1", "true", "yes")), default=v)
    ap.add_argument("--arcagi1-root", default=str(ARCAGI1_ROOT))
    ap.add_argument("--arcmini-root", default=str(ARCMINI_ROOT))
    ap.add_argument("--split", default=str(SPLIT))
    ap.add_argument("--ledger", default=None)
    ap.add_argument("--cap-s", type=float, default=None)
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--export", default=None)
    a = ap.parse_args()
    cfg = V.V2Config(**{k: getattr(a, k) for k in V.V2Config().__dict__})
    guard = budget.guarded(f"v2_train_{a.data}", a.ledger, a.cap_s, a.seconds or 0.0, power_check=(a.device != "cuda")) if a.ledger \
        else contextlib.nullcontext({})
    t0 = time.time()
    with guard as extra:
        tasks, val, fam, hv = build(a)
        out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
        from collections import Counter
        (out / "data_manifest.json").write_text(json.dumps({
            "data": a.data, "n_train_tasks": len(tasks), "by_source": Counter(t.source for t in tasks),
            "by_bucket": Counter(t.bucket for t in tasks), "n_base_val": len(val), "init": a.init}, indent=1, default=str))
        (out / "probe_items.json").write_text(json.dumps({"familiar": [[t.uid, j] for t, j in fam],
                                                           "heldout_familiar_rule": [[t.uid, j] for t, j in hv]}, indent=1))
        tr = V.V2Trainer(cfg, tasks, out, device=a.device, init_from=a.init_path if a.init == "s1" else None, init_which=a.init_which)
        if a.resume and (out / "last.pt").exists():
            tr.load(out / "last.pt"); print(f"resumed at step {tr.step}", flush=True)
        print(f"tasks {len(tasks)} (buckets {dict(Counter(t.bucket for t in tasks))}), base_val {len(val)}, init {tr.init}, "
              f"bucket weights {tr.weights}", flush=True)
        probe_fn = V.make_probe_fn(fam, hv, tasks, a.probe_n_eval)
        left = None if a.seconds is None else max(0.0, a.seconds - (time.time() - t0) - a.final_reserve_s)
        tr.run(a.steps, seconds=left, ckpt_every=a.ckpt_every, log_every=a.log_every, probe_every=a.probe_every, probe_fn=probe_fn,
               gate=(V.v1_gate(a.pilot_step, min_passes=a.pilot_passes, min_elapsed_s=a.pilot_seconds) if a.gate == "v1"
                     else V.continuation_gate(a.cont_min_passes, a.cont_floor)),
               max_draws=None if a.target_passes is None else int(a.target_passes * tr.n_pairs), probe_at_start=a.probe_at_start)
        if a.final_n_probe and a.final_n_probe != a.n_probe:
            fam_f = V.probe_items([t for t in tasks if t.source == ("arcagi1" if a.data == "mixed" else "arcmini")], a.final_n_probe, 20270101)
            hv_f = V.probe_items(val, a.final_n_probe, 20270102)
            probe_fn = V.make_probe_fn(fam_f, hv_f, tasks, a.probe_n_eval)
        final = probe_fn(tr); final.update(step=tr.step, examples_drawn=tr.n_drawn, passes=round(tr.n_drawn / max(1, tr.n_pairs), 4))
        verdict = V.v1_verdict(final)
        (out / "final_probe.json").write_text(json.dumps({"probe": final, "verdict": verdict, "targets": V.V1_TARGETS}, indent=1))
        print(json.dumps({"final_verdict": verdict, "step": tr.step}), flush=True)
        if a.export:
            tr.export(a.export); print(f"exported {a.export} at step {tr.step}", flush=True)
        extra.update(steps_done=tr.step, compute_s=round(tr.t_compute, 1), examples_drawn=tr.n_drawn,
                     passes=round(tr.n_drawn / max(1, tr.n_pairs), 4))


if __name__ == "__main__":      # required: the Gate B evaluator uses a spawn-context process
    main()
