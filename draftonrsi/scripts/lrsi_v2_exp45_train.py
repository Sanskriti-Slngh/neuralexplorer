"""Experiments 4 / 5 / 5b training (reports/LOOPED_RSI_V2_EXP45_PREREG.md). Each arm resumes from the preserved 5-pass state
(runs_lrsi/v2/v1/last.pt: weights, EMA, optimiser, sampler and RNG state), READ ONLY, and writes only to runs_lrsi/v2/exp45/arm_<x>/.
  arm 4  : memory="demos" (structured demonstration memory + cross-attention, zero-initialised)
  arm 5  : memory="none"  (the current architecture, continued)
  arm 5b : memory="query" (the same added module and cost, memory from the query only)
Equal GPU wall time per arm (--seconds), same data order (the sampler state is restored), same hyperparameters as the V1
continuation (batch 256, bf16). --snapshot-at N exports an extra snapshot the first time the examples drawn reach N (arm 5 at
arm 4's final exposure, for the equal-exposure comparison). Checkpoints every --ckpt-every steps; export at the end."""
import argparse, json, sys, time
from pathlib import Path
import torch
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from srsi_lrsi import budget, v2 as V  # noqa: E402
from srsi_lrsi.sources import ARCMINI_ROOT  # noqa: E402
BASE = ROOT / "runs_lrsi/v2/v1/last.pt"
ARMS = {"4": "demos", "5": "none", "5b": "query"}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--arm", required=True, choices=list(ARMS))
    ap.add_argument("--seconds", type=float, required=True)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--arcmini-root", default=str(ARCMINI_ROOT))
    ap.add_argument("--snapshot-at", type=int, default=None)
    ap.add_argument("--ckpt-every", type=int, default=2000)
    ap.add_argument("--log-every", type=int, default=200)
    ap.add_argument("--ledger", default=str(ROOT / "runs_lrsi/v2/gpu_ledger.jsonl"))
    ap.add_argument("--cap-s", type=float, required=True)
    a = ap.parse_args()
    out = ROOT / f"runs_lrsi/v2/exp45/arm_{a.arm}"; out.mkdir(parents=True, exist_ok=True)
    st0 = torch.load(BASE, map_location="cpu", weights_only=False)
    cfg = V.V2Config(**{**{k: v for k, v in st0["cfg"].items() if k in V.V2Config.__dataclass_fields__}, "memory": ARMS[a.arm]})
    tasks = V.load_arcmini(a.arcmini_root, "base")
    with budget.guarded(f"exp45_train_arm{a.arm}", a.ledger, a.cap_s, a.seconds + 120, power_check=False) as extra:
        tr = V.V2Trainer(cfg, tasks, out, device=a.device)
        resumed = (out / "last.pt").exists()
        tr.load(out / "last.pt" if resumed else BASE)
        print(f"arm {a.arm} memory={cfg.memory}; {'resumed own checkpoint' if resumed else 'from the 5-pass state'} at step {tr.step}, "
              f"drawn {tr.n_drawn}", flush=True)
        t0 = time.time(); snap_done = (out / "snapshot.pt").exists(); n0, s0 = tr.n_drawn, tr.step
        while time.time() - t0 < a.seconds:
            m = tr.train_step()
            if tr.step % a.log_every == 0:
                print(json.dumps({k: m[k] for k in ("step", "loss", "lm", "q_loss", "examples_drawn", "passes") if k in m} |
                                 ({"grad_norm_memory": m["grad_norm_memory"]} if "grad_norm_memory" in m else {})), flush=True)
            if tr.step % a.ckpt_every == 0:
                tr.save()
            if a.snapshot_at is not None and not snap_done and tr.n_drawn >= a.snapshot_at:
                tr.export(out / "snapshot.pt"); snap_done = True
                (out / "snapshot.json").write_text(json.dumps({"step": tr.step, "examples_drawn": tr.n_drawn, "target": a.snapshot_at}))
                print(f"equal-exposure snapshot at step {tr.step}, drawn {tr.n_drawn}", flush=True)
        tr.save(); tr.export(out / "final.pt")
        info = {"arm": a.arm, "memory": cfg.memory, "steps_this_run": tr.step - s0, "drawn_this_run": tr.n_drawn - n0,
                "final_step": tr.step, "final_drawn": tr.n_drawn, "passes_total": round(tr.n_drawn / tr.n_pairs, 4),
                "wall_s": round(time.time() - t0, 1), "s_per_step": round((time.time() - t0) / max(1, tr.step - s0), 4),
                "params_added": 0 if tr.mem is None else sum(p.numel() for p in tr.mem.parameters())}
        (out / "train_info.json").write_text(json.dumps(info, indent=1)); extra.update(info); print(json.dumps(info), flush=True)


if __name__ == "__main__":
    main()
