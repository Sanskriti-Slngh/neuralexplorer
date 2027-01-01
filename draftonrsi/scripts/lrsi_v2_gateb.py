"""Gate B for a v2 base (srsi_lrsi.gateb with the v2 solver): the same 200 development tasks, held-out-demonstration protocol,
stored predictions, out-of-process scoring and report as S1. A0 = encoder only; A1 = encoder + K-step refinement. NOT run in V0.

  python scripts/lrsi_v2_gateb.py predict --base runs_lrsi/v2/.../base_v2.pt --out runs_lrsi/v2/gateb --device cuda --audit \
      --ledger runs_lrsi/s1/gpu_ledger.jsonl --cap-s <approved>
  python scripts/lrsi_v2_gateb.py score --base runs_lrsi/v2/.../base_v2.pt --out runs_lrsi/v2/gateb --ledger ... --cap-s ...
"""
import argparse
import builtins
import contextlib
import gzip
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from srsi_lrsi import budget  # noqa: E402
from srsi_lrsi import v2 as V  # noqa: E402
from srsi_lrsi.gateb import GateB  # noqa: E402
from srsi_lrsi.pretrain import SPLIT  # noqa: E402
from srsi_lrsi.sources import ARCAGI1_ROOT  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=["predict", "score"])
    ap.add_argument("--base", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--protocol", default="heldout", choices=["heldout", "all"])
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--K", type=int, default=100)
    ap.add_argument("--n-aug", type=int, default=8)
    ap.add_argument("--n-eval", type=int, default=16)
    ap.add_argument("--arcagi1-root", default=str(ARCAGI1_ROOT))
    ap.add_argument("--split", default=str(SPLIT))
    ap.add_argument("--seconds", type=float, default=None)
    ap.add_argument("--ledger", default=None)
    ap.add_argument("--cap-s", type=float, default=None)
    ap.add_argument("--audit", action="store_true")
    a = ap.parse_args()
    t0 = time.time()
    reserve = a.seconds if (a.mode == "predict" and a.seconds) else 600.0
    guard = budget.guarded(f"v2_gateb_{a.mode}_{a.protocol}", a.ledger, a.cap_s, reserve, power_check=(a.device != "cuda")) \
        if a.ledger else contextlib.nullcontext({})
    with guard:
        m, e, ck = V.load_v2(a.base, a.device)
        solver = V.gateb_solver(m, e, {"K": a.K, "n_aug": a.n_aug, "n_eval": a.n_eval}, a.device)
        g = GateB(m, a.out, a.split, a.arcagi1_root, cfg={"K": a.K, "n_aug_vote": a.n_aug, "n_eval": a.n_eval}, device=a.device,
                  protocol=a.protocol, solver=solver)
        if a.mode == "predict":
            opened = []; ro, rg = builtins.open, gzip.open
            if a.audit:
                builtins.open = lambda f, *x, **k: (opened.append(str(f)), ro(f, *x, **k))[1]
                gzip.open = lambda f, *x, **k: (opened.append(str(f)), rg(f, *x, **k))[1]
            try:
                g.predict(deadline=None if a.seconds is None else t0 + a.seconds)
            finally:
                if a.audit:
                    builtins.open, gzip.open = ro, rg
                    bad = [p for p in opened if "/privileged/" in p or "/sealed/" in p]
                    Path(a.out, f"gateb_access_audit_{a.protocol}.json").write_text(json.dumps({"opened": sorted(set(opened)), "violations": bad}, indent=1))
                    print(f"access audit: {len(set(opened))} files opened, violations: {bad}")
                    if bad:
                        raise SystemExit("ACCESS AUDIT FAILED")
        else:
            r = g.score()
            print(json.dumps({k: r[k] for k in ("protocol", "n_tasks", "pass2", "A1_ci95", "A1_minus_A0", "A1_minus_A0_ci95", "discordant", "gate_pass", "config")}, indent=1))


if __name__ == "__main__":      # required: the evaluator uses a spawn-context process
    main()
