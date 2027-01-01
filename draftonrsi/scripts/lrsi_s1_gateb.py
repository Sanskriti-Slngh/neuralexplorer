"""S1c launch: Gate B (srsi_lrsi.gateb). `predict` is resumable; `score` runs the evaluator and writes the report.

Example (GPU session):
  python scripts/lrsi_s1_gateb.py predict --base runs_lrsi/s1/base.pt --out runs_lrsi/s1/gateb --device cuda --bf16
  python scripts/lrsi_s1_gateb.py score   --base runs_lrsi/s1/base.pt --out runs_lrsi/s1/gateb
"""
import argparse
import contextlib
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from srsi_lrsi import budget  # noqa: E402
from srsi_lrsi.gateb import GateB  # noqa: E402
from srsi_lrsi.pretrain import SPLIT, load_base  # noqa: E402
from srsi_lrsi.sources import ARCAGI1_ROOT  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=["predict", "score"])
    ap.add_argument("--base", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--protocol", default="heldout", choices=["heldout", "all"])
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--bf16", action="store_true")
    ap.add_argument("--K", type=int, default=100)
    ap.add_argument("--arcagi1-root", default=str(ARCAGI1_ROOT))
    ap.add_argument("--split", default=str(SPLIT))
    ap.add_argument("--seconds", type=float, default=None)
    ap.add_argument("--ledger", default=None)
    ap.add_argument("--cap-s", type=float, default=None, help="cumulative ledger cap; refuse to start if spent + reserve exceeds it")
    ap.add_argument("--reserve-s", type=float, default=None, help="seconds reserved for this stage (default: --seconds, or 600 for score)")
    ap.add_argument("--audit", action="store_true", help="record every file this (learner) process opens during predict")
    a = ap.parse_args()
    t0 = time.time()
    reserve = a.reserve_s if a.reserve_s is not None else (a.seconds if (a.mode == "predict" and a.seconds) else 600.0)
    guard = (budget.guarded(f"S1c_gateb_{a.mode}_{a.protocol}", a.ledger, a.cap_s, reserve) if a.ledger
             else contextlib.nullcontext({}))
    with guard:
        model, ck = load_base(a.base, a.device)
        g = GateB(model, a.out, a.split, a.arcagi1_root, cfg={"K": a.K, "bf16": a.bf16}, device=a.device, protocol=a.protocol)
        if a.mode == "predict":
            if a.audit:
                import builtins, gzip
                opened = []; ro, rg = builtins.open, gzip.open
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
            print(json.dumps({k: r[k] for k in ("protocol", "n_tasks", "pass2", "A1_ci95", "A1_minus_A0", "A1_minus_A0_ci95", "discordant", "gate_pass")}, indent=1))


if __name__ == "__main__":      # required: the evaluator uses a spawn-context process
    main()
