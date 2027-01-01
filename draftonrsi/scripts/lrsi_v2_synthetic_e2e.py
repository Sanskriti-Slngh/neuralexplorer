"""V0 engineering smoke test through the real launch scripts, on SYNTHETIC stores (not evidence of any capability):
train (time-capped, then resumed), probe-gated training stopped by the V1 kill rule, initialisation from an S1-format trunk,
export, Gate B predict (audited) + score with the v2 solver. Writes runs_lrsi/v2/synthetic_e2e.json."""
import json
import shutil
import subprocess
import sys
from dataclasses import asdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import torch  # noqa: E402

from srsi_lrsi import v2 as V  # noqa: E402
from srsi_lrsi.synthetic import make_stores  # noqa: E402
from srsi_lrsi.trm_lite import TRMLite  # noqa: E402

OUT = ROOT / "runs_lrsi" / "v2" / "synthetic_e2e"
TINY = ["--d", "32", "--heads", "2", "--H-cycles", "2", "--L-cycles", "2", "--enc-layers", "1", "--batch31", "1", "--max-batch", "6",
        "--n-max", "3", "--warmup", "10", "--max-ctx", "3", "--n-probe", "3", "--probe-n-eval", "2", "--log-every", "5"]


def sh(args):
    r = subprocess.run([sys.executable] + [str(a) for a in args], capture_output=True, text=True, cwd=ROOT)
    if r.returncode != 0:
        raise SystemExit(f"FAILED {args[:2]}:\n{r.stdout[-2000:]}\n{r.stderr[-3000:]}")
    return r.stdout


def main():
    if OUT.exists():
        shutil.rmtree(OUT)
    st = make_stores(OUT / "stores")
    common = ["--arcagi1-root", st / "arcagi1", "--arcmini-root", st / "arcmini", "--split", st / "split.json",
              "--ledger", OUT / "ledger.jsonl", "--cap-s", "600"]
    res = {"note": "engineering smoke test on synthetic stores; not evidence of capability"}
    tr = ROOT / "scripts" / "lrsi_v2_train.py"
    o1 = sh([tr, "--out", OUT / "a", "--data", "mixed", "--steps", "100000", "--seconds", "63", "--probe-every", "0", *TINY, *common])
    res["cap_line"] = next(l for l in o1.splitlines() if l.startswith("time cap reached"))          # the wall cap must fire
    n1 = int(res["cap_line"].split()[-1])
    o2 = sh([tr, "--out", OUT / "a", "--data", "mixed", "--steps", n1 + 10, "--resume", "--probe-every", "0", "--export", OUT / "a" / "base_v2.pt",
             *TINY, *common])
    res["resume_line"] = next((l for l in o2.splitlines() if l.startswith("resumed")), None)
    o3 = sh([tr, "--out", OUT / "g", "--data", "mixed", "--steps", "40", "--probe-every", "10", "--pilot-step", "20", *TINY, *common])
    res["gate_stop"] = next((l for l in o3.splitlines() if l.startswith("stopped by gate")), None)
    res["final_verdict"] = json.loads(next(l for l in o3.splitlines() if l.startswith('{"final_verdict"')))
    cfg = V.V2Config(d=32, heads=2, H_cycles=2, L_cycles=2)
    torch.save({"cfg": asdict(cfg.trm()), "state": TRMLite(cfg.trm(), seed=5).state_dict(), "step": 1}, OUT / "fake_s1_base.pt")
    o4 = sh([tr, "--out", OUT / "s1init", "--data", "arcmini", "--init", "s1", "--init-path", OUT / "fake_s1_base.pt", "--steps", "5",
             "--probe-every", "0", *TINY, *common])
    res["s1_init_line"] = next((l for l in o4.splitlines() if l.startswith("tasks")), None)
    gb = ROOT / "scripts" / "lrsi_v2_gateb.py"
    g_common = ["--base", OUT / "a" / "base_v2.pt", "--out", OUT / "gateb", "--arcagi1-root", st / "arcagi1", "--split", st / "split.json",
                "--K", "2", "--n-aug", "2", "--n-eval", "2", "--ledger", OUT / "ledger.jsonl", "--cap-s", "1200"]
    res["gateb_predict"] = sh([gb, "predict", "--audit", *g_common]).strip().splitlines()[-1]
    res["gateb_score"] = json.loads(sh([gb, "score", *g_common]))
    res["ledger"] = [json.loads(l) for l in (OUT / "ledger.jsonl").read_text().splitlines()]
    (ROOT / "runs_lrsi" / "v2" / "synthetic_e2e.json").write_text(json.dumps(res, indent=1, default=str))
    print(json.dumps({k: res[k] for k in ("cap_line", "resume_line", "gate_stop", "s1_init_line", "gateb_predict")}, indent=1))


if __name__ == "__main__":
    main()
