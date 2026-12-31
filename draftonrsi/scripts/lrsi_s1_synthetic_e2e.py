"""S1 engineering smoke test (NOT evidence of ARC performance). It runs the actual launch scripts on synthetic stores:
pretrain -> interrupt -> resume -> export -> Gate B predict -> interrupt -> resume -> score.
Writes runs_lrsi/s1/synthetic_e2e.json."""
import json
import shutil
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from srsi_lrsi import budget  # noqa: E402
from srsi_lrsi.synthetic import make_stores  # noqa: E402

budget.check(300)
t0 = time.time()
W = ROOT / "runs_lrsi" / "s1" / "synthetic_e2e"; shutil.rmtree(W, ignore_errors=True)
S = make_stores(W / "stores", n_train=30, n_dev=8, n_mini=60)
py = sys.executable
common = ["--out", str(W / "pre"), "--side", "11", "--d", "32", "--heads", "2", "--batch", "16", "--n-max", "4", "--warmup", "20",
          "--aug-arcagi1", "4", "--aug-arcmini", "2", "--ckpt-every", "25", "--log-every", "25",
          "--arcagi1-root", str(S / "arcagi1"), "--arcmini-root", str(S / "arcmini"), "--split", str(S / "split.json")]


def run(args):
    r = subprocess.run([py] + args, cwd=ROOT, capture_output=True, text=True)
    if r.returncode:
        raise SystemExit(r.stderr[-3000:])
    return r.stdout
log = {}
log["pretrain_1"] = run(["scripts/lrsi_s1_pretrain.py", "--steps", "200", "--seconds", "3"] + common).splitlines()[-1]   # interrupted by the time cap
p2 = run(["scripts/lrsi_s1_pretrain.py", "--steps", "200", "--resume", "--export", str(W / "base.pt")] + common)
log["pretrain_2_resume"] = p2.splitlines()[-3:]
resumed_line = next((l for l in p2.splitlines() if l.startswith("resumed at step")), None)
gb = ["--base", str(W / "base.pt"), "--out", str(W / "gateb"), "--K", "8", "--arcagi1-root", str(S / "arcagi1"), "--split", str(S / "split.json")]
log["gateb_predict_1"] = run(["scripts/lrsi_s1_gateb.py", "predict", "--seconds", "1"] + gb).splitlines()[-2:]
n1 = len((W / "gateb" / "gateb_predictions_heldout.jsonl").read_text().splitlines())
log["gateb_predict_2_resume"] = run(["scripts/lrsi_s1_gateb.py", "predict"] + gb).splitlines()[-2:]
n2 = len((W / "gateb" / "gateb_predictions_heldout.jsonl").read_text().splitlines())
log["gateb_score"] = json.loads(run(["scripts/lrsi_s1_gateb.py", "score"] + gb))
st = json.loads(log["pretrain_2_resume"][-1])
out = {"note": "engineering smoke test on synthetic stores; not evidence of ARC performance",
       "pretrain_first_invocation": log["pretrain_1"], "pretrain_resumed_to_step": st["step"],
       "resume_line": resumed_line, "exported": (W / "base.pt").exists(),
       "gateb_tasks_after_interrupt": n1, "gateb_tasks_after_resume": n2, "gateb_report": log["gateb_score"], "wall_s": round(time.time() - t0, 1)}
(ROOT / "runs_lrsi" / "s1" / "synthetic_e2e.json").write_text(json.dumps(out, indent=1))
budget.charge("s1_synthetic_e2e", time.time() - t0)
print(json.dumps(out, indent=1))
