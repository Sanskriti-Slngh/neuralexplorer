"""Task 2B training machinery on CPU with a tiny subset (no GPU, no held-out data)."""
import json
import os
import subprocess
import sys
from pathlib import Path

import pytest
import torch

from srsi_model.budget import BudgetExhausted, GPUBudget
from srsi_model.train2b import lr_at

ROOT = Path(__file__).resolve().parent.parent


def test_lr_schedule():
    cfg = {"planned_steps": 1000, "warmup_frac": 0.05, "lr": 1e-3, "final_lr": 1e-4}
    assert abs(lr_at(0, cfg) - 1e-3 / 50) < 1e-12 and abs(lr_at(49, cfg) - 1e-3) < 1e-12
    assert abs(lr_at(1000, cfg) - 1e-4) < 1e-12 and abs(lr_at(5000, cfg) - 1e-4) < 1e-12
    xs = [lr_at(s, cfg) for s in range(50, 1001)]
    assert all(a >= b for a, b in zip(xs, xs[1:]))


def test_aggregate_budget(tmp_path):
    led = tmp_path / "ledger.json"
    with GPUBudget(led, 100, "a") as b:
        assert 99 < b.remaining() <= 100
    L = json.loads(led.read_text()); L["runs"][0]["wall_s"] = 99.5; led.write_text(json.dumps(L))
    with pytest.raises(BudgetExhausted):
        GPUBudget(led, 100, "b").__enter__()
    # a hard watchdog: a child process that overruns the remaining budget is killed (exit 3) and recorded
    led2 = tmp_path / "l2.json"
    code = f"import time,sys; sys.path.insert(0,{str(ROOT)!r}); from srsi_model.budget import GPUBudget\n" \
           f"with GPUBudget({str(led2)!r}, 1.5, 'sleeper'):\n    time.sleep(5)"
    r = subprocess.run([sys.executable, "-c", code], timeout=30)
    assert r.returncode == 3
    run = json.loads(led2.read_text())["runs"][0]
    assert run["status"] == "killed_by_aggregate_watchdog" and 1.4 < run["wall_s"] < 3.0


def test_train_and_resume_cpu(tmp_path):
    cfg = json.loads((ROOT / "configs/task2b.json").read_text())
    cfg.update({"device": "cpu", "subset": 8, "ledger": str(tmp_path / "ledger.json"), "budget_cap_s": 600,
                "train_seconds": 6, "reserve_s": 0, "val_every_min": 0.05, "log_every": 1, "planned_steps": 20,
                "snapshot_minutes": [0.05], "profiled_step_s": 100.0, "max_tokens": 4096})
    cp = tmp_path / "cfg.json"; cp.write_text(json.dumps(cfg))
    env = {**os.environ, "PYTHONPATH": str(ROOT)}
    r = subprocess.run([sys.executable, "-m", "srsi_model.train2b", "--config", str(cp), "--out", str(tmp_path / "r")],
                       cwd=ROOT, env=env, capture_output=True, text=True, timeout=300)
    assert r.returncode == 0, r.stderr[-2000:]
    log = json.loads((tmp_path / "r/log.json").read_text())
    s1 = log["summary"]["steps"]
    assert s1 >= 1 and (tmp_path / "r/best.pt").exists() and (tmp_path / "r/last.pt").exists()
    assert log["val"] and "exact_episode@16" in log["val"][-1] and "loss@16" in log["val"][-1]
    ck = torch.load(tmp_path / "r/last.pt", weights_only=False)
    assert "optimizer" in ck and ck["train_state"]["step"] == s1
    r2 = subprocess.run([sys.executable, "-m", "srsi_model.train2b", "--config", str(cp), "--out", str(tmp_path / "r2"),
                         "--resume", str(tmp_path / "r/last.pt")], cwd=ROOT, env=env, capture_output=True, text=True, timeout=300)
    assert r2.returncode == 0, r2.stderr[-2000:]
    log2 = json.loads((tmp_path / "r2/log.json").read_text())
    assert log2["summary"]["steps"] > s1 and any("resumed" in e["event"] for e in log2["events"])
    runs = json.loads((tmp_path / "ledger.json").read_text())["runs"]
    assert len(runs) == 2 and all(x["status"] == "ok" for x in runs)
