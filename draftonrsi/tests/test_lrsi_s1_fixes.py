"""Tests for the three S1 engineering fixes after the S1 review (reports/LOOPED_RSI_S1_PLAN.md §10):
1. Gate B reports the configuration the PREDICTIONS were made with (the bf16 reporting erratum), and refuses mixed resumes;
2. the launch script fails fast (a failing test run blocks pretraining; a failing prediction run blocks scoring);
3. the budget guard is cumulative and charges crashed, interrupted and killed stages.
CPU; synthetic stores; a fake venv for the launch script. No real data is read."""
import json
import os
import signal
import subprocess
import sys
import textwrap
from pathlib import Path

import pytest
import torch

from srsi_lrsi import budget
from srsi_lrsi.gateb import GateB
from srsi_lrsi.synthetic import make_stores
from srsi_lrsi.trm_lite import TRMConfig, TRMLite

torch.set_num_threads(2)
ROOT = Path(__file__).resolve().parents[1]
CFG = dict(side=11, d=32, heads=2, H_cycles=2, L_cycles=2, n_sup=1)
GB = {"K": 3, "batch": 8, "n_max": 3, "n_eval": 3, "n_aug_adapt": 2, "n_aug_vote": 2}


@pytest.fixture(scope="module")
def syn(tmp_path_factory):
    return make_stores(tmp_path_factory.mktemp("synfix"))


def _gate(syn, out, cfg):
    return GateB(TRMLite(TRMConfig(**CFG), seed=0), out, syn / "split.json", syn / "arcagi1", cfg=cfg)


# ---------------------------------------------------------------- 1. bf16 reporting
def test_gateb_report_config_comes_from_the_predictions(syn, tmp_path):
    _gate(syn, tmp_path, {**GB, "bf16": True}).predict(log=lambda *_: None)
    rep = _gate(syn, tmp_path, GB).score()                     # the scorer itself is launched WITHOUT bf16, as in S1c
    assert rep["config"]["bf16"] is True and rep["config_source"] == "prediction records"
    assert rep["config"]["device"] == "cpu" and rep["config"]["K"] == GB["K"]
    with pytest.raises(RuntimeError, match="different configuration"):
        _gate(syn, tmp_path, GB).predict(log=lambda *_: None)   # resuming with another precision must not mix configs


def test_gateb_report_marks_predictions_without_a_recorded_config(syn, tmp_path):
    _gate(syn, tmp_path, GB).predict(log=lambda *_: None)
    p = tmp_path / "gateb_predictions_heldout.jsonl"
    rows = [json.loads(l) for l in p.read_text().splitlines()]
    p.write_text("".join(json.dumps({k: v for k, v in r.items() if k != "cfg"}) + "\n" for r in rows))   # pre-fix record format
    rep = _gate(syn, tmp_path, {**GB, "bf16": True}).score()
    assert rep["config"] is None and "not recorded" in rep["config_source"]


# ---------------------------------------------------------------- 3. budget guard
def test_guard_is_cumulative_and_refuses_over_cap(tmp_path):
    L = tmp_path / "l.jsonl"
    budget.charge("earlier", 50.0, path=L)
    with budget.guarded("a", L, cap=100, reserve=40) as extra:
        extra["steps_done"] = 7
    rows = [json.loads(l) for l in L.read_text().splitlines()]
    assert rows[-1]["stage"] == "a" and rows[-1]["status"] == "ok" and rows[-1]["steps_done"] == 7
    assert rows[-1]["closes"] == rows[-2]["open"] and rows[-2]["reserve"] == 40
    with pytest.raises(budget.OverBudget):
        with budget.guarded("b", L, cap=100, reserve=60):       # 50 + ~0 + 60 > 100: refused before anything runs
            raise AssertionError("must not run")
    assert not any(r["stage"].startswith("b") for r in map(json.loads, L.read_text().splitlines()))


def test_guard_charges_a_crashed_stage(tmp_path):
    L = tmp_path / "l.jsonl"
    with pytest.raises(ValueError):
        with budget.guarded("c", L, cap=100, reserve=10):
            raise ValueError("boom")
    last = json.loads(L.read_text().splitlines()[-1])
    assert last["stage"] == "c" and last["status"].startswith("crashed: ValueError") and last["s"] >= 0


def test_unclosed_entry_counts_at_its_full_reserve(tmp_path):
    L = tmp_path / "l.jsonl"
    budget.charge("old_format", 12.5, path=L)                 # entries written before the fix still count
    budget.charge("k_start", 0.0, path=L, open="k@1", reserve=300.0)   # a hard-killed stage: open, never closed
    assert budget.spent(L) == pytest.approx(312.5)
    with pytest.raises(budget.OverBudget):
        with budget.guarded("next", L, cap=400, reserve=100):
            pass


def test_guard_charges_a_sigterm_interrupted_stage(tmp_path):
    L = tmp_path / "l.jsonl"
    code = textwrap.dedent(f"""
        import os, signal, sys, time
        sys.path.insert(0, {str(ROOT)!r})
        from srsi_lrsi import budget
        with budget.guarded("t", {str(L)!r}, cap=100, reserve=10):
            os.kill(os.getpid(), signal.SIGTERM)
            time.sleep(5)
    """)
    r = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, timeout=60)
    assert r.returncode == 143, r.stderr
    last = json.loads(L.read_text().splitlines()[-1])
    assert last["stage"] == "t" and last["status"].startswith("crashed: SystemExit")


# ---------------------------------------------------------------- 2. fail-fast launch script
def _fake_env(tmp_path, fail_on):
    """A fake venv whose `python` logs its arguments and fails (exit 3) when they contain `fail_on`."""
    venv = tmp_path / "venv"; (venv / "bin").mkdir(parents=True)
    calls = tmp_path / "calls.txt"
    (venv / "bin" / "activate").write_text(f'export PATH="{venv / "bin"}:$PATH"\n')
    py = venv / "bin" / "python"
    py.write_text(f'#!/bin/bash\necho "$*" >> "{calls}"\n'
                  f'if [ -n "{fail_on}" ] && [[ "$*" == *"{fail_on}"* ]]; then echo "failed" >&2; exit 3; fi\nexit 0\n')
    py.chmod(0o755)
    root = tmp_path / "root"; (root / "runs_lrsi" / "s1").mkdir(parents=True)
    (root / "runs_lrsi" / "s1" / "base.pt").write_bytes(b"x")
    env = {**os.environ, "VENV": str(venv), "ROOT": str(root), "CAP_S": "20000", "PRE_S": "100", "GB_S": "100"}
    return env, calls


def _session(env, stage):
    return subprocess.run(["bash", str(ROOT / "scripts" / "lrsi_s1_session.sh")], env={**env, "STAGE": stage},
                          capture_output=True, text=True, timeout=60)


def test_session_failing_tests_block_pretraining(tmp_path):
    env, calls = _fake_env(tmp_path, "pytest")
    r = _session(env, "pretrain")
    assert r.returncode != 0
    assert "lrsi_s1_pretrain.py" not in calls.read_text()


def test_session_failing_prediction_blocks_scoring(tmp_path):
    env, calls = _fake_env(tmp_path, " predict ")
    r = _session(env, "gateb")
    assert r.returncode != 0
    c = calls.read_text()
    assert " predict " in c and " score " not in c


def test_session_gateb_runs_both_stages_under_the_cumulative_cap(tmp_path):
    env, calls = _fake_env(tmp_path, "")
    r = _session(env, "gateb")
    assert r.returncode == 0, r.stderr
    lines = calls.read_text().splitlines()
    assert [(" predict " in l, " score " in l) for l in lines] == [(True, False), (False, True)]
    assert all("--cap-s 20000" in l for l in lines)
