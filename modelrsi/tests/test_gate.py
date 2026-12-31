import json
import subprocess
import sys
from pathlib import Path

import pytest

from mrsi.gate import ROOT, Blocked, open_experiment, record_verdict


def make(root, name, requires=(), **gate):
    d = root / name
    d.mkdir(parents=True)
    (d / "PREREG.md").write_text("plan")
    (d / "gate.json").write_text(json.dumps({"requires": list(requires), "why": "test", **gate}))
    return d


def test_only_a_passed_and_unchanged_prerequisite_opens_the_gate(tmp_path):
    a = make(tmp_path, "a")
    make(tmp_path, "b", ["a"])
    make(tmp_path, "alone")
    go = lambda n: open_experiment(n, str(tmp_path))
    go("alone")
    with pytest.raises(Blocked, match="no verdict"):
        go("b")
    assert record_verdict("a", {"D0": True}, str(tmp_path))
    go("b")
    (a / "PREREG.md").write_text("easier plan")
    with pytest.raises(Blocked, match="changed after"):
        go("b")


def test_failed_verdict_blocks_and_cannot_be_rewritten(tmp_path):
    make(tmp_path, "a")
    make(tmp_path, "b", ["a"])
    assert not record_verdict("a", {"D0": True, "D4": False}, str(tmp_path))
    with pytest.raises(Blocked, match="D4"):
        open_experiment("b", str(tmp_path))
    with pytest.raises(Blocked, match="not rewritten"):
        record_verdict("a", {"D0": True, "D4": True}, str(tmp_path))
    assert not record_verdict("empty_a", {}, str(tmp_path)) if (make(tmp_path, "empty_a")) else None


def test_missing_paperwork_blocks(tmp_path):
    d = make(tmp_path, "a")
    (d / "gate.json").write_text('{"requires": []}')
    with pytest.raises(Blocked, match="why"):
        open_experiment("a", str(tmp_path))
    (d / "gate.json").unlink()
    with pytest.raises(Blocked, match="gate.json"):
        open_experiment("a", str(tmp_path))


def test_the_exact_mistake_cannot_recur(tmp_path):
    """Same shell pattern that ignored the gate before: `set -e` inside an && list. The later script must stop by itself."""
    make(tmp_path, "v2")
    make(tmp_path, "next", ["v2"])
    record_verdict("v2", {"D3": False}, str(tmp_path))
    py = f"{sys.executable} -c \"from mrsi.gate import open_experiment as o; o('next', '{tmp_path}'); open('{tmp_path}/RAN','w')\""
    r = subprocess.run(["zsh", "-c", f"{{ set -e; false; {py}; echo continued; }} && echo end"], capture_output=True, text=True, cwd=Path(__file__).parents[1])
    assert "BLOCKED" in r.stderr and not (tmp_path / "RAN").exists()


def test_v2_stays_failed_and_later_experiments_know_it():
    v = json.load(open(f"{ROOT}/env_v2/difficulty/verdict.json"))
    assert v["passed"] is False and v["criteria"]["D3"] is False and v["criteria"]["D4"] is False


@pytest.mark.parametrize("script", ["env2_difficulty.py", "h2_diagnosis.py", "h3_validate.py"])
def test_gpu_scripts_open_their_gate(script):
    assert "open_experiment(" in (Path(__file__).parents[1] / "scripts" / script).read_text()
