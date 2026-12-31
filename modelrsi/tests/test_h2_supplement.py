import difflib
import json
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).parents[1] / "scripts"))
import h2_supplement as x  # noqa: E402

from mrsi.ledger import Ledger, OverBudget  # noqa: E402
from mrsi.llm import LocalLLM, _key  # noqa: E402

RUNS = Path(__file__).parents[2] / "results/modelrsi/h2/diagnosis/runs.json"


def test_only_the_report_differs_and_every_cell_is_filled():
    B = x.build(json.load(open(RUNS)))
    assert {b: len(v) for b, v in B.items()} == {"no report": 64, "swapped, reply 0": 224, "swapped, reply 1": 224}
    q = {(m["settings"], m["report"], m["left_out"], m["i"]): p for b in B.values() for m, p in b}
    a, b = q["no replay", "wrong optimizer", 0, 0], q["no replay", "tiny batches", 0, 0]
    assert a.split("Settings you may change")[1] == b.split("Settings you may change")[1] and a != b
    diff = [l for l in difflib.ndiff(q["no replay", None, 0, 0].splitlines(), a.splitlines()) if l[0] in "+-"]
    assert all(l[2:4] == "- " or "no report" in l for l in diff)


def test_row_test_finds_a_report_effect_and_ignores_a_settings_effect():
    eye = [[float(i == j) for j in range(8)] for i in range(8)]
    assert x.row_test(eye) == (1.0, 8.0 ** -8)
    assert x.row_test([[float(i % 2)] * 8 for i in range(8)]) == (0.0, 1.0)


def test_saved_replies_are_reused_and_the_cap_holds(tmp_path, monkeypatch):
    jobs = [{"prompts": ["a"], "temperature": 0, "seed": s} for s in range(2)]
    f = tmp_path / "raw.jsonl"
    f.write_text(json.dumps({"key": _key(jobs[0]), "s": 5, "texts": ["A"]}) + "\n")
    led = Ledger(str(tmp_path / "led.jsonl"), 6)
    assert LocalLLM().saved_batches(jobs[:1], f, led, "x") == ["A"]
    with pytest.raises(OverBudget):
        LocalLLM().saved_batches(jobs, f, led, "x")
    with pytest.raises(AssertionError):
        LocalLLM().saved_batches(jobs[1:], f, led, "x")
