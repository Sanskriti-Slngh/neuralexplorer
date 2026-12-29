"""Static separation checks: learning code never touches evaluation targets."""
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
LEARNING_DIRS = ["srsi_model"]
FORBIDDEN = [r"srsi_data\.privileged", r"from srsi_data import privileged", r"targets/", r"sealed",
             r"privileged/", r"\._targets\b", r"load_targets", r"research_metadata", r"ControlPort", r"\.report\(", r"experimenter_family_map"]


def test_learning_code_has_no_privileged_access():
    files = [p for d in LEARNING_DIRS for p in (ROOT / d).rglob("*.py")]
    assert files, "no learning code found"
    bad = []
    for p in files:
        txt = p.read_text()
        for pat in FORBIDDEN:
            if re.search(pat, txt):
                bad.append((str(p.relative_to(ROOT)), pat))
    assert not bad, bad
