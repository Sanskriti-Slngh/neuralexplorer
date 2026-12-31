"""The scoring rules for the exploratory questions, checked before any reply exists."""
import random
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parents[1] / "scripts"))
import h2_explore as x  # noqa: E402
from h2_diagnosis import FAULTS, HEALTHY, LEARNERS  # noqa: E402

from mrsi.generator import get, options  # noqa: E402


def test_every_graded_option_is_legal_and_the_true_fix_gets_an_a():
    for n, (path, _) in FAULTS.items():
        a, b = x.GOOD[n]
        assert set(a + b) <= set(options(LEARNERS[n])) and not set(a) & set(b)
        assert x.grade(n, path, get(HEALTHY, path)) == "A" and x.grade(n, None, None) == "unusable"
        assert x.grade(n, "weights.rank", 2) == "D" and x.grade(n, "learning.order", "short_first") == "C"


def test_causes_and_symptoms_are_told_apart():
    for n in FAULTS:
        assert x.coded(n, x.TOLD[n]) == "cause"
    assert x.coded("no replay", "earlier concepts are forgotten") == "symptom only"
    assert x.coded("tiny batches", "the loss is high") == "symptom only" and x.coded("tiny batches", "banana") == "neither"


def test_copying_needs_four_words_in_a_row():
    r = "- earlier concepts, right at the end: 3%"
    assert x.copied("earlier concepts right at the end are weak", r) and not x.copied("concepts are weak at the end", r)
