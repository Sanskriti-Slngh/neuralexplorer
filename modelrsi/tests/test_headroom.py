"""H1b headroom support: gated retrieval, conditional reference learners, attribution, equal-compute accounting in the verifier.
CPU only (no model); the evaluator integration is tested on the tiny model in test_headroom_tiny.py."""
import copy
import random
import statistics as st

import pytest

from mrsi import measure as MS, reference as RF
from mrsi.system import retrieve
from mrsi.tasks import Example
from mrsi.verify import compute as CP
from mrsi.verify.spec import BASE
from mrsi.verify.verifier import Verifier, attribute

from test_verify import Synthetic


def ex(p, t="x"):
    return Example(p, t, "1", "iid", None)


STORE = [ex(f"### Problem\n{w} applied to {i}") for w in ("brip", "zorl", "brip") for i in range(4)] + [ex(f"### Problem\ncommon task {i}") for i in range(4)]


def test_gated_retrieval_is_off_by_default_and_abstains_without_a_distinctive_match():
    rng = lambda: random.Random(0)
    q = "### Problem\nbrip applied to 9"
    assert retrieve(q, STORE, 4, "similar", rng()) == retrieve(q, STORE, 4, "similar", rng(), None)
    got = retrieve(q, STORE, 8, "similar", rng(), (0.5, 0.5))
    assert got and all("brip" in e.prompt for e in got)                     # only examples sharing the distinctive word
    assert retrieve("### Problem\nqux applied to 9", STORE, 4, "similar", rng(), (0.5, 0.5)) == []   # no distinctive overlap: abstain


def learner(ref):
    return RF.ReferenceLearner(copy.deepcopy(BASE), {"learner": ref}, seed=0)


def test_conditional_replay_switches_on_a_forgetting_signal():
    L = learner({"cond_replay": {"low": 0.25, "high": 0.75, "delta": 0.1}})
    assert L.s["memory"]["replay"] == 0.25 and L.spec["memory"]["replay"] == 0.25
    a, b = ex("old a"), ex("old b"); L.info[id(a)] = {"concept": 1, "loss": 0.2}; L.info[id(b)] = {"concept": 1, "loss": 0.2}
    L.observe([ex("new"), a, b], [1.0, 0.25, 0.25], 1)                       # replayed loss barely rose: stay low
    assert L.s["memory"]["replay"] == 0.25
    L.observe([ex("new"), a, b], [1.0, 0.9, 0.8], 1)                         # forgotten: switch high
    assert L.s["memory"]["replay"] == 0.75 and L.trace[-1]["signal"] == "forgetting"


def test_loss_curriculum_and_lr_plateau_react_to_a_stalled_loss():
    L = learner({"curriculum": {"plateau": 0.02}})
    assert L._phase == "short"
    L.adapt_learning_rate(4, [1.0, 0.8, 0.6, 0.4])                            # still falling
    assert L._phase == "short"
    L.adapt_learning_rate(6, [1.0, 0.8, 0.5, 0.5, 0.5, 0.5])                  # stalled
    assert L._phase == "hard"
    M = learner({"lr_plateau": {"factor": 0.5, "plateau": 0.02}})
    base = M.adapt_learning_rate(6, [0.3, 0.2, 0.1, 0.05])
    stalled = M.adapt_learning_rate(6, [0.5, 0.5, 0.5, 0.5])
    assert stalled == pytest.approx(0.5 * base)


def test_reference_mechanisms_are_not_settings():
    from mrsi.generator import MENU, SELF_MENU
    from mrsi.verify.spec import SETTINGS
    names = {k for v in RF.REFERENCES.values() for part in v.values() for k in part}
    flat = {k.split(".")[-1] for k in MENU} | {k.split(".")[-1] for k in SELF_MENU} | {k for f in SETTINGS.values() for k in f}
    assert names and not names & flat                                         # outside the menu and the settings schema


def test_attribution_decomposes_learning():
    g = lambda vals: [{"valid": v} for v in vals]
    c = {"before": g([0, 0, 0, 0]), "plain_after": g([1, 1, 0, 0]), "bare_after": g([1, 0, 0, 0]), "after": g([1, 1, 1, 0])}
    a = MS.attribution([c], 4)
    assert a == {"weights_learning": 0.25, "retrieval_gain": 0.25, "execution_gain": 0.25}
    c2 = {k: v for k, v in c.items() if k != "bare_after"}                    # no retrieval: weights learning == learning
    assert MS.attribution([c2], 4)["retrieval_gain"] == 0.0


def test_compute_ratios_and_matched_reference():
    r = CP.ratios([{"cost": 3, "cost_train": 1, "cost_inference": 2}], [{"cost": 2, "cost_train": 1, "cost_inference": 1}])
    assert r == {"total": 1.5, "train": 1.0, "inference": 2.0, "equal_compute": False}
    assert CP.ratios([{"cost": 1.04}], [{"cost": 1.0}])["equal_compute"]
    m = CP.matched_reference(BASE, 2.6); assert m["execution"]["samples"] == 2 and BASE["execution"]["samples"] == 1
    assert CP.matched_reference(BASE, 1.3) is None and CP.matched_reference(BASE, 40)["execution"]["samples"] == 8


class SyntheticWithParts(Synthetic):
    def __call__(self, s, pool, unit, ref=None):
        r = super().__call__(s, pool, unit)
        boost = 0.1 if ref else 0.0
        r["learning"] = min(1.0, r["learning"] + boost)
        r["cost_train"], r["cost_inference"] = 0.5, r["cost"] - 0.5
        r["attribution"] = {"weights_learning": r["learning"] - 0.1 * s["memory"]["retrieve"] / 4, "retrieval_gain": 0.1 * s["memory"]["retrieve"] / 4,
                            "execution_gain": r["performance"] - r["learning"]}
        return r


def test_verifier_compare_reports_compute_attribution_and_references(tmp_path):
    v = Verifier(str(tmp_path / "log.jsonl"), SyntheticWithParts())
    base, ret = copy.deepcopy(BASE), copy.deepcopy(BASE); ret["memory"]["retrieve"] = 8
    out = v.compare({"base": base, "ret": ret, "gated": base}, [["ret", "base"], ["gated", "base"]], 12, refs={"gated": {"answer": {"gate": (0.5, 0.5)}}})
    p = out["pairs"]["ret vs base"]
    assert set(p["compute"]) == {"total", "train", "inference", "equal_compute"} and p["compute"]["equal_compute"] is False
    assert "retrieval adds" in p["source_of_gain"] and any("compute-matched" in x for x in p["source_of_gain"])
    q = out["pairs"]["gated vs base"]
    assert q["change"]["learning"][0] > 0.05                                   # the reference mechanism was actually applied
    again = v.compare({"base": base, "ret": ret, "gated": base}, [["ret", "base"], ["gated", "base"]], 12, refs={"gated": {"answer": {"gate": (0.5, 0.5)}}})
    assert again["units"] == out["units"]                                       # same frozen comparison returns to the same streams


def test_attribute_labels():
    up, flat = [0.1] * 10, [0.0, 0.01, -0.01] * 4
    lab = attribute({"weights_learning": flat, "retrieval_gain": up, "execution_gain": flat}, {"learning": up}, {"total": 1.0, "equal_compute": True})
    assert "retrieval adds" in lab and "learning gain not in the weights" in lab and not any("compute" in x for x in lab)
