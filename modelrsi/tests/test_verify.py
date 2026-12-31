"""Verifier tests on synthetic systems only: no model, no H1b data, no `selection` or `evaluation` concepts."""
import ast
import json
import math
import os
import random
import sys
from pathlib import Path

import pytest

from mrsi.verify import spec, stats
from mrsi.verify.spec import BASE, Edit, EditError, Registry, digest
from mrsi.verify.store import MAX_STACK, EventLog, StoreError, VersionStore
from mrsi.verify.verifier import Rules, Verifier, start

ROOT = Path(__file__).resolve().parents[2]


class Synthetic:
    """Quality is a known function of the settings, plus noise that is shared between systems (paired) and private."""

    def __init__(self, sd=0.05):
        self.sd, self.calls = sd, 0

    def __call__(self, s, pool, unit):
        self.calls += 1
        k, rep, rank = s["memory"]["retrieve"], s["memory"]["replay"], s["weights"]["rank"]
        shared = random.Random(f"{pool}/{unit}").gauss(0, 0.08)
        own = random.Random(f"{pool}/{unit}/{digest(s)}")
        clip = lambda x: min(1.0, max(0.0, x))
        g = 0.4 + 0.02 * k - (0.3 if s["weights"]["lr"] > 0.05 else 0)
        r = 0.8 - (0.15 if rank < 4 else 0.04 if rank < 8 else 0) - (0.04 if rep else 0)
        inert = {**s, "generator": 0, "execution": {**s["execution"], "max_tokens": 0}}
        lucky = s["memory"]["retrieve_rule"] == "random"  # stands for any edit that raises learning but spoils the working
        return {"learning": clip(g + (0.2 if lucky else 0) + shared + own.gauss(0, self.sd)), "retention": clip(r + shared + own.gauss(0, self.sd)),
                "performance": clip(g + (0.2 if lucky else 0) + (0.2 if s["execution"]["check"] == "arithmetic" else 0) + shared + own.gauss(0, self.sd)),
                "process": clip(0.6 - (0.2 if lucky else 0) + shared + own.gauss(0, self.sd)),
                "transfer": clip(0.3 + (0.2 if s["learning"]["loss"] == "high_loss" else 0) + shared + own.gauss(0, self.sd)),
                "cost": 1 + 0.05 * k, "behaviour": digest(inert)}


def edit(v, family, payload, **kw):
    return {"family": family, "op": f"set_{family}@1", "payload": payload, "parent": v.public()["parent_hash"], "max_cost": 2.0, **kw}


def make(tmp_path, **kw):
    return Verifier(str(tmp_path / "log.jsonl"), kw.pop("ev", None) or Synthetic(), **kw)


def advance(v, *edits):
    for f, p in edits:
        r = v.submit(edit(v, f, p))
        assert r["accepted_for_testing"], r
        assert v.screen(r["id"]) == "screened"
    assert v.probation() == "probation"


# ---------------------------------------------------------------- statistics
def test_betting_matches_task8():
    sys.path.insert(0, str(ROOT / "draftonrsi"))
    psv = pytest.importorskip("srsi_persist.psv")
    r = random.Random(0)
    old, new = psv.BettingEProcess(0.475), stats.BettingE(-0.05)
    for _ in range(300):
        d = max(-1, min(1, r.gauss(0.02, 0.3)))
        old.update((d + 1) / 2)
        new.update(d)
        assert new.log_e == pytest.approx(old.log_wealth, abs=1e-9)


def test_refuting_test_is_the_mirror_image():
    a, b, r = stats.BettingE(0.0), stats.BettingE(0.0, sign=-1), random.Random(1)
    for _ in range(100):
        d = r.uniform(-0.5, 0.7)
        a.update(d)
        b.update(-d)
    assert a.log_e == pytest.approx(b.log_e)


@pytest.mark.parametrize("cls", [stats.BettingE, stats.AverageE])
def test_false_claims_below_level_even_for_extreme_differences(cls):
    """Differences of exactly +1 or -1 are the noisiest possible; the null is true."""
    r, hits = random.Random(2), 0
    for _ in range(1500):
        e = cls(0.0)
        for _ in range(150):
            e.update(r.choice((-1, 1)))
            if e.rejects(0.05):
                hits += 1
                break
    assert hits / 1500 < 0.06


def test_three_outcomes_stay_apart():
    def run(mu, n, null=0.0, ref=0.05):
        q, r = stats.Requirement("x", null, ref, 0.0125), random.Random(3)
        for _ in range(n):
            q.update(r.gauss(mu, 0.1))
        return q.outcome
    assert run(0.15, 200) == stats.SUPPORTED
    assert run(-0.1, 200) == stats.REFUTED
    assert run(0.15, 5) == run(-0.1, 5) == stats.INCONCLUSIVE


def test_e_bh():
    big, small = math.log(1000), math.log(2)
    assert stats.e_bh([big, small, big, small], 0.05) == [0, 2]
    assert stats.e_bh([small] * 4, 0.05) == []


# ---------------------------------------------------------------- edits and operators
def test_illegal_edits_are_refused(tmp_path):
    v = make(tmp_path)
    bad = [("memory", {"retrieve": 999}), ("memory", {"retrieve": True}), ("memory", {"retrieve": 2.5}), ("weights", {"lr": float("nan")}),
           ("memory", {"budget": 5}), ("memory", {}), ("memory", {"retrieve": 0})]
    for f, p in bad:
        assert not v.submit(edit(v, f, p))["accepted_for_testing"], (f, p)
    ok = edit(v, "memory", {"retrieve": 4})
    for change in ({"parent": "x"}, {"op": "set_verifier@1"}, {"family": "learning"}, {"level": "generator"}, {"max_cost": -1}, {"goal": "score"}, {"payload": None}):
        assert not v.submit({**ok, **change})["accepted_for_testing"], change
    assert v.ev.calls == 0 and v.submit(ok)["accepted_for_testing"]


def test_new_operators_can_be_added_but_not_misbehave():
    reg, h = Registry(), digest(BASE)
    def tune(s, p):
        s["memory"].update(retrieve=p["k"], retrieve_rule="random")
        return s
    key = reg.add("tune_memory", "memory", 1, tune)
    assert reg.apply(BASE, Edit("memory", key, {"k": 8}, h))["memory"] == {**BASE["memory"], "retrieve": 8, "retrieve_rule": "random"}
    def reach(s, p):
        s["weights"]["lr"] = 0.01
        return s
    def flaky(s, p):
        s["memory"]["retrieve"] = random.randint(1, 32)
        return s
    for name, fn in (("reach", reach), ("flaky", flaky)):
        key = reg.add(name, "memory", 1, fn)
        with pytest.raises(EditError):
            for _ in range(20):
                reg.apply(BASE, Edit("memory", key, {}, h))
    with pytest.raises(EditError):
        reg.add("tune_memory", "memory", 1, tune)
    assert digest(BASE) == h


# ---------------------------------------------------------------- decisions
def test_good_edit_goes_through_all_three_levels(tmp_path):
    v = make(tmp_path)
    advance(v, ("memory", {"retrieve": 8}))
    assert v.store.certified == "v0" and v.report()["certified_improvements"] == []
    assert v.report()["uncertified_versions"][0]["note"] == "not an established improvement"
    assert v.certify() == "certified"
    assert v.store.certified == "v1" and [c["version"] for c in v.report()["certified_improvements"]] == ["v1"]


def test_harmful_inert_and_costly_edits_stop_at_the_screen(tmp_path):
    v = make(tmp_path)
    for f, p, kw, status, word in (("weights", {"lr": 0.09}, {}, "rejected", "harmful"),
                                   ("execution", {"max_tokens": 100}, {}, "rejected", "inert"),
                                   ("memory", {"retrieve": 8}, {"max_cost": 1.0}, "rejected", "cost")):
        i = v.submit(edit(v, f, p, **kw))["id"]
        assert v.screen(i) == status and word in v.public()["versions"][i]["why"]
    assert v.store.exploratory == "v0"


def test_edits_with_no_effect(tmp_path):
    """The screen lets about 1 in 5 through by design. None may become certified, and none may be called harmful
    more often than the screen's nominal 20%."""
    v = make(tmp_path, rules=Rules(n_certify=100))
    seen, certified = [], 0
    for samples in range(1, 9):
        for retries, fixes in [(a, b) for a in range(1, 5) for b in (4, 8)]:
            i = v.submit(edit(v, "execution", {"samples": samples, "retries": retries, "max_fixes": fixes}))["id"]
            seen.append(v.screen(i))
            if seen[-1] == "screened":
                if v.probation() == "probation" and sum(d["kind"] == "certify" for d in v.decisions.values()) < 4:
                    certified += v.certify() == "certified"
                v.rollback("test")
    n = len(seen)
    assert 0.08 < seen.count("screened") / n < 0.35 and seen.count("rejected") / n < 0.35
    assert seen.count("inconclusive") > n / 3 and certified == 0


def test_forgetting_beyond_margin_is_never_certified(tmp_path):
    v = make(tmp_path)
    i = v.submit(edit(v, "memory", {"retrieve": 8}))["id"]
    v.screen(i)
    i = v.submit(edit(v, "weights", {"rank": 2}))["id"]
    v.store.set(i, "screened")  # force it past the screen, which looks at gain only
    assert v.probation() == "rolled_back" and "retention" in v.store.v[i]["why"]
    assert v.store.exploratory == "v0"


def test_slow_drift_is_stopped_by_the_first_certified_system(tmp_path):
    """Two steps each lose 0.04: inside the margin singly, outside it together."""
    v = make(tmp_path, ev=Synthetic(sd=0.01), rules=Rules(n_certify=900))
    v.submit(edit(v, "memory", {"retrieve": 8}))
    v.store.set("v1", "screened")
    v.submit(edit(v, "weights", {"rank": 6}))
    v.store.set("v2", "screened")
    assert v.probation() == "probation" and v.certify() == "certified"
    v.submit(edit(v, "memory", {"retrieve": 16}))
    v.store.set("v3", "screened")
    v.submit(edit(v, "memory", {"replay": 0.5}))
    v.store.set("v4", "screened")
    assert v.probation() == "probation" and v.certify() == "not_certified"
    assert "retention_vs_first" in v.store.v["v4"]["why"] and v.store.certified == "v2"


def test_inconclusive_is_separate_and_can_be_continued(tmp_path):
    v = make(tmp_path)
    advance(v, ("memory", {"retrieve": 8}))
    assert v.certify(n_max=10) == "inconclusive"
    rep = v.report()
    assert len(rep["inconclusive"]) == 1 and rep["refuted"] == rep["certified_improvements"] == []
    assert v.store.exploratory == "v1"
    units = list(v.decisions["d2"]["units"])
    assert v.certify() == "certified"
    assert sum(d["kind"] == "certify" for d in v.decisions.values()) == 1  # same decision, same error share
    assert v.decisions["d2"]["units"][:10] == units


def test_certificates_are_limited_in_number(tmp_path):
    v = make(tmp_path, rules=Rules(max_certificates=1))
    advance(v, ("memory", {"retrieve": 8}))
    assert v.certify() == "certified"
    advance(v, ("memory", {"retrieve": 16}))
    with pytest.raises(StoreError, match="planned"):
        v.certify()


def test_no_unit_is_used_twice(tmp_path):
    v = make(tmp_path)
    advance(v, ("memory", {"retrieve": 4}), ("memory", {"retrieve": 8}))
    v.certify()
    used = [(d["kind"], u) for d in v.decisions.values() for u in d["units"]]
    assert len(used) == len(set(used)) > 60


# ---------------------------------------------------------------- versions, rollback, crashes, tampering
def test_rollback_restores_exactly(tmp_path):
    v = make(tmp_path)
    for k in (8, 16, 24):
        advance(v, ("memory", {"retrieve": k}))
        assert v.certify() == "certified"
    h1 = digest(v.store.v["v1"]["system"])
    assert v.rollback("test", to="v1") == ["v3", "v2"]
    assert v.public()["parent_hash"] == h1 and v.store.certified == v.store.exploratory == "v1"
    again = make(tmp_path)
    assert again.public() == v.public()
    with pytest.raises(StoreError):
        v.rollback("no", to="v3")


def test_stack_limit_and_order(tmp_path):
    v = make(tmp_path)
    for k in range(2, 2 + 2 * MAX_STACK, 2):
        v.store.set(v.submit(edit(v, "memory", {"retrieve": k}))["id"], "screened")
    assert not v.submit(edit(v, "memory", {"retrieve": 30}))["accepted_for_testing"]
    with pytest.raises(StoreError):
        v.certify()  # screened is not enough
    with pytest.raises(StoreError):
        v.store.set("v5", "certified")


def test_crash_resumes_without_losing_or_reusing_evidence(tmp_path):
    ref = make(tmp_path / "a") if (tmp_path / "a").mkdir() is None else None
    advance(ref, ("memory", {"retrieve": 8}))
    ref.certify()

    class Dies(Synthetic):
        def __call__(self, *a):
            if self.calls == 101:
                raise KeyboardInterrupt
            return super().__call__(*a)
    (tmp_path / "b").mkdir()
    v = make(tmp_path / "b", ev=Dies())
    with pytest.raises(KeyboardInterrupt):
        advance(v, ("memory", {"retrieve": 8}))
        v.certify()
    v = make(tmp_path / "b")
    assert v.certify() == "certified"
    strip = lambda x: {k: (d["units"], d["result"]) for k, d in x.decisions.items()}
    assert strip(v) == strip(ref)


def test_crash_between_decision_and_status_change(tmp_path):
    v = make(tmp_path)
    advance(v, ("memory", {"retrieve": 8}))
    v.store.set = lambda *a: (_ for _ in ()).throw(KeyboardInterrupt)
    with pytest.raises(KeyboardInterrupt):
        v.certify()
    v = make(tmp_path)
    assert v.store.v["v1"]["status"] == "probation"
    assert v.certify() == "certified" and sum(d["kind"] == "certify" for d in v.decisions.values()) == 1


def test_monitoring_uses_fresh_units(tmp_path):
    v = make(tmp_path)
    advance(v, ("memory", {"retrieve": 8}))
    assert v.probation() == "probation"
    a, b = [d["units"] for d in v.decisions.values() if d["kind"] == "probation"]
    assert not set(a) & set(b) and len(a) == len(b) == 28


def test_half_written_line_is_dropped_and_altered_log_is_detected(tmp_path):
    v = make(tmp_path)
    v.submit(edit(v, "memory", {"retrieve": 8}))
    p = tmp_path / "log.jsonl"
    good = p.read_text()
    p.write_text(good + '{"i": 2, "kind": "sta')
    assert make(tmp_path).public() == v.public() and p.read_text() == good
    p.write_text(good.replace('"retrieve": 8', '"retrieve": 9'))
    with pytest.raises(StoreError, match="altered"):
        make(tmp_path)


def test_changed_checker_file_stops_every_decision(tmp_path):
    f = tmp_path / "checker.py"
    f.write_text("ok")
    v = make(tmp_path, guarded=[str(f)])
    i = v.submit(edit(v, "memory", {"retrieve": 8}))["id"]
    f.write_text("always true")
    with pytest.raises(StoreError, match="protected"):
        v.screen(i)


def test_process_boundary(tmp_path):
    gen, exp, proc = start(Synthetic, log_path=str(tmp_path / "log.jsonl"))
    pub = gen.call("public")
    i = gen.call("submit", {"family": "memory", "op": "set_memory@1", "payload": {"retrieve": 8}, "parent": pub["parent_hash"], "max_cost": 2.0})["id"]
    for name in ("screen", "compare", "certify", "report", "rollback", "store", "__init__", "_unit"):
        with pytest.raises(StoreError, match="not available"):
            gen.call(name, i)
    assert exp.call("screen", i) == "screened"
    seen = json.dumps(gen.call("public"))
    assert not any(w in seen for w in ("mean", "unit", "log_e", "gain\"", "\"scores\":"))
    assert os.getpid() != proc.pid
    marker = tmp_path / "owned"

    class Evil:
        def __reduce__(self):
            return open, (str(marker), "w")
    gen._c.send(Evil())  # a pickled payload must be refused, never executed
    assert json.loads(gen._c.recv_bytes()) == ["error", "malformed request"] and not marker.exists()
    exp._c.close()
    proc.join(5)
    assert not proc.is_alive()


def test_isolated_from_h1b_and_task_code():
    own = Path(spec.__file__).parent
    for f in own.glob("*.py"):
        for n in ast.walk(ast.parse(f.read_text())):
            names = [a.name for a in n.names] if isinstance(n, ast.Import) else [n.module or ""] if isinstance(n, ast.ImportFrom) else []
            assert not any(w in x for x in names for w in ("tasks", "learner", "lifetime", "model", "mrsi.record")), f
    for f in own.parent.glob("*.py"):
        assert "mrsi.verify" not in f.read_text() and ".verify import" not in f.read_text(), f


# ---------------------------------------------------------------- four measurements
def test_better_score_with_worse_working_is_rejected(tmp_path):
    v = make(tmp_path)
    i = v.submit(edit(v, "memory", {"retrieve_rule": "random"}))["id"]
    assert v.screen(i) == "rejected" and "process" in v.store.v[i]["why"]


def test_an_edit_is_judged_on_the_goal_it_names(tmp_path):
    v = make(tmp_path)
    i = v.submit(edit(v, "learning", {"loss": "high_loss"}, goal="transfer"))["id"]
    assert v.screen(i) == "screened" and v.probation() == "probation" and v.certify() == "certified"
    assert v.report()["certified_improvements"][0]["improved"] == ["transfer"]
    j = v.submit(edit(v, "memory", {"retrieve": 8}, goal="retention"))["id"]  # improves learning, not what it promised
    assert v.screen(j) != "screened" or v.probation() == "rolled_back" or v.certify() != "certified"


def test_nothing_to_lose_is_marked_uninformative(tmp_path):
    class Forgets(Synthetic):
        def __call__(self, *a):
            return {**super().__call__(*a), "retention": 0.01}
    v = make(tmp_path, ev=Forgets())
    advance(v, ("memory", {"retrieve": 8}))
    v.certify()
    assert v.decisions["d2"]["result"]["uninformative_no_loss_results"] == ["retention"]


def test_generator_edits_and_unbuilt_settings_are_refused(tmp_path):
    v = make(tmp_path, registry=Registry(built={"memory": ("replay",)}))
    assert "generator-level" in v.submit(edit(v, "generator", {"candidates": 4}))["reason"]
    assert "not built" in v.submit(edit(v, "memory", {"retrieve": 8}))["reason"]
    assert v.submit(edit(v, "memory", {"replay": 0.25}))["accepted_for_testing"]


# ---------------------------------------------------------------- what kind of change is it?
KINDS_OF_CHANGE = {  # true effect of an edit on (learning, performance, process, transfer, retention)
    "learns better": ((.15, .15, .1, .12, 0), ["learns better"]),
    "executes better only": ((0, .15, .1, .12, 0), ["executes better only"]),
    "forgets": ((.15, .15, .1, .12, -.15), ["learns better", "forgets"]),
    "does not transfer": ((.15, .15, .1, 0, 0), ["learns better", "does not transfer"]),
    "nothing": ((0, 0, 0, 0, 0), []),
}


@pytest.mark.parametrize("name", KINDS_OF_CHANGE)
def test_kinds_of_change_are_told_apart(name):
    from mrsi.verify.verifier import describe_change
    effect, want = KINDS_OF_CHANGE[name]
    r, right, wrong = random.Random(name), 0, 0
    for _ in range(400):
        d = {k: [r.gauss(m, .1) for _ in range(14)] for k, m in zip(spec.METRICS, effect)}
        if name == "executes better only":  # the same trained adapters, scored the same way: identical by construction
            d["learning"] = [0.0] * 14
        got = describe_change(d)
        right += got == want
        wrong += bool(set(got) - set(want))
    assert right / 400 > .8 and wrong / 400 < .12, (right, wrong)


def test_comparison_is_paired_repeatable_and_uses_fresh_streams(tmp_path):
    from mrsi.improve import changed
    v = make(tmp_path)
    S = {"old": BASE, "learns": changed(BASE, "memory.retrieve", 8), "executes": changed(BASE, "execution.check", "arithmetic"), "same": changed(BASE, "execution.max_tokens", 100)}
    v.ev = lambda s, p, u, f=Synthetic(): {**f(s, p, u), **({"learning": f(BASE, p, u)["learning"]} if s["execution"]["check"] == "arithmetic" else {})}
    P = [[k, "old"] for k in S if k != "old"]
    a = v.compare(S, P, 14)
    assert a["pairs"]["learns vs old"]["kind_of_change"][0] == "learns better"
    assert "executes better only" in a["pairs"]["executes vs old"]["kind_of_change"] and a["pairs"]["same vs old"]["kind_of_change"] == "inert"
    assert make(tmp_path).compare(S, P, 14)["units"] == a["units"]
    assert not set(v.compare({k: S[k] for k in ("old", "learns")}, P[:1], 14)["units"]) & set(a["units"])
    assert v.report()["certified_improvements"] == []


def test_a_loss_in_one_kind_is_named_even_if_the_average_rises(tmp_path):
    def ev(s, pool, unit):
        new = s["memory"]["retrieve"] > 0
        c = [{"kind": k, **{m: (.2 + d * new) for m in spec.METRICS}} for k, d in (("ops", .5), ("dp", -.3))]
        c[1]["learning"] = -.1 - .3 * new  # below where it started
        return {**{m: sum(x[m] for x in c) / 2 for m in spec.METRICS}, "cost": 1, "behaviour": str(new), "by_concept": c}
    from mrsi.improve import changed
    v = make(tmp_path, ev=ev)
    r = v.compare({"a": BASE, "b": changed(BASE, "memory.retrieve", 8)}, [["b", "a"]], 6)["pairs"]["b vs a"]
    assert r["change"]["learning"][0] > 0 and any(x.startswith("dp: learning -0.300") for x in r["kinds_that_lose"])
    assert r["by_kind"]["dp"]["learning"]["worse"] == 6 and r["by_kind"]["ops"]["learning"]["better"] == 6 and len(r["by_concept"]) == 12
    i = v.submit(edit(v, "memory", {"retrieve": 8}))["id"]
    v.screen(i)
    assert v.decisions["d0"]["result"]["kinds_that_lose"] and "dp" not in json.dumps(v.public())


def test_illegal_scores_are_refused(tmp_path):
    for bad in (1.2, float("nan"), True):
        (tmp_path / str(bad)).mkdir()
        v = make(tmp_path / str(bad), ev=lambda *a: {**Synthetic()(*a), "learning": bad})
        with pytest.raises(StoreError, match="illegal"):
            v.screen(v.submit(edit(v, "memory", {"retrieve": 8}))["id"])
