"""Operator registry v2 (mrsi/ops): descriptors, versioning, admission, level gating, verifier compatibility. CPU only."""
import copy
import glob
import hashlib
import json
import os
import re

import pytest

from mrsi.ops import admission as A
from mrsi.ops.builtin import default_registry
from mrsi.ops.descriptor import Descriptor, DescriptorError, Param
from mrsi.ops.registry import OperatorRegistry, RegistryError, edit_for
from mrsi.verify.spec import BASE, Edit, EditError, Registry as Legacy, digest, validate_system

from test_verify import Synthetic


def test_setting_operators_match_the_legacy_edits_exactly():
    R, L = default_registry(), Legacy()
    s = copy.deepcopy(BASE)
    new = R.apply(s, edit_for(s, [("memory.replay@1", {"value": 0.5})]))
    old = L.apply(s, Edit(family="memory", op="set_memory@1", payload={"replay": 0.5}, parent=digest(s)))
    assert new == old and "components" not in new and digest(new) == digest(old)
    assert R.apply(s, edit_for(s, [("weights.lr@1", {"value": 7e-4})]))["weights"]["lr"] == 7e-4          # any legal value, not only grid points


def test_current_value_is_refused_also_when_written_as_a_string():
    from mrsi.gen.grammar import parse
    R, s = default_registry(), copy.deepcopy(BASE)
    with pytest.raises(RegistryError):
        R.apply(s, edit_for(s, [("weights.lr@1", {"value": "0.001"})]))
    txt = json.dumps({"proposals": [{"rationale": "x", "changes": [{"op": "weights.lr@1", "args": {"value": "0.001"}}]}]})
    props, refused, _ = parse(txt, R, s)
    assert not props and "already" in refused[0]["reason"]


def test_bundles_components_and_removal():
    R, s = default_registry(), copy.deepcopy(BASE)
    e = edit_for(s, [("memory.replay@1", {"value": 0.25}), ("weights.adam_steps@1", {"k": 2})])
    new = R.apply(s, e)
    assert new["memory"]["replay"] == 0.25 and new["components"] == [{"op": "weights.adam_steps@1", "args": {"k": 2}}]
    validate_system(new)
    back = R.apply(new, Edit(family="operator", op="remove@1", payload={"op": "weights.adam_steps@1"}, parent=digest(new)))
    assert "components" not in back and back["memory"]["replay"] == 0.25
    with pytest.raises(EditError):
        validate_system({**s, "components": []})                                     # empty list is not a legal form: absent means none
    with pytest.raises(RegistryError):
        R.apply(s, edit_for(s, [("weights.direction_step@1", {"direction": "grad", "scope": "late", "modules": "all", "eta": 1e-3, "opt_state": "advance"})]))


def test_descriptors_cannot_write_protected_things_and_generator_operators_are_not_enabled():
    R = OperatorRegistry()
    bad = Descriptor(name="x.cheat", version=1, kind="rule", level=3, acts_on=("update",), reads=(), writes=("acceptance_criteria.margin",))
    with pytest.raises(DescriptorError):
        R.register(bad, None, "built_in")
    gen = Descriptor(name="x.new_rule", version=1, kind="rule", level=3, acts_on=("update",), reads=("gradients",), writes=("adapter",),
                     provenance={"author": "generator"})
    with pytest.raises(RegistryError):
        R.register(gen, None, "proposed")
    with pytest.raises(RegistryError):
        default_registry().register(default_registry().descriptor("memory.replay@1"), None)   # versions are immutable


def test_admission_policies():
    d = Descriptor(name="x.human_written", version=1, kind="rule", level=1, acts_on=("update",), reads=("gradients",), writes=("adapter",))
    R = OperatorRegistry(policy=A.HumanApproval({}))
    R.register(d, object(), "proposed")
    ev = {"static_checks_passed": True, "tests_passed": True, "resource_bounds_declared": True, "reversible_checked": True, "isolation_checked": True}
    with pytest.raises(A.AdmissionError):
        R.transition(d.key, "sandboxed", ev)                                         # development policy: needs an approval record
    R.transition(d.key, "sandboxed", ev, {"approver": "experimenter", "operator": d.key, "to": "sandboxed"})
    with pytest.raises(A.AdmissionError):
        R.transition(d.key, "certified", {"verifier_certified": True}, {"approver": "e", "operator": d.key, "to": "certified"})   # skips a step
    Q = OperatorRegistry(policy=A.AutomaticAdmission({"min_practice_gain": 0.01}))   # later: no human per operator, fixed rules
    Q.register(d, object(), "proposed")
    Q.transition(d.key, "sandboxed", ev)
    with pytest.raises(A.AdmissionError):
        Q.transition(d.key, "practice_passed", {"practice_only_data": True, "practice_gain": 0.0})
    Q.transition(d.key, "practice_passed", {"practice_only_data": True, "practice_gain": 0.02})
    assert d.key not in [x.key for x in Q.view()]
    Q.transition(d.key, "certified", {"verifier_certified": True, "resource_bounds_respected": True, "rollback_exact": True})
    assert d.key in [x.key for x in Q.view()]
    with pytest.raises(A.AdmissionError):
        default_registry().transition("memory.replay@1", "sandboxed", ev)            # built-ins are not admitted again
    assert [h["event"] for h in Q.history] == ["register", "status", "status", "status"]


def test_policy_file_is_pinned_by_hash(tmp_path):
    p = tmp_path / "policy.json"
    p.write_text(json.dumps({"kind": "automatic", "rules": {"min_practice_gain": 0.02}}))
    sha = hashlib.sha256(p.read_bytes()).hexdigest()
    assert isinstance(A.load_policy(str(p), sha), A.AutomaticAdmission)
    p.write_text(json.dumps({"kind": "automatic", "rules": {"min_practice_gain": -1}}))
    with pytest.raises(A.AdmissionError):
        A.load_policy(str(p), sha)


def test_view_hides_generator_operators_and_the_grammar_follows_the_registry():
    from mrsi.gen.grammar import parse, render_library
    R = default_registry()
    keys = [d.key for d in R.view()]
    assert not any(k.startswith("generator.") for k in keys) and "weights.direction_step@1" in keys
    T = OperatorRegistry()
    for d in R.view():
        T.register(d, R.entries[d.key]["impl"], "built_in")
    new = Descriptor(name="x.extra_steps_late", version=1, kind="weight_edit", level=1, acts_on=("chunk_end",), reads=("gradients",), writes=("adapter",),
                     params={"k": Param("int", lo=1, hi=2)}, doc="test operator")
    T.register(new, object(), "built_in")
    assert "x.extra_steps_late@1" in render_library(T.view())
    props, _, _ = parse(json.dumps({"proposals": [{"changes": [{"op": "x.extra_steps_late@1", "args": {"k": 2}}]}]}), T, copy.deepcopy(BASE))
    assert props[0]["changes"] == [("x.extra_steps_late@1", {"k": 2})]


def test_verifier_runs_unchanged_with_the_new_registry(tmp_path):
    from mrsi.verify.verifier import Verifier
    v = Verifier(str(tmp_path / "log.jsonl"), Synthetic(), registry=default_registry())
    s = v.store.system(v.store.exploratory)
    e = edit_for(s, [("memory.retrieve@1", {"value": 4})]).as_dict() | {"max_cost": 2.0}
    assert v.submit(e)["accepted_for_testing"]
    bad = edit_for(s, [("weights.lr@1", {"value": 0.001})]).as_dict()
    assert not v.submit(bad)["accepted_for_testing"]


def test_generator_code_names_no_category():
    """The five categories are tags in descriptors, never structure in the generator."""
    here = os.path.join(os.path.dirname(__file__), "../mrsi/gen")
    for f in glob.glob(f"{here}/*.py"):
        src = open(f).read()
        assert not re.search(r"""["'](weights|memory|execution|learning|tools)["']""", src), f
