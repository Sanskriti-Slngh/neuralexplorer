"""Admission policies: the immutable rules under which an operator's status may change (docs/UNIFIED_GENERATOR_DESIGN.md §9.3).

A policy is loaded from an experimenter-side JSON file pinned by its sha256. It belongs to no system description, and the generator
has no reference to it. Two kinds:
  HumanApproval        (initial development) every step towards `certified` also needs a signed approval record from the experimenter
  AutomaticAdmission   (later) the registrar decides by fixed criteria on the evidence alone; no human in the loop per operator
Changing the policy means publishing a new policy file (new hash). Nothing here lets a generator choose or alter the policy."""
import hashlib
import json

ORDER = ("proposed", "sandboxed", "practice_passed", "certified")   # the only forward path; `retired` is reachable from any status


class AdmissionError(PermissionError):
    pass


def _need(evidence, *keys):
    miss = [k for k in keys if evidence.get(k) is not True]
    if miss:
        raise AdmissionError(f"missing or failed evidence: {miss}")


class Policy:
    kind = "base"

    def __init__(self, rules):
        self.rules = dict(rules)

    def check(self, current, new, evidence, approval=None):
        if new == "retired":
            return                                   # retiring (rollback) is always allowed; it only removes availability
        if current not in ORDER or new not in ORDER or ORDER.index(new) != ORDER.index(current) + 1:
            raise AdmissionError(f"{current} -> {new} is not a forward step")
        if new == "sandboxed":
            _need(evidence, "static_checks_passed", "tests_passed", "resource_bounds_declared", "reversible_checked", "isolation_checked")
        elif new == "practice_passed":
            _need(evidence, "practice_only_data")
            if not evidence.get("practice_gain", -1) > self.rules.get("min_practice_gain", 0.0):
                raise AdmissionError("practice gain below the policy's minimum")
        elif new == "certified":
            _need(evidence, "verifier_certified", "resource_bounds_respected", "rollback_exact")


class HumanApproval(Policy):
    kind = "human_approval"

    def check(self, current, new, evidence, approval=None):
        super().check(current, new, evidence, approval)
        if new != "retired" and not (approval and approval.get("approver") and approval.get("operator") == evidence.get("operator") and approval.get("to") == new):
            raise AdmissionError("this policy needs an experimenter approval record for every forward step")


class AutomaticAdmission(Policy):
    kind = "automatic"


KINDS = {"human_approval": HumanApproval, "automatic": AutomaticAdmission}


def load_policy(path, sha256):
    raw = open(path, "rb").read()
    if hashlib.sha256(raw).hexdigest() != sha256:
        raise AdmissionError("admission policy file does not match its pinned hash")
    d = json.loads(raw)
    if d.get("kind") not in KINDS:
        raise AdmissionError(f"unknown policy kind {d.get('kind')!r}")
    return KINDS[d["kind"]](d.get("rules", {}))


DEVELOPMENT = HumanApproval({"min_practice_gain": 0.0})   # the default while the architecture is being built
