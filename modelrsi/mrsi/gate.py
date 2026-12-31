"""Launch gates. Every experiment directory holds gate.json, written before it runs:

  {"requires": ["env_v2/difficulty", ...], "why": "..."}     may be an empty list for a stand-alone component experiment

A prerequisite counts only if its verdict.json says passed AND its preregistration is unchanged since the verdict. The check happens inside the
experiment script, before any model is loaded, so no shell command, chain or typo can skip it. There is no override flag."""
import hashlib
import json
import os

ROOT = os.path.join(os.path.dirname(__file__), "../../results/modelrsi")


class Blocked(SystemExit):
    def __init__(self, why):
        super().__init__(f"BLOCKED: {why}")


def _sha(path):
    return hashlib.sha256(open(path, "rb").read()).hexdigest()


def record_verdict(name, criteria, root=ROOT):
    """criteria: {name: bool}. A verdict is written once. A different second verdict is an error, never an update."""
    d = os.path.join(root, name)
    v = {"passed": bool(criteria) and all(x is True for x in criteria.values()), "criteria": criteria, "prereg_sha256": _sha(f"{d}/PREREG.md")}
    p = f"{d}/verdict.json"
    if os.path.exists(p) and json.load(open(p)) != v:
        raise Blocked(f"{name} already has another verdict; verdicts are not rewritten")
    json.dump(v, open(p, "w"), indent=1)
    return v["passed"]


def open_experiment(name, root=ROOT):
    """Call first in every script that uses the GPU."""
    d = os.path.join(root, name)
    for f in ("PREREG.md", "gate.json"):
        if not os.path.exists(f"{d}/{f}"):
            raise Blocked(f"{name} has no {f}")
    g = json.load(open(f"{d}/gate.json"))
    if not isinstance(g.get("requires"), list) or not g.get("why"):
        raise Blocked(f"{name}: gate.json must list its prerequisites and say why")
    for r in g["requires"]:
        p = os.path.join(root, r)
        if not os.path.exists(f"{p}/verdict.json"):
            raise Blocked(f"{name} needs {r}, which has no verdict")
        v = json.load(open(f"{p}/verdict.json"))
        if v.get("passed") is not True:
            raise Blocked(f"{name} needs {r}, which failed {[k for k, x in v['criteria'].items() if x is not True]}")
        if v["prereg_sha256"] != _sha(f"{p}/PREREG.md"):
            raise Blocked(f"{r}: preregistration changed after its verdict")
    return d
