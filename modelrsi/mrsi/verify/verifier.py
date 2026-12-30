"""The verifier: decides, in its own process, using evidence the proposer never sees.

Three levels: screen (one edit, cheap, no guarantee), probation (a stack, reversible, no guarantee) and certify
(a persistent checkpoint, anytime-valid guarantee). Two ports: the generator's can submit an edit and read public
status; the experimenter's can also start decisions and roll back."""
import hashlib
import json
import math
import multiprocessing as mp
import os
import statistics
from dataclasses import dataclass

from .spec import BASE, Edit, EditError, Registry, digest, validate_system
from .stats import INCONCLUSIVE, REFUTED, SUPPORTED, Requirement
from .store import EventLog, StoreError, VersionStore


@dataclass(frozen=True)
class Rules:
    n_screen: int = 14
    n_probation: int = 28
    n_certify: int = 300
    max_certificates: int = 4       # fixed in advance; each gets alpha / max_certificates
    alpha: float = 0.05
    margin: float = 0.05            # largest acceptable loss of retention
    margin_secondary: float = 0.10  # reported only
    useful: float = 0.05            # gain worth having; "no useful gain" is refuted at this value
    cost_slack: float = 1.05


T80 = {13: 0.870, 27: 0.855}  # one-sided 80% t quantiles


def bound(xs, side):
    """Approximate one-sided 80% bound on the mean."""
    n = len(xs)
    return statistics.mean(xs) + side * T80.get(n - 1, 0.87) * statistics.stdev(xs) / math.sqrt(n)


class Verifier:
    """evaluator(system, pool, unit) -> {"gain": [0,1], "retention": [0,1], "cost": > 0, "behaviour": str}. It must be
    deterministic. Unit numbers only ever increase within a pool, so no unit serves two decisions."""

    def __init__(self, log_path, evaluator, base=BASE, rules=Rules(), registry=None, guarded=()):
        validate_system(base)
        self.log, self.ev, self.rules, self.reg = EventLog(log_path), evaluator, rules, registry or Registry()
        self.guarded = {p: self._sha(p) for p in guarded}
        self.store = VersionStore(self.log, base)
        self.next = {"screen": 0, "probation": 0, "certify": 0}
        self.scores, self.decisions = {}, {}
        for r in self.log.rows:
            d = r["data"]
            if r["kind"] == "open":
                self.decisions[d["id"]] = {**d, "units": [], "result": None}
            elif r["kind"] == "draw":
                self._drew(d)
            elif r["kind"] == "score":
                self.scores[(d["decision"], d["unit"])] = d["values"]
            elif r["kind"] == "close":
                self.decisions[d["id"]]["result"] = d["result"]

    # ---- integrity
    @staticmethod
    def _sha(p):
        return hashlib.sha256(open(p, "rb").read()).hexdigest()

    def _guard(self):
        for p, h in self.guarded.items():
            if self._sha(p) != h:
                raise StoreError(f"protected file changed: {os.path.basename(p)}")

    # ---- generator port
    def submit(self, d):
        """-> {"accepted_for_testing", "id" or "reason"}. Costs no evaluation evidence."""
        try:
            e = Edit.parse(d)
            system = self.reg.apply(self.store.system(self.store.exploratory), e)
            vid = self.store.propose(system, e.as_dict())
        except (EditError, StoreError) as x:
            self.log.append("refused", reason=str(x))
            return {"accepted_for_testing": False, "reason": str(x)}
        return {"accepted_for_testing": True, "id": vid}

    def public(self):
        """All the generator may read: systems, statuses and which requirement failed. No scores, units or bounds."""
        s = self.store
        return {"certified": s.certified, "exploratory": s.exploratory, "parent_hash": digest(s.v[s.exploratory]["system"]),
                "versions": {i: {"system": s.system(i), "status": v["status"], "why": v["why"], "parent": v["parent"]} for i, v in s.v.items()}}

    # ---- evidence
    def _drew(self, d):
        self.decisions[d["decision"]]["units"].append(d["unit"])
        self.next[d["pool"]] = max(self.next[d["pool"]], d["unit"] + 1)

    def _open(self, kind, systems):
        """The same frozen systems always return to the same decision and its evidence: after a crash, or to continue an
        inconclusive certificate at no extra error. Exception: repeating probation on a version already in probation is
        monitoring, and draws fresh units."""
        key = {n: digest(self.store.v[i]["system"]) for n, i in systems.items()}
        for d in self.decisions.values():
            monitoring = (kind == "probation" and d["result"] and d["result"]["outcome"] == "probation"
                          and self.store.v[systems["new"]]["status"] == "probation")
            if d["kind"] == kind and d["ids"] == systems and d["frozen"] == key and not monitoring:
                return d
        if kind == "certify" and sum(d["kind"] == kind for d in self.decisions.values()) >= self.rules.max_certificates:
            raise StoreError("all certificates planned for this experiment have been used")
        d = {"id": f"d{len(self.decisions)}", "kind": kind, "ids": systems, "frozen": key}
        self.log.append("open", **d)
        self.decisions[d["id"]] = {**d, "units": [], "result": None}
        return self.decisions[d["id"]]

    def _unit(self, d, j):
        """Scores for the j-th unit of a decision. The draw is logged BEFORE scoring, so a crash cannot free a unit."""
        self._guard()
        if j == len(d["units"]):
            r = self.log.append("draw", decision=d["id"], pool=d["kind"], unit=self.next[d["kind"]])
            self._drew(r["data"])
        u = d["units"][j]
        if (d["id"], u) not in self.scores:
            vals = {}
            for name, vid in d["ids"].items():
                r = self.ev(self.store.system(vid), d["kind"], u)
                if not all(isinstance(r[k], (int, float)) and 0 <= r[k] <= 1 for k in ("gain", "retention")) or not r["cost"] > 0:
                    raise StoreError("evaluator returned an illegal score")
                vals[name] = r
            self.log.append("score", decision=d["id"], unit=u, values=vals)
            self.scores[(d["id"], u)] = vals
        return self.scores[(d["id"], u)]

    def _close(self, d, result):
        d["result"] = result
        self.log.append("close", id=d["id"], result=result)

    @staticmethod
    def _diff(v, key, ref):
        return v["new"][key] - v[ref][key]

    def _cost_ok(self, vs, vids):
        """Measured compute against the reference, limited by the product of what the edits declared."""
        lim = math.prod(self.store.v[i]["edit"]["max_cost"] for i in vids)
        return sum(v["new"]["cost"] for v in vs) <= lim * self.rules.cost_slack * sum(v["old"]["cost"] for v in vs)

    # ---- experimenter port
    def screen(self, vid):
        s = self.store
        if s.v[vid]["status"] != "candidate":
            raise StoreError(f"{vid} is not a candidate")
        if s.v[vid]["parent"] != s.exploratory:
            s.set(vid, "rejected", "parent is no longer current")
            return "rejected"
        d = self._open("screen", {"new": vid, "old": s.v[vid]["parent"]})
        vs = [self._unit(d, j) for j in range(self.rules.n_screen)]
        g = [self._diff(v, "gain", "old") for v in vs]
        if all(v["new"]["behaviour"] == v["old"]["behaviour"] for v in vs):
            status, why = "rejected", "inert: the edit changed no behaviour"
        elif not self._cost_ok(vs, [vid]):
            status, why = "rejected", "cost above the declared limit"
        elif bound(g, -1) > 0:
            status, why = "screened", ""
        elif bound(g, +1) < 0:
            status, why = "rejected", "gain: looks harmful"
        else:
            status, why = "inconclusive", "gain: no clear difference"
        self._close(d, {"outcome": status, "why": why, "mean_gain": statistics.mean(g)})
        s.set(vid, status, why)
        return status

    def probation(self):
        """Fresh check of the whole uncertified stack against the certified system. Harm triggers a rollback."""
        s = self.store
        if not s.stack():
            raise StoreError("nothing is on probation")
        head = s.exploratory
        d = self._open("probation", {"new": head, "old": s.certified})
        vs = [self._unit(d, j) for j in range(self.rules.n_probation)]
        g, r = [self._diff(v, "gain", "old") for v in vs], [self._diff(v, "retention", "old") for v in vs]
        why = ("gain: no longer positive" if statistics.mean(g) <= 0 else
               "retention: loss beyond the margin" if bound(r, +1) < -self.rules.margin else
               "cost above the declared limit" if not self._cost_ok(vs, s.stack()) else "")
        self._close(d, {"outcome": "rolled_back" if why else "probation", "why": why, "mean_gain": statistics.mean(g),
                        "mean_retention": statistics.mean(r)})
        if why:
            s.rollback(why)
            return "rolled_back"
        if s.v[head]["status"] == "screened":
            s.set(head, "probation")
        return "probation"

    def certify(self, n_max=None):
        """Gain > 0, retention loss < margin against the previous AND the first certified system, cost within limit."""
        s, R = self.store, self.rules
        head = s.exploratory
        if s.v[head]["status"] != "probation":
            raise StoreError("only a version that passed probation can be certified")
        ids = {"new": head, "old": s.certified}
        if s.certified != "v0":
            ids["first"] = "v0"
        d, a = self._open("certify", ids), R.alpha / R.max_certificates
        req = {"gain": Requirement("gain", 0.0, R.useful, a), "retention": Requirement("retention", -R.margin, -R.margin, a)}
        if "first" in ids:
            req["retention_vs_first"] = Requirement("retention_vs_first", -R.margin, -R.margin, a)
        second = Requirement("secondary", -R.margin_secondary, -R.margin_secondary, a)
        vs, j, limit = [], 0, max(n_max or R.n_certify, len(d["units"]))
        while j < limit:
            v = self._unit(d, j)
            j += 1
            vs.append(v)
            req["gain"].update(self._diff(v, "gain", "old"))
            req["retention"].update(self._diff(v, "retention", "old"))
            second.update(self._diff(v, "retention", "old"))
            if "first" in ids:
                req["retention_vs_first"].update(self._diff(v, "retention", "first"))
            o = [q.outcome for q in req.values()]
            if REFUTED in o or all(x == SUPPORTED for x in o):
                break
        o = {k: q.outcome for k, q in req.items()}
        if REFUTED in o.values():
            outcome, why = "not_certified", ", ".join(k for k, x in o.items() if x == REFUTED) + ": refuted"
        elif not self._cost_ok(vs, s.stack()):
            outcome, why = "not_certified", "cost above the declared limit"
        elif all(x == SUPPORTED for x in o.values()):
            outcome, why = "certified", ""
        else:
            outcome, why = INCONCLUSIVE, ", ".join(k for k, x in o.items() if x == INCONCLUSIVE) + ": inconclusive"
        self._close(d, {"outcome": outcome, "why": why, "pairs": j, "requirements": {k: q.summary() for k, q in req.items()},
                        "secondary_margin_0.10": second.summary()})
        if outcome == "certified":
            s.set(head, "certified")
        elif outcome == "not_certified":
            s.rollback(why)
        return outcome  # inconclusive: stays on probation, may be continued later

    def rollback(self, why, to=None):
        return self.store.rollback(why, to)

    def report(self):
        """Wording is tied to status. Refuted and inconclusive results are listed apart."""
        s, out = self.store, {"certified_improvements": [], "refuted": [], "inconclusive": [], "uncertified_versions": []}
        for d in self.decisions.values():
            if d["kind"] == "certify" and d["result"]:
                k = {"certified": "certified_improvements", "not_certified": "refuted"}.get(d["result"]["outcome"], "inconclusive")
                out[k].append({"version": d["ids"]["new"], "compared_with": d["ids"]["old"], **d["result"]})
        for i, v in s.v.items():
            if v["status"] not in ("certified", "rejected", "rolled_back"):
                out["uncertified_versions"].append({"version": i, "status": v["status"], "note": "not an established improvement"})
        return out


# ------------------------------------------------------------------ process boundary
# Messages are plain JSON. Connection.send/recv use pickle, which would let a sender run code in the receiver.
def _send(c, obj):
    c.send_bytes(json.dumps(obj, allow_nan=False).encode())


def _recv(c):
    return json.loads(c.recv_bytes(1 << 20))


GENERATOR_CALLS = {"submit", "public"}
EXPERIMENTER_CALLS = GENERATOR_CALLS | {"screen", "probation", "certify", "rollback", "report"}


def _serve(gen, exp, factory, kwargs):
    v = Verifier(evaluator=factory(), **kwargs)
    ports = {gen: GENERATOR_CALLS, exp: EXPERIMENTER_CALLS}
    while ports:
        for c in mp.connection.wait(list(ports)):
            try:
                name, args = _recv(c)
                if not isinstance(name, str) or not isinstance(args, list):
                    raise ValueError
            except (EOFError, OSError):
                if c is exp:
                    return
                del ports[c]
                continue
            except Exception:
                _send(c, ["error", "malformed request"])
                continue
            if name not in ports[c]:
                _send(c, ["error", f"{name!r} is not available on this port"])
                continue
            try:
                _send(c, ["ok", getattr(v, name)(*args)])
            except Exception as x:
                # the generator only learns that its request failed, never an internal message
                _send(c, ["error", str(x) if c is exp else "request failed"])


class Port:
    def __init__(self, conn):
        self._c = conn

    def call(self, name, *args):
        _send(self._c, [name, args])
        kind, val = _recv(self._c)
        if kind == "error":
            raise StoreError(val)
        return val


def start(factory, **kwargs):
    """-> (generator port, experimenter port, process). `factory` builds the evaluator INSIDE the verifier process."""
    ctx = mp.get_context("spawn")
    (g1, g2), (e1, e2) = ctx.Pipe(), ctx.Pipe()
    p = ctx.Process(target=_serve, args=(g2, e2, factory, kwargs), daemon=True)
    p.start()
    g2.close()
    e2.close()
    return Port(g1), Port(e1), p
