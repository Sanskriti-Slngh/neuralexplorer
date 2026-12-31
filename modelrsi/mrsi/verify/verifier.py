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

from .spec import BASE, METRICS, Edit, EditError, Registry, digest, validate_system
from .stats import INCONCLUSIVE, REFUTED, SUPPORTED, Requirement
from .store import EventLog, StoreError, VersionStore


@dataclass(frozen=True)
class Rules:
    n_screen: int = 14
    n_probation: int = 28
    n_certify: int = 300
    max_certificates: int = 4       # fixed in advance; each gets alpha / max_certificates
    alpha: float = 0.05
    margin: float = 0.05            # largest acceptable loss on any measurement
    floor: float = 0.10             # a reference scoring below this has nothing to lose: its no-loss result is marked uninformative
    margin_secondary: float = 0.10  # reported only
    useful: float = 0.05            # gain worth having; "no useful gain" is refuted at this value
    cost_slack: float = 1.05


def _t(q, df):
    """Student t quantile (Cornish-Fisher expansion; within 0.01 for df >= 5 and the levels used here)."""
    z = statistics.NormalDist().inv_cdf(q)
    return z + (z ** 3 + z) / (4 * df) + (5 * z ** 5 + 16 * z ** 3 + 3 * z) / (96 * df ** 2) + (3 * z ** 7 + 19 * z ** 5 + 17 * z ** 3 - 15 * z) / (384 * df ** 3)


def bound(xs, side, level=0.80):
    """Approximate one-sided bound on the mean."""
    n = len(xs)
    return statistics.mean(xs) + side * _t(level, n - 1) * statistics.stdev(xs) / math.sqrt(n)


def describe_change(diffs, margin=0.05, level=0.975):
    """What kind of change is this? diffs: {metric: paired differences}. Approximate one-sided 97.5% bounds; a description, not a certificate.
      learns better          familiar problems, scored with the FIXED answering procedure, improve
      executes better only   the system's own answers improve, but nothing more was learned (within the margin; exact if training is untouched)
      performs better, learning unclear   as above, but the learning difference is too uncertain to call
      forgets                retention falls
      does not transfer      it improves, but shows no gain on unseen structure, and a gain as large as the familiar one is excluded"""
    up = {k: bound(v, -1, level) > 0 for k, v in diffs.items()}
    out, gain = [], "learning" if up["learning"] else "performance"
    if up["learning"]:
        out.append("learns better")
    elif up["performance"]:
        out.append("executes better only" if bound(diffs["learning"], +1, level) < margin else "performs better, learning unclear")
    if bound(diffs["retention"], +1, level) < 0:
        out.append("forgets")
    if up[gain] and not up["transfer"] and bound([t - g for t, g in zip(diffs["transfer"], diffs[gain])], +1, level) < 0:
        out.append("does not transfer")
    return out


def attribute(att, diffs, compute, margin=0.05, level=0.975):
    """Where an improvement comes from (approximate one-sided bounds; a description, not a certificate)."""
    up = lambda x: bound(x, -1, level) > 0
    out = []
    if up(att["weights_learning"]):
        out.append("weights learn better")
    if up(att["retrieval_gain"]):
        out.append("retrieval adds")
    if up(att["execution_gain"]):
        out.append("execution adds")
    if up(diffs["learning"]) and not up(att["weights_learning"]):
        out.append("learning gain not in the weights")
    if out and not compute["equal_compute"]:
        out.append(f"uses {compute['total']:.2f}x compute: compare with a compute-matched reference")
    return out


def by_kind(pairs, margin):
    """pairs: [(new, old)] evaluator results. -> per kind: number of concepts, mean change, how many concepts got worse or better by more than the
    margin; and every concept separately. Averages can hide a loss; this cannot."""
    each = [{"unit": u, "kind": a["kind"], **{m: None if a[m] is None else round(a[m] - b[m], 4) for m in METRICS}}
            for u, (n, o) in enumerate(pairs) for a, b in zip(n.get("by_concept", ()), o.get("by_concept", ()))]
    out = {}
    for k in sorted({e["kind"] for e in each}):
        out[k] = {}
        for m in METRICS:
            x = [e[m] for e in each if e["kind"] == k and e[m] is not None]
            if x:
                out[k][m] = {"n": len(x), "mean": round(statistics.mean(x), 4), "worse": sum(v < -margin for v in x), "better": sum(v > margin for v in x)}
    return out, each


def losers(kinds, margin):
    return [f"{k}: {m} {v['mean']:+.3f} (n={v['n']})" for k, ms in kinds.items() for m, v in ms.items() if v["mean"] < -margin]


class Verifier:
    """evaluator(system, pool, unit) -> {each of METRICS: in [-1,1], "cost": > 0, "behaviour": str,
    optional "by_concept": [{"kind", each of METRICS or None}]}. Negative values are kept, never clipped.
    It must be deterministic. Scores count validly worked answers, not final answers alone (mrsi/measure.py).
    An edit must improve the measurement it names, and may not lose more than the margin on any other. Unit numbers only ever increase within a pool, so no unit serves two decisions."""

    def __init__(self, log_path, evaluator, base=BASE, rules=Rules(), registry=None, guarded=()):
        validate_system(base)
        self.log, self.ev, self.rules, self.reg = EventLog(log_path), evaluator, rules, registry or Registry()
        self.guarded = {p: self._sha(p) for p in guarded}
        self.store = VersionStore(self.log, base)
        self.next = {"screen": 0, "probation": 0, "certify": 0}
        self.scores, self.decisions, self.comparisons = {}, {}, {}
        for r in self.log.rows:
            d = r["data"]
            if r["kind"] == "open":
                self.decisions[d["id"]] = {**d, "units": [], "result": None}
            elif r["kind"] == "draw":
                self._drew(d)
            elif r["kind"] == "score":
                self.scores[(d["decision"], d["unit"])] = d["values"]
            elif r["kind"] == "compare":
                self.comparisons[d["id"]] = d
                self.next["probation"] = max(self.next["probation"], d["units"][-1] + 1)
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
            if e.family == "generator":  # judged by the edits it later produces, not by task scores
                raise EditError("generator edits need the generator-level test, which is not built yet")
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
                vals[name] = self._legal(r)
            if any(abs(a[k] - b[k]) > 1 + 1e-9 for a in vals.values() for b in vals.values() for k in METRICS):
                raise StoreError("a paired difference left [-1, 1], which the betting test needs")
            self.log.append("score", decision=d["id"], unit=u, values=vals)
            self.scores[(d["id"], u)] = vals
        return self.scores[(d["id"], u)]

    @staticmethod
    def _legal(r):
        if not all(isinstance(r[k], (int, float)) and not isinstance(r[k], bool) and math.isfinite(r[k]) and -1 <= r[k] <= 1 for k in METRICS) or not r["cost"] > 0:
            raise StoreError("evaluator returned an illegal score")
        return r

    def _close(self, d, result):
        d["result"] = result
        self.log.append("close", id=d["id"], result=result)

    @staticmethod
    def _diff(v, key, ref):
        return v["new"][key] - v[ref][key]

    def _means(self, vs):
        return {k: statistics.mean(self._diff(v, k, "old") for v in vs) for k in METRICS}

    def _cost_ok(self, vs, vids):
        """Measured compute against the reference, limited by the product of what the edits declared."""
        lim = math.prod(self.store.v[i]["edit"]["max_cost"] for i in vids)
        return sum(v["new"]["cost"] for v in vs) <= lim * self.rules.cost_slack * sum(v["old"]["cost"] for v in vs)

    def _goals(self, vids):
        return sorted({self.store.v[i]["edit"]["goal"] for i in vids})

    def _harmed(self, vs, goals):
        """Measurements that look worse by more than the margin (approximate, no guarantee)."""
        return [k for k in METRICS if k not in goals and bound([self._diff(v, k, "old") for v in vs], +1) < -self.rules.margin]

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
        goal = s.v[vid]["edit"]["goal"]
        g, harmed = [self._diff(v, goal, "old") for v in vs], self._harmed(vs, [goal])
        if all(v["new"]["behaviour"] == v["old"]["behaviour"] for v in vs):
            status, why = "rejected", "inert: the edit changed no behaviour"
        elif not self._cost_ok(vs, [vid]):
            status, why = "rejected", "cost above the declared limit"
        elif harmed:
            status, why = "rejected", ", ".join(harmed) + ": looks harmful"
        elif bound(g, -1) > 0:
            status, why = "screened", ""
        elif bound(g, +1) < 0:
            status, why = "rejected", f"{goal}: looks harmful"
        else:
            status, why = "inconclusive", f"{goal}: no clear difference"
        kinds, _ = by_kind([(v["new"], v["old"]) for v in vs], self.rules.margin)
        self._close(d, {"outcome": status, "why": why, "goal": goal, "mean_change": self._means(vs), "by_kind": kinds, "kinds_that_lose": losers(kinds, self.rules.margin),
                        "kind_of_change": describe_change({k: [self._diff(v, k, "old") for v in vs] for k in METRICS}, self.rules.margin)})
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
        mean, goals = self._means(vs), self._goals(s.stack())
        flat, harmed = [k for k in goals if mean[k] <= 0], self._harmed(vs, goals)
        why = (", ".join(flat) + ": no longer positive" if flat else
               ", ".join(harmed) + ": loss beyond the margin" if harmed else
               "cost above the declared limit" if not self._cost_ok(vs, s.stack()) else "")
        kinds, _ = by_kind([(v["new"], v["old"]) for v in vs], self.rules.margin)
        self._close(d, {"outcome": "rolled_back" if why else "probation", "why": why, "goals": goals, "mean_change": mean, "by_kind": kinds,
                        "kinds_that_lose": losers(kinds, self.rules.margin),
                        "kind_of_change": describe_change({k: [self._diff(v, k, "old") for v in vs] for k in METRICS}, self.rules.margin)})
        if why:
            s.rollback(why)
            return "rolled_back"
        if s.v[head]["status"] == "screened":
            s.set(head, "probation")
        return "probation"

    def certify(self, n_max=None):
        """Every measurement the stack's edits aim at improves; no other loses more than the margin; nothing has lost more than the
        margin against the FIRST certified system; cost within limit. All must hold, so testing several costs no extra error."""
        s, R = self.store, self.rules
        head = s.exploratory
        if s.v[head]["status"] != "probation":
            raise StoreError("only a version that passed probation can be certified")
        ids = {"new": head, "old": s.certified}
        if s.certified != "v0":
            ids["first"] = "v0"
        d, a = self._open("certify", ids), R.alpha / R.max_certificates
        goals = self._goals(s.stack())
        keep = lambda n: Requirement(n, -R.margin, -R.margin, a)
        req = {k: Requirement(k, 0.0, R.useful, a) if k in goals else keep(k) for k in METRICS}
        if "first" in ids:
            req.update({f"{k}_vs_first": keep(f"{k}_vs_first") for k in METRICS})
        second = Requirement("secondary", -R.margin_secondary, -R.margin_secondary, a)
        vs, j, limit = [], 0, max(n_max or R.n_certify, len(d["units"]))
        while j < limit:
            v = self._unit(d, j)
            j += 1
            vs.append(v)
            for name, q in req.items():
                k, _, first = name.partition("_vs_")
                q.update(self._diff(v, k, first or "old"))
            second.update(self._diff(v, "retention", "old"))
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
        weak = [k for k in METRICS if k not in goals and statistics.mean(v["old"][k] for v in vs) < R.floor]
        kinds, _ = by_kind([(v["new"], v["old"]) for v in vs], R.margin)
        self._close(d, {"outcome": outcome, "why": why, "pairs": j, "by_kind": kinds, "kinds_that_lose": losers(kinds, R.margin), "improved": goals if outcome == "certified" else [],
                        "uninformative_no_loss_results": weak, "mean_change": self._means(vs), "requirements": {k: q.summary() for k, q in req.items()},
                        "secondary_margin_0.10": second.summary()})
        if outcome == "certified":
            s.set(head, "certified")
        elif outcome == "not_certified":
            s.rollback(why)
        return outcome  # inconclusive: stays on probation, may be continued later

    def compare(self, systems, pairs, n, refs=None):
        """Frozen systems, all on the same n fresh streams. pairs: [[new, old], ...]. Certifies nothing. Asking again for the same systems
        returns to the same streams, so a comparison cannot be redrawn until it looks good.
        refs: {name: out-of-menu reference mechanism (mrsi/reference.py)} for systems that are run with one; part of the comparison key.
        Each pair also reports compute (training / inference / total ratio, equal-compute or not) and attribution (weights-only learning,
        retrieval, execution), so that a retrieval or execution gain, or one bought with extra compute, is not read as better learning."""
        refs = refs or {}
        for s in systems.values():
            validate_system(s)
        pairs = [list(p) for p in pairs]
        if n < 5 or not pairs or any(len(p) != 2 or set(p) - set(systems) for p in pairs):
            raise StoreError("a comparison needs known systems and at least 5 streams")
        key = digest([systems, pairs, n] + ([refs] if refs else []))
        if key not in self.comparisons:
            a = self.next["probation"]
            self.log.append("compare", id=key, systems=systems, pairs=pairs, units=list(range(a, a + n)))
            self.comparisons[key] = self.log.rows[-1]["data"]
            self.next["probation"] = a + n
        rows = []
        for u in self.comparisons[key]["units"]:
            self._guard()
            rows.append({k: self._legal(self.ev(s, "probation", u, ref=refs[k]) if k in refs else self.ev(s, "probation", u)) for k, s in systems.items()})
        out = {"units": self.comparisons[key]["units"], "scores": {k: {m: [r[k][m] for r in rows] for m in (*METRICS, "cost")} for k in systems}, "pairs": {}}
        for k, reference in pairs:
            d = {m: [r[k][m] - r[reference][m] for r in rows] for m in METRICS}
            kinds, each = by_kind([(r[k], r[reference]) for r in rows], self.rules.margin)
            out["pairs"][f"{k} vs {reference}"] = {
                "change": {m: [round(f, 4) for f in (statistics.mean(x), bound(x, -1, .975), bound(x, 1, .975))] for m, x in d.items()},
                "kind_of_change": "inert" if all(r[k]["behaviour"] == r[reference]["behaviour"] for r in rows) else describe_change(d, self.rules.margin),
                "by_kind": kinds, "by_concept": each, "kinds_that_lose": losers(kinds, self.rules.margin),
                "cost_ratio": round(sum(r[k]["cost"] for r in rows) / sum(r[reference]["cost"] for r in rows), 3)}
            from .compute import ratios
            cr = ratios([r[k] for r in rows], [r[reference] for r in rows])
            out["pairs"][f"{k} vs {reference}"]["compute"] = {a: (round(b, 3) if isinstance(b, float) else b) for a, b in cr.items()}
            if all("attribution" in r[k] and "attribution" in r[reference] for r in rows):
                att = {m: [r[k]["attribution"][m] - r[reference]["attribution"][m] for r in rows] for m in rows[0][k]["attribution"]}
                out["pairs"][f"{k} vs {reference}"]["attribution_change"] = {m: [round(f, 4) for f in (statistics.mean(x), bound(x, -1, .975), bound(x, 1, .975))] for m, x in att.items()}
                out["pairs"][f"{k} vs {reference}"]["source_of_gain"] = attribute(att, d, cr, self.rules.margin)
        self.log.append("compared", id=key, result=out["pairs"])
        return out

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
EXPERIMENTER_CALLS = GENERATOR_CALLS | {"screen", "probation", "certify", "compare", "rollback", "report"}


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
