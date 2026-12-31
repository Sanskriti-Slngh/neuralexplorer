"""Environment v4 difficulty check (results/modelrsi/env_v4/PREREG.md). Same procedure as the v3 check (scripts/env3_difficulty.py), on tasks4
(v3 without DP), FRESH seeds 1100-1103, cap 2,300 GPU-s. The report adds what the review asked for: lucky answers aggregate / non-code /
per kind, strict-equivalence grading beside exact matching, ceiling vs headroom per kind, assisted vs unassisted execution, graph error
localisation and an exploratory 48-update graph arm. `run` needs the GPU; `report` is CPU only and records the verdict once."""
import collections
import json
import random
import re
import statistics as st
import sys
import time

from mrsi import tasks4 as T
from mrsi.equivalence import grade_equiv
from mrsi.grade1 import grade
from mrsi.record import read

OUT = "../results/modelrsi/env_v4/difficulty"
CAP = 2300
KINDS = [(f, c.kind) for f in T.FAMILIES for c in T.KINDS[f]]
SEEDS = range(1100, 1104)                                   # fresh: v2 and v3 used 1000-1003 (and other namespaces)
JOBS = [(f, k, s) for s in SEEDS for f, k in KINDS]         # 24 preregistered concepts
EXPLORE = [("algo", "graph", 1100), ("algo", "graph", 1101)]  # exploratory: the same graph concepts with 12 updates per chunk (48)
NEED, NEED_EXPLORE = 130, 220


def run():
    from mrsi.gate import open_experiment
    open_experiment("env_v4/difficulty")
    from mrsi.checker import generate_checked
    from mrsi.learner import Learner
    from mrsi.ledger import Ledger, OverBudget, append, rows
    from mrsi.lifetime import Budget, run_lifetime
    from mrsi.model import Reasoner
    from mrsi.record import Recorder
    led = Ledger(f"{OUT}/gpu_ledger.jsonl", CAP)
    led.check()
    R, done = Reasoner(), {r["key"] for r in rows(f"{OUT}/runs.jsonl")}
    for f, k, s in JOBS:
        key = f"{k}_{s}"
        if key in done:
            continue
        led.check(NEED)
        t = time.perf_counter()
        try:
            r = run_lifetime(R, Learner(seed=s), [(f, "train", s, k)], s, recorder=Recorder(f"{OUT}/traces/{key}.jsonl.gz", f"{OUT}/adapters/{key}"), env=T)
            c = T.make_concept(f, "train", s, k)
            _, iid, ood = T.make_data(c, s, 64, 24, 24)
            outs, fixes = generate_checked(R, [e.prompt for e in iid + ood])
            append(f"{OUT}/runs.jsonl", {"key": key, "kind": k, "checked": outs, "checked_ok": [int(c.verify(e, o)) for e, o in zip(iid + ood, outs)], "fixes": fixes, **r})
        finally:
            led.charge(key, time.perf_counter() - t)
    done_x = {r["key"] for r in rows(f"{OUT}/explore_runs.jsonl")}
    for f, k, s in EXPLORE:                                  # exploratory, only after all 24 and only within the cap
        key = f"explore_{k}_{s}_48"
        if key in done_x:
            continue
        try:
            led.check(NEED_EXPLORE)
        except OverBudget as e:
            print("exploratory graph arm stopped:", e)
            break
        t = time.perf_counter()
        try:
            r = run_lifetime(R, Learner(seed=s), [(f, "train", s, k)], s,
                             budget=Budget(updates=12), recorder=Recorder(f"{OUT}/traces_explore/{key}.jsonl.gz"), env=T)
            append(f"{OUT}/explore_runs.jsonl", {"key": key, "kind": k, **r})
        finally:
            led.charge(key, time.perf_counter() - t)
    print("spent", round(led.spent()))


def ci(xs, rnd=random.Random(0), n=4000):
    b = sorted(st.mean(rnd.choices(xs, k=len(xs))) for _ in range(n))
    return [round(st.mean(xs), 3), round(b[int(.025 * n)], 3), round(b[int(.975 * n)], 3)]


def aulc(curve):
    """Mean of the familiar-valid curve over updates 0-24 (trapezoid): learning speed, not final level."""
    xs = sorted(curve)
    return sum((b - a) * (curve[a] + curve[b]) / 2 for a, b in zip(xs, xs[1:])) / (xs[-1] - xs[0])


def graph_errors(ev, outs):
    """First wrong line of each familiar graph answer: wrong node visited, or right node with a waiting list that misses / adds / misorders."""
    c = collections.Counter()
    for e, o in zip(ev, outs):
        if e["structure"] != "iid":
            continue
        got = [l.strip() for l in o.split("###")[0].strip().split("\n") if l.strip()]; ref = [l.strip() for l in e["target"].strip().split("\n")]
        i = next((i for i, (a, b) in enumerate(zip(got, ref)) if a != b), None)
        if i is None:
            c["right" if len(got) == len(ref) else "wrong length"] += 1; continue
        va, vb = re.match(r"visit (\d+)", got[i]), re.match(r"visit (\d+)", ref[i])
        wa, wb = re.search(r"waiting \[(.*)\]", got[i]), re.search(r"waiting \[(.*)\]", ref[i])
        if not (va and vb and wa and wb):
            c["other"] += 1
        elif va[1] != vb[1]:
            c["wrong node visited"] += 1
        else:
            A, B = [x for x in wa[1].split(", ") if x], [x for x in wb[1].split(", ") if x]
            c["waiting: same nodes, wrong order" if sorted(A) == sorted(B) else "waiting: missing node" if set(B) - set(A) and not set(A) - set(B)
              else "waiting: extra node" if set(A) - set(B) and not set(B) - set(A) else "waiting: missing and extra"] += 1
    return dict(c)


def report():
    R = [json.loads(l) for l in open(f"{OUT}/runs.jsonl")]
    assert sorted(r["key"] for r in R) == sorted(f"{k}_{s}" for _, k, s in JOBS), "the report needs all 24 preregistered concepts"
    v = collections.defaultdict(lambda: collections.defaultdict(list))
    luck = collections.defaultdict(collections.Counter)
    graph, curves = [], collections.defaultdict(list)
    for r in R:
        t = read(f"{OUT}/traces/{r['key']}.jsonl.gz")
        ev, E = t[0]["eval"], {x["when"]: x for x in t if x["type"] == "eval"}
        G = {w: [grade(e, o, k) for e, o, k in zip(ev, x["outputs"], x["ok"])] for w, x in E.items()}
        G["checked"] = [grade(e, o, k) for e, o, k in zip(ev, r["checked"], r["checked_ok"])]
        G["equivalent"] = [grade_equiv(e, o, k) for e, o, k in zip(ev, E[24]["outputs"], E[24]["ok"])]
        for g in G[24]:
            L = luck[r["kind"]]
            L["outputs"] += 1; L["right"] += g["answer"]; L["lucky"] += g["answer"] and not g["valid"]; L["invalid"] += not g["valid"]
        for w, g in G.items():
            for m in ("answer", "valid", "steps"):
                for p in ("iid", "pair", "long", "unseen"):
                    x = [float(a[m]) for a, e in zip(g, ev) if e["structure"] == p or (p == "unseen" and e["structure"] != "iid")]
                    if x:
                        v[(w, m, p)][r["kind"]].append(st.mean(x))
        curves[r["kind"]].append({w: st.mean(float(a["valid"]) for a, e in zip(G[w], ev) if e["structure"] == "iid") for w in (0, 6, 12, 18, 24)})
        if r["kind"] == "graph":
            graph.append({"concept": r["key"], "rule": json.loads(t[0]["rule"].split("/graph/")[1]), "familiar_valid_curve": curves["graph"][-1],
                          "first_errors": graph_errors(ev, E[24]["outputs"])})
    mk = lambda *k: {a: round(st.mean(b), 3) for a, b in v[k].items()}
    al = lambda *k: [x for b in v[k].values() for x in b]
    o = {"concepts": len(R), "familiar_valid_curve": {w: ci(al(w, "valid", "iid")) for w in (0, 6, 12, 18, 24)}, "unseen_valid_curve": {w: ci(al(w, "valid", "unseen")) for w in (0, 6, 12, 18, 24)}}
    for n, k in {"familiar valid": (24, "valid", "iid"), "familiar answer": (24, "answer", "iid"), "familiar valid, checked": ("checked", "valid", "iid"), "unseen valid": (24, "valid", "unseen"),
                 "unseen answer": (24, "answer", "unseen"), "unseen valid, checked": ("checked", "valid", "unseen"), "pair valid": (24, "valid", "pair"), "long valid": (24, "valid", "long"),
                 "unseen steps": (24, "steps", "unseen"), "familiar valid, equivalent": ("equivalent", "valid", "iid"), "unseen valid, equivalent": ("equivalent", "valid", "unseen")}.items():
        o[n] = {"mean": ci(al(*k)), **mk(*k)}
    fam, uns, zero = mk(24, "valid", "iid"), mk(24, "valid", "unseen"), st.mean(al(0, "valid", "iid") + al(0, "valid", "unseen"))
    F, U = st.mean(fam.values()), st.mean(uns.values())

    # ---- luck: aggregate (as v3), non-code, per kind; and the luck RATE among wrong working (level-independent)
    tot = lambda ks: [sum(luck[k]["lucky"] for k in ks), sum(luck[k]["right"] for k in ks), sum(luck[k]["invalid"] for k in ks)]
    allk, noncode = list(luck), [k for k in luck if k != "kit"]
    a, nc = tot(allk), tot(noncode)
    o["lucky right answers"] = {
        "aggregate (code included, as v3)": [a[0], a[1], round(a[0] / max(1, a[1]), 3)],
        "non-code": [nc[0], nc[1], round(nc[0] / max(1, nc[1]), 3)],
        "per kind [lucky, right, share]": {k: [luck[k]["lucky"], luck[k]["right"], round(luck[k]["lucky"] / max(1, luck[k]["right"]), 3)] for k in allk},
        "per kind [lucky, wrong working, rate]": {k: [luck[k]["lucky"], luck[k]["invalid"], round(luck[k]["lucky"] / max(1, luck[k]["invalid"]), 3)] for k in noncode},
        "note": "code is graded by running the program, so it cannot have a lucky answer; it is shown in the aggregate only"}
    rate = {k: luck[k]["lucky"] / max(1, luck[k]["invalid"]) for k in noncode}

    # ---- criteria (frozen in PREREG.md; plain, unassisted execution, exact matching)
    o["criteria"] = {"D0": [round(zero, 3), zero <= .05],
                     "D1": [[k for k in fam if fam[k] < .2], sum(x >= .2 for x in fam.values()) >= len(fam) - 1],
                     "D2": [round(F, 3), round(U, 3), F <= .85 and U <= .85],
                     "D3": [[k for k in uns if uns[k] < .05], sum(x >= .05 for x in uns.values()) >= 4],
                     }
    failed_13 = [k for d in ("D1", "D3") if not o["criteria"][d][-1] for k in o["criteria"][d][0]]
    o["criteria"]["D4"] = D4(nc, rate, failed_13)
    o["left out of later decisions"] = sorted(set(failed_13) | set(o["criteria"]["D4"][0]))

    # ---- equivalence (finding 2): would strict-equivalence grading change any criterion or any kind by more than .02?
    fe, ue = mk("equivalent", "valid", "iid"), mk("equivalent", "valid", "unseen")
    eq_fam = sum(x >= .2 for x in fe.values()) >= len(fe) - 1; eq_uns = sum(x >= .05 for x in ue.values()) >= 4
    moved = {k: [round(fe[k] - fam[k], 3), round(ue[k] - uns[k], 3)] for k in fam}
    o["equivalence"] = {"valid gained per kind [familiar, unseen]": moved,
                        "changes a criterion": eq_fam != o["criteria"]["D1"][1] or eq_uns != o["criteria"]["D3"][1],
                        "kind moved by more than .02": [k for k, (x, y) in moved.items() if x > .02 or y > .02]}

    # ---- per-kind suitability (findings 3 and 5)
    o["per kind"] = {}
    for k in fam:
        cv = {w: st.mean(c[w] for c in curves[k]) for w in (0, 6, 12, 18, 24)}
        first = next((w for w in (6, 12, 18, 24) if cv[w] >= .5), None)
        ceiling = fam[k] > .85 or uns[k] > .85
        o["per kind"][k] = {"familiar valid": fam[k], "unseen valid": uns[k],
                            "familiar valid, checked (execution-assisted)": o["familiar valid, checked"][k], "unseen valid, checked (execution-assisted)": o["unseen valid, checked"][k],
                            "learning speed: AULC familiar valid 0-24": round(aulc(cv), 3), "first update with familiar valid >= .5": first, "curve": {w: round(x, 3) for w, x in cv.items()},
                            "final-accuracy headroom": not ceiling,
                            "use": ("learning speed and retention only (final accuracy at ceiling)" if ceiling else "final accuracy, learning speed and retention")}
    from mrsi.checker import first_slip
    slips, wrong = collections.Counter(), collections.Counter()
    for r in R:
        t = read(f"{OUT}/traces/{r['key']}.jsonl.gz"); ev = t[0]["eval"]; last = [x for x in t if x["type"] == "eval" and x["when"] == 24][0]
        for e, out, k in zip(ev, last["outputs"], last["ok"]):
            if e["structure"] != "iid" and not grade(e, out, k)["valid"]:
                wrong[r["kind"]] += 1; slips[r["kind"]] += first_slip(out) is not None
    o["unseen failures that are arithmetic slips"] = {k: [slips[k], wrong[k]] for k in wrong}

    # ---- graph (finding 4): per concept, error localisation; exploratory 48-update arm
    o["graph"] = {"concepts": graph}
    xs = [json.loads(l) for l in open(f"{OUT}/explore_runs.jsonl")] if __import__("os").path.exists(f"{OUT}/explore_runs.jsonl") else []
    arm = []
    for x in xs:
        t = read(f"{OUT}/traces_explore/{x['key']}.jsonl.gz"); ev = t[0]["eval"]
        arm.append({"concept": x["key"], "familiar_valid_curve": {e2["when"]: round(st.mean(float(grade(e, oo, kk)["valid"]) for e, oo, kk in zip(ev, e2["outputs"], e2["ok"]) if e["structure"] == "iid"), 3)
                                                              for e2 in t if e2["type"] == "eval"}})
    o["graph"]["exploratory 48 updates (not a criterion)"] = arm or "not run (cap)"

    # ---- comparisons and every failure, whatever the verdict
    v3 = json.load(open("../results/modelrsi/env_v3/difficulty/report.json"))
    o["v3 [familiar valid, unseen valid]"] = {k: [v3["familiar valid"].get(k), v3["unseen valid"].get(k)] for k in fam}
    o["seconds_per_concept"] = round(st.mean(r["wall_s"] for r in R), 1)
    o["failures"] = {d: x for d, x in o["criteria"].items() if not x[-1]}
    from mrsi.gate import record_verdict
    o["verdict_passed"] = record_verdict("env_v4/difficulty", {d: bool(x[-1]) for d, x in o["criteria"].items()})
    json.dump(o, open(f"{OUT}/report.json", "w"), indent=1)
    for k, x in o.items():
        print(k, json.dumps(x))


def D4(nc, rate, left_out=()):
    """Frozen in PREREG.md (section D4, decided by the user before the check): every non-code kind whose luck rate (right answers among
    outputs with wrong working) exceeds .15 is named and left out; D4 passes if >= 4 kinds with >= 1 per family remain, counting also the
    kinds left out by a failed D1 or D3 (`left_out`). -> [kinds over the limit, rates, passed]"""
    over = sorted(k for k, r in rate.items() if r > .15)
    keep = [c.kind for f in T.FAMILIES for c in T.KINDS[f] if c.kind not in set(over) | set(left_out)]
    fams = {T.BY_KIND[k].family for k in keep}
    return [over, {k: round(r, 3) for k, r in rate.items()}, len(keep) >= 4 and fams == set(T.FAMILIES)]


if __name__ == "__main__":
    {"run": run, "report": report}[sys.argv[1]]()
