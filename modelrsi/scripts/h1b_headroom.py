"""H1b-headroom (docs/H1B_HEADROOM_PLAN.md; results/modelrsi/h1b_headroom/calibration/PREREG.md). Hand-designed systems only; no generator.

  calibrate   GPU. Streams 0 and 1 of the dedicated `headroom` pool (environment v4, Amendment 1), every cell. Gate: env_v4/difficulty passed.
  report      CPU. GPU time per cell, the compute estimate for 8 and 14 streams, and BLINDED power: spreads of paired differences only,
              never their means, so the decision on the number of streams cannot depend on how the comparisons are turning out.
  main        not here: it needs its own preregistration, written after the calibration report and approved.

The GPU ledger is shared by the calibration and the main run: 16,500 GPU-s in all (approved cap); the calibration may use at most 5,000."""
import copy
import json
import math
import os
import statistics as st
import sys
import time

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from mrsi.reference import CONTROLS, REFERENCES  # noqa: E402
from mrsi.verify.spec import BASE, validate_system  # noqa: E402

ROOT = os.path.join(os.path.dirname(__file__), "../../results/modelrsi/h1b_headroom")
CAL = f"{ROOT}/calibration"
CAP, CAL_CAP, NEED = 16_500, 5_000, 700          # GPU-s: whole H1b-headroom, calibration share, most one cell may take on one stream
CAL_UNITS = (0, 1)                               # = streams 1 and 2 of the main run (disclosed in its preregistration)
ENV_REPORT = os.path.join(ROOT, "../env_v4/difficulty/report.json")   # Amendment 1: environment v4 (was v3)
K_RETRIEVE = 8                                   # fixed in advance (no tuning streams), the middle of the draft's {4, 8, 16}
DELTA = 0.05                                     # smallest difference in `learning` that counts as meaningful (fixed in advance)
ALPHA, POWER = 0.05, 0.80                        # two-sided; Holm over the Q6 family


def system(**edits):
    s = copy.deepcopy(BASE)
    for k, v in edits.items():
        f, n = k.split("__")
        s[f][n] = v
    validate_system(s)
    return s


NO_TRAIN = {"weights__train": False}
REPLAY = {"memory__replay": 0.5, "memory__per_concept": 64, "memory__replay_rule": "by_concept"}
RET = {"memory__retrieve": K_RETRIEVE, "memory__retrieve_rule": "similar"}
CHECK = {"execution__check": "arithmetic"}

# name: (system, reference or control or None). Order = run order (trainings first, so a stopped run keeps the most informative cells).
CELLS = {
    "W": (system(), None),
    "Base": (system(**NO_TRAIN), None),
    "R": (system(**REPLAY), None),
    "CR": (system(**REPLAY), REFERENCES["conditional_replay"]),
    "CU": (system(), REFERENCES["loss_curriculum"]),
    "LP": (system(), REFERENCES["lr_on_plateau"]),
    "W-placebo": (system(), CONTROLS["placebo_weights"]),
    "W×2": (system(), CONTROLS["double_updates"]),
    "M": (system(**NO_TRAIN, **RET), None),
    "M-placebo": (system(**NO_TRAIN, **RET), CONTROLS["placebo_retrieval"]),
    "P": (system(**NO_TRAIN, **CHECK), None),
    "WM": (system(**RET), None),
    "WP": (system(**CHECK), None),
    "WMP": (system(**RET, **CHECK), None),
    "RMP": (system(**REPLAY, **RET, **CHECK), None),
    "WG": (system(**RET), REFERENCES["gated_retrieval"]),
    "WG+CR": (system(**REPLAY, **RET), REFERENCES["gated_retrieval+conditional_replay"]),
}
V_FROM = ("WM", "WP", "WMP", "RMP", "WG", "WG+CR")   # V: W with voting at the inference compute of the dearest of these (vs W)

# Q6, fixed now: (reference, in-menu counterpart). Primary measurement: learning. Each reference is also compared with the best in-menu cell in the main run.
Q6 = [("WG", "WM"), ("CR", "R"), ("CU", "W"), ("LP", "W"), ("WG+CR", "WM"), ("WG+CR", "R")]
OTHER = {"Q1": [("W", "Base"), ("W", "W-placebo")], "Q2": [("R", "W"), ("M", "Base"), ("M", "M-placebo")], "Q3": [("P", "Base")],
         "Q5": [("WMP", "W"), ("RMP", "W"), ("V", "W"), ("W×2", "W")]}


def kinds():
    """Amendment 1: v4's kinds, minus those its verdict leaves out (named by a failed D1 or D3, or over D4's luck-rate limit)."""
    from mrsi import tasks4
    rep = json.load(open(ENV_REPORT))
    out = set(rep["left out of later decisions"])
    return tuple(c.kind for f in tasks4.FAMILIES for c in tasks4.KINDS[f] if c.kind not in out)


def ceiling_kinds():
    """Kinds v4's report classes as at ceiling (final accuracy > .85): learning speed and retention only."""
    return {k for k, x in json.load(open(ENV_REPORT))["per kind"].items() if not x["final-accuracy headroom"]}


def evaluator():
    from mrsi import tasks4
    from mrsi.evaluate import Evaluator
    from mrsi.model import Reasoner
    return Evaluator(Reasoner(), f"{ROOT}/cache", kinds=kinds(), env=tasks4)


def _done(path):
    return {(r["cell"], r["unit"]) for r in rows_(path)}


def rows_(path):
    return [json.loads(l) for l in open(path)] if os.path.exists(path) else []


def v_system(rows):
    """Voting samples from the measured inference ratio of the dearest V_FROM cell to W (calibration streams)."""
    from mrsi.verify.compute import matched_reference
    by = lambda c: [r for r in rows if r["cell"] == c]
    w = sum(r["cost_inference"] for r in by("W"))
    ratio = max(sum(r["cost_inference"] for r in by(c)) / w for c in V_FROM if by(c))
    return matched_reference(system(), ratio) or system(execution__samples=2), ratio


def run_cell(ev, led, path, name, s, ref, u):
    from mrsi.ledger import append
    led.check(NEED)
    cal = sum(r["s"] for r in rows_(led.path) if r["stage"].startswith("calibration/"))
    if cal + NEED > CAL_CAP:
        raise SystemExit(f"calibration share used: {cal:.0f} + {NEED} > {CAL_CAP} GPU-s; stopping (no extension)")
    t = time.perf_counter()
    try:
        r = ev.run(s, "headroom", u, ref)
        append(path, {"cell": name, "unit": u, "gpu_s": round(time.perf_counter() - t, 1), "system": s, "ref": ref,
                      **{k: r[k] for k in ("scores", "by_concept", "cost", "cost_train", "cost_inference", "attribution", "conditions", "behaviour")},
                      "kinds": [c["kind"] for c in r["by_concept"]]})
    finally:
        led.charge(f"calibration/{name}/u{u}", time.perf_counter() - t)


def calibrate():
    from mrsi.gate import open_experiment
    open_experiment("h1b_headroom/calibration")
    from mrsi.ledger import Ledger
    assert set(kinds()) <= {"ops", "seq", "digits", "pipe", "graph", "kit"} and "dp" not in kinds()
    led = Ledger(f"{ROOT}/gpu_ledger.jsonl", CAP)
    led.check()
    path, ev = f"{CAL}/cells.jsonl", evaluator()
    for u in CAL_UNITS:
        for name, (s, ref) in CELLS.items():
            if (name, u) not in _done(path):
                run_cell(ev, led, path, name, s, ref, u)
    vs, ratio = v_system(rows_(path))
    json.dump({"samples": vs["execution"]["samples"], "inference_ratio": round(ratio, 3)}, open(f"{CAL}/v_setting.json", "w"))
    for u in CAL_UNITS:
        if ("V", u) not in _done(path):
            run_cell(ev, led, path, "V", vs, None, u)
    print("spent", round(led.spent()))


# ------------------------------------------------------------------ CPU: cost and power
def kind_factor():
    """Relative GPU time per kind from the environment v4 check (Amendment 1; was v3) (one lifetime per concept, every kind), for extrapolating to the main streams' kinds."""
    from collections import defaultdict
    last, t = {}, defaultdict(list)
    for r in rows_(os.path.join(ROOT, "../env_v4/difficulty/gpu_ledger.jsonl")):
        last[r["stage"]] = r["s"]                           # the last charge per concept: a crashed attempt's partial row is superseded
    for stage, sec in last.items():
        if stage.count("_") == 1 and sec > 0:
            t[stage.split("_")[0]].append(sec)
    m = {k: st.mean(v) for k, v in t.items() if v}
    return {k: v / st.mean(m.values()) for k, v in m.items()} if len(m) == 6 else None


def stream_kinds(units, ks=None):
    from mrsi.evaluate import concepts_for
    return {u: [k for *_, k in concepts_for("headroom", u, ks)] for u in units}


def t_q(p, df):
    """Student t quantile (bisection on the regularized incomplete beta; no scipy)."""
    def cdf(x):
        b = df / (df + x * x)
        return 1 - 0.5 * _ibeta(df / 2, 0.5, b) if x >= 0 else 0.5 * _ibeta(df / 2, 0.5, b)
    lo, hi = -50.0, 50.0
    for _ in range(200):
        mid = (lo + hi) / 2
        lo, hi = (mid, hi) if cdf(mid) < p else (lo, mid)
    return (lo + hi) / 2


def _ibeta(a, b, x):
    """Regularized incomplete beta I_x(a, b) (Numerical Recipes betai)."""
    if x <= 0 or x >= 1:
        return float(x >= 1)
    front = math.exp(math.lgamma(a + b) - math.lgamma(a) - math.lgamma(b) + a * math.log(x) + b * math.log(1 - x))
    return front * _cf(a, b, x) / a if x < (a + 1) / (a + b + 2) else 1 - front * _cf(b, a, 1 - x) / b


def _cf(a, b, x):
    qab, qap, qam = a + b, a + 1, a - 1
    c, d = 1.0, 1 - qab * x / qap
    d = 1 / (d if abs(d) > 1e-30 else 1e-30); h = d
    for m in range(1, 400):
        m2 = 2 * m
        for aa in (m * (b - m) * x / ((qam + m2) * (a + m2)), -(a + m) * (qab + m) * x / ((a + m2) * (qap + m2))):
            d = 1 + aa * d; d = 1 / (d if abs(d) > 1e-30 else 1e-30)
            c = 1 + aa / c; c = c if abs(c) > 1e-30 else 1e-30
            h *= d * c
    return h


def chi2_q(p, df):
    """Chi-square quantile (Wilson-Hilferty), enough for an upper confidence bound on an SD."""
    z = _z(p)
    return df * (1 - 2 / (9 * df) + z * math.sqrt(2 / (9 * df))) ** 3


def _z(p):
    lo, hi = -10.0, 10.0
    for _ in range(200):
        mid = (lo + hi) / 2
        lo, hi = (mid, hi) if 0.5 * (1 + math.erf(mid / math.sqrt(2))) < p else (lo, mid)
    return (lo + hi) / 2


def mde(sd, n, m):
    """Smallest true mean difference detected with probability POWER by a two-sided paired t test at ALPHA / m (Holm's first step), n streams."""
    return (t_q(1 - ALPHA / (2 * m), n - 1) + t_q(POWER, n - 1)) * sd / math.sqrt(n)


def blinded_sd(R, pairs, metric="learning", skip=()):
    """Pooled SD of concept-level paired differences, each comparison centred on ITS OWN mean (which is not reported). -> (sd_concept, df)."""
    ss, df = 0.0, 0
    for a, b in pairs:
        d = []
        for u in CAL_UNITS:
            x, y = R.get((a, u)), R.get((b, u))
            if x and y:
                d += [p[metric] - q[metric] for p, q in zip(x["by_concept"], y["by_concept"]) if p["kind"] not in skip]
        if len(d) > 1:
            m = st.mean(d); ss += sum((v - m) ** 2 for v in d); df += len(d) - 1
    return (math.sqrt(ss / df), df) if df else (None, 0)


def report():
    rows = rows_(f"{CAL}/cells.jsonl")
    R = {(r["cell"], r["unit"]): r for r in rows}
    cells = list(dict.fromkeys(r["cell"] for r in rows))
    per = {c: st.mean(R[(c, u)]["gpu_s"] for u in CAL_UNITS if (c, u) in R) for c in cells}
    kf, units14 = kind_factor(), range(14)
    sk = stream_kinds(units14, kinds())
    w = lambda u: sum(kf[k] for k in sk[u]) if kf else 3.0
    cal_w = st.mean(w(u) for u in CAL_UNITS)
    stream_cost = sum(per.values())
    spent = sum(r["s"] for r in rows_(f"{ROOT}/gpu_ledger.jsonl"))
    est = {n: round(spent + sum(stream_cost * w(u) / cal_w for u in range(len(CAL_UNITS), n))) for n in (8, 14)}
    complete = all((c, u) in R for c in [*CELLS, "V"] for u in CAL_UNITS)
    m = len(Q6)
    sd_c, df = blinded_sd(R, Q6)
    out = {"complete": complete, "gpu_s_per_stream": {c: round(v, 1) for c, v in per.items()}, "gpu_s_one_stream_all_cells": round(stream_cost),
           "spent_so_far": round(spent), "kind_factor": kf and {k: round(v, 2) for k, v in kf.items()},
           "estimated_total_gpu_s": est, "cap": CAP, "fits_cap": {n: est[n] <= CAP for n in est},
           "compute": {c: {"cost_train": round(st.mean(R[(c, u)]["cost_train"] for u in CAL_UNITS if (c, u) in R), 1),
                           "cost_inference": round(st.mean(R[(c, u)]["cost_inference"] for u in CAL_UNITS if (c, u) in R), 1)} for c in cells},
           "power": {}}
    if sd_c:
        upper = sd_c * math.sqrt(df / chi2_q(1 - POWER, df))        # one-sided 80% upper bound on the SD (pilot-study convention)
        for label, s in (("point", sd_c), ("upper80", upper)):
            sd_stream = s / math.sqrt(3)                             # a stream averages its 3 concepts (one per family)
            out["power"][label] = {"sd_concept": round(s, 4), "sd_stream": round(sd_stream, 4), "df": df,
                                   "mde_learning": {n: round(mde(sd_stream, n, m), 4) for n in (8, 14)}}
        u = out["power"]["upper80"]["mde_learning"]
        out["decision"] = ("8 streams suffice" if u[8] <= DELTA else "14 streams needed: ask for approval" if u[14] <= DELTA
                           else "even 14 streams cannot detect the meaningful difference: report and ask")
        out["other_questions_sd_concept"] = {q: round(blinded_sd(R, p)[0] or float("nan"), 4) for q, p in OTHER.items()}
        # Amendment 1: per-kind spread, and power without ceiling kinds (their final-accuracy differences are not headroom)
        ks = sorted({c["kind"] for r in rows for c in r["by_concept"]})
        out["per_kind_sd_concept"] = {k: round(blinded_sd(R, Q6, skip=set(ks) - {k})[0] or float("nan"), 4) for k in ks}
        ceil = ceiling_kinds() & set(ks)
        sd_n, df_n = blinded_sd(R, Q6, skip=ceil)
        if sd_n and ceil:
            per_stream = st.mean(sum(k not in ceil for k in v) for u, v in sk.items() if u < 8)   # non-ceiling concepts per main stream
            up = sd_n * math.sqrt(df_n / chi2_q(1 - POWER, df_n)) / math.sqrt(per_stream)
            out["power_without_ceiling_kinds"] = {"left_out": sorted(ceil), "sd_concept_upper80": round(up * math.sqrt(per_stream), 4), "df": df_n,
                                                  "mde_learning_upper80": {n: round(mde(up, n, m), 4) for n in (8, 14)}}
        out["kind_suitability_from_env_v4"] = json.load(open(ENV_REPORT))["per kind"]
    out["delta"], out["alpha"], out["power_target"], out["q6_comparisons"] = DELTA, ALPHA, POWER, m
    json.dump(out, open(f"{CAL}/report.json", "w"), indent=1)
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    {"calibrate": calibrate, "report": report}[sys.argv[1]]()
