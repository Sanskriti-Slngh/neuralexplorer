"""Experiments 4 / 5 / 5b evaluation (reports/LOOPED_RSI_V2_EXP45_PREREG.md). Frozen checkpoints; Mac; ledger-guarded.
Stages:
  timing      per arm, seconds per task at 8, 24 and 35 views (2 loops) on 32 selector_train tasks (no labels)
  candidates  visible files only: A4 @24 (+ shuffled-memory and mismatched-memory controls @8), A5 @35, A5b @24, A5eq @24 on
              base_fresh2; A4 / A5b @24 and A5 @35 on metatrain_fresh
  freeze      writes frozen_plan.json: checkpoint sha256s, matched view counts, every comparison -- before any target is read
  evaluate    SINGLE USE (marker file): reads base_fresh2 / metatrain_fresh targets and computes every preregistered quantity
              (--dry runs the same code on selector_train tasks instead; no marker)"""
import argparse, gzip, hashlib, json, sys, time
from collections import Counter, defaultdict
from math import comb
from pathlib import Path
import numpy as np, torch
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from srsi_lrsi import budget, v2 as V, exp45 as X  # noqa: E402
from srsi_lrsi.fast_state import augmentations, seed_of  # noqa: E402
from srsi_lrsi.selector import gkey  # noqa: E402
D = ROOT / "runs_lrsi/v2/exp45"; FRESH = ROOT / "data/arcmini_v3_fresh"; LEDGER = ROOT / "runs_lrsi/v2/mac_ledger.jsonl"
CK = {"A4": D / "arm_4/final.pt", "A5": D / "arm_5/final.pt", "A5b": D / "arm_5b/final.pt", "A5eq": D / "arm_5/snapshot.pt"}
MARKER = D / "EVALUATED"; MARGIN = 20.0
MISSING = ["cond_recolor", "repeat_k", "geom", "select_crop", "seq2", "panel_mirror"]     # < 0.20 in experiment 1 (base_val)
JOBS = [("A4", "base_fresh2", 24, None), ("A5", "base_fresh2", 35, None), ("A5b", "base_fresh2", 24, None), ("A5eq", "base_fresh2", 24, None),
        ("A4", "base_fresh2", 8, "shuffled"), ("A4", "base_fresh2", 8, "mismatched"),
        ("A4", "metatrain_fresh", 24, None), ("A5", "metatrain_fresh", 35, None), ("A5b", "metatrain_fresh", 24, None)]


def cap():
    return float([json.loads(l) for l in LEDGER.read_text().splitlines() if '"exp45_mac_budget"' in l][-1]["cap_abs"])


def read(p):
    with gzip.open(p, "rt") as f:
        return [json.loads(l) for l in f]


DRY = False                      # --dry: both evaluation sets are replaced by the first 30 selector_train tasks (training data)


def real(part):
    return "selector_train" if DRY and part in ("base_fresh2", "metatrain_fresh") else part


def visible(part):
    g = lambda x: np.asarray(x, np.int8)
    rows = read(FRESH / "visible" / f"{real(part)}.jsonl.gz")
    if DRY and part in ("base_fresh2", "metatrain_fresh"):
        rows = rows[::max(1, len(rows) // 30)][:30]                       # spread over families
    return [{"uid": r["uid"], "demos": [(g(a), g(b)) for a, b in r["demos"]], "query": g(r["query"])} for r in rows]


def cand_path(arm, part, n, ctl):
    return D / f"{'dry_' if DRY else ''}cand_{arm}_{part}_{n}{'_' + ctl if ctl else ''}.pt"


def load(arm, dev):
    m, e, mem, kind, ck = V.load_v2_mem(CK[arm], dev)
    return m, e, mem, kind


def views(uid, n):
    return augmentations(n, seed_of("v2-eval-views", uid))


def stage_timing(a, dev, deadline):
    tasks = visible("selector_train")[:32]; res = {}
    for arm in ("A4", "A5", "A5b"):
        m, e, mem, kind = load(arm, dev); res[arm] = {}
        for n in (8, 24, 35):
            torch.mps.synchronize(); t0 = time.perf_counter()
            for t in tasks:
                X.gen_eval(m, e, mem, kind, t["demos"], t["query"], views(t["uid"], n), 11, dev)
            torch.mps.synchronize(); res[arm][n] = round((time.perf_counter() - t0) / len(tasks), 4)
    (D / "timing.json").write_text(json.dumps(res, indent=1)); print("timing", res, flush=True)


def mismatched_partner(tasks, fam):
    """For each task, the next task in file order from a DIFFERENT family (analysis-only use of the family label)."""
    out = {}
    for i, t in enumerate(tasks):
        for j in list(range(i + 1, len(tasks))) + list(range(0, i)):
            if fam[tasks[j]["uid"]] != fam[t["uid"]]:
                out[t["uid"]] = tasks[j]; break
    return out


def stage_candidates(a, dev, deadline):
    for arm, part, n, ctl in JOBS:
        path = cand_path(arm, part, n, ctl)
        tasks = visible(part)
        recs = torch.load(path, weights_only=False) if path.exists() else []
        done = {r["uid"] for r in recs}
        if len(done) == len(tasks):
            continue
        m, e, mem, kind = load(arm, dev)
        if ctl == "mismatched":                                             # partners searched over the WHOLE partition
            fam_all = {r["uid"]: r["family"] for r in read(FRESH / "privileged" / f"{real(part)}.jsonl.gz")}
            g = lambda x: np.asarray(x, np.int8)
            full = [{"uid": r["uid"], "demos": [(g(a_), g(b_)) for a_, b_ in r["demos"]], "query": g(r["query"])} for r in read(FRESH / "visible" / f"{real(part)}.jsonl.gz")]
            pf = mismatched_partner(full, fam_all); partner = {t["uid"]: pf[t["uid"]] for t in tasks}
        else:
            partner = None
        t0 = time.time()
        for t in tasks:
            if t["uid"] in done:
                continue
            if time.time() > deadline:
                torch.save(recs, path); print(f"[{arm} {part} {n} {ctl}] budget reached; stopping (resumable)", flush=True); return
            md = X.shuffled_outputs(t["demos"]) if ctl == "shuffled" else (partner[t["uid"]]["demos"] if ctl == "mismatched" else None)
            r = X.gen_eval(m, e, mem, kind, t["demos"], t["query"], views(t["uid"], n), 11, dev, mem_demos=md); r["uid"] = t["uid"]
            recs.append(r)
        torch.save(recs, path); print(f"[{arm} {part} {n} {ctl}] {len(recs)} records ({time.time() - t0:.0f}s)", flush=True)


def stage_freeze(a, dev, deadline):
    tm = json.loads((D / "timing.json").read_text())
    t4 = tm["A4"]["24"]; xs, ys = [8, 24, 35], [tm["A5"][str(k)] for k in (8, 24, 35)]
    nm = int(min(35, next((k for k in range(24, 36) if np.interp(k, xs, ys) >= t4), 35)))
    t4_8 = tm["A4"]["8"]; ys8 = [tm["A5"][str(k)] for k in (8, 24, 35)]
    nm8 = int(min(35, next((k for k in range(8, 36) if np.interp(k, xs, ys8) >= t4_8), 35)))
    plan = {"checkpoints": {k: hashlib.sha256(v.read_bytes()).hexdigest() for k, v in CK.items()},
            "train_info": {k: json.loads((D / f"arm_{k}/train_info.json").read_text()) for k in ("4", "5", "5b")},
            "snapshot": json.loads((D / "arm_5/snapshot.json").read_text()) if (D / "arm_5/snapshot.json").exists() else None,
            "timing": tm, "matched_A5_views_for_A4_24": nm, "matched_A5_views_for_A4_8": nm8, "missing_families": MISSING,
            "primary": "A4 @24 q-weighted vote vs A5 @matched views, base_fresh2, exact; success >= +2.0 points, McNemar p < 0.05, no family below -3 net",
            "secondary": ["A4@24 vs A5b@24 (q-weighted vote)", "oracle A4@24 vs A5@matched", "single view A4 vs A5", "missing families A4@24 vs A5@matched",
                          "metatrain_fresh A4@24 vs A5@matched", "equal exposure A4@24 vs A5eq@24", "A4@8 vs A4@8 shuffled memory",
                          "A4@8 vs A4@8 mismatched memory", "A5b@24 vs A5@matched"],
            "correction": "Holm-Bonferroni over the 9 secondaries, family-wise alpha 0.05"}
    (D / "frozen_plan.json").write_text(json.dumps(plan, indent=1)); print(json.dumps({k: plan[k] for k in ("matched_A5_views_for_A4_24", "matched_A5_views_for_A4_8", "timing")}), flush=True)


def sig(x):
    return 1 / (1 + np.exp(-x))


def answer(rec, n):
    """(single view, q-weighted vote, oracle) answer keys at loop 2 over the first n views."""
    p = rec["pred"][1][:n]; q = rec["q"][1][:n]; G = rec["grids"]
    by = defaultdict(float)
    for v in range(n):
        if p[v] >= 0:
            by[int(p[v])] += float(sig(q[v]))
    qv = G[max(by, key=by.get)] if by else None
    return (G[p[0]] if p[0] >= 0 else None), qv, {G[i] for i in by}


def mcnemar(g, l):
    nn = g + l
    return 1.0 if nn == 0 else min(1.0, 2 * sum(comb(nn, k) for k in range(0, min(g, l) + 1)) / 2 ** nn)


def stage_evaluate(a, dev, deadline):
    dry = a.dry
    if MARKER.exists() and not dry:
        raise SystemExit("experiments 4-5 evaluation already done (single use)")
    plan = json.loads((D / "frozen_plan.json").read_text())
    for k, v in CK.items():
        assert hashlib.sha256(v.read_bytes()).hexdigest() == plan["checkpoints"][k], f"checkpoint {k} changed after freezing"
    nm, nm8 = plan["matched_A5_views_for_A4_24"], plan["matched_A5_views_for_A4_8"]
    def targets(part):
        keep = {t["uid"] for t in visible(part)}
        return {r["uid"]: (gkey(np.asarray(r["target"], np.int8)), r["family"]) for r in read(FRESH / "privileged" / f"{real(part)}.jsonl.gz") if r["uid"] in keep}
    T = {p: targets(p) for p in ("base_fresh2", "metatrain_fresh")}
    def recs(arm, part, n, ctl=None):
        return {r["uid"]: r for r in torch.load(cand_path(arm, part, n, ctl), weights_only=False)}
    C = {(arm, part, n, ctl): recs(arm, part, n, ctl) for arm, part, n, ctl in JOBS}
    def scores(key, n, part):
        R = C[key]; out = {}
        for u, (tk, f) in T[part].items():
            sv, qv, orc = answer(R[u], n)
            out[u] = {"single": sv == tk, "qvote": qv == tk, "oracle": tk in orc, "family": f}
        return out
    S = {
        "A4@24": scores(("A4", "base_fresh2", 24, None), 24, "base_fresh2"), "A4@8": scores(("A4", "base_fresh2", 24, None), 8, "base_fresh2"),
        "A5@matched": scores(("A5", "base_fresh2", 35, None), nm, "base_fresh2"), "A5@matched8": scores(("A5", "base_fresh2", 35, None), nm8, "base_fresh2"),
        "A5@24": scores(("A5", "base_fresh2", 35, None), 24, "base_fresh2"), "A5@35": scores(("A5", "base_fresh2", 35, None), 35, "base_fresh2"),
        "A5b@24": scores(("A5b", "base_fresh2", 24, None), 24, "base_fresh2"), "A5eq@24": scores(("A5eq", "base_fresh2", 24, None), 24, "base_fresh2"),
        "A4@8_shuffled": scores(("A4", "base_fresh2", 8, "shuffled"), 8, "base_fresh2"), "A4@8_mismatched": scores(("A4", "base_fresh2", 8, "mismatched"), 8, "base_fresh2"),
        "meta_A4@24": scores(("A4", "metatrain_fresh", 24, None), 24, "metatrain_fresh"), "meta_A5@matched": scores(("A5", "metatrain_fresh", 35, None), nm, "metatrain_fresh"),
        "meta_A5b@24": scores(("A5b", "metatrain_fresh", 24, None), 24, "metatrain_fresh")}
    def summ(s):
        vals = list(s.values())
        r = {k: round(float(np.mean([v[k] for v in vals])), 4) for k in ("single", "qvote", "oracle")}
        r["selection_gap"] = round(r["oracle"] - r["qvote"], 4); r["n"] = len(vals)
        fam = defaultdict(list)
        for v in vals:
            fam[v["family"]].append(v)
        r["per_family"] = {f: {k: round(float(np.mean([x[k] for x in L])), 3) for k in ("single", "qvote", "oracle")} for f, L in sorted(fam.items())}
        return r
    def cmp(a_, b_, key="qvote", fams=None):
        us = [u for u in S[a_] if fams is None or S[a_][u]["family"] in fams]
        g = sum(1 for u in us if S[a_][u][key] and not S[b_][u][key]); l = sum(1 for u in us if S[b_][u][key] and not S[a_][u][key])
        fam = defaultdict(lambda: [0, 0])
        for u in us:
            f = S[a_][u]["family"]; fam[f][0] += int(S[a_][u][key] and not S[b_][u][key]); fam[f][1] += int(S[b_][u][key] and not S[a_][u][key])
        return {"a": a_, "b": b_, "metric": key, "n": len(us), "acc_a": round(float(np.mean([S[a_][u][key] for u in us])), 4),
                "acc_b": round(float(np.mean([S[b_][u][key] for u in us])), 4), "delta_points": round(100 * (g - l) / max(1, len(us)), 2),
                "gains": g, "regressions": l, "p": mcnemar(g, l), "per_family_net": {f: c - r for f, (c, r) in sorted(fam.items())},
                "worst_family_net": min([c - r for c, r in fam.values()] or [0])}
    R = {"summaries": {k: summ(v) for k, v in S.items()}, "matched_views": {"A5_for_A4_24": nm, "A5_for_A4_8": nm8}}
    prim = cmp("A4@24", "A5@matched"); prim["success"] = bool(prim["delta_points"] >= 2.0 and prim["p"] < 0.05 and prim["worst_family_net"] >= -3)
    R["primary"] = prim
    sec = {"A4_vs_A5b": cmp("A4@24", "A5b@24"), "oracle_A4_vs_A5": cmp("A4@24", "A5@matched", "oracle"), "single_A4_vs_A5": cmp("A4@24", "A5@24", "single"),
           "missing_families_A4_vs_A5": cmp("A4@24", "A5@matched", fams=set(MISSING)), "unfamiliar_A4_vs_A5": cmp("meta_A4@24", "meta_A5@matched"),
           "equal_exposure_A4_vs_A5eq": cmp("A4@24", "A5eq@24"), "memory_use_shuffled": cmp("A4@8", "A4@8_shuffled"),
           "memory_use_mismatched": cmp("A4@8", "A4@8_mismatched"), "A5b_vs_A5": cmp("A5b@24", "A5@matched")}
    order = sorted(sec, key=lambda k: sec[k]["p"]); m = len(order); run = 0.0
    for i, k in enumerate(order):
        run = max(run, min(1.0, (m - i) * sec[k]["p"])); sec[k]["p_holm"] = round(run, 4)
    R["secondary"] = sec
    (D / ("results_dry.json" if dry else "results.json")).write_text(json.dumps(R, indent=1))
    if not dry:
        MARKER.write_text(json.dumps({"t": time.strftime("%Y-%m-%dT%H:%M:%S")}))
    print(json.dumps({"primary": {k: v for k, v in prim.items() if k != "per_family_net"},
                      "secondary": {k: {kk: v[kk] for kk in ("acc_a", "acc_b", "delta_points", "gains", "regressions", "p", "p_holm")} for k, v in sec.items()}}, indent=1))


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("stage", choices=["timing", "candidates", "freeze", "evaluate"]); ap.add_argument("--dry", action="store_true")
    a = ap.parse_args(); dev = "mps"
    global DRY
    DRY = a.dry
    if DRY and a.stage not in ("candidates", "evaluate"):
        raise SystemExit("--dry applies to the candidates and evaluate stages")
    C_ = cap(); rem = C_ - budget.spent(LEDGER)
    if rem <= MARGIN + 5:
        raise SystemExit(f"no Mac budget left ({rem:.0f} s)")
    with budget.guarded(f"exp45_{a.stage}{'_dry' if a.dry else ''}", LEDGER, C_, rem - 1, power_check=True):
        {"timing": stage_timing, "candidates": stage_candidates, "freeze": stage_freeze, "evaluate": stage_evaluate}[a.stage](a, dev, time.time() + rem - MARGIN)


if __name__ == "__main__":
    main()
