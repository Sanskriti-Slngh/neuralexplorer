"""Selector experiment, training and the single-use evaluation (reports/LOOPED_RSI_V2_SELECTOR_PREREG.md).
  train     : fit every preregistered configuration on selector_train (query labels) or selector_demo (demonstration labels only);
              choose gate thresholds and B2's threshold on the validation split; measure the selector's per-task overhead;
              compute the matched view counts N'; FREEZE everything into runs_lrsi/v2/selector/frozen_plan.json + models.pt.
  mismatch  : label-based candidate statistics of base_seen vs selector_train (both training data).
  evaluate  : SINGLE USE. Reads base_fresh targets for the first time, applies the frozen plan, writes the results and a marker
              file; refuses to run if the marker exists. Nothing is tuned on its results."""
import argparse, gzip, json, sys, time
from collections import Counter, defaultdict
from math import comb
from pathlib import Path
import numpy as np, torch
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from srsi_lrsi import budget  # noqa: E402
from srsi_lrsi import selector as SEL  # noqa: E402
from srsi_lrsi.sources import ARCMINI_ROOT  # noqa: E402
D = ROOT / "runs_lrsi/v2/selector"; FRESH = ROOT / "data/arcmini_v3_fresh"; LEDGER = ROOT / "runs_lrsi/v2/mac_ledger.jsonl"
VIEWS = (8, 16, 24, 35)
MARKER = D / "EVALUATED"
torch.set_num_threads(4)


def cap():
    return float([json.loads(l) for l in LEDGER.read_text().splitlines() if '"selector_budget"' in l][-1]["cap_abs"])


def read(path):
    with gzip.open(path, "rt") as f:
        return [json.loads(l) for l in f]


def tasks_visible(path):
    g = lambda x: np.asarray(x, np.int8)
    return {r["uid"]: {"demos": [(g(a), g(b)) for a, b in r["demos"]], "query": g(r["query"])} for r in read(path)}


def build(recs, vis, labels, views=VIEWS):
    """labels: {(uid, demo): target key} or None (evaluation: labels joined later)."""
    items = []
    for r in recs:
        t = vis[r["uid"]]
        if r["demo"] >= 0:
            demos = [t["demos"][k] for k in range(len(t["demos"])) if k != r["demo"]]; query = t["demos"][r["demo"]][0]
        else:
            demos, query = t["demos"], t["query"]
        for n in views:
            f = SEL.features(r, demos, query, n)
            if f is None:
                continue
            f["uid"], f["demo"], f["n"] = r["uid"], r["demo"], n
            f["gkeys"] = [r["grids"][g] for g in f["gids"]]
            if labels is not None:
                tgt = labels[(r["uid"], r["demo"])]
                f["label"] = np.array([k == tgt for k in f["gkeys"]], np.float32)
            items.append(f)
    return items


def split(items, fam, frac=0.1, seed=20270104):
    uids = sorted({it["uid"] for it in items}); rng = np.random.default_rng(seed)
    byf = defaultdict(list)
    for u in uids:
        byf[fam[u]].append(u)
    val = set()
    for f, us in byf.items():
        val |= set(rng.permutation(us)[:max(1, round(frac * len(us)))].tolist())
    return [it for it in items if it["uid"] not in val], [it for it in items if it["uid"] in val]


def acc_of(items, picks):
    return float(np.mean([it["label"][p] > 0 for it, p in zip(items, picks)]))


def pick(models, items, mode, tau, bs=256):
    out, gps = [], []
    for i in range(0, len(items), bs):
        chunk = items[i:i + bs]; b = SEL.collate(chunk)
        mq = torch.tensor(np.stack([np.pad(it["maxq"], (0, 35 - len(it["maxq"])), constant_values=-1e9) for it in chunk]))
        p, gp = SEL.decide(models, b, mode, tau, maxq=mq)
        out += p.tolist(); gps += ([] if gp is None else gp.tolist())
    return out, gps


def rule_b2(items, tau1):
    out = []
    for it in items:
        if it["winner_mean_q"] < tau1 and len(it["gids"]) > 1:
            mq = it["maxq"].copy(); mq[it["win"]] = -1e9; out.append(int(mq.argmax()))
        else:
            out.append(it["win"])
    return out


SPECS = {"S_sup_FRT": dict(use_F=True, use_R=True, use_T=True), "S_sup_F": dict(use_F=True, use_R=False, use_T=False),
         "S_sup_R": dict(use_F=False, use_R=True, use_T=False), "S_sup_T": dict(use_F=False, use_R=False, use_T=True),
         "S_sup_FR": dict(use_F=True, use_R=True, use_T=False), "S_sup_FT": dict(use_F=True, use_R=False, use_T=True),
         "B1_clogit": dict(use_F=True, use_R=False, use_T=False, linear=True)}


def stage_train(a):
    fam_tr = {r["uid"]: r["family"] for r in read(FRESH / "privileged/selector_train.jsonl.gz")}
    tgt_tr = {r["uid"]: SEL.gkey(np.asarray(r["target"], np.int8)) for r in read(FRESH / "privileged/selector_train.jsonl.gz")}
    vis_tr = tasks_visible(FRESH / "visible/selector_train.jsonl.gz")
    recs = torch.load(D / "cand_selector_train.pt", weights_only=False)
    items = build(recs, vis_tr, {(u, -1): k for u, k in tgt_tr.items()})
    tr, va = split(items, fam_tr)
    print(f"selector_train: {len({i['uid'] for i in tr})} train / {len({i['uid'] for i in va})} val tasks; {len(tr)} / {len(va)} items", flush=True)
    models, plan = {}, {"configs": {}, "n_train_tasks": len({i['uid'] for i in tr}), "n_val_tasks": len({i['uid'] for i in va})}
    for name, spec in SPECS.items():
        print(name, flush=True); models[name] = SEL.train(tr, va, spec)
    if (D / "cand_selector_demo.pt").exists():
        drecs = torch.load(D / "cand_selector_demo.pt", weights_only=False)
        dl = {(r["uid"], r["demo"]): SEL.gkey(vis_tr[r["uid"]]["demos"][r["demo"]][1]) for r in drecs}   # demonstration outputs only
        ditems = build(drecs, vis_tr, dl)
        dtr, dva = split(ditems, fam_tr)
        print(f"S_demo: {len(dtr)} / {len(dva)} demonstration items", flush=True)
        models["S_demo_FRT"] = SEL.train(dtr, dva, SPECS["S_sup_FRT"])
    # thresholds on the validation split (query labels of selector_train), per model and mode, at each view count
    grid = np.round(np.arange(0.05, 0.96, 0.05), 2)
    for name, ms in models.items():
        cfg = {"tau": {}}
        for n in VIEWS:
            vn = [it for it in va if it["n"] == n]
            if ms[0].gate is not None:
                for mode in ("both", "gate"):
                    best = max(grid, key=lambda t: (acc_of(vn, pick(ms, vn, mode, t)[0]), -abs(t - 0.5)))
                    cfg["tau"][f"{mode}@{n}"] = float(best)
            cfg[f"val_acc_rank@{n}"] = acc_of(vn, pick(ms, vn, "rank", 0.5)[0])
        plan["configs"][name] = cfg
    qs = np.quantile([it["winner_mean_q"] for it in va], np.linspace(0.02, 0.6, 30))
    plan["B2_tau1"] = {str(n): float(max(qs, key=lambda t: acc_of([it for it in va if it["n"] == n], rule_b2([it for it in va if it["n"] == n], t)))) for n in VIEWS}
    plan["val_qvote"] = {str(n): acc_of([it for it in va if it["n"] == n], [it["win"] for it in va if it["n"] == n]) for n in VIEWS}
    # selector overhead per task (feature building + forward), measured on validation tasks at 24 views
    v24 = [r for r in recs if r["uid"] in {it["uid"] for it in va}][:100]
    t0 = time.perf_counter(); its = build(v24, vis_tr, None, views=(24,)); pick(models["S_sup_FRT"], its, "both", 0.5, bs=1)
    plan["selector_overhead_s_per_task"] = round((time.perf_counter() - t0) / len(v24), 5)
    tm = json.loads((D / "timing.json").read_text())["s_per_task_by_views"]; xs = sorted(int(k) for k in tm); ys = [tm[str(k)] for k in xs]
    def matched(n):
        target = float(np.interp(n, xs, ys)) + plan["selector_overhead_s_per_task"]
        return int(min(35, next((m for m in range(n, 36) if np.interp(m, xs, ys) >= target), 35)))
    plan["matched_views"] = {str(n): matched(n) for n in VIEWS}
    plan["timing"] = tm
    torch.save({k: [m.state_dict() for m in v] for k, v in models.items()}, D / "models.pt")
    (D / "frozen_plan.json").write_text(json.dumps(plan, indent=1))
    print(json.dumps({k: plan[k] for k in ("matched_views", "selector_overhead_s_per_task", "val_qvote", "B2_tau1")}, indent=1), flush=True)


def stage_mismatch(a):
    def stats(recs, vis, tgt):
        out = {}
        for n in (24, 35):
            its = build(recs, vis, tgt, views=(n,))
            lab = [it["label"] for it in its]
            out[n] = {"n_tasks": len(its), "qvote_acc": round(float(np.mean([l[it["win"]] > 0 for l, it in zip(lab, its)])), 4),
                      "oracle": round(float(np.mean([l.sum() > 0 for l in lab])), 4),
                      "fixable_rate": round(float(np.mean([(l.sum() > 0) and not (l[it["win"]] > 0) for l, it in zip(lab, its)])), 4),
                      "mean_candidates": round(float(np.mean([len(it["gids"]) for it in its])), 2),
                      "mean_winner_q": round(float(np.mean([it["winner_mean_q"] for it in its])), 3)}
        return out
    res = {}
    vis_tr = tasks_visible(FRESH / "visible/selector_train.jsonl.gz")
    tgt_tr = {(r["uid"], -1): SEL.gkey(np.asarray(r["target"], np.int8)) for r in read(FRESH / "privileged/selector_train.jsonl.gz")}
    res["selector_train_fresh"] = stats(torch.load(D / "cand_selector_train.pt", weights_only=False), vis_tr, tgt_tr)
    if (D / "cand_base_seen.pt").exists():
        vis_b = tasks_visible(Path(ARCMINI_ROOT) / "visible/base.jsonl.gz")
        tgt_b = {(r["uid"], -1): SEL.gkey(np.asarray(r["target"], np.int8)) for r in read(Path(ARCMINI_ROOT) / "privileged/base.jsonl.gz")}
        res["base_seen"] = stats(torch.load(D / "cand_base_seen.pt", weights_only=False), vis_b, tgt_b)
    (D / "mismatch.json").write_text(json.dumps(res, indent=1)); print(json.dumps(res, indent=1))


def mcnemar(g, l):
    n = g + l
    return 1.0 if n == 0 else min(1.0, 2 * sum(comb(n, k) for k in range(0, min(g, l) + 1)) / 2 ** n)


def auroc(pos, neg):
    if not pos or not neg:
        return None
    p, q = np.asarray(pos, float), np.asarray(neg, float)
    return float((p[:, None] > q[None, :]).mean() + 0.5 * (p[:, None] == q[None, :]).mean())


def stage_evaluate(a):
    dry = getattr(a, "dry", False)
    if MARKER.exists() and not dry:
        raise SystemExit("base_fresh has already been evaluated (single use); refusing to run again")
    plan = json.loads((D / "frozen_plan.json").read_text())
    st = torch.load(D / "models.pt", weights_only=False)
    models = {}
    for name, sds in st.items():
        spec = SPECS["S_sup_FRT"] if name == "S_demo_FRT" else SPECS[name]
        ms = []
        for sd in sds:
            m = SEL.SetSelector(**spec); m.load_state_dict(sd); m.eval(); ms.append(m)
        models[name] = ms
    if dry:                                   # the same code path on selector_train validation tasks (training data); base_fresh untouched
        priv = read(FRESH / "privileged/selector_train.jsonl.gz")
        vis = tasks_visible(FRESH / "visible/selector_train.jsonl.gz")
        fam_tr = {r["uid"]: r["family"] for r in priv}
        allrecs = torch.load(D / "cand_selector_train.pt", weights_only=False)
        _, va = split([{"uid": r["uid"]} for r in allrecs], fam_tr)
        keep = {it["uid"] for it in va}; recs = [r for r in allrecs if r["uid"] in keep]
    else:
        priv = read(FRESH / "privileged/base_fresh.jsonl.gz")
        vis = tasks_visible(FRESH / "visible/base_fresh.jsonl.gz")
        recs = torch.load(D / "cand_base_fresh.pt", weights_only=False)
    tgt = {(r["uid"], -1): SEL.gkey(np.asarray(r["target"], np.int8)) for r in priv}
    meta = {r["uid"]: (r["family"], r["level"]) for r in priv}
    allv = build(recs, vis, tgt, views=tuple(range(1, 36)))
    byn = defaultdict(dict)
    for it in allv:
        byn[it["n"]][it["uid"]] = it
    uids = sorted(byn[35])
    def correct(n, picks):
        return {u: bool(byn[n][u]["label"][p] > 0) if u in byn[n] else False for u, p in picks.items()}
    qv = {n: correct(n, {u: byn[n][u]["win"] for u in byn[n]}) for n in range(1, 36)}
    oracle = {n: {u: bool(byn[n][u]["label"].sum() > 0) if u in byn[n] else False for u in uids} for n in VIEWS}
    R = {"n_tasks": len(uids), "qvote_by_views": {n: round(float(np.mean([qv[n].get(u, False) for u in uids])), 4) for n in range(1, 36)},
         "oracle_by_views": {n: round(float(np.mean(list(oracle[n].values()))), 4) for n in VIEWS}, "plan": {k: plan[k] for k in ("matched_views", "selector_overhead_s_per_task", "timing")}}
    def evaluate(name, n, mode):
        items = [byn[n][u] for u in uids if u in byn[n]]
        if name == "B2_rule":
            p = rule_b2(items, plan["B2_tau1"][str(n)]); gp = None
        else:
            tau = plan["configs"][name]["tau"].get(f"{mode}@{n}", 0.5)
            p, gp = pick(models[name], items, mode if models[name][0].gate is not None else "rank", tau)
        ok = correct(n, {it["uid"]: pi for it, pi in zip(items, p)})
        nm = plan["matched_views"][str(n)]; base = qv[nm]
        g = sum(1 for u in uids if ok.get(u, False) and not base.get(u, False)); l = sum(1 for u in uids if base.get(u, False) and not ok.get(u, False))
        acc = float(np.mean([ok.get(u, False) for u in uids])); b = float(np.mean([base.get(u, False) for u in uids])); o = float(np.mean(list(oracle[n].values())))
        fam = defaultdict(lambda: [0, 0])
        for u in uids:
            fam[meta[u][0]][0] += int(ok.get(u, False) and not base.get(u, False)); fam[meta[u][0]][1] += int(base.get(u, False) and not ok.get(u, False))
        lev = defaultdict(list)
        for u in uids:
            lev[meta[u][1]].append(ok.get(u, False))
        return {"views": n, "mode": mode, "matched_qvote_views": nm, "accuracy": round(acc, 4), "matched_qvote_accuracy": round(b, 4),
                "delta_points": round(100 * (acc - b), 2), "corrections": g, "regressions": l, "p_mcnemar": mcnemar(g, l),
                "oracle_headroom_recovered_pct": round(100 * (acc - b) / max(1e-9, o - b), 1), "oracle": round(o, 4),
                "worst_family_net": min(c - r for c, r in fam.values()), "per_family_net": {f: c - r for f, (c, r) in sorted(fam.items())},
                "per_level_accuracy": {str(k): round(float(np.mean(v)), 4) for k, v in sorted(lev.items())}}, (items, p, gp)
    prim, (items24, p24, gp24) = evaluate("S_sup_FRT", 24, "both")
    prim["success"] = bool(prim["delta_points"] >= 2.0 and prim["p_mcnemar"] < 0.05 and prim["worst_family_net"] >= -3)
    R["primary"] = prim
    sec = {}
    for n in (8, 16, 35):
        sec[f"S_sup_FRT_both@{n}"] = evaluate("S_sup_FRT", n, "both")[0]
    if "S_demo_FRT" in models:
        sec["S_demo_FRT_both@24"] = evaluate("S_demo_FRT", 24, "both")[0]
    sec["S_sup_FRT_rank@24"] = evaluate("S_sup_FRT", 24, "rank")[0]
    sec["S_sup_FRT_gate@24"] = evaluate("S_sup_FRT", 24, "gate")[0]
    for k in ("S_sup_F", "S_sup_R", "S_sup_T", "S_sup_FR", "S_sup_FT"):
        sec[f"{k}_both@24"] = evaluate(k, 24, "both")[0]
    sec["B1_clogit@24"] = evaluate("B1_clogit", 24, "rank")[0]
    sec["B2_rule@24"] = evaluate("B2_rule", 24, "gate")[0]
    order = sorted(sec, key=lambda k: sec[k]["p_mcnemar"]); m = len(order); running = 0.0
    for i, k in enumerate(order):                                              # Holm step-down adjusted p-values
        running = max(running, min(1.0, (m - i) * sec[k]["p_mcnemar"])); sec[k]["p_holm"] = round(running, 4)
    R["secondary"] = sec
    # components, primary model at 24 views
    win_ok = [it["label"][it["win"]] > 0 for it in items24]; fix = [(it["label"].sum() > 0) and not w for it, w in zip(items24, win_ok)]
    unf = [(it["label"].sum() == 0) for it in items24]
    R["components_primary@24"] = {
        "vote_failure_detection_auroc": auroc([g for g, w in zip(gp24, win_ok) if not w], [g for g, w in zip(gp24, win_ok) if w]),
        "fixable_vs_correct_auroc": auroc([g for g, f in zip(gp24, fix) if f], [g for g, w in zip(gp24, win_ok) if w]),
        "fixable_vs_unfixable_auroc": auroc([g for g, f in zip(gp24, fix) if f], [g for g, u in zip(gp24, unf) if u]),
        "n_fixable": int(sum(fix)), "n_correct_winner": int(sum(win_ok)), "n_unfixable": int(sum(unf))}
    b = SEL.collate([it for it, f in zip(items24, fix) if f]) if any(fix) else None
    if b is not None:
        with torch.no_grad():
            ss = torch.stack([torch.log_softmax(mm(b)[0], -1) for mm in models["S_sup_FRT"]]).mean(0)
        top, aucs = [], []
        for i, it in enumerate([it for it, f in zip(items24, fix) if f]):
            s = ss[i, :len(it["gids"])].numpy().copy(); s[it["win"]] = -1e9
            top.append(it["label"][int(s.argmax())] > 0)
            others = [j for j in range(len(it["gids"])) if j != it["win"]]
            aucs.append(auroc([s[j] for j in others if it["label"][j] > 0], [s[j] for j in others if it["label"][j] == 0]))
        R["components_primary@24"]["replacement_top1_on_fixable"] = round(float(np.mean(top)), 4)
        R["components_primary@24"]["replacement_within_task_auroc"] = round(float(np.mean([x for x in aucs if x is not None])), 4) if any(x is not None for x in aucs) else None
    over = [p != it["win"] for p, it in zip(p24, items24)]
    R["components_primary@24"]["override_rate"] = round(float(np.mean(over)), 4)
    R["components_primary@24"]["override_precision"] = round(float(np.mean([it["label"][p] > 0 for p, it, o in zip(p24, items24, over) if o])), 4) if any(over) else None
    R["label_free_distribution_base_fresh@24"] = {"mean_candidates": round(float(np.mean([len(it["gids"]) for it in items24])), 2),
                                                  "mean_winner_q": round(float(np.mean([it["winner_mean_q"] for it in items24])), 3)}
    (D / ("results_dry.json" if dry else "results.json")).write_text(json.dumps(R, indent=1, default=str))
    if not dry:                               # results now exist: base_fresh is spent
        MARKER.write_text(json.dumps({"t": time.strftime("%Y-%m-%dT%H:%M:%S"), "note": "base_fresh targets read; single use"}))
    print(json.dumps({"primary": {k: v for k, v in R["primary"].items() if k not in ("per_family_net",)},
                      "secondary": {k: {kk: v[kk] for kk in ("accuracy", "matched_qvote_accuracy", "delta_points", "corrections", "regressions", "p_mcnemar", "p_holm", "oracle_headroom_recovered_pct")} for k, v in sec.items()},
                      "components": R["components_primary@24"]}, indent=1, default=str))


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("stage", choices=["train", "mismatch", "evaluate"])
    ap.add_argument("--dry", action="store_true", help="evaluate: run on selector_train validation tasks instead of base_fresh"); a = ap.parse_args()
    C = cap(); rem = C - budget.spent(LEDGER)
    with budget.guarded(f"selector_{a.stage}{'_dry' if a.dry else ''}", LEDGER, C, max(1.0, rem - 5), power_check=True):
        {"train": stage_train, "mismatch": stage_mismatch, "evaluate": stage_evaluate}[a.stage](a)


if __name__ == "__main__":
    main()
