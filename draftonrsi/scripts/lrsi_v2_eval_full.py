"""Experiments 1-3 of the priority plan (reports/LOOPED_RSI_V2_PRIORITY_PLAN.md, with the approved amendment), read-only on the
preserved 5-pass checkpoint (runs_lrsi/v2/v1/base_v2_c.pt, EMA). No training, no weight change. ARC-Mini base_val only.

Phase A (exp 1 + 2): all 1,380 base_val tasks; 8 fixed views (augmentations seeded per task; the first = identity) x 16 loops.
  Per task every predicted grid is kept (unique grids + per [loop][view] index), with UNROUNDED q per [loop][view], the target,
  exact/valid flags and each view's halting loop. Strategies at equal recursive steps (views x loops = 16): 1x16, 2x8, 4x4, 8x2
  (first V views, read at loop L) are derived from these recordings.
Phase T (exp 2 compute): the actual wall time of each strategy, run directly (V views batched, L loops) on 64 fixed tasks.
Phase B (exp 3): refinement (srsi_lrsi.v2.refine, K steps, identity view) on uncertain tasks (identity-view q <= 0 at its halting
  loop, UNROUNDED q) stratified by family, plus a confident control; query and hold-one-out demonstration predictions and losses
  before and after; all predicted grids kept.
Family/level labels are research metadata, used only for breakdowns. Budget: a cumulative cap anchored in the v2 Mac ledger at
first launch (ledger total + the approved seconds); every phase reserves exactly what remains and stops itself before it runs out,
so interruptions and restarts cannot exceed the cap (an unclosed entry counts at its full reserve). Resumable.
"""
import argparse
import gzip
import json
import sys
import time
from collections import Counter, defaultdict
from math import comb
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from srsi_lrsi import budget  # noqa: E402
from srsi_lrsi import v2 as V  # noqa: E402
from srsi_lrsi.act import stablemax_ce  # noqa: E402
from srsi_lrsi.fast_state import apply_aug, augmentations, seed_of  # noqa: E402
from srsi_lrsi.sources import ARCMINI_ROOT  # noqa: E402
from srsi_lrsi.trm_lite import encode_grid  # noqa: E402

OUT = ROOT / "runs_lrsi" / "v2" / "eval_full"
CKPT = ROOT / "runs_lrsi" / "v2" / "v1" / "base_v2_c.pt"
LEDGER = ROOT / "runs_lrsi" / "v2" / "mac_ledger.jsonl"
N_LOOPS, N_VIEWS = 16, 8
STRATEGIES = [(1, 16), (2, 8), (4, 4), (8, 2)]
MARGIN_S = 30.0


def mcnemar(g, l):
    n = g + l
    return 1.0 if n == 0 else min(1.0, 2 * sum(comb(n, k) for k in range(0, min(g, l) + 1)) / 2 ** n)


def metadata():
    with gzip.open(Path(ARCMINI_ROOT) / "privileged" / "base_val.jsonl.gz", "rt") as f:
        return {r["uid"]: {"family": r["family"], "level": r["level"]} for r in map(json.loads, f)}


def gkey(g):
    return None if g is None else f"{g.shape[0]}x{g.shape[1]}:" + "".join(str(int(v)) for v in np.asarray(g).ravel())


def views(uid):
    return augmentations(N_VIEWS, seed_of("v2-eval-views", uid))


def sync(dev):
    if str(dev) == "mps":
        torch.mps.synchronize()


def loss_of(logits, y, a, s):
    Y = torch.tensor(encode_grid(apply_aug(y, a), s))[None].to(logits.device)
    ce, mask = stablemax_ce(logits[:1].float(), Y)
    return float((ce.sum(-1) / mask.sum(-1).clamp_min(1))[0])


@torch.no_grad()
def phase_a_task(model, enc, t, dev):
    demos, (x, y) = t.pairs[:-1], t.pairs[-1]
    r = V.predict_steps(model, enc, demos, [x], views(t.uid), t.bucket, N_LOOPS, dev)[0]
    uniq, pred = [], []
    for st in r["steps"]:
        row = []
        for g in st:
            k = gkey(g)
            if k is None:
                row.append(-1); continue
            if k not in uniq:
                uniq.append(k)
            row.append(uniq.index(k))
        pred.append(row)
    target = gkey(y)
    exact = [[(i >= 0 and uniq[i] == target) for i in row] for row in pred]
    return {"uid": t.uid, "target": target, "grids": uniq, "pred": pred, "exact": exact, "q": r["q"],
            "halt": [int(h) + 1 for h in V.halting_index(r["q"])]}


def halt_at(qcol, L):
    """First loop (1-based) with q > 0 among loops 1..L, else L (the model's own stop, capped at the strategy's loops)."""
    return next((i + 1 for i in range(L) if qcol[i] > 0), L)


def strategy(rec, Vn, L):
    """The strategy 'first Vn views, L loops': answers and oracles from the recordings."""
    tgt = rec["target"]
    def g(loop, v):
        i = rec["pred"][loop - 1][v]; return None if i < 0 else rec["grids"][i]
    fin = [g(L, v) for v in range(Vn)]
    hal = [g(halt_at([rec["q"][k][v] for k in range(N_LOOPS)], L), v) for v in range(Vn)]
    def vote(cands):
        c = Counter(x for x in cands if x is not None)
        top = [k for k, _ in c.most_common(2)]
        return (bool(top) and top[0] == tgt), (tgt in top)
    v1, v2 = vote(fin); h1, h2 = vote(hal)
    qL = [rec["q"][L - 1][v] for v in range(Vn)]
    conf = fin[int(np.argmax(qL))] == tgt                                     # select the view the model is most confident in
    return {"vote_top1": v1, "vote_top2": v2, "halt_vote_top1": h1, "halt_vote_top2": h2, "conf_select": conf,
            "oracle_final": any(x == tgt for x in fin),                         # some view's final answer is right
            "oracle_generate": any(g(k, v) == tgt for k in range(1, L + 1) for v in range(Vn))}  # right anywhere it computed


@torch.no_grad()
def demo_eval(model, enc, demos, s, dev, delta=None):
    """Hold-one-out on the visible demonstrations (each predicted from the others), identity view: loss and exact at loop 16
    and at the halting loop, predicted grids."""
    out = []
    for j in range(len(demos)):
        ctx = [demos[k] for k in range(len(demos)) if k != j]
        x, y = demos[j]
        r = V.predict_steps(model, enc, ctx, [x], [V.IDENTITY], s, N_LOOPS, dev, delta)[0]
        h = V.halting_index(r["q"])[0]
        out.append({"loss16": loss_of(r["logits"][-1], y, V.IDENTITY, s), "loss_halt": loss_of(r["logits"][h], y, V.IDENTITY, s),
                    "exact16": V._eq(r["steps"][-1][0], y), "exact_halt": V._eq(r["steps"][h][0], y),
                    "pred_halt": gkey(r["steps"][h][0])})
    return out


def query_eval(model, enc, t, dev, delta=None):
    demos, (x, y) = t.pairs[:-1], t.pairs[-1]
    r = V.predict_steps(model, enc, demos, [x], [V.IDENTITY], t.bucket, N_LOOPS, dev, delta)[0]
    h = V.halting_index(r["q"])[0]
    return {"exact_halt": V._eq(r["steps"][h][0], y), "exact16": V._eq(r["steps"][-1][0], y), "valid_halt": r["steps"][h][0] is not None,
            "loss_halt": loss_of(r["logits"][h], y, V.IDENTITY, t.bucket), "loss16": loss_of(r["logits"][-1], y, V.IDENTITY, t.bucket),
            "q_halt": r["q"][h][0], "halt": h + 1, "pred_halt": gkey(r["steps"][h][0])}


def phase_b_task(model, enc, t, K, dev):
    demos = t.pairs[:-1]
    t0 = time.time()
    before_q, before_d = query_eval(model, enc, t, dev), demo_eval(model, enc, demos, t.bucket, dev)
    t1 = time.time()
    delta = V.refine(model, enc, demos, [V.IDENTITY], t.bucket, K, device=dev, seed=seed_of("v2-eval-refine", t.uid))
    t2 = time.time()
    after_q, after_d = query_eval(model, enc, t, dev, delta), demo_eval(model, enc, demos, t.bucket, dev, delta)
    return {"uid": t.uid, "before": {"query": before_q, "demos": before_d}, "after": {"query": after_q, "demos": after_d},
            "delta_norm": float(delta.norm()), "seconds": {"eval_before": round(t1 - t0, 2), "refine": round(t2 - t1, 2), "eval_after": round(time.time() - t2, 2)}}


def budget_anchor(add_s):
    """The cumulative cap for this approval, written once to the ledger; restarts reuse it."""
    rows = [json.loads(l) for l in LEDGER.read_text().splitlines() if l.strip()] if LEDGER.exists() else []
    a = [r for r in rows if r.get("stage") == "eval_full_budget"]
    if a:
        return float(a[-1]["cap_abs"])
    cap = budget.spent(LEDGER) + add_s
    budget.charge("eval_full_budget", 0.0, path=LEDGER, cap_abs=round(cap, 1), note=f"user-approved {add_s:.0f} additional Mac-s for experiments 1-3")
    return cap


def guarded_phase(name, cap, fn):
    rem = cap - budget.spent(LEDGER)
    if rem <= MARGIN_S + 5:
        print(f"[{name}] skipped: {rem:.0f} s of the budget left", flush=True); return
    with budget.guarded(name, LEDGER, cap, rem, power_check=True) as x:
        deadline = time.time() + rem - MARGIN_S
        x.update(fn(deadline) or {})


def done(path):
    return {json.loads(l)["uid"] for l in path.read_text().splitlines() if l.strip()} if path.exists() else set()


def summarise(meta, A, T, B):
    S = {"n_tasks_phaseA": len(A), "strategies": {}}
    fam = lambda u: meta[u]["family"]
    rate = lambda xs: round(float(np.mean(xs)), 4) if len(xs) else None
    st = {f"{v}x{l}": {r["uid"]: strategy(r, v, l) for r in A} for v, l in STRATEGIES}
    st["8x16_ref"] = {r["uid"]: strategy(r, 8, 16) for r in A}
    st["1x2_ref"] = {r["uid"]: strategy(r, 1, 2) for r in A}
    keys = ("vote_top1", "vote_top2", "halt_vote_top1", "halt_vote_top2", "conf_select", "oracle_final", "oracle_generate")
    for name, d in st.items():
        S["strategies"][name] = {k: rate([v[k] for v in d.values()]) for k in keys}
        S["strategies"][name]["selection_gap_final"] = round(S["strategies"][name]["oracle_final"] - S["strategies"][name]["vote_top1"], 4)
        S["strategies"][name]["selection_gap_generate"] = round(S["strategies"][name]["oracle_generate"] - S["strategies"][name]["vote_top1"], 4)
    def paired(a, b, k="vote_top1"):
        g = sum(1 for u in st[a] if not st[a][u][k] and st[b][u][k]); l = sum(1 for u in st[a] if st[a][u][k] and not st[b][u][k])
        return {"gained": g, "lost": l, "p_mcnemar": round(mcnemar(g, l), 4)}
    S["strategy_vs_1x16"] = {n: paired("1x16", n) for n in ("2x8", "4x4", "8x2")}
    S["strategy_vs_1x16_halt_vote"] = {n: paired("1x16", n, "halt_vote_top1") for n in ("2x8", "4x4", "8x2")}
    S["exp2_loops"] = {"identity_loop16_vs_loop2": paired("1x2_ref", "1x16"), "vote8_loop16_vs_loop2": paired("8x2", "8x16_ref")}
    # experiment 1: per family / level (identity view at its own halting loop = the 1x16 halt_vote_top1 for one view)
    S["per_family"] = {}
    for kind in ("family", "level"):
        groups = defaultdict(list)
        for r in A:
            groups[str(meta[r["uid"]][kind])].append(r["uid"])
        for key, us in sorted(groups.items()):
            S["per_family"][f"{kind}={key}"] = {"n": len(us), **{name: {k: rate([st[name][u][k] for u in us]) for k in ("halt_vote_top1", "vote_top1", "oracle_final", "oracle_generate")}
                                                                  for name in ("1x16", "2x8", "4x4", "8x2", "8x16_ref")}}
    for key, row in S["per_family"].items():
        if key.startswith("family="):
            v = row["1x16"]["halt_vote_top1"]
            row["status"] = "missing" if v < 0.20 else ("partial" if v < 0.60 else "present")
    qs = np.array([r["q"][r["halt"][0] - 1][0] for r in A], float); ys = np.array([st["1x16"][r["uid"]]["halt_vote_top1"] for r in A], bool)
    if 0 < ys.sum() < len(ys):
        order = np.argsort(qs); ranks = np.empty(len(qs)); ranks[order] = np.arange(1, len(qs) + 1)
        S["q_auroc_identity_halt"] = round(float((ranks[ys].sum() - ys.sum() * (ys.sum() + 1) / 2) / (ys.sum() * (~ys).sum())), 4)
    if T:
        S["compute"] = T
    if B:
        out = {}
        for group in ("uncertain", "confident"):
            L = [b for b in B if b["group"] == group]
            if not L:
                continue
            c = sum(1 for b in L if not b["before"]["query"]["exact_halt"] and b["after"]["query"]["exact_halt"])
            r_ = sum(1 for b in L if b["before"]["query"]["exact_halt"] and not b["after"]["query"]["exact_halt"])
            dloss = [np.mean([d["loss16"] for d in b["after"]["demos"]]) - np.mean([d["loss16"] for d in b["before"]["demos"]]) for b in L]
            qloss = [b["after"]["query"]["loss16"] - b["before"]["query"]["loss16"] for b in L]
            dex = [np.mean([d["exact_halt"] for d in b["after"]["demos"]]) - np.mean([d["exact_halt"] for d in b["before"]["demos"]]) for b in L]
            from scipy.stats import spearmanr                                      # noqa: E402
            fam_rows = defaultdict(lambda: {"n": 0, "corrections": 0, "regressions": 0})
            for b in L:
                f = fam(b["uid"]); fam_rows[f]["n"] += 1
                fam_rows[f]["corrections"] += int(not b["before"]["query"]["exact_halt"] and b["after"]["query"]["exact_halt"])
                fam_rows[f]["regressions"] += int(b["before"]["query"]["exact_halt"] and not b["after"]["query"]["exact_halt"])
            fitted = [i for i, b in enumerate(L) if dex[i] > 0]
            out[group] = {"n": len(L), "query_exact_before": rate([b["before"]["query"]["exact_halt"] for b in L]),
                          "query_exact_after": rate([b["after"]["query"]["exact_halt"] for b in L]), "corrections": c, "regressions": r_,
                          "p_mcnemar": round(mcnemar(c, r_), 4),
                          "demo_loss16_before": rate([np.mean([d["loss16"] for d in b["before"]["demos"]]) for b in L]),
                          "demo_loss16_after": rate([np.mean([d["loss16"] for d in b["after"]["demos"]]) for b in L]),
                          "demo_exact_before": rate([np.mean([d["exact_halt"] for d in b["before"]["demos"]]) for b in L]),
                          "demo_exact_after": rate([np.mean([d["exact_halt"] for d in b["after"]["demos"]]) for b in L]),
                          "query_loss16_before": rate([b["before"]["query"]["loss16"] for b in L]), "query_loss16_after": rate([b["after"]["query"]["loss16"] for b in L]),
                          "spearman_dDemoLoss_dQueryLoss": round(float(spearmanr(dloss, qloss).correlation), 4) if len(L) > 2 else None,
                          "query_exact_change_where_demo_exact_rose": rate([L[i]["after"]["query"]["exact_halt"] - L[i]["before"]["query"]["exact_halt"] for i in fitted]),
                          "n_demo_exact_rose": len(fitted),
                          "mean_seconds": {k: rate([b["seconds"][k] for b in L]) for k in ("eval_before", "refine", "eval_after")},
                          "per_family": dict(sorted(fam_rows.items()))}
        S["exp3"] = out
    return S


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--device", default="mps" if torch.backends.mps.is_available() else "cpu")
    ap.add_argument("--add-s", type=float, default=2700.0, help="approved additional Mac-seconds (anchored once in the ledger)")
    ap.add_argument("--K", type=int, default=20)
    ap.add_argument("--uncertain-per-family", type=int, default=15)
    ap.add_argument("--confident-per-family", type=int, default=5)
    ap.add_argument("--timing-tasks", type=int, default=64)
    ap.add_argument("--phases", default="A,T,B")
    a = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    cap = budget_anchor(a.add_s)
    print(f"budget: cumulative cap {cap:.0f} s; ledger total {budget.spent(LEDGER):.0f} s", flush=True)
    model, enc, ck = V.load_v2(CKPT, a.device)
    tasks = V.load_arcmini(ARCMINI_ROOT, "base_val"); meta = metadata()
    pa, pt, pb = OUT / "phaseA.jsonl", OUT / "phaseT.json", OUT / "phaseB.jsonl"

    def run_a(deadline):
        seen = done(pa); n = 0; t0 = time.time()
        with open(pa, "a") as f:
            for i, t in enumerate(tasks):
                if t.uid in seen:
                    continue
                if time.time() > deadline:
                    print("[A] budget reached; stopping (resumable)", flush=True); break
                f.write(json.dumps(phase_a_task(model, enc, t, a.device)) + "\n"); f.flush(); n += 1
                if n % 100 == 0:
                    print(f"[A] {len(seen) + n}/{len(tasks)} ({time.time() - t0:.0f}s)", flush=True)
        return {"phaseA_done": len(done(pa))}

    def run_t(deadline):
        order = np.random.default_rng(seed_of("v2-eval-timing")).permutation(len(tasks))[:a.timing_tasks]
        res = {}
        for Vn, L in STRATEGIES + [(8, 16)]:
            if time.time() > deadline:
                break
            sync(a.device); t0 = time.perf_counter()
            for i in order:
                t = tasks[i]
                V.predict_steps(model, enc, t.pairs[:-1], [t.pairs[-1][0]], views(t.uid)[:Vn], t.bucket, L, a.device)
            sync(a.device)
            res[f"{Vn}x{L}"] = {"s_per_task": round((time.perf_counter() - t0) / len(order), 4)}
        base = res.get("1x16", {}).get("s_per_task")
        for k in res:
            res[k]["relative_to_1x16"] = round(res[k]["s_per_task"] / base, 3) if base else None
        res["n_tasks"] = len(order); res["note"] = "wall time on the Mac (MPS), single process; includes the encoder pass per view"
        pt.write_text(json.dumps(res, indent=1))
        return {"timing": res}

    if "A" in a.phases:
        guarded_phase("eval_full_phaseA", cap, run_a)
    A = [json.loads(l) for l in pa.read_text().splitlines() if l.strip()] if pa.exists() else []
    if "T" in a.phases and not pt.exists():
        guarded_phase("eval_full_phaseT", cap, run_t)
    T = json.loads(pt.read_text()) if pt.exists() else None
    if "B" in a.phases and len(A) == len(tasks):
        rec = {r["uid"]: r for r in A}
        rng = np.random.default_rng(seed_of("v2-eval-refine-select"))
        groups = defaultdict(lambda: {"uncertain": [], "confident": []})
        for t in tasks:
            r = rec[t.uid]; q = r["q"][r["halt"][0] - 1][0]                          # unrounded
            groups[meta[t.uid]["family"]]["uncertain" if q <= 0 else "confident"].append(t)
        sel = []
        for fam, d in sorted(groups.items()):
            for group, n in (("uncertain", a.uncertain_per_family), ("confident", a.confident_per_family)):
                L2 = d[group]; idx = rng.permutation(len(L2))[:n]
                sel += [(L2[i], group) for i in sorted(idx)]
        order = np.random.default_rng(seed_of("v2-eval-refine-order")).permutation(len(sel))   # interleave families, in case the budget ends early

        def run_b(deadline):
            seen = done(pb); n = 0; t0 = time.time()
            with open(pb, "a") as f:
                for k in order:
                    t, group = sel[k]
                    if t.uid in seen:
                        continue
                    if time.time() > deadline:
                        print("[B] budget reached; stopping (resumable)", flush=True); break
                    r = phase_b_task(model, enc, t, a.K, a.device); r["group"] = group
                    f.write(json.dumps(r) + "\n"); f.flush(); n += 1
                    if n % 50 == 0:
                        print(f"[B] {len(seen) + n}/{len(sel)} ({time.time() - t0:.0f}s)", flush=True)
            return {"phaseB_done": len(done(pb)), "phaseB_selected": len(sel)}
        (OUT / "phaseB_selection.json").write_text(json.dumps([[t.uid, g] for t, g in sel]))
        guarded_phase("eval_full_phaseB", cap, run_b)
    B = [json.loads(l) for l in pb.read_text().splitlines() if l.strip()] if pb.exists() else []
    S = summarise(meta, A, T, B)
    S["budget"] = {"cap_abs": cap, "ledger_total": round(budget.spent(LEDGER), 1)}
    (OUT / "summary.json").write_text(json.dumps(S, indent=1))
    print(json.dumps({k: S[k] for k in ("strategies", "strategy_vs_1x16", "exp2_loops", "budget") if k in S}, indent=1))
    if "exp3" in S:
        print(json.dumps({g: {k: v for k, v in d.items() if k != "per_family"} for g, d in S["exp3"].items()}, indent=1))


if __name__ == "__main__":
    main()
