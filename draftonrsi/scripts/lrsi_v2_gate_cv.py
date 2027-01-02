"""Gate follow-up (reports/LOOPED_RSI_V2_GATE_AND_EXP45_PLAN.md section 3): nested cross-validation on CACHED selector_train
candidates only (no model inference; base frozen; base_fresh untouched). 24 views; the 25-view q-weighted vote is the
matched-compute reference.
Outer 5-fold (grouped by task, stratified by family): the ranker (S-sup F+R+T candidate scorer, 3 seeds) is trained on 4 folds and
scores the held-out fold -> out-of-fold ranker scores and the proposed replacement r (top non-winner) for every task.
Gates on out-of-fold features (task context + winner and replacement features + ranker scores), inner 5-fold so every decision
comes from a gate that never saw the task:
  G0 binary fixable-failure vs correct-winner (unfixable masked; the original design), override iff p > 0.5
  G1 three-class (correct / fixable / unfixable), override iff P(fixable) * rho > P(correct), rho = P(r correct | fixable) on the
     training folds
  G2 expected gain of the specific replacement, classes {-1, 0, +1}, override iff P(+1) - P(-1) > 0"""
import json, sys, time
from collections import defaultdict
from pathlib import Path
import numpy as np, torch
import torch.nn.functional as Fn
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / "scripts"))
import lrsi_v2_selector_train_eval as TE  # noqa: E402
from srsi_lrsi import budget, selector as SEL  # noqa: E402
OUT = ROOT / "runs_lrsi/v2/selector/gate_cv.json"
torch.set_num_threads(4)


def folds(uids, fam, k=5, seed=20270105):
    rng = np.random.default_rng(seed); byf = defaultdict(list)
    for u in sorted(uids):
        byf[fam[u]].append(u)
    f = {}
    for fm, us in byf.items():
        for i, u in enumerate(rng.permutation(us)):
            f[u] = i % k
    return f


def gate_x(it, scores):
    s = scores.copy(); w = it["win"]; s_o = s.copy(); s_o[w] = -1e9; r = int(s_o.argmax()) if len(it["gids"]) > 1 else w
    def cf(j):
        return np.concatenate([it["B"][j], it["F"][j], it["T"][j]])
    x = np.concatenate([it["ctx"], cf(w), cf(r), [s[w], s[r], s[r] - s[w], float(len(it["gids"]) > 1)]]).astype(np.float32)
    return x, r


def mlp(nin, nout, seed):
    torch.manual_seed(seed)
    return torch.nn.Sequential(torch.nn.Linear(nin, 32), torch.nn.GELU(), torch.nn.Linear(32, 32), torch.nn.GELU(), torch.nn.Linear(32, nout))


def fit(X, y, w, nout, seed, epochs=60):
    m = mlp(X.shape[1], nout, seed); opt = torch.optim.AdamW(m.parameters(), lr=1e-3, weight_decay=1e-4)
    Xt, yt, wt = torch.tensor(X), torch.tensor(y), torch.tensor(w, dtype=torch.float32)
    mu, sd = Xt.mean(0), Xt.std(0).clamp_min(1e-6); Xn = (Xt - mu) / sd
    rng = np.random.default_rng(seed)
    for _ in range(epochs):
        for idx in np.array_split(rng.permutation(len(X)), max(1, len(X) // 128)):
            out = m(Xn[idx])
            loss = (Fn.binary_cross_entropy_with_logits(out[:, 0], yt[idx].float(), reduction="none") if nout == 1
                    else Fn.cross_entropy(out, yt[idx], reduction="none"))
            loss = (loss * wt[idx]).sum() / wt[idx].sum().clamp_min(1e-9)
            opt.zero_grad(); loss.backward(); opt.step()
    return lambda Z: (torch.sigmoid(m((torch.tensor(Z) - mu) / sd)[:, 0]) if nout == 1 else torch.softmax(m((torch.tensor(Z) - mu) / sd), -1)).detach().numpy()


def main():
    priv = TE.read(TE.FRESH / "privileged/selector_train.jsonl.gz")
    fam = {r["uid"]: r["family"] for r in priv}; tgt = {(r["uid"], -1): SEL.gkey(np.asarray(r["target"], np.int8)) for r in priv}
    vis = TE.tasks_visible(TE.FRESH / "visible/selector_train.jsonl.gz")
    recs = torch.load(TE.D / "cand_selector_train.pt", weights_only=False)
    items = {it["uid"]: it for it in TE.build(recs, vis, tgt, views=(24,))}
    q25 = {it["uid"]: bool(it["label"][it["win"]] > 0) for it in TE.build(recs, vis, tgt, views=(25,))}
    uids = sorted(items); F = folds(uids, fam)
    oof = {}
    t0 = time.time()
    for k in range(5):
        tr_all = [items[u] for u in uids if F[u] != k]; te = [items[u] for u in uids if F[u] == k]
        tr, va = TE.split(tr_all, fam)
        ms = SEL.train(tr, va, TE.SPECS["S_sup_FRT"], log=lambda *_: None)
        b = SEL.collate(te)
        with torch.no_grad():
            s = torch.stack([torch.log_softmax(m(b)[0], -1) for m in ms]).mean(0).numpy()
        for i, it in enumerate(te):
            oof[it["uid"]] = s[i, :len(it["gids"])]
        print(f"outer fold {k}: ranker trained ({time.time() - t0:.0f}s)", flush=True)
    X, R, Y0, Y1, Y2, lab = [], [], [], [], [], {}
    for u in uids:
        it = items[u]; x, r = gate_x(it, oof[u]); X.append(x); R.append(r)
        wok = it["label"][it["win"]] > 0; rok = it["label"][r] > 0; anyok = it["label"].sum() > 0
        cls = 0 if wok else (1 if anyok else 2); gain = int(rok) - int(wok)
        Y1.append(cls); Y2.append(gain + 1); Y0.append(int(cls == 1)); lab[u] = (wok, rok, anyok, cls, gain)
    X = np.stack(X); Y0, Y1, Y2 = np.array(Y0), np.array(Y1), np.array(Y2)
    dec = {g: {} for g in ("G0", "G1", "G2")}; score = {g: {} for g in dec}
    for k in range(5):
        tri = [i for i, u in enumerate(uids) if F[u] != k]; tei = [i for i, u in enumerate(uids) if F[u] == k]
        w0 = np.array([1.0 if Y1[i] != 2 else 0.0 for i in tri])
        p0 = np.mean([fit(X[tri], Y0[tri], w0, 1, s)(X[tei]) for s in range(3)], 0)
        p1 = np.mean([fit(X[tri], Y1[tri], np.ones(len(tri)), 3, s)(X[tei]) for s in range(3)], 0)
        p2 = np.mean([fit(X[tri], Y2[tri], np.ones(len(tri)), 3, s)(X[tei]) for s in range(3)], 0)
        fix_tr = [i for i in tri if Y1[i] == 1]; rho = float(np.mean([lab[uids[i]][1] for i in fix_tr])) if fix_tr else 0.0
        for j, i in enumerate(tei):
            u = uids[i]; multi = len(items[u]["gids"]) > 1
            score["G0"][u] = float(p0[j]); dec["G0"][u] = multi and p0[j] > 0.5
            score["G1"][u] = float(p1[j][1] * rho - p1[j][0]); dec["G1"][u] = multi and p1[j][1] * rho > p1[j][0]
            score["G2"][u] = float(p2[j][2] - p2[j][0]); dec["G2"][u] = multi and (p2[j][2] - p2[j][0]) > 0
    ok = {"qvote24": {u: lab[u][0] for u in uids}, "qvote25_matched": q25,
          "rank_only": {u: bool(items[u]["label"][int(oof[u].argmax())] > 0) for u in uids}}
    for g in dec:
        ok[g] = {u: (lab[u][1] if dec[g][u] else lab[u][0]) for u in uids}
    def pair(a, b):
        gn = sum(1 for u in uids if ok[b][u] and not ok[a][u]); ls = sum(1 for u in uids if ok[a][u] and not ok[b][u])
        return {"gained": gn, "lost": ls, "delta_points": round(100 * (gn - ls) / len(uids), 2), "p": TE.mcnemar(gn, ls)}
    oracle = float(np.mean([lab[u][2] for u in uids])); base = float(np.mean(list(q25.values())))
    res = {"n_tasks": len(uids), "views": 24, "oracle24": round(oracle, 4), "accuracy": {k: round(float(np.mean(list(v.values()))), 4) for k, v in ok.items()},
           "rho_mean": None, "comparisons": {}, "components": {}}
    ps = []
    for g in dec:
        res["comparisons"][g] = {"vs_qvote25": pair("qvote25_matched", g), "vs_rank_only": pair("rank_only", g),
                                 "override_rate": round(float(np.mean([dec[g][u] for u in uids])), 4),
                                 "override_precision": round(float(np.mean([lab[u][1] for u in uids if dec[g][u]])), 4) if any(dec[g].values()) else None,
                                 "headroom_recovered_pct": round(100 * (np.mean(list(ok[g].values())) - base) / (oracle - base), 1)}
        ps += [(g, "vs_qvote25", res["comparisons"][g]["vs_qvote25"]["p"]), (g, "vs_rank_only", res["comparisons"][g]["vs_rank_only"]["p"])]
        sc = score[g]
        fail = [sc[u] for u in uids if not lab[u][0]]; corr = [sc[u] for u in uids if lab[u][0]]
        fixv = [sc[u] for u in uids if lab[u][3] == 1]; unf = [sc[u] for u in uids if lab[u][3] == 2]
        posg = [sc[u] for u in uids if lab[u][4] == 1]; nong = [sc[u] for u in uids if lab[u][4] != 1]
        res["components"][g] = {"failure_auroc": round(TE.auroc(fail, corr), 4), "fixable_vs_correct_auroc": round(TE.auroc(fixv, corr), 4),
                                "fixable_vs_unfixable_auroc": round(TE.auroc(fixv, unf), 4), "positive_gain_auroc": round(TE.auroc(posg, nong), 4)}
    res["rank_only_vs_qvote25"] = pair("qvote25_matched", "rank_only")
    order = sorted(ps, key=lambda t: t[2]); m = len(order); run = 0.0; holm = {}
    for i, (g, c, p) in enumerate(order):
        run = max(run, min(1.0, (m - i) * p)); holm[(g, c)] = round(run, 4)
    for g in dec:
        for c in ("vs_qvote25", "vs_rank_only"):
            res["comparisons"][g][c]["p_holm"] = holm[(g, c)]
        cmp = res["comparisons"][g]
        cmp["meaningful"] = bool(cmp["vs_qvote25"]["delta_points"] >= 1.0 and cmp["vs_rank_only"]["delta_points"] >= 1.0
                                 and cmp["vs_qvote25"]["p_holm"] < 0.05 and cmp["vs_rank_only"]["p_holm"] < 0.05)
    res["fixable_tasks"] = int(sum(1 for u in uids if lab[u][3] == 1)); res["unfixable_tasks"] = int(sum(1 for u in uids if lab[u][3] == 2))
    res["replacement_correct_on_fixable_oof"] = round(float(np.mean([lab[u][1] for u in uids if lab[u][3] == 1])), 4)
    OUT.write_text(json.dumps(res, indent=1)); print(json.dumps(res, indent=1))


if __name__ == "__main__":
    L = TE.LEDGER
    rows = [json.loads(l) for l in L.read_text().splitlines() if l.strip()]
    a = [r for r in rows if r.get("stage") == "gate_cv_budget"]
    cap = float(a[-1]["cap_abs"]) if a else budget.spent(L) + 600
    if not a:
        budget.charge("gate_cv_budget", 0.0, path=L, cap_abs=round(cap, 1), note="user-approved 600 Mac-s: gate cross-validation on cached selector_train")
    with budget.guarded("gate_cv", L, cap, cap - budget.spent(L) - 1, power_check=True):
        main()
