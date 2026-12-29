"""Task 3 Parts B and C on cached frozen-backbone outputs, plus real early-exit latency.

Units: a decision is made per query (sample); 'loops' = mean loops per query. Accuracy is
reported per query and per episode (an episode is exact if all its queries are exact at their
own stopping loops). Thresholds are chosen by 2-fold cross-fitting inside instval: each
episode's policy is selected on the other fold, so reported instval numbers are not
selection-biased. Halting heads are fitted only on the training-subset cache.
"""
import hashlib
import json
import sys
import time
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from srsi_data.loader import ARCData, V2_ROOT  # noqa: E402
from srsi_model.budget import CPUBudget, GPUBudget  # noqa: E402
from srsi_model.data import collate, episode_samples, token_budget_batches  # noqa: E402
from srsi_model.halting import HaltingHead, expected_utility_loss, run_early_exit  # noqa: E402
from scripts.task3_run import CFG, LOOPS, OUT, ROOT, family_map, load_model, subsets  # noqa: E402

TAUS = np.round(np.concatenate([np.linspace(0.02, 0.98, 49), [0.99, 0.995]]), 4)
STAB_K = [2, 3, 4, 5, 6, 8]


def load_cache(name):
    z = np.load(OUT / f"cache_{name}.npz", allow_pickle=False)
    return {k: z[k] for k in z.files}


def fold_of(uid):
    return int(hashlib.sha256(f"task3-fold|{uid}".encode()).hexdigest(), 16) % 2


# ---------------------------------------------------------------- policy evaluation
def outcome(E, stop):
    """E [N,16] bool, stop [N] in 1..16 -> correct [N] bool."""
    return E[np.arange(len(stop)), stop - 1]


def first_stop(score, thr):
    """Stop at the first loop t < 16 with score >= thr, else 16."""
    ok = score[:, :15] >= thr
    return np.where(ok.any(1), ok.argmax(1) + 1, 16)


class Groups:
    def __init__(self, uid):
        self.uid = uid
        self.eps, self.inv = np.unique(uid, return_inverse=True)

    def episode(self, corr):
        """episode exact = all queries exact."""
        out = np.ones(len(self.eps), bool)
        np.logical_and.at(out, self.inv, corr)
        return out

    def episode_prob(self, p):
        out = np.ones(len(self.eps))
        np.multiply.at(out, self.inv, p)
        return out


def evaluate_policy(E, stop, G, sel):
    corr = outcome(E, stop)
    s = sel
    return {"exact_query": float(corr[s].mean()), "loops": float(stop[s].mean()),
            "exact_episode": float(G.episode(corr)[np.unique(G.inv[s])].mean())}


def oracle_frontier(E):
    ever = E.any(1)
    first = np.where(ever, E.argmax(1) + 1, 1)
    order = np.argsort(np.where(ever, first, 99))
    N = len(E); costs, accs = [], []
    base = np.ones(N)
    for k in range(0, int(ever.sum()) + 1):
        c = base.copy(); c[order[:k]] = first[order[:k]]
        costs.append(float(c.mean())); accs.append(k / N)
    return costs, accs


def stable_first(E):
    out = np.full(len(E), 0)
    for i, r in enumerate(E):
        if not r[-1]:
            continue
        t = 16
        while t > 1 and r[t - 2]:
            t -= 1
        out[i] = t
    return out


# ---------------------------------------------------------------- Part C fitting
def fit_heads(fit, dev):
    X = torch.tensor(fit["feats"].astype(np.float32), device=dev)
    Y = torch.tensor(fit["exact"].astype(np.float32), device=dev)
    N, T, D = X.shape
    flat = X.reshape(-1, D)
    mu, sd = flat.mean(0), flat.std(0).clamp_min(1e-3)
    heads, logs = {}, {}
    for lam in CFG["lambdas"]:
        torch.manual_seed(CFG["head_seed"])
        head = HaltingHead().to(dev); head.mu.copy_(mu); head.sd.copy_(sd)
        opt = torch.optim.Adam(head.parameters(), lr=CFG["head_lr"], weight_decay=1e-4)
        hist = []
        for ep in range(CFG["head_epochs"]):
            h = head(flat).view(N, T)
            loss, ml = expected_utility_loss(h, Y, lam)
            opt.zero_grad(); loss.backward(); opt.step()
            if ep % 25 == 0 or ep == CFG["head_epochs"] - 1:
                hist.append({"epoch": ep, "loss": float(loss), "expected_loops": float(ml)})
        heads[lam] = head.eval(); logs[lam] = hist
    return heads, logs


@torch.no_grad()
def head_scores(heads, feats, dev):
    X = torch.tensor(feats.astype(np.float32), device=dev)
    N, T, D = X.shape
    return {lam: h(X.reshape(-1, D)).view(N, T).cpu().numpy() for lam, h in heads.items()}


def crossfit(cands, E, G, folds, target_loss):
    """cands: {name: stop [N]}. For each fold, pick on the other fold the candidate with the fewest
    loops whose episode exact is >= fixed-16 - target_loss (fallback: best exact); apply it here."""
    stop = np.zeros(len(E), int); chosen = {}
    f16 = np.full(len(E), 16)
    for f in (0, 1):
        other = folds != f
        ref = evaluate_policy(E, f16, G, other)["exact_episode"]
        best = None
        for name, st in cands.items():
            r = evaluate_policy(E, st, G, other)
            ok = r["exact_episode"] >= ref - target_loss
            key = (ok, -r["loops"] if ok else r["exact_episode"], r["exact_episode"])
            if best is None or key > best[0]:
                best = (key, name, r)
        stop[folds == f] = cands[best[1]][folds == f]
        chosen[f] = {"candidate": best[1], "selection_fold_result": best[2], "selection_fold_fixed16": ref}
    return stop, chosen


def random_matched(E, G, folds, target_loops):
    """Random stopping: stop at each loop with constant hazard p (forced at 16), p set per fold so
    the expected mean loops equals the learned policy's. Evaluated exactly (expectations)."""
    def dist(p):
        t = np.arange(1, 17)
        pr = p * (1 - p) ** (t - 1); pr[-1] = (1 - p) ** 15
        return pr
    exp_corr = np.zeros(len(E)); loops = np.zeros(len(E)); ps = {}
    for f in (0, 1):
        lo, hi = 1e-6, 1.0
        for _ in range(60):
            mid = (lo + hi) / 2
            m = (dist(mid) * np.arange(1, 17)).sum()
            lo, hi = (mid, hi) if m > target_loops[f] else (lo, mid)
        pr = dist((lo + hi) / 2); ps[f] = (lo + hi) / 2
        s = folds == f
        exp_corr[s] = (E[s] * pr[None, :]).sum(1); loops[s] = (pr * np.arange(1, 17)).sum()
    return exp_corr, loops, ps


def boot(G, a_ep, b_ep, a_loops, b_loops, n=5000, seed=0):
    """Paired episode bootstrap of (a - b) for episode exact and mean loops per query."""
    rng = np.random.default_rng(seed)
    ne = len(G.eps)
    ql = defaultdict(list)
    for i, e in enumerate(G.inv):
        ql[e].append(i)
    idx = rng.integers(0, ne, (n, ne))
    d_ex = (a_ep - b_ep)[idx].mean(1)
    al = np.array([a_loops[ql[e]].mean() for e in range(ne)]); bl = np.array([b_loops[ql[e]].mean() for e in range(ne)])
    w = np.array([len(ql[e]) for e in range(ne)])
    d_lp = ((al - bl) * w)[idx].sum(1) / w[idx].sum(1)
    return {"d_exact_episode": float((a_ep - b_ep).mean()), "ci95_exact": [float(np.percentile(d_ex, 2.5)), float(np.percentile(d_ex, 97.5))],
            "d_loops": float(((al - bl) * w).sum() / w.sum()), "ci95_loops": [float(np.percentile(d_lp, 2.5)), float(np.percentile(d_lp, 97.5))]}


def stage_halting():
    dev = torch.device(CFG["device"])
    with GPUBudget(ROOT / CFG["gpu_ledger"], CFG["gpu_cap_s"], "task3:halting-fit") as gb, \
            CPUBudget(ROOT / CFG["cpu_ledger"], CFG["cpu_cap_s"], "task3:halting") as cb:
        torch.set_num_threads(2)
        t0 = time.time()
        iv, fit = load_cache("instval"), load_cache("fit")
        E = iv["exact"].astype(bool); N = len(E)
        G = Groups(iv["uid"]); folds = np.array([fold_of(u) for u in iv["uid"]])
        allq = np.ones(N, bool)
        res = {"n_queries": N, "n_episodes": len(G.eps), "fold_sizes_episodes": [int((np.array([fold_of(u) for u in G.eps]) == f).sum()) for f in (0, 1)]}
        # ---------------- Part B
        fixed = {t: evaluate_policy(E, np.full(N, t), G, allq) for t in LOOPS}
        ever = E.any(1); first = np.where(ever, E.argmax(1) + 1, 0); stab = stable_first(E)
        o_any = np.where(ever, first, 1)
        n16 = int(E[:, 15].sum())
        order = np.argsort(np.where(ever, first, 99))
        o_match = np.ones(N, int); o_match[order[:n16]] = first[order[:n16]]
        o_stable = np.where(stab > 0, stab, 1)
        costs, accs = oracle_frontier(E)
        res["partB"] = {"fixed": fixed,
                        "earliest_correct_hist": {int(k): int(v) for k, v in zip(*np.unique(first[ever], return_counts=True))},
                        "never_correct": int((~ever).sum()),
                        "earliest_stable_correct_hist": {int(k): int(v) for k, v in zip(*np.unique(stab[stab > 0], return_counts=True))},
                        "oracle_any_correct": evaluate_policy(E, o_any, G, allq),
                        "oracle_match_loop16": evaluate_policy(E, o_match, G, allq),
                        "oracle_stable": evaluate_policy(E, o_stable, G, allq),
                        "frontier": {"loops": costs[::5] + [costs[-1]], "exact_query": accs[::5] + [accs[-1]]},
                        "note": "privileged diagnostic upper bounds (use correctness); not deployable"}
        # ---------------- Part C
        heads, fitlog = fit_heads(fit, dev)
        gb.heartbeat(); cb.heartbeat()
        sc = head_scores(heads, iv["feats"], dev)
        F = iv["feats"].astype(np.float32)
        conf = np.minimum(np.minimum(F[:, :, 1], F[:, :, 2]), F[:, :, 6])     # min(size maxprob H, W, min cell maxprob)
        run = np.rint(F[:, :, 14] * 16)
        cand_learned = {f"lam={lam}|tau={tau}": first_stop(sc[lam], tau) for lam in CFG["lambdas"] for tau in TAUS}
        cand_conf = {f"tau={tau}": first_stop(conf, tau) for tau in TAUS}
        cand_stab = {f"k={k}": first_stop(run, k) for k in STAB_K}
        pol = {}
        for name, cands in (("learned", cand_learned), ("confidence", cand_conf), ("stability", cand_stab)):
            st, ch = crossfit(cands, E, G, folds, CFG["max_exact_loss"])
            pol[name] = {"stop": st, "chosen": ch}
        for t in (1, 2, 4, 8, 16):
            pol[f"fixed{t}"] = {"stop": np.full(N, t)}
        pol["oracle"] = {"stop": o_any}
        learned_loops = {f: pol["learned"]["stop"][folds == f].mean() for f in (0, 1)}
        rc, rl, ps = random_matched(E, G, folds, learned_loops)
        summary = {}
        for name, p in pol.items():
            summary[name] = evaluate_policy(E, p["stop"], G, allq)
        summary["random_matched"] = {"exact_query": float(rc.mean()), "loops": float(rl.mean()),
                                     "exact_episode": float(G.episode_prob(rc).mean()), "hazard_per_fold": ps}
        ep_of = {name: G.episode(outcome(E, p["stop"])).astype(float) for name, p in pol.items()}
        ep_of["random_matched"] = G.episode_prob(rc)
        loops_of = {name: p["stop"].astype(float) for name, p in pol.items()}; loops_of["random_matched"] = rl
        comps = {}
        for other in ["fixed16", "fixed8", "fixed4", "confidence", "stability", "random_matched", "oracle"]:
            comps[f"learned - {other}"] = boot(G, ep_of["learned"], ep_of[other], loops_of["learned"], loops_of[other], CFG["n_boot"])
        for other in ["fixed16", "fixed8"]:
            for name in ["confidence", "stability"]:
                comps[f"{name} - {other}"] = boot(G, ep_of[name], ep_of[other], loops_of[name], loops_of[other], CFG["n_boot"])
        # full learned trade-off curve (lambda=best by fold-0 selection, all thresholds), for the figure
        curve = {str(lam): [evaluate_policy(E, first_stop(sc[lam], tau), G, allq) | {"tau": float(tau)} for tau in TAUS] for lam in CFG["lambdas"]}
        conf_curve = [evaluate_policy(E, first_stop(conf, tau), G, allq) | {"tau": float(tau)} for tau in TAUS]
        stab_curve = [evaluate_policy(E, first_stop(run, k), G, allq) | {"k": k} for k in STAB_K]
        l16 = summary["fixed16"]
        crit = {"loops_reduction_vs_16": 1 - summary["learned"]["loops"] / 16,
                "exact_episode_loss_vs_16": l16["exact_episode"] - summary["learned"]["exact_episode"]}
        crit["pass_20pct_and_1pp"] = bool(crit["loops_reduction_vs_16"] >= 0.20 and crit["exact_episode_loss_vs_16"] <= 0.01)
        res["partC"] = {"summary": summary, "comparisons": comps, "chosen": {k: v["chosen"] for k, v in pol.items() if "chosen" in v},
                        "criterion": crit, "curves": {"learned": curve, "confidence": conf_curve, "stability": stab_curve},
                        "fit_log": {str(k): v for k, v in fitlog.items()}}
        np.savez(OUT / "policies_instval.npz", **{f"stop_{k}": v["stop"] for k, v in pol.items()}, folds=folds, uid=iv["uid"])
        torch.save({"heads": {str(k): h.state_dict() for k, h in heads.items()}, "lambdas": CFG["lambdas"]}, OUT / "halting_heads.pt")
        res["wall_s"] = round(time.time() - t0, 1)
        (OUT / "halting.json").write_text(json.dumps(res, indent=1, default=float))
        print(json.dumps({k: {kk: round(vv, 4) for kk, vv in v.items() if isinstance(vv, float)} for k, v in summary.items()}, indent=1))
        print(json.dumps(crit), json.dumps({k: {kk: (round(vv, 4) if isinstance(vv, float) else vv) for kk, vv in v.items()} for k, v in comps.items()}, indent=1))


# ---------------------------------------------------------------- real early exit
def stage_latency():
    dev = torch.device(CFG["device"])
    with GPUBudget(ROOT / CFG["gpu_ledger"], CFG["gpu_cap_s"], "task3:latency") as gb, \
            CPUBudget(ROOT / CFG["cpu_ledger"], CFG["cpu_cap_s"], "task3:latency") as cb:
        t0 = time.time()
        model = load_model(dev)
        d = ARCData(V2_ROOT); fam = family_map()
        S = subsets(d, fam)
        eps = d.episodes("base", uids=S["instval"])
        samples = [s for e in eps for s in episode_samples(e)]
        iv = load_cache("instval")
        assert [s[0] for s in samples] == iv["uid"].tolist() and [s[1] for s in samples] == iv["k"].tolist()
        P = np.load(OUT / "policies_instval.npz")
        H = json.loads((OUT / "halting.json").read_text())
        ck = torch.load(OUT / "halting_heads.pt", weights_only=False)
        heads = {}
        for lam, sd in ck["heads"].items():
            h = HaltingHead().to(dev); h.load_state_dict(sd); h.eval(); heads[lam] = h
        folds = torch.tensor(P["folds"], device=dev)
        batches = token_budget_batches(samples, 10, CFG["max_tokens"])
        cb_batches = [(b, collate([(*samples[i][:4], None) for i in b], 10, dev)) for b in batches]

        def learned_policy(rows):
            ch = H["partC"]["chosen"]["learned"]
            cfgs = {int(f): (ch[f]["candidate"].split("|")[0].split("=")[1], float(ch[f]["candidate"].split("|")[1].split("=")[1])) for f in ch}
            def pol(t, feat, idx):
                g = rows[idx]
                out = torch.zeros(len(idx), dtype=torch.bool, device=dev)
                for f, (lam, tau) in cfgs.items():
                    m = folds[g] == f
                    if m.any():
                        out[m] = heads[lam](feat[m]) >= tau
                return out
            return pol

        def table_policy(stop_np, rows):
            st = torch.tensor(stop_np, device=dev)
            return lambda t, feat, idx: st[rows[idx]] <= t

        def conf_policy(rows, kind):
            ch = H["partC"]["chosen"][kind]
            thr = {int(f): float(ch[f]["candidate"].split("=")[1]) for f in ch}
            def pol(t, feat, idx):
                g = rows[idx]; th = torch.where(folds[g] == 0, thr[0], thr[1]).to(feat.dtype)
                if kind == "confidence":
                    score = torch.minimum(torch.minimum(feat[:, 1], feat[:, 2]), feat[:, 6])
                else:
                    score = torch.round(feat[:, 14] * 16)
                return score >= th
            return pol

        rng = np.random.default_rng(1)
        hz = H["partC"]["summary"]["random_matched"]["hazard_per_fold"]
        rnd = np.array([min(16, int(rng.geometric(hz[str(f)] if isinstance(hz, dict) and str(f) in hz else hz[f]))) for f in P["folds"]])
        policies = {"learned": ("learned", None), "confidence": ("conf", "confidence"), "stability": ("conf", "stability"),
                    "oracle": ("table", P["stop_oracle"]), "random_matched(1 draw)": ("table", rnd)}
        res = {"fixed_ms_per_query": {}, "policies": {}}

        def sync():
            torch.mps.synchronize()
        # warm-up
        model(cb_batches[0][1], 16); sync()
        for t in (1, 2, 4, 8, 16):
            best = None
            for _ in range(2):
                sync(); ts = time.time()
                for _, b in cb_batches:
                    model(b, t)
                sync(); dt = time.time() - ts; best = dt if best is None else min(best, dt)
            res["fixed_ms_per_query"][t] = 1000 * best / len(samples)
        gb.heartbeat()
        for name, (kind, arg) in policies.items():
            best = None; stops = np.zeros(len(samples), int); mism = 0
            for rep in range(2):
                sync(); ts = time.time()
                outs = []
                for b, batch in cb_batches:
                    rows = torch.tensor(b, device=dev)
                    pol = learned_policy(rows) if kind == "learned" else conf_policy(rows, arg) if kind == "conf" else table_policy(arg, rows)
                    outs.append((b, run_early_exit(model, batch, pol)))
                sync(); dt = time.time() - ts; best = dt if best is None else min(best, dt)
            for b, (st, grids, Hh, Ww) in outs:
                st = st.cpu().numpy(); grids = grids.cpu().numpy(); Hh = Hh.cpu().numpy(); Ww = Ww.cpu().numpy()
                for j, i in enumerate(b):
                    stops[i] = st[j]
                    t = st[j] - 1
                    same = np.array_equal(grids[j], iv["grids"][i, t]) and (Hh[j], Ww[j]) == tuple(iv["hw"][i, t])
                    mism += not same
            E = iv["exact"].astype(bool)
            corr = E[np.arange(len(stops)), stops - 1]
            expect = P[f"stop_{name}"] if f"stop_{name}" in P.files else None
            res["policies"][name] = {"ms_per_query": 1000 * best / len(samples), "mean_loops": float(stops.mean()),
                                     "exact_query": float(corr.mean()), "prediction_mismatch_vs_cache": int(mism),
                                     "stop_loops_match_simulation": None if expect is None else bool((stops == expect).all())}
            gb.heartbeat()
        res["wall_s"] = round(time.time() - t0, 1)
        (OUT / "latency.json").write_text(json.dumps(res, indent=1, default=float))
        print(json.dumps(res, indent=1, default=float))
