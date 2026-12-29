"""Task 3: demonstration sensitivity (A), oracle halting headroom (B), learned halting (C).

    .venv/bin/python scripts/task3_run.py sensitivity   # GPU: Part A
    .venv/bin/python scripts/task3_run.py cache         # GPU: frozen per-loop features/predictions
    .venv/bin/python scripts/task3_run.py halting       # CPU: Part B + Part C fit/selection
    .venv/bin/python scripts/task3_run.py latency       # GPU: real early-exit runs

Data: base-partition internal subsets only (training subset and the 960-episode instval).
Every stage runs under the shared GPU ledger (GPU stages) and the CPU ledger (all stages).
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
from srsi_data.metrics import query_metrics  # noqa: E402
from srsi_model.budget import CPUBudget, GPUBudget  # noqa: E402
from srsi_model.data import collate, episode_samples, token_budget_batches  # noqa: E402
from srsi_model.halting import (N_FEAT, HaltingHead, expected_utility_loss, loop_features,  # noqa: E402
                                run_early_exit)
from srsi_model.model import LoopedReasoner, ModelConfig, decode  # noqa: E402
from srsi_model.train import check_init  # noqa: E402
from scripts.task3_lib import ADAPTATION, CONDITIONS, DEPENDENCE, build_conditions, verify_counterfactual  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "runs3"
CFG = json.loads((ROOT / "configs/task3.json").read_text())
LOOPS = list(range(1, 17))
QBF = "taskQBfDBScsibpM2ASDDAHZE"


def load_model(dev):
    p = ROOT / CFG["checkpoint"]
    if hashlib.sha256(p.read_bytes()).hexdigest() != CFG["checkpoint_sha256"]:
        raise RuntimeError("frozen checkpoint hash mismatch")
    ck = torch.load(p, map_location="cpu", weights_only=False)
    check_init(ck)
    m = LoopedReasoner(ModelConfig(**ck["model_config"])).to(dev)
    m.load_state_dict(ck["model"]); m.eval()
    for q in m.parameters():
        q.requires_grad_(False)
    return m


def family_map():
    fam = json.loads((ROOT / "configs/experimenter_family_map_v2.json").read_text())
    return {u: g.split("/")[-1] for u, g in fam.items()}


def subsets(d, fam):
    split = json.loads((ROOT / CFG["split_file"]).read_text())
    train = sorted(split["train"], key=lambda u: hashlib.sha256(f"task3|{u}".encode()).hexdigest())
    per = defaultdict(list)
    for u in train:
        if len(per[fam[u]]) < CFG["train_sample_per_family"]:
            per[fam[u]].append(u)
    sample = sorted(u for v in per.values() for u in v)
    used = set(sample)
    fit = [u for u in train if u not in used][:CFG["fit_episodes"]]
    return {"instval": sorted(split["instval"]), "trainsample": sample, "fit": sorted(fit)}


@torch.no_grad()
def predict_items(model, items, dev):
    """items: (uid, k, demos, query, expected, original). Returns per item {t: (grid, canvas)}."""
    samples = [(u, k, dm, q, None) for u, k, dm, q, *_ in items]
    out = [None] * len(samples)
    for b in token_budget_batches(samples, 10, CFG["max_tokens"]):
        batch = collate([samples[i] for i in b], 10, dev)
        outs = model(batch, 16, read_at=LOOPS)
        dec = {t: decode(*outs[t], 10)[0] for t in LOOPS}
        canv = {t: outs[t][0].argmax(-1).cpu().numpy().astype(np.int8) for t in LOOPS}
        for j, i in enumerate(b):
            out[i] = {t: (dec[t][j], canv[t][j]) for t in LOOPS}
    return out


# ---------------------------------------------------------------- Part A
def stage_sensitivity():
    dev = torch.device(CFG["device"])
    with GPUBudget(ROOT / CFG["gpu_ledger"], CFG["gpu_cap_s"], "task3:sensitivity") as gb, \
            CPUBudget(ROOT / CFG["cpu_ledger"], CFG["cpu_cap_s"], "task3:sensitivity") as cb:
        t0 = time.time()
        model = load_model(dev)
        d = ARCData(V2_ROOT); fam = family_map()
        tg = d.training_targets("base", "train")
        S = subsets(d, fam)
        res = {"sets": {}}
        for name in ("instval", "trainsample"):
            eps = d.episodes("base", uids=S[name])
            conds, skipped = build_conditions(eps, tg, fam)
            orig_demos = {e.uid: e.demos for e in eps}
            ver = {c: all(verify_counterfactual(it, orig_demos[it[0]], c) for it in conds[c]) for c in ADAPTATION}
            preds = {c: predict_items(model, conds[c], dev) for c in CONDITIONS}
            gb.heartbeat(); cb.heartbeat()
            orig_pred = {(it[0], it[1]): p for it, p in zip(conds["original"], preds["original"])}
            per = {}
            for c in CONDITIONS:
                rows = []
                for it, p in zip(conds[c], preds[c]):
                    u, k, _, _, exp, orig_t = it
                    op = orig_pred[(u, k)]
                    r = {"fam": fam[u], "uid": u}
                    for t in LOOPS:
                        g, cv = p[t]
                        m = query_metrics(g, exp, cv)
                        r[t] = {"exact": m["exact"], "cell": m["cell_pred"], "dims": m["dims"],
                                "exact_orig_target": bool(g.shape == orig_t.shape and np.array_equal(g, orig_t)),
                                "changed_vs_original": not (g.shape == op[t][0].shape and np.array_equal(g, op[t][0]))}
                    rows.append(r)
                per[c] = rows
            res["sets"][name] = {"n_episodes": len(eps), "skipped": skipped, "counterfactual_verified": ver,
                                 "summary": summarise_sensitivity(per)}
            arrs = {}
            for c, rows in per.items():
                for key in ("exact", "cell", "exact_orig_target", "changed_vs_original"):
                    arrs[f"{c}__{key}"] = np.array([[r[t][key] for t in LOOPS] for r in rows], np.float32)
                arrs[f"{c}__fam"] = np.array([r["fam"] for r in rows]); arrs[f"{c}__uid"] = np.array([r["uid"] for r in rows])
            np.savez_compressed(OUT / f"sens_{name}.npz", **arrs)
        res["wall_s"] = round(time.time() - t0, 1)
        (OUT / "sensitivity.json").write_text(json.dumps(res, indent=1, default=float))
        for n, s in res["sets"].items():
            print(n, {c: {k: round(s["summary"]["overall"][c][str(t)][k], 3) for t in (1, 16) for k in ("exact",)} for c in CONDITIONS})


def summarise_sensitivity(per):
    out = {"overall": {}, "per_family": defaultdict(dict), "n": {}}
    for c, rows in per.items():
        out["n"][c] = len(rows)
        agg = {}
        for t in LOOPS:
            agg[str(t)] = {k: float(np.mean([r[t][k] for r in rows])) if rows else None
                           for k in ("exact", "cell", "dims", "exact_orig_target", "changed_vs_original")}
        out["overall"][c] = agg
        fams = sorted({r["fam"] for r in rows})
        for f in fams:
            fr = [r for r in rows if r["fam"] == f]
            out["per_family"][f][c] = {str(t): {k: float(np.mean([r[t][k] for r in fr])) for k in
                                                ("exact", "cell", "exact_orig_target", "changed_vs_original")}
                                       for t in (1, 4, 8, 16)} | {"n": len(fr)}
    out["per_family"] = dict(out["per_family"])
    return out


# ---------------------------------------------------------------- Part A control probe
def stage_probe():
    """Diagnostic control for cf_relabel: keep the ORIGINAL demos and recolour only the query with
    the same pi. If predictions still equal pi(target), colour handling comes from the query, not
    from the demonstrations. (No verified expected answer exists here; we report what it follows.)"""
    dev = torch.device(CFG["device"])
    with GPUBudget(ROOT / CFG["gpu_ledger"], CFG["gpu_cap_s"], "task3:probe") as gb, \
            CPUBudget(ROOT / CFG["cpu_ledger"], CFG["cpu_cap_s"], "task3:probe") as cb:
        model = load_model(dev)
        d = ARCData(V2_ROOT); fam = family_map()
        tg = d.training_targets("base", "train")
        S = subsets(d, fam)
        out = {}
        for name in ("instval", "trainsample"):
            eps = d.episodes("base", uids=S[name])
            orig = {e.uid: e.demos for e in eps}
            conds, _ = build_conditions(eps, tg, fam)
            items = [(u, k, orig[u], q_pi, new_t, t) for u, k, _, q_pi, new_t, t in conds["cf_relabel"]]
            preds = predict_items(model, items, dev)
            rows = {t: {"follows_pi_target": [], "equals_original_target": []} for t in LOOPS}
            for it, p in zip(items, preds):
                for t in LOOPS:
                    g = p[t][0]
                    rows[t]["follows_pi_target"].append(g.shape == it[4].shape and np.array_equal(g, it[4]))
                    rows[t]["equals_original_target"].append(g.shape == it[5].shape and np.array_equal(g, it[5]))
            out[name] = {"n": len(items), **{str(t): {k: float(np.mean(v)) for k, v in rows[t].items()} for t in LOOPS}}
            gb.heartbeat(); cb.heartbeat()
        (OUT / "probe_query_only_relabel.json").write_text(json.dumps(out, indent=1))
        print({n: {t: out[n][str(t)] for t in (1, 8, 16)} for n in out})


# ---------------------------------------------------------------- cache for B and C
def stage_cache():
    dev = torch.device(CFG["device"])
    with GPUBudget(ROOT / CFG["gpu_ledger"], CFG["gpu_cap_s"], "task3:cache") as gb, \
            CPUBudget(ROOT / CFG["cpu_ledger"], CFG["cpu_cap_s"], "task3:cache") as cb:
        t0 = time.time()
        model = load_model(dev)
        d = ARCData(V2_ROOT); fam = family_map()
        tg = d.training_targets("base", "train")
        S = subsets(d, fam)
        for name in ("instval", "fit"):
            eps = d.episodes("base", uids=S[name])
            samples = [s for e in eps for s in episode_samples(e, tg[e.uid])]
            N = len(samples)
            F = np.zeros((N, 16, N_FEAT), np.float16); E = np.zeros((N, 16), bool); CELL = np.zeros((N, 16), np.float32)
            G = np.zeros((N, 16, 10, 10), np.int8); HW = np.zeros((N, 16, 2), np.int8)
            for b in token_budget_batches(samples, 10, CFG["max_tokens"]):
                batch = collate([(*samples[i][:4], None) for i in b], 10, dev)
                outs = loop_features(model, batch)
                for t, (f, grid, H, W) in enumerate(outs):
                    f = f.cpu().numpy(); grid = grid.cpu().numpy(); H = H.cpu().numpy(); W = W.cpu().numpy()
                    for j, i in enumerate(b):
                        y = samples[i][4]
                        g = grid[j, :H[j], :W[j]]
                        m = query_metrics(g, y, grid[j])
                        F[i, t] = f[j]; E[i, t] = m["exact"]; CELL[i, t] = m["cell_pred"]
                        G[i, t] = grid[j]; HW[i, t] = (H[j], W[j])
            gb.heartbeat(); cb.heartbeat()
            np.savez_compressed(OUT / f"cache_{name}.npz", feats=F, exact=E, cell=CELL,
                                grids=G if name == "instval" else np.zeros(0), hw=HW if name == "instval" else np.zeros(0),
                                uid=np.array([s[0] for s in samples]), k=np.array([s[1] for s in samples]),
                                fam=np.array([fam[s[0]] for s in samples]))
            print(name, N, "exact@1/8/16", E[:, 0].mean(), E[:, 7].mean(), E[:, 15].mean())
        print("wall", round(time.time() - t0, 1))


if __name__ == "__main__":
    stage = sys.argv[1]
    if stage == "sensitivity":
        stage_sensitivity()
    elif stage == "cache":
        stage_cache()
    elif stage == "probe":
        stage_probe()
    elif stage in ("halting", "latency"):
        from scripts.task3_halt import stage_halting, stage_latency
        (stage_halting if stage == "halting" else stage_latency)()
    else:
        raise SystemExit(f"unknown stage {stage}")
