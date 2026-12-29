"""Task 2B final evaluation (experimenter side; counts against the aggregate GPU budget).

1. Freeze the selected checkpoint (runs2b/train/best.pt -> runs2b/frozen/selected.pt,
   read-only, SHA-256 recorded) before any held-out access.
2. Evaluate ONCE on base/heldout_instances and devval/eval through the isolated evaluator:
   predictions (grid + uncropped canvas) at every loop 1..16 plus all trivial baselines, in
   one submission per episode. Target-dependent metrics are computed inside the evaluator.
   instval (the selection set, training-side targets) uses the same metric definitions.
3. Separately timed fixed-depth forward passes (inputs only) for accuracy vs inference time.
4. Loop analytics, paired episode-bootstrap CIs, breakdowns and preregistered criteria.
"""
import hashlib
import json
import os
import shutil
import stat
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from srsi_data.evaluator import start_evaluator  # noqa: E402
from srsi_data.loader import ARCData, V2_ROOT  # noqa: E402
from srsi_data.metrics import dim_preserving, query_metrics  # noqa: E402
from srsi_model.budget import GPUBudget  # noqa: E402
from srsi_model.data import collate, episode_samples, token_budget_batches  # noqa: E402
from srsi_model.model import LoopedReasoner, ModelConfig, decode  # noqa: E402
from srsi_model.train import check_init  # noqa: E402
from scripts.eval_backbone import baselines  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
LOOPS = list(range(1, 17))
CMP = [1, 2, 4, 8]
QBF = "taskQBfDBScsibpM2ASDDAHZE"
MAXTOK = 8192


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def freeze():
    src = ROOT / "runs2b/train/best.pt"
    dst_dir = ROOT / "runs2b/frozen"; dst_dir.mkdir(parents=True, exist_ok=True)
    dst = dst_dir / "selected.pt"
    if dst.exists():
        raise RuntimeError("selected checkpoint already frozen; final evaluation runs once")
    shutil.copy2(src, dst)
    os.chmod(dst, stat.S_IRUSR | stat.S_IRGRP | stat.S_IROTH)
    log = json.loads((ROOT / "runs2b/train/log.json").read_text())
    ck = torch.load(dst, map_location="cpu", weights_only=False)
    sel_val = next(v for v in log["val"] if v["step"] == ck["step"])
    info = {"path": str(dst.relative_to(ROOT)), "sha256": sha(dst), "source": str(src.relative_to(ROOT)),
            "source_sha256": sha(src), "step": ck["step"], "selection_rule": "max instval loop-16 exact episode accuracy; ties -> min loop-16 val loss",
            "selection_val": sel_val, "frozen_at": time.time()}
    (dst_dir / "SELECTED.json").write_text(json.dumps(info, indent=1))
    return dst, info


@torch.no_grad()
def predict_full(model, samples, device):
    """{depth: (grid cropped to predicted dims, uncropped canvas)} per sample."""
    model.eval()
    out = [dict() for _ in samples]
    for b in token_budget_batches(samples, 10, MAXTOK):
        batch = collate([(*samples[i][:4], None) for i in b], 10, device)
        outs = model(batch, 16, read_at=LOOPS)
        for t in LOOPS:
            grids, _, _ = decode(*outs[t], 10)
            canv = outs[t][0].argmax(-1).to("cpu").numpy().astype(np.int8)
            for j, i in enumerate(b):
                out[i][t] = (grids[j], canv[j])
    return out


@torch.no_grad()
def timed_depths(model, samples, device, reps=2):
    """Wall time of fixed-depth forward passes (only the final read-out), ms per episode."""
    model.eval()
    batches = [collate([(*samples[i][:4], None) for i in b], 10, device) for b in token_budget_batches(samples, 10, MAXTOK)]
    model(batches[0], 16); torch.mps.synchronize()
    res = {}
    for t in LOOPS:
        best = None
        for _ in range(reps):
            torch.mps.synchronize(); ts = time.time()
            for b in batches:
                model(b, t)
            torch.mps.synchronize(); dt = time.time() - ts
            best = dt if best is None else min(best, dt)
        res[t] = 1000 * best / len(samples)
    return res


def variants_for(ep, preds_by_query):
    v = {f"loops={t}": [{"grid": p[t][0], "canvas": p[t][1]} for p in preds_by_query] for t in LOOPS}
    v.update(baselines(ep))
    return v


def score_local(eps, variants, targets):
    """instval: identical metric definitions, computed here (training-side targets)."""
    rep = {}
    for e in eps:
        tg = targets[e.uid]
        m = {}
        for k, vv in variants[e.uid].items():
            m[k] = [query_metrics(p["grid"], t, p["canvas"]) if isinstance(p, dict) else query_metrics(p, t, None)
                    for p, t in zip(vv, tg)]
        rep[e.uid] = {"metrics": m, "queries": [{"dim_preserving": dim_preserving(q.shape, t), "target_shape": list(t.shape)}
                                                for q, t in zip(e.queries, tg)]}
    return rep


def run_set(model, d, split, uids, device, fam, local_targets=None):
    eps = d.episodes(split, uids=uids)
    samples = [s for e in eps for s in episode_samples(e)]
    preds = predict_full(model, samples, device)
    byq = defaultdict(list)
    for s, p in zip(samples, preds):
        byq[s[0]].append(p)
    variants = {e.uid: variants_for(e, byq[e.uid]) for e in eps}
    if local_targets is not None:
        rep = score_local(eps, variants, local_targets)
    else:
        learner, control = start_evaluator(V2_ROOT, split)
        try:
            for u, v in variants.items():
                learner.submit(u, v)
            control.close()
            rep = control.report()
        finally:
            control.shutdown()
    return {u: {"fam": fam[u], "metrics": r["metrics"], "queries": r["queries"]} for u, r in rep.items()}, samples


# ---------------------------------------------------------------- analysis
def episode_table(rep, keys):
    """Arrays over episodes: exact episode per variant, query-level metric means, flags."""
    uids = sorted(rep)
    T = {"uid": uids, "fam": np.array([rep[u]["fam"] for u in uids]),
         "dim_pres": np.array([all(q["dim_preserving"] for q in rep[u]["queries"]) for u in uids])}
    for k in keys:
        ms = [rep[u]["metrics"][k] for u in uids]
        T[k] = {"exact_episode": np.array([all(m["exact"] for m in q) for q in ms], float)}
        for mk in ("exact", "dims", "cell_pred", "cell_true_region", "exact_true_dims"):
            vals = [[m[mk] for m in q] for q in ms]
            if any(v is None for q in vals for v in q):
                continue
            T[k][mk + "_q"] = [np.array(q, float) for q in vals]
    return T


def summarise(T, sel, keys):
    out = {"n_episodes": int(sel.sum()), "n_queries": int(sum(len(T[keys[0]]["exact_q"][i]) for i in np.where(sel)[0]))}
    for k in keys:
        r = {"exact_episode": float(T[k]["exact_episode"][sel].mean()) if sel.any() else None}
        for mk in ("exact", "dims", "cell_pred", "cell_true_region", "exact_true_dims"):
            if mk + "_q" in T[k]:
                qs = np.concatenate([T[k][mk + "_q"][i] for i in np.where(sel)[0]]) if sel.any() else np.array([])
                r[mk + ("_query" if mk == "exact" else "")] = float(qs.mean()) if len(qs) else None
        out[k] = r
    return out


def loop_dynamics(T, sel):
    E = np.stack([T[f"loops={t}"]["exact_episode"][sel] for t in LOOPS], 1)  # [n, 16]
    n = len(E)
    first = [int(np.argmax(r) + 1) if r.any() else None for r in E]
    stable = []
    for r in E:
        if not r[-1]:
            stable.append(None); continue
        t = 16
        while t > 1 and r[t - 2]:
            t -= 1
        stable.append(t)
    up = int(((E[:, :-1] == 0) & (E[:, 1:] == 1)).sum()); down = int(((E[:, :-1] == 1) & (E[:, 1:] == 0)).sum())
    solved16 = E[:, 15] == 1
    unsolved_early = (E[:, [0, 1, 3, 7]] == 0).all(1)
    return {"n": n, "first_correct_loop_hist": dict(sorted(Counter([f for f in first if f]).items())),
            "never_correct": int(sum(f is None for f in first)),
            "first_stable_loop_hist": dict(sorted(Counter([s for s in stable if s]).items())),
            "not_correct_at_16": int(sum(s is None for s in stable)),
            "incorrect_to_correct_transitions": up, "correct_to_incorrect_transitions": down,
            "episodes_with_any_flip": int(((E[:, :-1] != E[:, 1:]).any(1)).sum()),
            "solved_at_16": int(solved16.sum()),
            "frac_solved16_unsolved_at_1_2_4_8": float((solved16 & unsolved_early).sum() / max(1, solved16.sum()))}


def boot_gain(T, sel, a=16, bs=CMP, n_boot=5000, seed=0):
    rng = np.random.default_rng(seed)
    E16 = T[f"loops={a}"]["exact_episode"][sel]
    n = len(E16)
    idx = rng.integers(0, n, (n_boot, n)) if n else None
    out = {}
    for b in bs:
        diff = E16 - T[f"loops={b}"]["exact_episode"][sel]
        if n == 0:
            out[f"16-{b}"] = None; continue
        bt = diff[idx].mean(1)
        out[f"16-{b}"] = {"gain": float(diff.mean()), "ci95": [float(np.percentile(bt, 2.5)), float(np.percentile(bt, 97.5))],
                          "n": int(n)}
    return out


def analyse(rep):
    keys = [f"loops={t}" for t in LOOPS] + sorted({k for r in rep.values() for k in r["metrics"] if k.startswith("base:")})
    T = episode_table(rep, keys)
    alls = np.ones(len(T["uid"]), bool)
    groups = {"all": alls, "excluding_QBfDBScs": T["fam"] != QBF,
              "dimension_preserving": T["dim_pres"], "dimension_changing": ~T["dim_pres"]}
    res = {"groups": {}, "per_generator": {}}
    for g, sel in groups.items():
        res["groups"][g] = {"metrics": summarise(T, sel, keys), "dynamics": loop_dynamics(T, sel), "loop_gain": boot_gain(T, sel)}
    for f in sorted(set(T["fam"])):
        sel = T["fam"] == f
        res["per_generator"][f] = {"metrics": {k: v for k, v in summarise(T, sel, keys).items()
                                                 if k in ("n_episodes", "n_queries", "loops=1", "loops=2", "loops=4", "loops=8", "loops=16")
                                                 or k.startswith("base:")},
                                   "dynamics": loop_dynamics(T, sel), "loop_gain": boot_gain(T, sel),
                                   "dim_preserving_frac": float(T["dim_pres"][sel].mean())}
    return res


def criteria(h):
    a = h["groups"]["all"]; m16 = a["metrics"]["loops=16"]
    g = a["loop_gain"]["16-1"]
    pos = [f for f, r in h["per_generator"].items() if r["loop_gain"]["16-1"]["gain"] > 0]
    pos_ci = [f for f, r in h["per_generator"].items() if r["loop_gain"]["16-1"]["ci95"][0] > 0]
    return {
        "exact_episode@16 >= 0.10": {"value": m16["exact_episode"], "pass": m16["exact_episode"] >= 0.10},
        "dims@16 >= 0.85": {"value": m16["dims"], "pass": m16["dims"] >= 0.85},
        "cell_pred@16 >= 0.65": {"value": m16["cell_pred"], "pass": m16["cell_pred"] >= 0.65,
                                 "note": "cell accuracy with predicted dimensions; cell_true_region reported alongside"},
        "exact_episode@16 excluding QBfDBScs >= 0.05": {"value": h["groups"]["excluding_QBfDBScs"]["metrics"]["loops=16"]["exact_episode"],
                                                         "pass": h["groups"]["excluding_QBfDBScs"]["metrics"]["loops=16"]["exact_episode"] >= 0.05},
        "gain 16-1 >= 0.02 with CI lower > 0": {"value": g["gain"], "ci95": g["ci95"], "pass": g["gain"] >= 0.02 and g["ci95"][0] > 0},
        ">= 3 generators with positive 16-1 gain": {"value": len(pos), "generators": pos, "pass": len(pos) >= 3,
                                                     "stricter_ci_lower_gt_0": pos_ci},
    }


def main():
    cfg = json.loads((ROOT / "configs/task2b.json").read_text())
    with GPUBudget(ROOT / cfg["ledger"], cfg["budget_cap_s"], "eval2b") as budget:
        t0 = time.time()
        sel_path, info = freeze()
        dev = torch.device(cfg["device"])
        ck = torch.load(sel_path, map_location="cpu", weights_only=False)
        check_init(ck)
        model = LoopedReasoner(ModelConfig(**ck["model_config"])).to(dev)
        model.load_state_dict(ck["model"]); model.eval()
        d = ARCData(V2_ROOT)
        fam = json.loads((ROOT / "configs/experimenter_family_map_v2.json").read_text())
        fam = {u: g.split("/")[-1] for u, g in fam.items()}
        split = json.loads((ROOT / cfg["split_file"]).read_text())
        out = {"selected": info, "device": "Apple M5 GPU (PyTorch MPS)"}
        ev = ROOT / "runs2b/eval"; ev.mkdir(parents=True, exist_ok=True)

        def checkpoint_out():
            (ev / "final_eval.json").write_text(json.dumps(out, indent=1, default=float))
        # held-out sets first: they are the primary results (partial results are saved after each)
        rep_h, samples_h = run_set(model, d, "base", d.uids("base", "heldout_instances"), dev, fam)
        out["heldout"] = analyse(rep_h); out["criteria_heldout"] = criteria(out["heldout"]); checkpoint_out(); budget.heartbeat()
        rep_d, _ = run_set(model, d, "devval", d.uids("devval", "eval"), dev, fam)
        out["devval"] = analyse(rep_d); checkpoint_out(); budget.heartbeat()
        tg = d.training_targets("base", "train")
        rep_iv, _ = run_set(model, d, "base", split["instval"], dev, fam, local_targets=tg)
        out["instval_selection_set"] = analyse(rep_iv); checkpoint_out(); budget.heartbeat()
        rng = np.random.default_rng(0)
        tsel = sorted(rng.choice(len(samples_h), 160, replace=False).tolist())
        out["timing_ms_per_episode"] = timed_depths(model, [samples_h[i] for i in tsel], dev, reps=1)
        out["timing_note"] = "fixed-depth forward passes (final read-out only), 160 held-out query inputs, one timed pass after warm-up, 8192-token batches"
        out["wall_s"] = round(time.time() - t0, 1)
        checkpoint_out()
        print(json.dumps(out["criteria_heldout"], indent=1, default=float))
        print("wall", out["wall_s"])


if __name__ == "__main__":
    main()
