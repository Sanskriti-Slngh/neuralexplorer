"""Task 7B: computational self-improvement pilot (TASK7B_PREREG.md). Nothing beyond build / profile / smoke runs
before the independent source-code review.

    build                 CPU   prior-hash exclusion (5D-R train/profile/dev, 7A probes), validation + sealed splits,
                                manifest, exclusion and distribution reports, heuristic baselines (validation only)
    profile               GPU   per-step costs and memory of every stage
    s1                    GPU   S1 = S0 fine-tuned on the training-family MIXTURE with the multi-depth objective
                                (= the equal-total-compute mixture of the specialist gate)
    specialists           GPU   one full-parameter specialist per training family (from S0)
    gate_full             GPU   generic headroom (S1 vs S0), full-parameter specialisation headroom H_f, common target
    rank4                 GPU   rank-4 family edits and one shared rank-4 edit on S1 (generator's exact edit space)
    gate_rank             GPU   rank-constrained headroom
    tune                  GPU   conventional task-local baselines on S1 (validation)
    overfit               GPU   G1 fixed-episode overfit check (4 episodes)
    pilot                 GPU   G1 meta-learning-rate pilot (first 200 steps of the 1,000-step schedule)
    smoke                 CPU   every stage at tiny size into runs7b/smoke/ (results are not findings)
Gates are enforced: a stage refuses to run unless the preceding gate passed (except in smoke).
Sealed test targets are never read by any stage here (srsi_env.flood_store.FloodData.targets refuses and logs).
"""
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from srsi_env import flood_families as FF  # noqa: E402
from srsi_env.flood_store import FloodData, retention_episode, write_split  # noqa: E402
from srsi_meta import flood_adapt as FA  # noqa: E402
from srsi_meta.adapt import Held  # noqa: E402
from srsi_meta.edits import EditSpace  # noqa: E402
from srsi_meta.generator import UpdateGenerator  # noqa: E402
from srsi_meta.meta_train import meta_train, monitor_row, train_external  # noqa: E402
from srsi_meta.rules import Adam  # noqa: E402
from srsi_meta.stats import hier_bootstrap, paired_difference  # noqa: E402
from srsi_meta.transfer import health_6ct  # noqa: E402
from srsi_model.budget import CPUBudget, GPUBudget  # noqa: E402
from srsi_model.model import LoopedReasoner, ModelConfig  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "runs7b"
S0_CKPT = ROOT / "runs5dr" / "ckpt" / "flood_original_step5000.pt"
GPU_CAP, CPU_CAP = 2400, 600
TRAIN = FF.TRAIN_FAMILIES
SIZES = {"val_in": 32, "val_out": 32, "val_hard": 32, "val_ret": 512, "test_in": 25, "test_out": 50, "test_hard": 50, "test_ret": 512,
         "n_S": 16, "n_Q_eval": 64, "n_Q_train": 32, "n_R": 16}          # val_in / test_in: episodes PER training family
EXT = {"steps_specialist": 1200, "steps_mixture": 4800, "r4_steps_specialist": 1000, "r4_steps_shared": 4000, "lr_full": 3e-4, "lr_edit": 1e-3, "batch_support": 16, "batch_query": 16,
       "warm": 50, "floor": 0.1, "eval_every": 1000, "ckpt_every": 500}
GEN = {"K": 4, "K_diag": 8, "tau": 0.1, "meta_batch": 4, "overfit_steps": 200, "overfit_lrs": [1e-2], "pilot_lrs": [1e-3, 3e-3, 1e-2],
       "pilot_steps": 150, "main_schedule": 1000, "monitor_every": 25, "pilot_val_per_family": 16}
TUNE = {"grids": {"SGD_dense": [0.01, 0.03, 0.1, 0.3, 1.0, 3.0], "LoRA_SGD": [0.01, 0.03, 0.1, 0.3, 1.0, 3.0],
                  "Adam_dense": [1e-4, 3e-4, 1e-3, 3e-3, 1e-2, 3e-2], "LoRA_Adam": [1e-4, 3e-4, 1e-3, 3e-3, 1e-2, 3e-2]},
        "val_per_family": 4, "max_extensions": 2}
GATE = {"acc_drop_stop": 0.02, "full_min_loops": 0.5, "rank_min_loops": 0.25, "min_families": 2, "overfit_min_loops": 1.0, "overfit_acc_tol": 0.01, "target_offset": 0.01}
STREAM = {"external": 0, "generator": 100_000, "overfit": 200_000}       # disjoint train-stream index ranges
SMOKE = False


def device():
    return torch.device("cpu") if SMOKE or not torch.backends.mps.is_available() else torch.device("mps")


def sync(dev):
    if dev.type == "mps":
        torch.mps.synchronize()


def load_model(path, dev):
    ck = torch.load(path, map_location="cpu", weights_only=False)
    m = LoopedReasoner(ModelConfig(**ck["model_config"])); m.load_state_dict(ck["model"], strict=True)
    m.requires_grad_(False); m.eval()
    return m.to(dev)


def save_model(m, path, extra=None):
    torch.save({"model": {k: v.detach().cpu() for k, v in m.state_dict().items()}, "model_config": m.cfg.__dict__, **(extra or {})}, path)


def data():
    return FloodData(OUT / "data")


def train_exclusion():
    return frozenset(json.loads((OUT / "data" / "train_exclusion_hashes.json").read_text()))


# ---------------------------------------------------------------- build (CPU)
def prior_hashes():
    """Every flood grid used before Task 7B: 5D-R training stream (steps 1-5,000), its profile batches, its 320-grid
    held-out (now development) set, and the Task 7A probes."""
    from scripts import task5dr as R
    from scripts import task7a_inspect as P
    src = {}
    ev, _, ex = R.flood_eval_set(); src["5dr_dev"] = {FF.ghash(s[3]) for s in ev}
    src["5dr_train"] = {FF.ghash(s[3]) for st in range(1, 5001) for s in R.flood_train_batch(st, ex)}
    _, _, ex4 = R.flood_eval_set(4); src["5dr_profile"] = {FF.ghash(s[3]) for st in range(12) for s in R.flood_train_batch(10_000 + st, ex4)}
    pr = set()
    for fam in P.FAMILIES:
        pr |= {FF.ghash(x[0]) for x in P.probe_set(fam, 96, (5, 6) if fam.startswith(("serp", "rooms")) else (4, 6), ex)}
    for sides in ((3, 6), (7, 8)):
        pr |= {FF.ghash(x[0]) for x in P.probe_set("random_5dr", 96, sides, ex)}
    src["7a_probes"] = pr
    return src


def build_splits(root, prior, sizes):
    """Validation splits (exclusion: prior), then sealed splits (exclusion: prior + validation). Returns the manifest."""
    man = {"created": time.strftime("%Y-%m-%dT%H:%M:%S"), "splits": {}, "exclusion": {}}
    excl = set(prior); report = {}

    def eps(split, fams, per, hard=False):
        out = []
        for f in fams:
            out += [FF.make_episode((split, f, i), f, sizes["n_S"], sizes["n_Q_eval"], exclude=excl, hard=hard) for i in range(per)]
        return out

    def ret(split, n):
        r = FF.rng("retention", split); items = []; seen = set()
        for i in range(n):
            g, y, d, k = FF.base_instance(r, i % 5, exclude=FF._Either(excl, seen)); seen.add(FF.ghash(g)); items.append((g, y, d))
        return retention_episode(items, {"family": "base_5dr", "d_query": [x[2] for x in items]})

    plan = [("val_in", lambda: eps("val_in", TRAIN, sizes["val_in"]), False), ("val_out", lambda: eps("val_out", FF.VAL_OUT_FAMILIES, sizes["val_out"]), False),
            ("val_hard", lambda: eps("val_hard", ("SH",), sizes["val_hard"], hard=True), False), ("val_ret", lambda: [ret("val_ret", sizes["val_ret"])], False),
            ("test_in", lambda: eps("test_in", TRAIN, sizes["test_in"]), True),
            ("test_out", lambda: eps("test_out", ("SV",), sizes["test_out"]) + eps("test_out", ("SP",), sizes["test_out"]), True),
            ("test_hard", lambda: eps("test_hard", ("SH",), sizes["test_hard"], hard=True), True), ("test_ret", lambda: [ret("test_ret", sizes["test_ret"])], True)]
    for name, fn, sealed in plan:
        E = fn()
        hs = write_split(root, name, E, sealed, man)
        report[name] = {"overlap_with_exclusion_before_write": len(set(hs) & excl), "rejected_by_exclusion_or_duplicate": int(sum(e.meta.get("rejected_by_exclusion_or_duplicate", 0) for e in E))}
        excl |= set(hs)
        man["splits"][name]["distribution"] = distribution(E)
    man["exclusion"] = {"prior_union": len(prior), "per_split": report}
    return man, excl


def distribution(E):
    fam = {}
    for e in E:
        f = e.meta["family"]; fam.setdefault(f, {"episodes": 0, "d": [], "unr": []})
        fam[f]["episodes"] += 1; fam[f]["d"] += e.meta["d_query"]; fam[f]["unr"] += e.meta.get("unreachable_query", [])
    return {f: {"episodes": v["episodes"], "d_mean": float(np.mean(v["d"])), "d_max": int(np.max(v["d"])), "d_p90": float(np.percentile(v["d"], 90)),
                "unreachable_share": float(np.mean(v["unr"])) if v["unr"] else None} for f, v in fam.items()}


def heuristics(D, splits):
    from scripts.task5dr import baseline_preds
    out = {}
    for name in splits:
        meta = D.meta(name); res = {}
        for (sup, q), m in zip(D.episodes(name), meta):
            f = m["family"]
            for g, y in q:
                p = baseline_preds(g)
                for k in ("copy", "fill_all_empty", "geodesic_le4", "geodesic_le8"):
                    res.setdefault(f, {}).setdefault(k, []).append(bool(np.array_equal(p[k], y)))
        out[name] = {f: {k: float(np.mean(v)) for k, v in d.items()} for f, d in res.items()}
    return out


def stage_build():
    root = OUT / "data"; root.mkdir(parents=True, exist_ok=True)
    t0 = time.time(); prior = prior_hashes(); t_prior = time.time() - t0
    allp = set().union(*prior.values())
    man, excl = build_splits(root, allp, SIZES)
    man["exclusion"]["prior_sources"] = {k: len(v) for k, v in prior.items()}
    man["exclusion"]["prior_union"] = len(allp)
    man["exclusion"]["prior_overlaps"] = {f"{a}&{b}": len(prior[a] & prior[b]) for a in prior for b in prior if a < b}
    (root / "train_exclusion_hashes.json").write_text(json.dumps(sorted(excl)))
    man["train_exclusion"] = {"path": "train_exclusion_hashes.json", "n": len(excl), "note": "prior + every validation and sealed grid; the training streams reject these"}
    man["sizes"] = SIZES; man["prior_hash_time_s"] = round(t_prior, 1)
    (root / "manifest.json").write_text(json.dumps(man, indent=1))
    D = data(); h = heuristics(D, ["val_in", "val_out", "val_hard"])
    (OUT / "data_report.json").write_text(json.dumps({"distribution": {k: v["distribution"] for k, v in man["splits"].items()},
                                                      "exclusion": man["exclusion"], "heuristic_exact_validation_only": h}, indent=1))
    print(json.dumps({"exclusion": man["exclusion"], "heuristics": h}, indent=1)[:3000])


# ---------------------------------------------------------------- episode streams (deterministic; optionally pre-generated)
_CACHE = {}


def _cached(kind):
    if kind not in _CACHE:
        p = OUT / "cache" / f"{kind}.pkl.gz"
        from srsi_env.flood_store import _load
        _CACHE[kind] = _load(p) if p.exists() else None
    return _CACHE[kind]


def ext_episode(f, i, excl):
    c = _cached("external")
    if c is not None and i < len(c[f]):
        return c[f][i]
    ep = FF.train_episode(f, STREAM["external"] + i, EXT["batch_support"], EXT["batch_query"], excl)
    return ep.support + ep.query


def ext_batch(fams, excl):
    """External training step s: episode (fam = fams[(s-1) % len], idx = (s-1) // len): 16 support + 16 query
    instances. The mixture at 4N steps sees exactly the union of the four specialists' first N episodes."""
    return lambda s: ext_episode(fams[(s - 1) % len(fams)], (s - 1) // len(fams), excl)


def gen_episode_uncached(excl, step, j, n_Q=None, offset=STREAM["generator"], mb=None):
    mb = mb or GEN["meta_batch"]; n_Q = n_Q or SIZES["n_Q_train"]
    idx = (step - 1) * mb + j
    f = TRAIN[idx % len(TRAIN)]
    ep = FF.train_episode(f, offset + idx // len(TRAIN), SIZES["n_S"], n_Q, excl)
    r = FF.rng("gen_ret", offset, step, j)
    R = [FF.base_instance(r, k % 5, exclude=excl)[:2] for k in range(SIZES["n_R"])]
    return {"support": ep.support, "query": ep.query, "ret": R}


def gen_episode(excl):
    def fn(step, j):
        c = _cached("generator")
        if c is not None and step - 1 < len(c) and j < len(c[step - 1]):
            return c[step - 1][j]
        return gen_episode_uncached(excl, step, j)
    return fn


def stage_cache():
    """CPU: pre-generate the external-training episodes (shared by S1, specialists and rank-4 runs) and the
    generator pilot stream (identical for every candidate); identical to on-the-fly generation (tested)."""
    from srsi_env.flood_store import _dump
    excl = train_exclusion(); (OUT / "cache").mkdir(exist_ok=True); info = {}
    n = max(EXT["steps_specialist"], EXT["r4_steps_specialist"], -(-EXT["steps_mixture"] // len(TRAIN)), -(-EXT["r4_steps_shared"] // len(TRAIN)))
    t = time.time()
    ext = {f: [ext_episode_uncached(f, i, excl) for i in range(n)] for f in TRAIN}
    _dump(ext, OUT / "cache" / "external.pkl.gz"); info["external"] = {"episodes_per_family": n, "s": round(time.time() - t, 1)}
    t = time.time()
    gen = [[gen_episode_uncached(excl, s, j) for j in range(GEN["meta_batch"])] for s in range(1, GEN["pilot_steps"] + 1)]
    _dump(gen, OUT / "cache" / "generator.pkl.gz"); info["generator"] = {"meta_steps": len(gen), "s": round(time.time() - t, 1)}
    from srsi_env.flood_store import _sha
    info["sha256"] = {k: _sha(OUT / "cache" / f"{k}.pkl.gz") for k in ("external", "generator")}
    (OUT / "cache" / "cache_manifest.json").write_text(json.dumps(info, indent=1)); _CACHE.clear(); print(json.dumps(info))


def ext_episode_uncached(f, i, excl):
    ep = FF.train_episode(f, STREAM["external"] + i, EXT["batch_support"], EXT["batch_query"], excl)
    return ep.support + ep.query


# ---------------------------------------------------------------- losses
def full_loss(model, dev):
    def fn(pairs):
        b = FA.batch_of([g for g, _ in pairs], [y for _, y in pairs], dev)
        outs, _ = FA.run_loops(model, b, FA.T_MAX, range(1, FA.T_MAX + 1))
        L, _ = FA.per_loop_losses(outs, b, range(1, FA.T_MAX + 1))
        return FA.multi_depth(L), {"reason": float(L[-1].mean().detach()), "c_surr": float(L.mean().detach())}
    return fn


def edit_loss(model, space, st, dev, lam_m=0.1, tau=GEN["tau"]):
    """Rank-4 edit in the generator's exact space (A from A0, B from 0, trust-region projection); same objective
    (reasoning + compute surrogate) + the update-magnitude penalty."""
    def fn(pairs):
        p = space.project(st, tau)
        Lt = FA.edit_losses(model, space, p, pairs, dev)
        mag = sum(r ** 2 for r in space.rel_norms(p))
        return FA.multi_depth(Lt) + lam_m * mag, {"reason": float(Lt[-1].mean().detach()), "c_surr": float(Lt.mean().detach()), "mag": float(mag.detach())}
    return fn


# ---------------------------------------------------------------- evaluation
def eval_episodes(model, eps, dev, space=None, edit_fn=None):
    rows = []
    for sup, q in eps:
        st = edit_fn(sup) if edit_fn is not None else None
        E, S = FA.predict_matrix(model, [g for g, _ in q], [y for _, y in q], dev, space=space, st=st)
        rows.append((E, S))
    return rows


def summarise(rows, fams=None, alpha=None):
    E = np.concatenate([r[0] for r in rows]); S = np.concatenate([r[1] for r in rows])
    out = {"pooled": FA.frontier(E), "W_per_episode": [float(FA.wrong_loops(r[0]).mean()) for r in rows],
           "stability_halt": {f"k{k}": dict(zip(("acc", "mean_loops"), FA.stability_halt(E, S, k=k))) for k in (1, 2)}}
    if alpha is not None:
        out["common_target"] = {"alpha": alpha, "depth": FA.target_depth(out["pooled"]["acc_by_loop"], alpha)}
    if fams is not None:
        out["by_family"] = {}
        for f in sorted(set(fams)):
            idx = [i for i, x in enumerate(fams) if x == f]
            Ef = np.concatenate([rows[i][0] for i in idx])
            out["by_family"][f] = {"frontier": FA.frontier(Ef), "W_per_episode": [out["W_per_episode"][i] for i in idx]}
    return out


def val(D, name, per_family=None):
    eps, meta = D.episodes(name), D.meta(name)
    fams = [m["family"] for m in meta]
    if per_family is not None:
        keep = [i for i, f in enumerate(fams) if sum(1 for j in range(i) if fams[j] == f) < per_family]
        eps, fams = [eps[i] for i in keep], [fams[i] for i in keep]
    return eps, fams


def headroom(rows_ref, rows_spec_by_f, fams, thr, ret_ref=None, ret_spec=None, retention_stops=False):
    """H_f = W(reference) - W(specialist f) on family-f episodes, paired over episodes, with loop-8 accuracy and
    retention alongside (Addendum P1). correctness_stop: a PASSING family whose in-family loop-8 accuracy drops by
    more than GATE["acc_drop_stop"] (or, if retention_stops, whose val_ret loop-8 accuracy does) -> stop for review."""
    res = {}
    for f in TRAIN:
        idx = [i for i, x in enumerate(fams) if x == f]
        a = [float(FA.wrong_loops(rows_ref[i][0]).mean()) for i in idx]
        b = [float(FA.wrong_loops(rows_spec_by_f[f][k][0]).mean()) for k, i in enumerate(idx)]
        ci = paired_difference([a], [b])
        acc_r = float(np.concatenate([rows_ref[i][0] for i in idx])[:, 7].mean())
        acc_s = float(np.concatenate([r[0] for r in rows_spec_by_f[f]])[:, 7].mean())
        acc8_diff = paired_difference([[float(rows_spec_by_f[f][k][0][:, 7].mean()) for k in range(len(idx))]], [[float(rows_ref[i][0][:, 7].mean()) for i in idx]])
        row = {"H": ci["mean"], "lo": ci["lo"], "hi": ci["hi"], "W_ref": float(np.mean(a)), "W_spec": float(np.mean(b)),
               "acc8_ref": acc_r, "acc8_spec": acc_s, "acc8_spec_minus_ref": acc8_diff, "passes": bool(ci["mean"] >= thr and ci["lo"] > 0)}
        if ret_ref is not None and ret_spec is not None:
            row["retention_acc8_ref"] = ret_ref["acc_by_loop"]["8"]; row["retention_acc8_spec"] = ret_spec[f]["acc_by_loop"]["8"]
            row["retention_W_ref"] = ret_ref["W"]; row["retention_W_spec"] = ret_spec[f]["W"]
        flag = row["passes"] and (acc_r - acc_s > GATE["acc_drop_stop"] or
                                  (retention_stops and ret_ref is not None and row["retention_acc8_ref"] - row["retention_acc8_spec"] > GATE["acc_drop_stop"]))
        row["correctness_flag"] = bool(flag)
        res[f] = row
    res["n_families_passing"] = sum(res[f]["passes"] for f in TRAIN)
    res["gate_passes"] = res["n_families_passing"] >= GATE["min_families"]
    res["correctness_stop"] = any(res[f]["correctness_flag"] for f in TRAIN)
    res["proceed"] = bool(res["gate_passes"] and not res["correctness_stop"])
    return res


# ---------------------------------------------------------------- GPU stages
def _ckpt(name):
    (OUT / "ckpt").mkdir(parents=True, exist_ok=True)
    return OUT / "ckpt" / name


def train_full(name, fams, steps, dev, base=S0_CKPT):
    model = load_model(base, dev); model.train()
    excl = train_exclusion(); D = data(); veps, vf = val(D, "val_in", per_family=2)
    keep = [i for i, f in enumerate(vf) if f in fams]; veps = [veps[i] for i in keep]
    ck = _ckpt(f"{name}.train.pt")
    log = train_external(list(model.parameters()), full_loss(model, dev), ext_batch(fams, excl), steps, EXT["lr_full"], warm=EXT["warm"], floor=EXT["floor"],
                         ckpt=ck, ckpt_every=EXT["ckpt_every"], resume=ck if ck.exists() else None, eval_fn=lambda: _eval_and_back(model, veps, dev),
                         eval_every=EXT["eval_every"], state=lambda: {k: v.detach().cpu().clone() for k, v in model.state_dict().items()},
                         load=lambda d: model.load_state_dict(d))
    model.eval(); model.requires_grad_(False)
    save_model(model, _ckpt(f"{name}.pt"), {"fams": list(fams), "steps": steps})
    (OUT / f"train_{name}.json").write_text(json.dumps(log, indent=1))
    return model, log


def _eval_and_back(model, eps, dev):
    model.eval()
    with torch.no_grad():
        W = summarise(eval_episodes(model, eps, dev))["pooled"]["W"]
    model.train()
    return {"W_val_subset": W}


def train_edit(name, fams, steps, dev, base):
    model = load_model(base, dev); space = EditSpace(model)
    st = {"A": [a.clone() for a in space.A0], "B": [torch.zeros_like(b) for b in space.zeros()["B"]]}
    params = st["A"] + st["B"]; excl = train_exclusion(); D = data(); veps, vf = val(D, "val_in", per_family=2)
    veps = [e for e, f in zip(veps, vf) if f in fams]
    ck = _ckpt(f"{name}.train.pt")
    ev = lambda: {"W_val_subset": summarise(eval_episodes(model, veps, dev, space=space, edit_fn=lambda s: space.project({k: [x.detach() for x in v] for k, v in st.items()}, GEN["tau"])))["pooled"]["W"]}
    log = train_external(params, edit_loss(model, space, st, dev), ext_batch(fams, excl), steps, EXT["lr_edit"], warm=EXT["warm"], floor=EXT["floor"],
                         ckpt=ck, ckpt_every=EXT["ckpt_every"], resume=ck if ck.exists() else None, eval_fn=ev, eval_every=EXT["eval_every"])
    final = space.project({k: [x.detach().cpu() for x in v] for k, v in st.items()}, GEN["tau"])
    torch.save({"edit": final, "fams": list(fams), "steps": steps, "base": str(base)}, _ckpt(f"{name}.pt"))
    (OUT / f"train_{name}.json").write_text(json.dumps(log, indent=1))
    return log


def save_rows(name, rows):
    (OUT / "eval_arrays").mkdir(exist_ok=True)
    np.savez_compressed(OUT / "eval_arrays" / f"{name}.npz", E=np.stack([r[0] for r in rows]), S=np.stack([r[1] for r in rows]))


def load_rows(name):
    z = np.load(OUT / "eval_arrays" / f"{name}.npz")
    return list(zip(z["E"], z["S"]))


def overfit_episodes(excl):
    fixed = []
    for k, f in enumerate(TRAIN):
        ep = FF.train_episode(f, STREAM["overfit"], SIZES["n_S"], 2 * SIZES["n_Q_train"], excl)
        r = FF.rng("overfit_ret", k)
        fixed.append({"support": ep.support, "query": ep.query[:SIZES["n_Q_train"]], "fresh": ep.query[SIZES["n_Q_train"]:],
                      "ret": [FF.base_instance(r, i % 5, exclude=excl)[:2] for i in range(SIZES["n_R"])]})
    return fixed


def stage_generic():
    """After S1: generic efficiency (S0 vs S1) on every validation split, the common target, and S1's remaining
    wrong-loop headroom on the four fixed overfit episodes (is the >= 1-loop criterion attainable at all?)."""
    dev = device(); D = data(); res = {}
    m0, m1 = load_model(S0_CKPT, dev), load_model(_ckpt("S1.pt"), dev)
    eps, fams = val(D, "val_in")
    r = {k: eval_episodes(m, eps, dev) for k, m in (("S0", m0), ("S1", m1))}
    for k in r:
        save_rows(f"{k}_val_in", r[k])
    alpha = summarise(r["S1"])["pooled"]["acc_by_loop"]["8"] - GATE["target_offset"]
    (OUT / "common_target.json").write_text(json.dumps({"alpha": alpha, "definition": "pooled val_in exact of S1 at loop 8 minus 0.01", "frozen": True}))
    res["common_target_alpha"] = alpha
    for k in r:
        sm = summarise(r[k], fams, alpha)
        sm["by_family"] = {f: {"W": float(np.mean(v["W_per_episode"])), **v["frontier"]} for f, v in sm["by_family"].items()}
        res[f"{k}_val_in"] = sm
    res["W_S0_minus_S1_val_in"] = paired_difference([res["S0_val_in"]["W_per_episode"]], [res["S1_val_in"]["W_per_episode"]])
    res["acc8_S1_minus_S0_val_in"] = paired_difference([[float(x[0][:, 7].mean()) for x in r["S1"]]], [[float(x[0][:, 7].mean()) for x in r["S0"]]])
    for split in ("val_out", "val_hard", "val_ret"):
        e2 = D.episodes(split)
        for k, m in (("S0", m0), ("S1", m1)):
            rows = eval_episodes(m, e2, dev); save_rows(f"{k}_{split}", rows)
            res[f"{k}_{split}"] = summarise(rows, None, alpha)
        if split != "val_ret":
            res[f"W_S0_minus_S1_{split}"] = paired_difference([res[f"S0_{split}"]["W_per_episode"]], [res[f"S1_{split}"]["W_per_episode"]])
    fx = overfit_episodes(train_exclusion())
    q = [(e["support"], e["query"]) for e in fx]
    fe = {k: summarise(eval_episodes(m, q, dev)) for k, m in (("S0", m0), ("S1", m1))}
    W1 = fe["S1"]["pooled"]["W"]
    res["fixed_overfit_episodes"] = {"S0": fe["S0"]["pooled"], "S1": fe["S1"]["pooled"], "S1_W_per_episode": fe["S1"]["W_per_episode"],
                                     "S1_remaining_W": W1, "criterion_loops": GATE["overfit_min_loops"],
                                     "criterion_attainable_in_principle": bool(W1 >= GATE["overfit_min_loops"]),
                                     "note": "the criterion needs W(S1) - W(G1) >= 1.0 with W(G1) >= 0, so it is attainable only if W(S1) >= 1.0; "
                                             "W counts loop 1, so this also requires answers to become correct earlier than S1 at a mass of 1 loop per query"}
    (OUT / "generic.json").write_text(json.dumps(res, indent=1))
    print(json.dumps({"alpha": alpha, "W_S0_S1": (res["S0_val_in"]["pooled"]["W"], res["S1_val_in"]["pooled"]["W"]),
                      "acc8": (res["S0_val_in"]["pooled"]["acc_by_loop"]["8"], res["S1_val_in"]["pooled"]["acc_by_loop"]["8"]),
                      "fixed": {k: res["fixed_overfit_episodes"][k] for k in ("S1_remaining_W", "criterion_attainable_in_principle")}}, indent=1))


def stage_s1():
    require("mps_check.json", "passes")
    dev = device(); train_full("S1", TRAIN, EXT["steps_mixture"], dev)


def stage_specialists():
    dev = device()
    for f in TRAIN:
        train_full(f"spec_{f}", (f,), EXT["steps_specialist"], dev)


def stage_gate_full():
    dev = device(); D = data(); eps, fams = val(D, "val_in"); ret = D.episodes("val_ret")
    res = {"n_val_episodes": len(eps)}
    alpha = res["common_target_alpha"] = json.loads((OUT / "common_target.json").read_text())["alpha"]
    r0, r1 = load_rows("S0_val_in"), load_rows("S1_val_in")                     # from the generic stage (same models, same data)
    res["S0"] = summarise(r0, fams, alpha); res["S1"] = summarise(r1, fams, alpha)
    res["generic_headroom_W_S0_minus_S1"] = paired_difference([res["S0"]["W_per_episode"]], [res["S1"]["W_per_episode"]])
    res["retention_val_ret"] = {k: summarise(load_rows(f"{k}_val_ret"))["pooled"] for k in ("S0", "S1")}
    spec_rows, spec_ret = {}, {}
    for f in TRAIN:
        mf = load_model(_ckpt(f"spec_{f}.pt"), dev)
        idx = [i for i, x in enumerate(fams) if x == f]
        spec_rows[f] = eval_episodes(mf, [eps[i] for i in idx], dev); save_rows(f"spec_{f}_val_in_{f}", spec_rows[f])
        res[f"spec_{f}"] = summarise(spec_rows[f], None, alpha)
        rr = eval_episodes(mf, ret, dev); save_rows(f"spec_{f}_val_ret", rr)
        spec_ret[f] = res[f"spec_{f}_retention_val_ret"] = summarise(rr)["pooled"]
    res["full_parameter_headroom"] = headroom(r1, spec_rows, fams, GATE["full_min_loops"], res["retention_val_ret"]["S1"], spec_ret, retention_stops=False)
    for k in ("S0", "S1"):
        res[k]["by_family"] = {f: {"W": float(np.mean(v["W_per_episode"])), "acc_by_loop": v["frontier"]["acc_by_loop"]} for f, v in res[k]["by_family"].items()}
    (OUT / "gate_full.json").write_text(json.dumps(res, indent=1))
    print(json.dumps({"alpha": alpha, "headroom": res["full_parameter_headroom"], "generic": res["generic_headroom_W_S0_minus_S1"]}, indent=1))


def require(gate_file, key):
    if SMOKE:
        return
    g = json.loads((OUT / gate_file).read_text())
    for k in key.split("."):
        g = g[k]
    if not g:
        raise SystemExit(f"gate {gate_file}:{key} did not pass: stage refused (the gate is not relaxed)")


def stage_rank4():
    require("gate_full.json", "full_parameter_headroom.proceed")
    dev = device()
    for f in TRAIN:
        train_edit(f"r4spec_{f}", (f,), EXT["r4_steps_specialist"], dev, _ckpt("S1.pt"))
    train_edit("r4shared", TRAIN, EXT["r4_steps_shared"], dev, _ckpt("S1.pt"))


def stage_gate_rank():
    dev = device(); D = data(); eps, fams = val(D, "val_in"); ret = D.episodes("val_ret")
    alpha = json.loads((OUT / "common_target.json").read_text())["alpha"]
    model = load_model(_ckpt("S1.pt"), dev); space = EditSpace(model)
    ed = lambda name: {k: [x.to(dev) for x in v] for k, v in torch.load(_ckpt(f"{name}.pt"), weights_only=False)["edit"].items()}
    shared = ed("r4shared"); rs = eval_episodes(model, eps, dev, space, lambda s: shared); save_rows("r4shared_val_in", rs)
    rsr = eval_episodes(model, ret, dev, space, lambda s: shared); save_rows("r4shared_val_ret", rsr)
    res = {"S1_plus_shared_rank4": summarise(rs, fams, alpha), "S1_plus_shared_rank4_retention": summarise(rsr)["pooled"],
           "S1_retention": summarise(load_rows("S1_val_ret"))["pooled"]}
    spec_rows, spec_ret = {}, {}
    for f in TRAIN:
        e = ed(f"r4spec_{f}"); idx = [i for i, x in enumerate(fams) if x == f]
        spec_rows[f] = eval_episodes(model, [eps[i] for i in idx], dev, space, lambda s, e=e: e); save_rows(f"r4spec_{f}_val_in_{f}", spec_rows[f])
        res[f"S1_plus_r4spec_{f}"] = summarise(spec_rows[f], None, alpha)
        rr = eval_episodes(model, ret, dev, space, lambda s, e=e: e); save_rows(f"r4spec_{f}_val_ret", rr)
        spec_ret[f] = res[f"S1_plus_r4spec_{f}_retention"] = summarise(rr)["pooled"]
    res["rank4_headroom"] = headroom(rs, spec_rows, fams, GATE["rank_min_loops"], res["S1_plus_shared_rank4_retention"], spec_ret, retention_stops=True)
    res["rank4_headroom_vs_P2_threshold_0.5"] = {f: res["rank4_headroom"][f]["H"] >= 0.5 and res["rank4_headroom"][f]["lo"] > 0 for f in TRAIN}
    r1 = load_rows("S1_val_in")
    res["shared_rank4_minus_S1_W"] = paired_difference([summarise(r1)["W_per_episode"]], [res["S1_plus_shared_rank4"]["W_per_episode"]])
    res["shared_rank4_acc8_minus_S1"] = res["S1_plus_shared_rank4"]["pooled"]["acc_by_loop"]["8"] - summarise(r1)["pooled"]["acc_by_loop"]["8"]
    (OUT / "gate_rank.json").write_text(json.dumps(res, indent=1))
    print(json.dumps({"rank4_headroom": res["rank4_headroom"]}, indent=1))


def adapt_edit(model, space, rule_fn, K, dev):
    def fn(sup):
        with torch.enable_grad():
            st, _ = FA.adapt_flood(model, space, rule_fn(), sup, K, dev, tau=GEN["tau"])
        return {k: [x.detach() for x in v] for k, v in st.items()}
    return fn


def stage_tune():
    require("gate_rank.json", "rank4_headroom.proceed")
    dev = device(); D = data(); eps, fams = val(D, "val_in", per_family=TUNE["val_per_family"])
    model = load_model(_ckpt("S1.pt"), dev); space = EditSpace(model)
    alpha = json.loads((OUT / "common_target.json").read_text())["alpha"]
    score = lambda cls, lr, K: float(np.mean(summarise(eval_episodes(model, eps, dev, space, adapt_edit(model, space, lambda: cls(lr), K, dev)))["W_per_episode"]))
    res = {"selection": f"mean val_in W ({TUNE['val_per_family']} episodes per family), K = 4; ties -> smaller lr", "by_method": {}}
    for name, cls in FA.CONV.items():
        sc = {lr: score(cls, lr, GEN["K"]) for lr in TUNE["grids"][name]}; added = []
        for _ in range(TUNE["max_extensions"]):
            best = min(sc, key=lambda lr: (sc[lr], lr))
            if best not in (min(sc), max(sc)):
                break
            new = best / 10 ** 0.5 if best == min(sc) else best * 10 ** 0.5
            sc[new] = score(cls, new, GEN["K"]); added.append(new)
        best = min(sc, key=lambda lr: (sc[lr], lr))
        rows = eval_episodes(model, eps, dev, space, adapt_edit(model, space, lambda: cls(best), GEN["K_diag"], dev))
        res["by_method"][name] = {"scores_K4": {str(k): v for k, v in sc.items()}, "extension_points": added, "selected": best,
                                  "still_at_edge": best in (min(sc), max(sc)), "K8_diagnostic_at_selected_lr": summarise(rows, None, alpha)["pooled"]}
        print(name, best, round(sc[best], 3), flush=True)
    res["lr0_for_generator"] = res["by_method"]["LoRA_Adam"]["selected"]
    (OUT / "tune.json").write_text(json.dumps(res, indent=1))


def gen_new(space, lr0, variant="G1"):
    torch.manual_seed(0)
    return UpdateGenerator(space, lr0, variant, rule_dim=FA.REP_DIM, stabilized=True)


def run_fn(model, space, dev, ret_base_fn):
    def fn(gen, ep):
        st, lg = FA.adapt_flood(model, space, gen, ep["support"], GEN["K"], dev, tau=GEN["tau"])
        obj, parts = FA.flood_objective(model, space, st, lg["trace"], Held(ep["query"]), Held(ep["ret"]), ret_base_fn(ep["ret"]), dev)
        return obj, parts, lg
    return fn


def ret_base(model, dev):
    def fn(R):
        with torch.no_grad():
            return FA.edit_losses(model, None, None, R, dev)[-1].mean()
    return fn


def gen_monitor(model, space, dev, probe):
    def score(st):
        E, _ = FA.predict_matrix(model, [g for g, _ in probe[1]], [y for _, y in probe[1]], dev, loops=FA.T_MAX, space=space, st={k: [x.detach() for x in v] for k, v in st.items()})
        return float(FA.wrong_loops(E).mean()) / FA.T_MAX
    return lambda gen, gn: monitor_row(model, space, gen, gn, probe[0], GEN["K"], dev, GEN["tau"], FA.adapt_flood, score)


def stage_overfit():
    require("gate_rank.json", "rank4_headroom.proceed")
    dev = device(); model = load_model(_ckpt("S1.pt"), dev); space = EditSpace(model); excl = train_exclusion()
    lr0 = json.loads((OUT / "tune.json").read_text())["lr0_for_generator"]
    fixed = overfit_episodes(excl)
    q_eps = [(e["support"], e["query"]) for e in fixed]; f_eps = [(e["support"], e["fresh"]) for e in fixed]
    base = {"query": summarise(eval_episodes(model, q_eps, dev)), "fresh": summarise(eval_episodes(model, f_eps, dev))}
    res = {"lr0": lr0, "S1": {k: v["pooled"] for k, v in base.items()}, "runs": {}}
    for mlr in GEN["overfit_lrs"]:
        g = gen_new(space, lr0); ck = _ckpt(f"overfit_{mlr}.pt")
        log = meta_train(g, lambda s, j: fixed[j], run_fn(model, space, dev, ret_base(model, dev)), GEN["overfit_steps"], mlr, len(fixed),
                         ckpt=ck, ckpt_every=50, resume=ck if ck.exists() else None, monitor_fn=gen_monitor(model, space, dev, q_eps[0]), monitor_every=GEN["monitor_every"])
        ae = adapt_edit(model, space, lambda: g, GEN["K"], dev)
        q, fr = summarise(eval_episodes(model, q_eps, dev, space, ae)), summarise(eval_episodes(model, f_eps, dev, space, ae))
        h = health_6ct(log, "G1")
        dW = base["query"]["pooled"]["W"] - q["pooled"]["W"]; dacc = q["pooled"]["acc_by_loop"]["8"] - base["query"]["pooled"]["acc_by_loop"]["8"]
        res["runs"][str(mlr)] = {"query": q["pooled"], "fresh": fr["pooled"], "W_reduction_query": dW, "acc8_change_query": dacc, "health": h, "log": log,
                                 "passes": bool(dW >= GATE["overfit_min_loops"] and dacc >= -GATE["overfit_acc_tol"] and h["healthy"])}
        print(mlr, round(dW, 3), round(dacc, 3), h["healthy"], flush=True)
        (OUT / "overfit.json").write_text(json.dumps(res, indent=1))
    res["passes"] = any(r["passes"] for r in res["runs"].values())
    (OUT / "overfit.json").write_text(json.dumps(res, indent=1))


def stage_pilot():
    require("overfit.json", "passes")
    dev = device(); model = load_model(_ckpt("S1.pt"), dev); space = EditSpace(model); excl = train_exclusion(); D = data()
    lr0 = json.loads((OUT / "tune.json").read_text())["lr0_for_generator"]
    alpha = json.loads((OUT / "common_target.json").read_text())["alpha"]
    veps, vf = val(D, "val_in", per_family=GEN["pilot_val_per_family"])
    res = {"lr0": lr0, "candidates": {}}
    for mlr in GEN["pilot_lrs"]:
        g = gen_new(space, lr0); ck = _ckpt(f"pilot_{mlr}.pt")
        log = meta_train(g, gen_episode(excl), run_fn(model, space, dev, ret_base(model, dev)), GEN["main_schedule"], mlr, GEN["meta_batch"],
                         total_steps=GEN["main_schedule"], stop_at=GEN["pilot_steps"], ckpt=ck, ckpt_every=50, resume=ck if ck.exists() else None,
                         monitor_fn=gen_monitor(model, space, dev, veps[0]), monitor_every=GEN["monitor_every"])
        s = summarise(eval_episodes(model, veps, dev, space, adapt_edit(model, space, lambda: g, GEN["K"], dev)), vf, alpha)
        res["candidates"][str(mlr)] = {"val_W": s["pooled"]["W"], "val": s, **health_6ct(log, "G1"), "log": log}
        (OUT / "pilot.json").write_text(json.dumps(res, indent=1))
        print(mlr, round(s["pooled"]["W"], 3), res["candidates"][str(mlr)]["healthy"], flush=True)
    from srsi_meta.transfer import select_meta_lr
    res["selection"] = select_meta_lr({float(k): {"val_residual": v["val_W"], "healthy": v["healthy"]} for k, v in res["candidates"].items()})
    (OUT / "pilot.json").write_text(json.dumps(res, indent=1))


# ---------------------------------------------------------------- GPU integration check (Addendum P1)
MPS_TOL = {"init_equiv_rel": 1e-5, "edit_rel_err": 1e-3, "edit_cos": 0.9999, "meta_grad_rel_err": 1e-2, "meta_grad_cos": 0.999,
           "param_after_step_rel_err": 1e-3, "merged_abs_logit": 1e-3, "external_loss_rel": 1e-4}


def stage_mps_check():
    """Generator initialisation equivalence, finite gradients and one complete meta-step on the GPU, compared with
    CPU from identical initialisation and data, within the tolerances of TASK7B_PREREG Addendum P1."""
    dev, cpu = device(), torch.device("cpu"); res = {"device": str(dev), "tolerances": MPS_TOL}
    M = {d: load_model(S0_CKPT, d) for d in (dev, cpu)}; SP = {d: EditSpace(M[d]) for d in (dev, cpu)}
    excl = train_exclusion(); eps = [gen_episode(excl)(1, j) for j in range(GEN["meta_batch"])]; sup = eps[0]["support"]
    flat = lambda st: torch.cat([x.detach().float().cpu().reshape(-1) for x in st["A"] + st["B"]])
    dense = lambda sp, st: torch.cat([x.detach().float().cpu().reshape(-1) for x in sp.dense(st)])
    ref, rlog = FA.adapt_flood(M[dev], SP[dev], Adam(1e-3), sup, GEN["K"], dev, tau=GEN["tau"])
    for v in ("G1", "metasgd"):
        st, lg = FA.adapt_flood(M[dev], SP[dev], gen_new(SP[dev], 1e-3, v), sup, GEN["K"], dev, tau=GEN["tau"])
        d = max(float((flat(a) - flat(b)).abs().max()) for a, b in zip(rlog["trace"], lg["trace"]))
        scale = max(float(flat(a).abs().max()) for a in rlog["trace"])
        res[f"init_equivalence_{v}"] = {"bitwise": d == 0.0, "max_abs_diff": d, "rel": d / scale, "passes": d / scale <= MPS_TOL["init_equiv_rel"]}
    refc, _ = FA.adapt_flood(M[cpu], SP[cpu], Adam(1e-3), sup, GEN["K"], cpu, tau=GEN["tau"])
    a, b = dense(SP[dev], ref), dense(SP[cpu], refc)
    res["lora_adam_edit_device_vs_cpu"] = {"rel_err": float((a - b).norm() / b.norm()), "cos": float(torch.nn.functional.cosine_similarity(a, b, 0))}
    res["lora_adam_edit_device_vs_cpu"]["passes"] = res["lora_adam_edit_device_vs_cpu"]["rel_err"] <= MPS_TOL["edit_rel_err"] and res["lora_adam_edit_device_vs_cpu"]["cos"] >= MPS_TOL["edit_cos"]
    G, logs = {}, {}
    for d in (dev, cpu):                                                         # one complete meta-step on each device
        g = gen_new(SP[d], 1e-3)
        logs[d] = meta_train(g, lambda s, j: eps[j], run_fn(M[d], SP[d], d, ret_base(M[d], d)), 1, 1e-2, len(eps), log_every=1)
        G[d] = {"grad": torch.cat([p.grad.detach().float().cpu().reshape(-1) for p in g.parameters()]),
                "params": torch.cat([p.detach().float().cpu().reshape(-1) for p in g.parameters()]),
                "finite": bool(all(torch.isfinite(p.grad).all() and torch.isfinite(p).all() for p in g.parameters())),
                "groups": logs[d]["curve"][0]["group_grad_norms"], "objective": logs[d]["curve"][0]["objective"]}
    ga, gb = G[dev]["grad"], G[cpu]["grad"]; p0 = torch.cat([p.detach().float().reshape(-1) for p in gen_new(SP[cpu], 1e-3).parameters()])
    res["meta_step"] = {"finite_device": G[dev]["finite"], "finite_cpu": G[cpu]["finite"], "nonfinite_stop": "nonfinite_at_step" in logs[dev],
                        "objective_device": G[dev]["objective"], "objective_cpu": G[cpu]["objective"],
                        "grad_rel_err": float((ga - gb).norm() / gb.norm()), "grad_cos": float(torch.nn.functional.cosine_similarity(ga, gb, 0)),
                        "param_change_rel_err": float(((G[dev]["params"] - p0) - (G[cpu]["params"] - p0)).norm() / (G[cpu]["params"] - p0).norm()),
                        "group_grad_norms_device": G[dev]["groups"], "group_grad_norms_cpu": G[cpu]["groups"]}
    ms = res["meta_step"]
    ms["passes"] = bool(ms["finite_device"] and ms["finite_cpu"] and not ms["nonfinite_stop"] and ms["grad_rel_err"] <= MPS_TOL["meta_grad_rel_err"]
                        and ms["grad_cos"] >= MPS_TOL["meta_grad_cos"] and ms["param_change_rel_err"] <= MPS_TOL["param_after_step_rel_err"])
    q = eps[0]["query"]; b = FA.batch_of([g_ for g_, _ in q], [y for _, y in q], dev)
    with torch.no_grad():
        SP[dev].apply(ref); un = M[dev](b, 16, read_at=[8, 16]); SP[dev].clear()
        before = [x.base.weight.detach().clone() for _, x in SP[dev].mods]
        with FA.merged(SP[dev], ref):
            me = M[dev](b, 16, read_at=[8, 16])
        restored = all(torch.equal(w, x.base.weight) for w, (_, x) in zip(before, SP[dev].mods))
    md = max(float((x - y).abs().max()) for t in un for x, y in zip(un[t], me[t]))
    res["merged_vs_unmerged_device"] = {"max_abs_logit_diff": md, "weights_restored_bitwise": restored, "passes": md <= MPS_TOL["merged_abs_logit"] and restored}
    pairs = ext_batch(TRAIN, excl)(1)
    lo = {d: float(full_loss(M[d], d)(pairs)[0].detach()) for d in (dev, cpu)}
    res["external_loss_device_vs_cpu"] = {"device": lo[dev], "cpu": lo[cpu], "rel": abs(lo[dev] - lo[cpu]) / abs(lo[cpu])}
    res["external_loss_device_vs_cpu"]["passes"] = res["external_loss_device_vs_cpu"]["rel"] <= MPS_TOL["external_loss_rel"]
    res["passes"] = all(v["passes"] for v in res.values() if isinstance(v, dict) and "passes" in v)
    (OUT / "mps_check.json").write_text(json.dumps(res, indent=1)); print(json.dumps({k: v for k, v in res.items() if k != "tolerances"}, indent=1)[:3500])


# ---------------------------------------------------------------- profile
def stage_profile():
    dev = device(); excl = train_exclusion(); res = {"device": str(dev)}
    m = load_model(S0_CKPT, dev); space = EditSpace(m)
    ep = FF.train_episode("SH", 999_999, 16, 32, excl)
    pairs = ep.support + ep.query[:16]; grids = [g for g, _ in pairs]; tg = [y for _, y in pairs]

    def timeit(fn, n=5, warm=2):
        for _ in range(warm):
            fn()
        sync(dev); ts = []
        for _ in range(n):
            t = time.time(); fn(); sync(dev); ts.append(time.time() - t)
        return float(np.median(ts))
    with torch.no_grad():
        b = FA.batch_of(grids * 8, tg * 8, dev)
        for T in (1, 2, 4, 6, 8, 16):
            res[f"infer_mps_batch256_T{T}_ms_per_example"] = timeit(lambda: FA.run_loops(m, b, T, [T])) / len(grids * 8) * 1e3
    mt = load_model(S0_CKPT, dev); mt.train(); opt = torch.optim.AdamW(mt.parameters(), lr=1e-5)
    fl = full_loss(mt, dev)

    def step_full():
        loss, _ = fl(pairs); opt.zero_grad(); loss.backward(); opt.step()
    for p in mt.parameters():
        p.requires_grad_(True)
    res["external_full_step_s"] = timeit(step_full)
    st = {"A": [a.clone().requires_grad_() for a in space.A0], "B": [torch.zeros_like(b_).requires_grad_() for b_ in space.zeros()["B"]]}
    el = edit_loss(m, space, st, dev); opt2 = torch.optim.AdamW(st["A"] + st["B"], lr=1e-5)

    def step_edit():
        loss, _ = el(pairs); opt2.zero_grad(); loss.backward(); opt2.step()
    res["external_edit_step_s"] = timeit(step_edit)
    for name, mk in (("LoRA_Adam", lambda: Adam(1e-3)), ("Adam_dense", lambda: FA.DenseAdam(1e-3)), ("G1", lambda: gen_new(space, 1e-3))):
        r = mk()
        res[f"adapt_K4_{name}_s"] = timeit(lambda: FA.adapt_flood(m, space, r, ep.support, 4, dev, tau=GEN["tau"]), n=3)
    g = gen_new(space, 1e-3); fn = gen_episode(excl)
    eps = [fn(1, j) for j in range(GEN["meta_batch"])]
    rf = run_fn(m, space, dev, ret_base(m, dev)); opt3 = torch.optim.AdamW(g.parameters(), lr=1e-5)

    def meta_step():
        opt3.zero_grad()
        for e in eps:
            o, _, _ = rf(g, e); (o / len(eps)).backward()
        opt3.step()
    res["meta_step_G1_K4_mb4_s"] = timeit(meta_step, n=3, warm=1)
    t = time.time(); [fn(2, j) for j in range(4)]; res["episode_generation_s_per_meta_step_cpu"] = time.time() - t
    veps = data().episodes("val_in")[:4]
    res["eval_episode_frozen_s"] = timeit(lambda: eval_episodes(m, veps[:1], dev), n=3)
    res["eval_episode_G1_adapt_s"] = timeit(lambda: eval_episodes(m, veps[:1], dev, space, adapt_edit(m, space, lambda: g, 4, dev)), n=3)
    if dev.type == "mps":
        res["mps_driver_allocated_GB"] = torch.mps.driver_allocated_memory() / 1e9
    cpu = torch.device("cpu"); mc = load_model(S0_CKPT, cpu); torch.set_num_threads(1)
    with torch.no_grad():
        b1 = FA.batch_of(grids[:1], tg[:1], cpu)
        for T in (1, 2, 4, 6, 8, 16):
            res[f"infer_cpu1thread_batch1_T{T}_ms"] = timeit(lambda: FA.run_loops(mc, b1, T, [T]), n=7) * 1e3
    sc = EditSpace(mc)
    for name, mk in (("LoRA_Adam", lambda: Adam(1e-3)), ("G1", lambda: gen_new(sc, 1e-3))):
        r = mk(); res[f"adapt_K4_{name}_cpu1thread_s"] = timeit(lambda: FA.adapt_flood(mc, sc, r, ep.support, 4, cpu, tau=GEN["tau"]), n=3, warm=1)
    res["flops"] = {"per_loop_6x6": FA.flops_per_loop(73), "adapt_K4_support16_mean": FA.adaptation_flops([g_ for g_, _ in ep.support], 4),
                    "inference_T8_mean": FA.mean_inference_flops([g_ for g_, _ in ep.query], 8)}
    (OUT / "profile.json").write_text(json.dumps(res, indent=1)); print(json.dumps(res, indent=1))


# ---------------------------------------------------------------- smoke
def stage_smoke():
    """Every stage end to end at tiny size on CPU into runs7b/smoke/ (results are not findings)."""
    global OUT, SMOKE
    OUT, SMOKE = ROOT / "runs7b" / "smoke", True
    (OUT / "ckpt").mkdir(parents=True, exist_ok=True); (OUT / "data").mkdir(parents=True, exist_ok=True)
    SIZES.update({"val_in": 2, "val_out": 1, "val_hard": 1, "val_ret": 8, "test_in": 1, "test_out": 1, "test_hard": 1, "test_ret": 8,
                  "n_S": 4, "n_Q_eval": 4, "n_Q_train": 4, "n_R": 4})
    EXT.update({"steps_specialist": 3, "steps_mixture": 4, "r4_steps_specialist": 2, "r4_steps_shared": 4, "eval_every": 2, "ckpt_every": 2, "batch_support": 4, "batch_query": 4})
    GEN.update({"overfit_steps": 2, "overfit_lrs": [1e-2], "pilot_lrs": [1e-2], "pilot_steps": 2, "main_schedule": 10, "monitor_every": 1,
                "pilot_val_per_family": 1, "meta_batch": 2})
    TUNE.update({"grids": {k: v[:2] for k, v in TUNE["grids"].items()}, "val_per_family": 1, "max_extensions": 1})
    root = OUT / "data"
    man, excl = build_splits(root, set(), SIZES)
    (root / "train_exclusion_hashes.json").write_text(json.dumps(sorted(excl))); (root / "manifest.json").write_text(json.dumps(man, indent=1))
    heuristics(data(), ["val_in"]); _CACHE.clear(); stage_cache()
    for fn in (stage_mps_check, stage_profile, stage_s1, stage_generic, stage_specialists, stage_gate_full, stage_rank4, stage_gate_rank, stage_tune, stage_overfit, stage_pilot):
        t = time.time(); fn(); print("smoke ok", fn.__name__, round(time.time() - t, 1), flush=True)
    assert data().sealed_accesses() == [], "a pilot stage touched sealed targets"
    print("smoke complete; sealed accesses: 0")


EST_S = {"generic": 45, "s1": 260, "specialists": 260, "gate_full": 60, "rank4": 520, "gate_rank": 60, "tune": 160, "overfit": 300, "pilot": 720}


def budget_ok(stage):
    """Refuse a GPU stage whose profiled estimate exceeds the remaining 7B GPU budget (stop before exceeding)."""
    p = OUT / "gpu_ledger.json"
    used = json.loads(p.read_text())["used_s"] if p.exists() else 0.0
    est = EST_S.get(stage, 0)
    return GPU_CAP - used >= est, {"used_s": used, "remaining_s": GPU_CAP - used, "estimate_s": est}


def power_ok():
    import subprocess
    b = subprocess.run(["pmset", "-g", "batt"], capture_output=True, text=True).stdout
    return "AC Power" in b, b.strip().splitlines()[0] if b.strip() else ""


if __name__ == "__main__":
    stage = sys.argv[1]
    fns = {"build": stage_build, "cache": stage_cache, "profile": stage_profile, "s1": stage_s1, "generic": stage_generic, "mps_check": stage_mps_check, "specialists": stage_specialists, "gate_full": stage_gate_full,
           "rank4": stage_rank4, "gate_rank": stage_gate_rank, "tune": stage_tune, "overfit": stage_overfit, "pilot": stage_pilot, "smoke": stage_smoke}
    OUT.mkdir(exist_ok=True)
    if stage in ("build", "smoke"):
        torch.set_num_threads(4)
        with CPUBudget(OUT / "cpu_ledger.json", CPU_CAP, f"task7b:{stage}"):
            fns[stage]()
    elif stage == "cache":
        with CPUBudget(OUT / "cpu_ledger.json", CPU_CAP, f"task7b:{stage}"):
            stage_cache()
    else:
        ac, line = power_ok()
        if not ac:
            raise SystemExit(f"AC power required for GPU stages: {line}")
        with open(OUT / "power_log.jsonl", "a") as f:
            f.write(json.dumps({"time": time.strftime("%Y-%m-%dT%H:%M:%S"), "stage": stage, "power": line}) + "\n")
        if stage == "mps_check":          # additional check: its own ledger (Addendum P1). The first mps_check run (2026-12-29)
            with GPUBudget(OUT / "gpu_ledger_checks.json", 120, f"task7b:{stage}"):   # was charged to gpu_ledger.json because this
                fns[stage]()                                                         # branch was missing (reported in TASK7B_REPORT)
            sys.exit(0)
        ok, info = budget_ok(stage)
        if not ok:
            raise SystemExit(f"stage {stage} refused: estimated {info['estimate_s']} s exceeds the remaining GPU budget {info['remaining_s']:.0f} s")
        with GPUBudget(OUT / "gpu_ledger.json", GPU_CAP, f"task7b:{stage}"):
            fns[stage]()
