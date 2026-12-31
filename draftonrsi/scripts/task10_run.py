"""Task 10 full experiment driver (TASK10_PREREG.md + Amendments 1-3). CPU only.

Ledgers: runs10/full_ledger.json (experiment, cap 8,600 CPU-s, kernel-enforced) and runs10/impl_ledger.json
(implementation / tests / smoke, cap 100). Block sub-caps are checked between units; the 450 CPU-s reserve covers block
overruns (usage reported). Formal certification (stage 'certify') has its OWN separately approved budget and is refused
here unless runs10/CERTIFICATION_APPROVED exists.

Stages
  smoke                    tiny versions of every stage + measured unit costs (implementation ledger)
  gate2                    regime-P pool + B1 held-out evaluation + fixed policies + preregistered B1 analysis -> STOP if B1 fails
  O ARM SEED [ols]         regime O (or O-LS) lifetime, 12 generations
  ablate EDITOR SEED       A2: E without one editor
  xsearch SEED             external configuration search (both views)
  F ARM SEED               F0 / F1 lifetime (8 meta-generations; F1 meta-decisions, replication)
  Fmeasure SEED            C1 / C2: imp@3 of the generation-0 / 4 / 8 mechanisms on meta-evaluation episodes
  final                    sealed final sets, views Q and C, every head; provisional PSV of primary heads vs G1
  analyze                  all preregistered criteria; three capabilities reported independently
"""
from __future__ import annotations

import copy
import json
import sys
import time
from dataclasses import replace
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from srsi_gsm import baselines as BL, compute as C, diagnose as DG, editors as ED, faults as FT, loop as LP, mechanism as MC, modification as M, regime_p as RP, selector as SEL, system as SY, verify as V  # noqa: E402
from srsi_meta import selfmod as S  # noqa: E402
from srsi_model.budget import CPUBudget  # noqa: E402
from srsi_gsm import analysis as AN  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "runs10"
FULL, FULL_CAP = OUT / "full_ledger.json", 8600.0
IMPL, IMPL_CAP = OUT / "impl_ledger.json", 100.0
P = json.loads((ROOT / "reports" / "task10_final_params.json").read_text()) if (ROOT / "reports" / "task10_final_params.json").exists() else None
SIZES_O = {"construct": 4, "diag": 4, "experience": 8, "select": 8, "accept": 24, "retain": 12}
N_PROPS, N_GEN, F_GENS, F_EPS = 6, 12, 8, 6
PRIMARY = ("A", "A_prime", "B", "E", "D_rr", "D_best", "E_cm")
CONTROLS = ("C", "E_rand", "E_score", "E_shuf", "E_fe")
OLS_ARMS = ("E", "E_fe", "D_rr", "E_cm")


def jdump(p, o):
    p = Path(p); p.parent.mkdir(parents=True, exist_ok=True); t = p.with_suffix(".tmp"); t.write_text(json.dumps(o, indent=1, default=str)); t.replace(p)


def jload(p, d=None):
    p = Path(p)
    return json.loads(p.read_text()) if p.exists() else d


def block_used(prefix):
    L = jload(FULL, {"runs": []})
    return sum(r["cpu_s"] for r in L.get("runs", []) if r["name"].startswith("task10:" + prefix))


def reserve_left():
    L = jload(FULL, {"runs": []}); over = 0.0
    for b, cap in P["subcaps"].items():
        over += max(0.0, sum(r["cpu_s"] for r in L.get("runs", []) if r["name"].startswith("task10:" + b)) - cap)
    return P["reserve"] - over


def within(block, t0, extra=0.0):
    used = block_used(block) + (time.process_time() - t0) + extra
    return used <= P["subcaps"][block] + max(0.0, reserve_left())


# ---------------------------------------------------------------- pool mechanism (gate 2 output)
def pool_mechanism(ctx, kind="behaviour", frozen_editors=False, tag=""):
    g = jload(OUT / f"{tag}gate2.json"); pool = jload(OUT / f"{tag}gate2_pool.json")
    recs = list(pool.values())
    F = np.array([r["f"] if kind == "behaviour" else r["f_score"] for r in recs]); Y = RP.Y_of(recs)
    lam = g["B1"]["lambda_cv"]["behaviour" if kind == "behaviour" else "scores_only"]
    m = MC.Mechanism(ctx, feature_kind=kind, frozen_editors=frozen_editors); m.fit_pool(F, Y, lam=lam)
    return m


def pool_mechanism_b1p(ctx, kind="full", frozen_editors=False):
    """Amendment 5: the selector that passed B1' (diagnosis v2 'full' features, or scores-only), fitted on the B1' TRAINING
    records with the B1' cross-validated lambda."""
    g = jload(OUT / "gate2b.json"); recs = list(jload(OUT / "gate2b_records.json")["train"].values())
    F = np.array([r["f_full"] if kind == "full" else r["f_score"] for r in recs]); Y = RP.Y_of(recs)
    lam = g["lambda_cv"]["full" if kind == "full" else "scores_only"]
    m = MC.Mechanism(ctx, feature_kind=kind, frozen_editors=frozen_editors); m.fit_pool(F, Y, lam=lam)
    return m


def b1p_mode():
    return (OUT / "DISCOVERY_APPROVED").exists() and jload(OUT / "gate2b.json", {}).get("B1prime_pass", False)


def d_best_strategy(tag=""):
    if not tag and b1p_mode():
        return jload(OUT / "gate2b.json")["best_fixed_strategy"]
    return [k for k in jload(OUT / f"{tag}gate2.json")["B1"]["controls_mean_realised"] if k.startswith("D_best_")][0][len("D_best_"):]


# ---------------------------------------------------------------- gate 2
def stage_gate2(smoke=False):
    ctx = SY.Ctx("R2"); v = V.SystemVerifier(); t0 = time.process_time()
    n_pool, n_held = (1, 1) if smoke else (P["gate2"]["pool_per_cell"], P["gate2"]["held_per_cell"])
    if smoke:
        FT.SIZES_P.update({"construct": 2, "diag": 2, "experience": 2, "select": 2, "accept": 2, "retain": 2})
    pool_eps = FT.episodes(ctx, "pool", FT.TRAIN_TYPES, n_pool, 0, OUT)
    held_eps = FT.episodes(ctx, "b1", FT.HELDOUT_TYPES, n_held, 100, OUT)
    if smoke:
        pool_eps, held_eps = pool_eps[::5][:3], held_eps[::3][:3]
    tag = "smoke_" if smoke else ""
    pool = jload(OUT / f"{tag}gate2_pool.json", {}); held = jload(OUT / f"{tag}gate2_held.json", {})
    for ep in pool_eps:
        if ep["id"] not in pool:
            if not smoke and not within("gate2", t0):
                raise SystemExit("gate2 sub-cap reached")
            pool[ep["id"]] = RP.full_info(ctx, v, ep, 1 if smoke else N_PROPS); jdump(OUT / f"{tag}gate2_pool.json", pool)
            print("pool", ep["id"], {s: round(o["realised"]["aulc_gain"], 4) for s, o in pool[ep["id"]]["outcomes"].items()}, flush=True)
    for ep in held_eps:
        if ep["id"] not in held:
            if not smoke and not within("gate2", t0):
                raise SystemExit("gate2 sub-cap reached")
            held[ep["id"]] = RP.full_info(ctx, v, ep, 1 if smoke else N_PROPS); jdump(OUT / f"{tag}gate2_held.json", held)
            print("held", ep["id"], {s: round(o["realised"]["aulc_gain"], 4) for s, o in held[ep["id"]]["outcomes"].items()}, flush=True)
    # fixed-modification policies: rank the top candidates on a fixed subset of POOL episodes (selection data), then install
    recs = [p for r in pool.values() for p in r["proposals"]]
    cands = BL.fixed_modification_candidates(recs, top=2 if smoke else P["gate2"]["fixed_top"])
    rank_eps = pool_eps[:: max(1, len(pool_eps) // (2 if smoke else P["gate2"]["fixed_rank_eps"]))][: (2 if smoke else P["gate2"]["fixed_rank_eps"])]
    rank = [(float(np.mean([RP.fixed_select_score(ctx, v, ep, c, ch) for ep in rank_eps])), c, ch) for c, ch in cands]
    best = max(rank, key=lambda r: r[0]) if rank else (0.0, "tools", BL.LS_CHANGES)
    by_id = {ep["id"]: ep for ep in held_eps}
    fixed_ls = [RP.fixed_outcome(ctx, v, by_id[i], "tools", BL.LS_CHANGES)["aulc_gain"] for i in held]
    fixed_best = [RP.fixed_outcome(ctx, v, by_id[i], best[1], best[2])["aulc_gain"] for i in held]
    res = RP.b1_analysis(list(pool.values()), list(held.values()), fixed_ls, fixed_best, {"component": best[1], "changes": best[2], "pool_score": best[0]})
    out = {"B1": res, "fixed_rank": [{"score": r[0], "component": r[1], "changes": r[2]} for r in rank], "cpu_s": time.process_time() - t0}
    jdump(OUT / f"{tag}gate2.json", out)
    print("B1_pass", res["B1_pass"], json.dumps({k: (round(x["mean"], 4), round(x["lower95_one_sided"], 4)) for k, x in res["comparisons"].items()}))
    if not smoke and not res["B1_pass"]:
        (OUT / "STOP_B1_FAILED").write_text("B1 failed its preregistered criterion; F0/F1, certification and all remaining stages wait for review.\n")


def stage_gate2b(smoke=False):
    """B1' (Amendment 4): balanced training families, held-out severities and instances, exploratory unseen types."""
    ctx = SY.Ctx("R2"); v = V.SystemVerifier(); t0 = time.process_time()
    Q = json.loads((ROOT / "reports" / "task10_b1prime_params.json").read_text()) if not smoke else \
        {"n_train_new_per_cell": 1, "n_test_sev_per_family": 1, "n_test_inst_per_cell": 1, "n_unseen_per_cell": 1, "subcap": 1e9}
    tag = "smoke_" if smoke else ""
    if smoke:
        FT.SIZES_P.update({"construct": 2, "diag": 2, "experience": 2, "select": 2, "accept": 2, "retain": 2})
    def budget_ok():
        return smoke or block_used("gate2b") + (time.process_time() - t0) <= Q["subcap"]
    store = jload(OUT / f"{tag}gate2b_records.json", {"train": {}, "test": {}, "unseen": {}})
    def save():
        jdump(OUT / f"{tag}gate2b_records.json", store)
    # (1) reused Gate-2 TRAINING-pool episodes: same deterministic episode, diagnosis v2 recomputed, outcomes reused
    pool = jload(OUT / "gate2_pool.json", {})
    reuse = [k for k in pool if k.split(":")[1] in FT.B1P_REUSED][: (1 if smoke else None)]
    for k in reuse:
        if k in store["train"]:
            continue
        if not budget_ok():
            raise SystemExit("gate2b sub-cap reached")
        _, f, si, sd = k.split(":"); ep = FT.make_episode(ctx, "pool", f, int(si), int(sd), OUT)
        rep2, vecs = RP.diag_v2(ctx, ep); rec = dict(pool[k]); rec.update(diagnosis_v2=rep2, **vecs, reused_from="gate2_pool"); store["train"][k] = rec; save()
    jobs = []
    for f, (levels, held) in FT.B1P_FAMILIES.items():
        if f not in FT.B1P_REUSED:
            jobs += [("train", "b1p_train", f, sev, li, sd) for li, sev in enumerate(levels) for sd in range(Q["n_train_new_per_cell"])]
        jobs += [("test", "b1p_test_sev", f, held, 3, 200 + sd) for sd in range(Q["n_test_sev_per_family"])]
        jobs += [("test", "b1p_test_inst", f, sev, li, 300 + sd) for li, sev in enumerate(levels) for sd in range(Q["n_test_inst_per_cell"])]
    for f, levels in FT.B1P_UNSEEN.items():
        jobs += [("unseen", "b1p_unseen", f, sev, li, 400 + sd) for li, sev in enumerate(levels) for sd in range(Q["n_unseen_per_cell"])]
    if smoke:
        jobs = [j for j in jobs if j[0] == "train"][:2] + [j for j in jobs if j[0] == "test"][:2] + [j for j in jobs if j[0] == "unseen"][:1]
    for grp, pl, f, sev, li, sd in jobs:
        ep = FT.make_episode_b1p(ctx, pl, f, sev, li, sd, OUT)
        if ep["id"] in store[grp]:
            continue
        if not budget_ok():
            raise SystemExit("gate2b sub-cap reached")
        rec = RP.full_info(ctx, v, ep, 1 if smoke else N_PROPS, diag_version=2)
        if grp != "train":
            rec["always_line_search"] = RP.fixed_outcome(ctx, v, ep, "tools", BL.LS_CHANGES)["aulc_gain"]
        store[grp][ep["id"]] = rec; save()
        print(grp, ep["id"], {s_: round(o["realised"]["aulc_gain"], 4) for s_, o in rec["outcomes"].items()}, flush=True)
    tr, te, un = list(store["train"].values()), list(store["test"].values()), list(store["unseen"].values())
    res = RP.b1p_analysis(tr, te, un, [r["always_line_search"] for r in te], [r["always_line_search"] for r in un])
    res["cpu_s"] = time.process_time() - t0
    jdump(OUT / f"{tag}gate2b.json", res)
    print("B1prime_pass", res["B1prime_pass"], json.dumps({k: (round(x["mean"], 4), round(x["lower95_one_sided"], 4)) for k, x in res["main"]["comparisons"].items()}))


DISCOVERY_STAGES = ("O", "ablate", "xsearch", "final", "analyze")


def require_b1(stage=None):
    """Amendment 5: discovery stages may run only if B1' passed AND discovery is approved (runs10/DISCOVERY_APPROVED);
    recursion (F, Fmeasure) and certification need their own approval files, which do not exist."""
    if stage in ("F", "Fmeasure") and not (OUT / "RECURSION_APPROVED").exists():
        raise SystemExit("recursion (F0/F1, C1/C2) is not authorised")
    if stage in DISCOVERY_STAGES and b1p_mode():
        return
    if (OUT / "STOP_B1_FAILED").exists() or not jload(OUT / "gate2.json", {}).get("B1", {}).get("B1_pass"):
        raise SystemExit("gate: neither B1 nor (B1' + discovery approval) permits this stage")


# ---------------------------------------------------------------- regime O / O-LS lifetimes
def arm_objects(ctx, arm, seed, tag=""):
    """(selector, editors, kwargs) for the new-loop arms. In discovery mode (Amendment 5) every E-family arm uses the B1'
    selector on diagnosis v2 ('full'); E-score uses the B1' scores-only selector; E-shuf draws reports from B1' training."""
    if not tag and b1p_mode() and (arm.startswith("E") or arm == "E_comp"):
        if arm in ("E", "E_cm", "E_comp") or arm.startswith("E_minus_"):
            m = pool_mechanism_b1p(ctx); kw = {"view": "C"} if arm == "E_cm" else ({"compose": True} if arm == "E_comp" else {})
            if arm.startswith("E_minus_"):
                kw["allowed"] = tuple(s for s in SEL.STRATS if s != arm[len("E_minus_"):])
            kw["feature_kind"] = "full"; return m, m.editors, kw
        if arm == "E_fe":
            m = pool_mechanism_b1p(ctx, frozen_editors=True); return m, m.editors, {"feature_kind": "full"}
        if arm == "E_score":
            m = pool_mechanism_b1p(ctx, "scores_only"); return m, m.editors, {"feature_kind": "scores_only"}
        if arm == "E_shuf":
            m = pool_mechanism_b1p(ctx); bank = [np.array(r["f_full"]) for r in jload(OUT / "gate2b_records.json")["train"].values()]
            return SEL.ShuffledReportSelector(m, bank, seed), m.editors, {"feature_kind": "full"}
        if arm == "E_rand":
            return SEL.RandomSelector(), ED.make_editors(ctx, len(DG.FULL_NAMES)), {"feature_kind": "full"}
    if arm == "B":
        return SEL.FixedSelector("weights"), ED.make_editors(ctx, len(DG.FEATURES)), {}
    if arm == "C":
        return SEL.FixedSelector("learning"), ED.make_editors(ctx, len(DG.FEATURES)), {}
    if arm == "D_rr":
        return SEL.RoundRobinSelector(), ED.make_editors(ctx, len(DG.FEATURES)), {}
    if arm == "D_best":
        return SEL.FixedSelector(d_best_strategy(tag)), ED.make_editors(ctx, len(DG.FEATURES)), {}
    if arm == "E_rand":
        return SEL.RandomSelector(), ED.make_editors(ctx, len(DG.FEATURES)), {}
    if arm in ("E", "E_cm", "E_comp") or arm.startswith("E_minus_"):
        m = pool_mechanism(ctx, tag=tag); kw = {"view": "C"} if arm == "E_cm" else ({"compose": True} if arm == "E_comp" else {})
        if arm.startswith("E_minus_"):
            kw["allowed"] = tuple(s for s in SEL.STRATS if s != arm[len("E_minus_"):])
        return m, m.editors, kw
    if arm == "E_fe":
        m = pool_mechanism(ctx, frozen_editors=True, tag=tag); return m, m.editors, {}
    if arm == "E_score":
        m = pool_mechanism(ctx, "scores_only", tag=tag); return m, m.editors, {"feature_kind": "scores_only"}
    if arm == "E_shuf":
        m = pool_mechanism(ctx, tag=tag); bank = [np.array(r["f"]) for r in jload(OUT / f"{tag}gate2_pool.json").values()]
        return SEL.ShuffledReportSelector(m, bank, seed), m.editors, {}
    raise KeyError(arm)


def stage_O(arm, seed, ols=False, smoke=False, n_gen=None):
    ctx = SY.Ctx("R2"); v = V.SystemVerifier(); t0 = time.process_time()
    regime = "OLS" if ols else "O"; block = "ablations" if arm.startswith("E_minus_") else ("ols" if ols else ("O_primary" if arm in PRIMARY else "O_controls"))
    tag = f"{'smoke_' if smoke else ''}{regime}_{arm}_s{seed}"; d = OUT / "lifetimes" / tag
    start = BL.g1_ls(ctx) if ols else ctx.root_system()
    n_gen = n_gen or (1 if smoke else N_GEN)
    sizes = {k: 2 for k in SIZES_O} if smoke else SIZES_O
    if arm == "A":
        return stage_A(ctx, v, seed, d, n_gen, sizes, smoke)
    if arm == "A_prime":
        return stage_Aprime(ctx, v, seed, d, smoke)
    if not smoke and not within(block, t0, extra=3.0 * n_gen):               # the whole lifetime must fit, else not started
        jdump(d / "not_run.json", {"arm": arm, "seed": seed, "reason": f"block {block} sub-cap would be exceeded"}); print(tag, "not run (budget)", flush=True); return
    sel, eds, kw = arm_objects(ctx, arm, seed, "smoke_" if smoke else "")
    store = V.SystemVersionStore(start, d / "versions"); log = LP.ExperienceLog(d / "experience.jsonl"); ran = 0
    for g in range(1, n_gen + 1):
        if not smoke and not within(block, t0):
            print(tag, "block sub-cap reached after", ran, "generations", flush=True); break
        ran = g
        data = V.roles(ctx, seed, g, sizes, prefix=f"t10{regime}_{arm}")
        row = LP.run_generation(ctx, store, sel, eds, v, data, g, np.random.default_rng([seed, g, 7, MC._key_int(arm) % 2 ** 31]), log, n_props=1 if smoke else N_PROPS, **kw)
        print(tag, g, row["strategy"], row.get("outcome"), round(row.get("select_gain", 0) or 0, 4), flush=True)
    store.save(); head = store.system(store.head)
    jdump(d / "head.json", {"arm": arm, "seed": seed, "regime": regime, "head": store.head, "config": list(head.config), "generations_run": ran,
                            "commits": [k for k, x in store.versions.items() if x["status"] == "committed"], "cpu_s": time.process_time() - t0})
    torch.save({"config": list(head.config), "theta": [t.cpu() for t in head.theta]}, d / "head.pt")


def stage_A(ctx, v, seed, d, n_gen, sizes, smoke):
    """Arm A: the existing 9D/9F self-modification rule (selfmod.run_generation, arm D, I1), data sizes matched."""
    from scripts import task9d as T9D, task9f as TF
    cfgd = json.loads((ROOT / "runs9f" / "frozen_config.json").read_text())["config"]
    cfg = S.GenConfig(**{**{k: (tuple(x) if isinstance(x, list) else x) for k, x in cfgd.items()}, "iface": "I1"})
    cfg = replace(cfg, n_batches=2, n_construct=sizes["construct"] // 2 or 1, n_select=sizes["select"], n_accept=sizes["accept"], n_retain=sizes["retain"])
    arm = TF.Arm("D", "I1", ctx.space, seed, root=d / "versions"); hist = []
    for g in range(n_gen):
        data = S.generation_tasks(ctx.env, seed, g, cfg, ctx.sampler, T9D.orig_task, prefix="t10A")
        o = S.run_generation("D", g, ctx.env, ctx.model, ctx.space, arm.store, arm.updater_of, arm.obj, v, cfg, data, arm.registry, arm.alpha, arm.theta_g1, ref_norms=arm.ref_norms)
        arm.store.save(); hist.append({"gen": g, "selected": o["selected"], "decision": str(o.get("decision"))[:200]}); print("A", seed, g, o["selected"], flush=True)
    head = ctx.root_system().with_changes({}, theta=arm.store.theta(arm.store.head))
    jdump(d / "head.json", {"arm": "A", "seed": seed, "regime": "O", "head": arm.store.head, "history": hist, "config": list(head.config)})
    torch.save({"config": list(head.config), "theta": [t.cpu() for t in head.theta]}, d / "head.pt")


def stage_Aprime(ctx, v, seed, d, smoke):
    """Arm A': the 9G cumulative recursive route (40 unverified steps, checkpoints accepted only by the verifier rule)."""
    from scripts import task9d as T9D, task9g as T9G
    cum = T9G.Cum(ctx.space, True); steps = 2 if smoke else 40; n = 2 if smoke else 16
    acc = {"acc": [ctx.sampler(ctx.env, ("t10Ap_acc", seed), i) for i in range(4 if smoke else 48)], "ret": [T9D.orig_task(ctx.env, ("t10Ap_ret", seed), i) for i in range(2 if smoke else 24)]}
    root = ctx.root_system(); m0 = v.metrics_sys(ctx, root, acc["acc"]); r0 = v.retention_sys(ctx, root, acc["ret"])
    best = (0.0, list(ctx.theta_root), 0); rows = []
    for k in range(1, steps + 1):
        cum.step(ctx.env, ctx.model, ctx.space, [ctx.sampler(ctx.env, ("t10Ap_con", seed, k), i) for i in range(n)])
        if k in ((1, 2) if smoke else (2, 5, 10, 20, 40)):
            s = root.with_changes({}, theta=cum.theta); m = v.metrics_sys(ctx, s, acc["acc"]); r = v.retention_sys(ctx, s, acc["ret"])
            dec = v.provisional(m0, m, r0, r); rows.append({"step": k, **dec})
            if dec["accept"] and dec["aulc_gain"] > best[0]:
                best = (dec["aulc_gain"], [t.clone() for t in cum.theta], k)
    head = root.with_changes({}, theta=best[1])
    jdump(d / "head.json", {"arm": "A_prime", "seed": seed, "regime": "O", "checkpoints": rows, "best_verified_step": best[2], "config": list(head.config)})
    torch.save({"config": list(head.config), "theta": [t.cpu() for t in head.theta]}, d / "head.pt")


# ---------------------------------------------------------------- Amendment 6: parallel generation (PG) lifetimes
PG_ARMS = {"PG": ("measured", "Q", False), "PG_rand": ("random", "Q", False), "PG_fixed": ("fixed:tools", "Q", False),
           "PG_multi": ("composite", "Q", False), "PG_fe": ("measured", "Q", True), "PG_cm": ("measured", "Ca", False)}


def stage_PG(arm, seed, smoke=False):
    from srsi_gsm import parallel as PL
    if not smoke and not (OUT / "PG_APPROVED").exists():
        raise SystemExit("parallel-generation experiments (Amendment 6) are not authorised")
    ctx = SY.Ctx("R2"); v = V.SystemVerifier(); t0 = time.process_time(); choice, view, frozen = PG_ARMS[arm]
    tag = f"{'smoke_' if smoke else ''}PG_{arm}_s{seed}"; d = OUT / "lifetimes" / tag; n_gen = 1 if smoke else N_GEN
    sizes = {k: 2 for k in SIZES_O} if smoke else SIZES_O
    if not smoke:
        est = N_GEN * (7.0 if view == "Ca" else 3.5)
        if block_used("PG_lifetimes") + (time.process_time() - t0) + est > P["subcaps"]["PG_lifetimes"]:
            jdump(d / "not_run.json", {"arm": arm, "seed": seed, "reason": "PG_lifetimes sub-cap would be exceeded"}); print(tag, "not run (budget)", flush=True); return
    eds = ED.make_editors(ctx, len(DG.FULL_NAMES), frozen=frozen); preds = {s_: PL.EditorPredictor(len(DG.FULL_NAMES)) for s_ in SEL.STRATS}
    store = V.SystemVersionStore(ctx.root_system(), d / "versions"); log = LP.ExperienceLog(d / "experience.jsonl")
    for g in range(1, n_gen + 1):
        data = V.roles(ctx, seed, g, sizes, prefix=f"t10PG_{arm}")
        row = PL.run_generation_parallel(ctx, store, eds, preds, v, data, g, np.random.default_rng([seed, g, 11, MC._key_int(arm) % 2 ** 31]), log, choice=choice, view=view)
        print(tag, g, row["outcome"], row.get("leader"), flush=True)
    store.save(); head = store.system(store.head)
    jdump(d / "head.json", {"arm": arm, "seed": seed, "head": store.head, "config": list(head.config), "cpu_s": time.process_time() - t0})
    torch.save({"config": list(head.config), "theta": [t.cpu() for t in head.theta]}, d / "head.pt")


def stage_final2(smoke=False):
    """Fresh sealed final set t10_final2 (never used before): in-family + retention, views Q, C (reserved), Ca (actual).
    Heads: G1, G1 + LS, the earlier E / E-cm / B lifetimes, every PG lifetime, and the weights-only / config-only projections of
    the PG-cm heads (non-weight / weight contribution tests)."""
    from scripts import task9d as T9D
    if not smoke and not (OUT / "PG_APPROVED").exists():
        raise SystemExit("not authorised")
    c2 = SY.Ctx("R2"); v = V.SystemVerifier(); n_in, n_ret = (2, 2) if smoke else (36, 16)
    tasks = [c2.sampler(c2.env, ("t10_final2", "in"), i) for i in range(n_in)]
    ret = [T9D.orig_task(c2.env, ("t10_final2_ret",), i) for i in range(n_ret)]
    exp = [V.support_only(c2.sampler(c2.env, ("t10_final2", "exp"), i)) for i in range(2 if smoke else 8)]
    H = {"G1": c2.root_system(), "G1_LS": BL.g1_ls(c2)}
    old = {"E": "O_E", "E_cm": "O_E_cm", "B": "O_B"}
    for new, oldp in old.items():
        for p in sorted((OUT / "lifetimes").glob(f"{oldp}_s[0-9]/head.pt")):
            H[f"{new}_s{p.parent.name[-1]}"] = load_head(p)
    for p in sorted((OUT / "lifetimes").glob(("smoke_" if smoke else "") + "PG_*_s[0-9]/head.pt")):
        arm = p.parent.name[len("smoke_PG_" if smoke else "PG_"):-3]; sd = p.parent.name[-1]; h = load_head(p); H[f"{arm}_s{sd}"] = h
        if arm == "PG_cm":
            H[f"PG_cm_weightsonly_s{sd}"] = c2.root_system().with_changes({}, theta=h.theta)
            H[f"PG_cm_configonly_s{sd}"] = h.with_changes({}, theta=c2.theta_root)
    path = OUT / f"{'smoke_' if smoke else ''}final2.json"; res = jload(path, {})
    for name, h in H.items():
        if name in res:
            continue
        mem = SY.build_memory(c2, h, exp); r = {}
        cq = v.curve_sys(c2, h, tasks, mem); cc = v.curve_fe(c2, h, tasks, mem); ca = v.curve_fe(c2, h, tasks, mem, mode="actual")
        for w, curves, agg in (("Q", cq, v.aulc), ("C", cc, v.aulc_fe), ("Ca", ca, v.aulc_fe)):
            last = max(curves[0]); r[f"in_family|{w}"] = {"aulc": [agg(c) for c in curves], "k16": [c[last] for c in curves]}
            r[f"retention|{w}"] = v.retention_view(w, c2, h, ret, mem)
        r["in_family_curves|Ca"] = [[c[b] for b in sorted(c)] for c in ca]
        a = SY.new_acct()
        for t in tasks[:4]:
            SY.system_adapt(c2, h, t["support"], 16, mem, a)
        r["fe_per_step_actual"] = C.realised_fe(a, h.cfg, 32) / max(1, a["gen_steps"]); r["c_max"] = C.step_cost_max(h.cfg, 32)
        r["config_non_default"] = {k: x for k, x in h.config if x != SY.DEFAULTS[k]}
        res[name] = r; jdump(path, res); print("final2", name, flush=True)


# ---------------------------------------------------------------- external search
def stage_xsearch(seed, smoke=False):
    ctx = SY.Ctx("R2"); v = V.SystemVerifier()
    nr, nl = (2, 1) if smoke else (P["xsearch"]["n_random"], P["xsearch"]["n_local"])
    res = BL.external_search(ctx, v, seed, nr, nl)
    jdump(OUT / f"{'smoke_' if smoke else ''}xsearch_s{seed}.json", res); print("xsearch", seed, json.dumps(res["best"], default=str)[:400])


# ---------------------------------------------------------------- F0 / F1 lifetimes and C1 / C2
def stage_F(arm, seed, smoke=False):
    ctx = SY.Ctx("R2"); v = V.SystemVerifier(); t0 = time.process_time(); d = OUT / "lifetimes" / f"{'smoke_' if smoke else ''}{arm}_s{seed}"
    if smoke:
        FT.SIZES_P.update({"construct": 2, "diag": 2, "experience": 2, "select": 2, "accept": 2, "retain": 2})
    mech = pool_mechanism(ctx, tag="smoke_" if smoke else "")
    store = MC.MechVersionStore(mech); snaps = {0: mech.state()}; decisions = []
    gens, n_eps = (2, 1) if smoke else (P["F"]["meta_generations"], P["F"]["training_episodes_per_generation"])
    n_sel, n_acc, n_rep = (1, 2, 1) if smoke else (P["F"]["meta_selection_starts"], P["F"]["meta_acceptance_starts"], P["F"]["replication_episodes"])
    types = list(FT.TRAIN_TYPES)
    def ep_of(pool, k, held=False):
        T = FT.HELDOUT_TYPES if held else FT.TRAIN_TYPES; names = list(T); f = names[k % len(names)]; si = (k // len(names)) % 3
        return FT.make_episode(ctx, pool, f, si, 1000 * (seed + 1) + k, OUT)
    meta_eds = MC.meta_editors()
    for g in range(1, gens + 1):
        for k in range(n_eps):
            MC.imp3(ctx, v, mech, ep_of("mcon", g * 100 + k), ("mcon", arm, seed, g, k), learn=True)
        if arm == "F1" and g % 2 == 0:
            rng = np.random.default_rng([seed, g, 31])
            cands = []
            for j in range(2):
                comp = ("meta.selector", "meta.editor")[int(rng.integers(2))]
                mods = meta_eds[comp].propose({}, mech.meta, np.zeros(1), rng, 1)
                if mods:
                    cands.append((mods[0], mech.clone(meta=M.apply(mech.meta, mods[0]))))
            sel_eps = [ep_of("msel", seed * 997 + g * 10 + i) for i in range(n_sel)]
            key = ("msel", seed, g)
            inc_sel = [MC.imp3(ctx, v, mech, ep, (key, ep["id"]))["aulc_gain"] for ep in sel_eps]
            scored = [(float(np.mean([MC.imp3(ctx, v, cm, ep, (key, ep["id"]))["aulc_gain"] for ep in sel_eps])), mod, cm) for mod, cm in cands]
            row = {"gen": g, "candidates": [{"describe": mod.describe(), "sel_mean": s_} for s_, mod, _ in scored], "inc_sel_mean": float(np.mean(inc_sel))}
            if scored:
                s_best, mod, cm = max(scored, key=lambda x: x[0]); win = s_best > float(np.mean(inc_sel))
                if win:
                    acc = V.Sealed([ep_of("macc", seed * 997 + g * 100 + i) for i in range(n_acc)], "meta_accept")
                    dec = MC.decide_meta(ctx, v, mech, cm, acc, ("macc", seed, g), win)
                    row["decision"] = {k_: x for k_, x in dec.items() if k_ != "runs"}
                    vid = store.propose(cm, {"describe": mod.describe()})
                    if dec["accept"]:
                        store.commit(vid, {"accepted": vid, **row["decision"]})
                        rep_eps = [ep_of("mrep", seed * 997 + g * 50 + i, held=True) for i in range(n_rep)]
                        ra, rb = MC.paired_imp(ctx, v, mech, cm, rep_eps, ("mrep", seed, g))
                        row["replication"] = {"mean_d": float(np.mean([b["aulc_gain"] - a["aulc_gain"] for a, b in zip(ra, rb)])), "n": len(rep_eps)}
                        row["replication"]["replicated"] = row["replication"]["mean_d"] > 0
                        mech = cm
                    else:
                        store.reject(vid, "provisional meta rule not met")
                else:
                    row["decision"] = {"accept": False, "reason": "no candidate beat the incumbent on meta-selection"}
            decisions.append(row); print(arm, seed, "meta-decision", g, json.dumps(row, default=str)[:300], flush=True)
        if g in ((1, 2) if smoke else (4, 8)):
            snaps[g] = mech.state()
    torch.save({"snapshots": snaps, "store": {"versions": store.versions, "head": store.head}}, (d.mkdir(parents=True, exist_ok=True), d / "mechanism.pt")[1])
    jdump(d / "F.json", {"arm": arm, "seed": seed, "decisions": decisions, "head": store.head, "versions": store.versions, "cpu_s": time.process_time() - t0})


def stage_Fmeasure(seed, smoke=False):
    ctx = SY.Ctx("R2"); v = V.SystemVerifier()
    if smoke:
        FT.SIZES_P.update({"construct": 2, "diag": 2, "experience": 2, "select": 2, "accept": 2, "retain": 2})
    n = 2 if smoke else P["F"]["c1c2_episodes_per_seed"]; names = list(FT.HELDOUT_TYPES)
    eps = [FT.make_episode(ctx, "mevc", names[k % 4], (k // 4) % 3, 50_000 + 100 * seed + k, OUT) for k in range(n)]
    out = {}
    for arm in ("F0", "F1"):
        snaps = torch.load(OUT / "lifetimes" / f"{'smoke_' if smoke else ''}{arm}_s{seed}" / "mechanism.pt", weights_only=False)["snapshots"]
        for g, st in snaps.items():
            if arm == "F1" and g == 0:
                continue                                                 # generation 0 is shared (same initial mechanism)
            m = MC.Mechanism(ctx); m.load_state(st); m._apply_meta()
            name = "init" if g == 0 else f"{arm}@{g}"
            out[name] = [MC.imp3(ctx, v, m, ep, ("mevc", seed, ep["id"]))["aulc_gain"] for ep in eps]
            print("Fmeasure", seed, name, round(float(np.mean(out[name])), 4), flush=True)
    jdump(OUT / f"{'smoke_' if smoke else ''}Fmeasure_s{seed}.json", out)


# ---------------------------------------------------------------- final evaluation (sealed final sets, views Q and C)
def final_sets(n):
    from scripts import task9d as T9D, task9g as T9G
    c2, c3, c1 = SY.Ctx("R2"), SY.Ctx("R3"), SY.Ctx("R1")
    return {"in_family": (c2, [c2.sampler(c2.env, ("t10_final", "in"), i) for i in range(n["in_family"])]),
            "held_out_subspaces": (c2, [c2.env.task9("t10_final_held", "structured", T9G.HELD9G[i % 4], 4, i) for i in range(n["held"])]),
            "R3": (c3, [c3.sampler(c3.env, ("t10_final", "R3"), i) for i in range(n["R3"])]),
            "R1": (c1, [c1.sampler(c1.env, ("t10_final", "R1"), i) for i in range(n["R1"])]),
            "retention": (c2, [T9D.orig_task(c2.env, ("t10_final_ret",), i) for i in range(n["retention"])]),
            "experience": [V.support_only(c2.sampler(c2.env, ("t10_final", "exp"), i)) for i in range(n["experience"])]}


def eval_head(v, system, FS):
    out = {}
    mem = SY.build_memory(FS["in_family"][0], system, FS["experience"])
    for name in ("in_family", "held_out_subspaces", "R3", "R1"):
        ctx, ts = FS[name]
        for w in ("Q", "C"):
            m = v.metrics_view(w, ctx, system, ts, mem); out[f"{name}|{w}"] = {"aulc": [x["aulc"] for x in m], "k16": [x["k16"] for x in m]}
    ctx, ts = FS["retention"]
    for w in ("Q", "C"):
        out[f"retention|{w}"] = v.retention_view(w, ctx, system, ts, mem)
    a = SY.new_acct()
    for t in FS["in_family"][1][:8]:
        SY.system_adapt(FS["in_family"][0], system, t["support"], 16, mem, a)
    out["fe_per_step_realised"] = C.realised_fe(a, system.cfg, 32) / max(1, a["gen_steps"]); out["c_max"] = C.step_cost_max(system.cfg, 32)
    return out


def load_head(path):
    d = torch.load(path, weights_only=False)
    return SY.System(tuple((p, v) for p, v in d["config"]), tuple(d["theta"]))


def stage_final(smoke=False):
    v = V.SystemVerifier(); n = {k: 2 for k in ("in_family", "held", "R3", "R1", "retention", "experience")} if smoke else P["final"]
    FS = final_sets(n); ctx = FS["in_family"][0]; res = jload(OUT / f"{'smoke_' if smoke else ''}final.json", {})
    heads = {"G1": ctx.root_system(), "G1_LS": BL.g1_ls(ctx)}
    for s in (0, 1):
        x = jload(OUT / f"{'smoke_' if smoke else ''}xsearch_s{s}.json")
        if x:
            for w in ("Q", "C"):
                heads[f"G1_X{w}_s{s}"] = SY.System.make(ctx.theta_root, x["best"][w]["config"])
    for p in sorted((OUT / "lifetimes").glob(("smoke_" if smoke else "[!s]") + "*/head.pt")):
        heads[p.parent.name] = load_head(p)
    for name, h in heads.items():
        if name not in res:
            res[name] = eval_head(v, h, FS); jdump(OUT / f"{'smoke_' if smoke else ''}final.json", res); print("final", name, flush=True)
    jdump(OUT / f"{'smoke_' if smoke else ''}final.json", res)
    # per-lifetime PSV of primary-arm heads vs G1 (FrozenVerifier.certify: provisional margins 0.005 / 0.01, verifier clip 1.5;
    # expected to stay open: >= 1,047 units needed even if every difference were 0). Reported separately; never a criterion.
    from scripts import task9d as T9D
    if not smoke and b1p_mode():
        return                                                               # Amendment 5: per-head PSV dropped (uninformative)
    nc, nr = (2, 2) if smoke else (P["final"]["psv_units"], P["final"]["psv_retention"])
    CT_ = [ctx.sampler(ctx.env, ("t10_final_cert",), i) for i in range(nc)]; CR = [T9D.orig_task(ctx.env, ("t10_final_cert_ret",), i) for i in range(nr)]
    g1 = heads["G1"]; mg, rg = v.metrics_sys(ctx, g1, CT_), v.retention_sys(ctx, g1, CR); psv = jload(OUT / f"{'smoke_' if smoke else ''}final_psv.json", {})
    for name, h in heads.items():
        arm = name.split("_s")[0][2:] if name.startswith("O_") else None
        if (arm in PRIMARY or smoke) and name.startswith(("O_", "smoke_O_")) and name not in psv:
            mem = SY.build_memory(ctx, h, FS["experience"])
            psv[name] = v.certify(f"t10_head_{name}", "G1", name, 0.05, mg, v.metrics_sys(ctx, h, CT_, mem), rg, v.retention_sys(ctx, h, CR, mem))
            psv[name]["label"] = "per-lifetime PSV at the PROVISIONAL margins (0.005 / 0.01, clip 1.5); not the Task-10 recursion certification"
            jdump(OUT / f"{'smoke_' if smoke else ''}final_psv.json", psv)


# ---------------------------------------------------------------- certification (separate approval)
def stage_certify(seed, smoke=False):
    """One window for F1 seed `seed`: initial mechanism vs its generation-8 mechanism, fresh paired episodes (pool 'cert',
    held-out fault types), common random numbers. Only for the first three F1 seeds (seed order) passing provisional C1/C2."""
    from srsi_gsm import certify as CT
    if not smoke and not (OUT / "CERTIFICATION_APPROVED").exists():
        raise SystemExit("formal certification needs its separate approval (runs10/CERTIFICATION_APPROVED); not run")
    if not smoke:
        an = jload(OUT / "analysis.json", {}); allowed = an.get("certification_seeds", [])
        if seed not in allowed[:3]:
            raise SystemExit(f"seed {seed} is not among the first three F1 seeds passing provisional C1/C2: {allowed}")
    ctx = SY.Ctx("R2"); v = V.SystemVerifier()
    snaps = torch.load(OUT / "lifetimes" / f"{'smoke_' if smoke else ''}F1_s{seed}" / "mechanism.pt", weights_only=False)["snapshots"]
    last = max(snaps); inc = MC.Mechanism(ctx); inc.load_state(snaps[0]); inc._apply_meta(); cand = MC.Mechanism(ctx); cand.load_state(snaps[last]); cand._apply_meta()
    names = list(FT.HELDOUT_TYPES); nmax = 3 if smoke else CT.N_MAX
    def pairs():
        for k in range(nmax):
            ep = FT.make_episode(ctx, "cert", names[k % 4], (k // 4) % 3, 70_000 + 1000 * seed + k, OUT)
            yield MC.imp3(ctx, v, inc, ep, ("cert", seed, ep["id"])), MC.imp3(ctx, v, cand, ep, ("cert", seed, ep["id"]))
    w = CT.run_window(pairs()); jdump(OUT / f"{'smoke_' if smoke else ''}certify_s{seed}.json", w.summary()); print("certify", seed, w.summary()["label"])


# ---------------------------------------------------------------- smoke (implementation ledger)
def stage_smoke():
    t = {}
    def timed(name, fn):
        t0 = time.process_time(); fn(); t[name] = time.process_time() - t0; print("smoke", name, round(t[name], 2), flush=True)
    global P
    P = P or {"subcaps": {}, "reserve": 0}
    timed("gate2_tiny", lambda: stage_gate2(smoke=True))
    for arm in ("B", "C", "D_rr", "D_best", "E", "E_rand", "E_score", "E_shuf", "E_fe", "E_cm", "E_minus_tools"):
        timed(f"O_{arm}_tiny", lambda arm=arm: stage_O(arm, 0, smoke=True))
    timed("OLS_E_tiny", lambda: stage_O("E", 0, ols=True, smoke=True))
    timed("A_tiny", lambda: stage_O("A", 0, smoke=True)); timed("Aprime_tiny", lambda: stage_O("A_prime", 0, smoke=True))
    timed("xsearch_tiny", lambda: stage_xsearch(0, smoke=True))
    for arm in ("F0", "F1"):
        timed(f"{arm}_tiny", lambda arm=arm: stage_F(arm, 0, smoke=True))
    timed("E_comp_tiny", lambda: stage_O("E_comp", 0, smoke=True))
    timed("Fmeasure_tiny", lambda: stage_Fmeasure(0, smoke=True))
    for arm in PG_ARMS:
        timed(f"PG_{arm}_tiny", lambda arm=arm: stage_PG(arm, 0, smoke=True))
    timed("certify_tiny", lambda: stage_certify(0, smoke=True))
    timed("final_tiny", lambda: stage_final(smoke=True))
    # measured unit costs at FULL size (one unit each)
    ctx = SY.Ctx("R2"); v = V.SystemVerifier()
    FT.SIZES_P.update({"construct": 4, "diag": 4, "experience": 8, "select": 8, "accept": 8, "retain": 8})
    ep = FT.make_episode(ctx, "pool", "learning_low", 0, 9_999, OUT)
    timed("unit_full_info", lambda: RP.full_info(ctx, v, ep, N_PROPS))
    ep2 = FT.make_episode(ctx, "mevc", "workspace", 0, 9_998, OUT)
    timed("unit_imp3", lambda: MC.imp3(ctx, v, MC.Mechanism(ctx), ep2, ("smoke", 0)))
    data = V.roles(ctx, 9, 1, SIZES_O, prefix="t10smoke_unit")
    store = V.SystemVersionStore(ctx.root_system()); eds = ED.make_editors(ctx, len(DG.FEATURES))
    timed("unit_O_generation", lambda: LP.run_generation(ctx, store, SEL.RoundRobinSelector(), eds, v, data, 1, np.random.default_rng(0), LP.ExperienceLog(), n_props=N_PROPS))
    jdump(OUT / "smoke_costs.json", t)


# ---------------------------------------------------------------- analysis
def holm(pvals, alpha=0.05):
    order = sorted(pvals, key=pvals.get); out, m = {}, len(pvals); prev = True
    for i, k in enumerate(order):
        rej = prev and pvals[k] <= alpha / (m - i); out[k] = rej; prev = rej
    return out


if __name__ == "__main__":
    torch.set_num_threads(1)
    OUT.mkdir(parents=True, exist_ok=True)
    a = sys.argv[1:]
    if a[0] in ("PG", "final2", "analyze_pg"):
        if not (OUT / "PG_APPROVED").exists():
            raise SystemExit("parallel-generation experiments are not authorised")
        PGP = json.loads((ROOT / "reports" / "task10_pg_params.json").read_text())
        FULL, FULL_CAP = OUT / "pg_ledger.json", float(PGP["cap"]); P = {"subcaps": PGP["subcaps"], "reserve": 0}
        blk = {"PG": "PG_lifetimes", "final2": "final2", "analyze_pg": "analyze_pg"}[a[0]]
        with CPUBudget(FULL, FULL_CAP, f"task10:{blk}:{':'.join(a)}"):
            if a[0] == "PG":
                for sd in [int(z) for z in a[2].split(",")]:
                    stage_PG(a[1], sd)
            elif a[0] == "final2":
                stage_final2()
            else:
                from srsi_gsm import analysis_pg as APG
                r = APG.main(OUT); print(json.dumps({"holm_primary": r["holm_primary"], "decision_table_inputs": r["decision_table_inputs"]}, indent=1))
        sys.exit(0)
    if a[0] == "smoke":
        with CPUBudget(IMPL, IMPL_CAP, "task10_impl:smoke"):
            stage_smoke()
        sys.exit(0)
    if P is None:
        raise SystemExit("reports/task10_final_params.json (committed final preregistration parameters) is required")
    block = {"gate2": "gate2", "gate2b": "gate2b", "O": None, "ablate": "ablations", "xsearch": "xsearch", "F": "F", "Fmeasure": "Fmeasure", "final": "final",
             "analyze": "analyze", "certify": "certification"}[a[0]]
    if a[0] == "certify":
        FULL, FULL_CAP = OUT / "certification_ledger.json", 2700.0              # separately approved block
    elif a[0] in DISCOVERY_STAGES and b1p_mode():
        FULL, FULL_CAP = OUT / "discovery_ledger.json", 3700.0                  # Amendment 5: authorised discovery block (kernel-enforced)
        P = {**P, "subcaps": json.loads((ROOT / "reports" / "task10_discovery_params.json").read_text())["subcaps"],
             "reserve": json.loads((ROOT / "reports" / "task10_discovery_params.json").read_text())["reserve"]}
    if a[0] not in ("gate2", "gate2b"):
        require_b1(a[0])
    if a[0] == "O":
        ols = len(a) > 3 and a[3] == "ols"; arm = a[1]
        block = "ols" if ols else ("O_primary" if arm in PRIMARY else "O_controls")
    name = f"task10:{block}:{':'.join(a)}"
    with CPUBudget(FULL, FULL_CAP, name):
        seeds = lambda x: [int(z) for z in x.split(",")]                         # one process may run several seeds (less overhead)
        {"gate2": lambda: stage_gate2(), "gate2b": lambda: stage_gate2b(), "O": lambda: [stage_O(a[1], sd, ols=len(a) > 3 and a[3] == "ols") for sd in seeds(a[2])],
         "ablate": lambda: [stage_O(f"E_minus_{a[1]}", sd) for sd in seeds(a[2])], "xsearch": lambda: [stage_xsearch(sd) for sd in seeds(a[1])],
         "F": lambda: [stage_F(a[1], sd) for sd in seeds(a[2])], "Fmeasure": lambda: [stage_Fmeasure(sd) for sd in seeds(a[1])], "final": lambda: stage_final(),
         "analyze": lambda: AN.main(OUT, P), "certify": lambda: stage_certify(int(a[1]))}[a[0]]()
