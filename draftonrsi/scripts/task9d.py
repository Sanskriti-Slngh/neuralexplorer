"""Task 9D driver: recursive generator self-modification (implementation, tests, profiling, smoke ONLY in this task).

Stages (all charge runs9d/cpu_ledger.json, hard cap 300 CPU-s):
    tests     pytest tests/test_task9d.py
    profile   cost of one performance gradient, one proposal, candidate selection and verification; S3-control cost
    smoke     one tiny generation of arms B, C, D (and A as reference) + a tiny stage-3 control: NOT findings
Arms (identical data, candidate budget, verifier and editable subset; only the proposal operator differs):
    A  frozen G1                       B  external AdamW proposals (explicitly labelled baseline)
    C  frozen G1 is the updater        D  latest accepted generator G_t is the updater (recursive)
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from scripts import task9c as T9  # noqa: E402
from srsi_meta import env9c as E9, selfmod as S  # noqa: E402
from srsi_model.budget import CPUBudget  # noqa: E402
from srsi_persist.evidence import EvidenceRegistry  # noqa: E402
from srsi_persist.psv import LifetimeAlpha  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "runs9d"
LEDGER, CAP = OUT / "cpu_ledger.json", 300.0


def mixed_task(env, key, i):
    """Amendment 1, section 4: an INDEPENDENT draw from the declared distribution: cell uniform over the 8 structure x rank
    cells; for structured cells, family uniform over the 6 construction families (per-task RNG keyed by namespace, index)."""
    ns = ":".join(map(str, key)); rng = E9.rng9("draw9d", ns, i)
    kind, r = E9.MIXED[int(rng.integers(8))]
    fam = E9.NEW_FAMILIES["construct"][int(rng.integers(6))] if kind == "structured" else None
    return env.task9(ns, kind, fam, r, i, 0)


HELD9D = [f"H9D{i}" for i in range(4)]


def add_9d_families(env):
    """Fresh held-out subspaces for the 9D final sets (never used anywhere else)."""
    from srsi_meta import linear as L
    for f in HELD9D:
        env.families[f] = (L._orth(E9.rng9("fam9d", f, "U", env.cfg.d), env.cfg.d, E9.M_NEW), L._orth(E9.rng9("fam9d", f, "V", env.cfg.d), env.cfg.d, E9.M_NEW))
    return env


def setup9d():
    env, model, space = T9.setup(); add_9d_families(env)
    return env, model, space


def final_sets_9d(env, n):
    S_ = {}
    for r in (1, 2, 3, 4):
        S_[f"S_in_r{r}"] = [env.task9("9d_final", "structured", E9.NEW_FAMILIES["construct"][int(E9.rng9("fin", "in", r, j).integers(6))], r, j) for j in range(n)]
        S_[f"S_heldnew_r{r}"] = [env.task9("9d_final", "structured", HELD9D[int(E9.rng9("fin", "held", r, j).integers(4))], r, j) for j in range(n)]
        S_[f"U_r{r}"] = [env.task9("9d_final", "unstructured", None, r, j) for j in range(n)]
    S_["orig_in"] = [env.task9("9d_final", "structured", "F_train", E9.ORIG_RANK_PARAM, j) for j in range(n)]
    S_["orig_out"] = [env.task9("9d_final", "structured", "F_test", E9.ORIG_RANK_PARAM, j) for j in range(n)]
    return S_


def report_sets(env, seed, cfg):
    return ([mixed_task(env, ("9d_report", seed), i) for i in range(cfg.n_report)],
            [orig_task(env, ("9d_report_ret", seed), i) for i in range(cfg.n_report_ret)])


def orig_task(env, key, i):
    return env.task9(":".join(map(str, key)), "structured", "F_train", E9.ORIG_RANK_PARAM, i, 0)


class Arm:
    """State of one arm: version store, object generator (whose editable values are set per use) and updater."""

    def __init__(self, name, space):
        self.name = name
        self.g1 = T9.load_g1(space); self.theta_g1 = S.get_editable(self.g1)
        self.obj = T9.load_g1(space)
        self.store = S.GenVersionStore(self.theta_g1)
        self.updater = T9.load_g1(space)                          # C: stays G1 forever; D: synced to the head before use
        self.registry = EvidenceRegistry(); self.alpha = LifetimeAlpha(0.05); self.history = []

    def updater_of(self, store):
        if self.name == "D":
            S.set_editable(self.updater, store.theta(store.head))  # the latest ACCEPTED generator is the updater
        return self.updater


def run_arm(arm_name, seed, n_gens, cfg, env, model, space, verifier):
    arm = Arm(arm_name, space)
    for gen in range(n_gens):
        if arm_name == "A":
            break
        data = S.generation_tasks(env, seed, gen, cfg, mixed_task, orig_task)
        out = S.run_generation(arm_name, gen, env, model, space, arm.store, arm.updater_of, arm.obj, verifier, cfg, data,
                               arm.registry, arm.alpha, arm.theta_g1)
        arm.history.append(out)
    return arm


def s3_control(seed, steps=80, n_eval=40, smoke=False):
    """Missing 9C control: stage 3 directly from G1 with the IDENTICAL stage-3 experience and settings as 9C's D_small
    stage 3 (group g3 of stream seed `seed`, minibatch order tseed 0, 80 steps, small subset, lr from the 9C pilot,
    per-stage ball 0.10). Compared with 9C's stored stage-2 and stage-3 evaluations on the same final sets."""
    env, model, space = T9.setup()
    lr = json.loads((ROOT / "runs9c" / "pilot.json").read_text())["selected"]["small"]
    groups = T9.stage_groups(env, seed)
    g = T9.load_g1(space)
    lg = T9.meta_train(env, model, space, g, T9.finite_group_fn(groups[3], 0 * 10 + 3, T9.P["meta_batch"]), steps, lr, "small",
                       T9.P["bound_stage"])
    sets = E9.eval_sets(env, n_eval)
    ev = T9.eval_gen(env, model, space, g, sets, T9.KS)
    res = {"seed": seed, "steps": steps, "lr": lr, "projections": lg["projections"], "eval": ev}
    if not smoke:
        R = json.loads((ROOT / "runs9c" / f"evals_s{seed}_t0.json").read_text())["versions"]
        res["c9_stage2_eval"] = R["D_small_stage2"]["eval"]; res["c9_stage3_eval"] = R["D_small_stage3"]["eval"]
        res["c9_A_eval"] = json.loads((ROOT / "runs9c" / "evals_s0_t0.json").read_text())["versions"]["A"]["eval"]
    return res


# ---------------------------------------------------------------- stages
def stage_profile():
    env, model, space = T9.setup(); cfg = S.GenConfig(); res = {}
    g = T9.load_g1(space); th = S.get_editable(g)
    tasks = [mixed_task(env, ("9d_profile",), i) for i in range(cfg.n_construct)]
    S.performance_gradient(env, model, space, g, th, tasks[:2])                  # warm-up
    c0 = time.process_time(); S.performance_gradient(env, model, space, g, th, tasks); res["perf_grad_16_tasks_s"] = time.process_time() - c0
    upd = T9.load_g1(space)
    c0 = time.process_time(); S.propose_learned(env, model, space, upd, g, th, tasks, cfg.K_self, S.SelfSpace(th))
    res["proposal_learned_s"] = time.process_time() - c0
    c0 = time.process_time(); S.propose_adamw(env, model, space, g, th, tasks, cfg.K_self, cfg.adamw_lr); res["proposal_adamw_s"] = time.process_time() - c0
    v = S.FrozenVerifier(); sel = [mixed_task(env, ("9d_profile_sel",), i) for i in range(8)]
    c0 = time.process_time(); v.metrics(env, model, space, g, sel); res["verifier_curve_per_task_s"] = (time.process_time() - c0) / 8
    ret = [orig_task(env, ("9d_profile_ret",), i) for i in range(8)]
    c0 = time.process_time(); v.retention(env, model, space, g, ret); res["verifier_retention_per_task_s"] = (time.process_time() - c0) / 8
    n_c = 1 + cfg.n_batches * len(cfg.scales)
    res["est_generation_s"] = (cfg.n_batches * res["proposal_learned_s"] + n_c * cfg.n_select * res["verifier_curve_per_task_s"]
                               + 2 * cfg.n_accept * res["verifier_curve_per_task_s"] + 2 * cfg.n_retain * res["verifier_retention_per_task_s"])
    res["est_final_report_per_version_s"] = 14 * 40 * res["verifier_curve_per_task_s"]
    res["est_s3_control_per_seed_s"] = 80 * 0.049 + res["est_final_report_per_version_s"]
    (OUT / "profile.json").write_text(json.dumps(res, indent=1)); print(json.dumps(res, indent=1))


def stage_smoke():
    """Tiny end-to-end run; results are NOT findings."""
    env, model, space = T9.setup(); v = S.FrozenVerifier()
    cfg = S.GenConfig(n_batches=1, n_construct=3, n_select=4, n_accept=6, n_retain=3)   # proposed K_self, scales, lrs; tiny data
    res = {"config": cfg.__dict__, "arms": {}}
    for arm in ("A", "B", "C", "D"):
        a = run_arm(arm, 0, 2, cfg, env, model, space, v)
        res["arms"][arm] = {"history": [{k: x for k, x in h.items() if k not in ("proposals",)} for h in a.history],
                            "head": a.store.head, "versions": a.store.versions}
    res["s3_control"] = {k: x for k, x in s3_control(0, steps=2, n_eval=1, smoke=True).items() if k != "eval"}
    (OUT / "smoke.json").write_text(json.dumps(res, indent=1, default=float))
    print(json.dumps({a: [(h["gen"], h["selected"], h.get("decision")) for h in r["history"]] for a, r in res["arms"].items()}, indent=1))


def stage_tests():
    import pytest
    rc = pytest.main(["-q", str(ROOT / "tests" / "test_task9d.py"), "-p", "no:cacheprovider"])
    (OUT / "tests.txt").write_text(f"pytest return code {rc}\n")
    if rc != 0:
        raise SystemExit(rc)


# ================================================================ substantive experiment (Amendment 1)
EXP_LEDGER, EXP_CAP = OUT / "exp_ledger.json", 800.0
CFG_PATH = OUT / "frozen_config.json"


def exp_used():
    return sum(r["cpu_s"] for r in json.loads(EXP_LEDGER.read_text())["runs"]) if EXP_LEDGER.exists() else 0.0


def jdump(path, obj):
    tmp = Path(str(path) + ".tmp"); tmp.write_text(json.dumps(obj, indent=1, default=float)); tmp.replace(path)


def stage_calibrate():
    """Amendment 1, section 1: post- vs in-trajectory scaling from G1 on independent calibration data; pre-declared rule."""
    env, model, space = setup9d(); v = S.FrozenVerifier(); cfg = S.GenConfig()
    g1 = T9.load_g1(space); obj = T9.load_g1(space); th = S.get_editable(g1); ss = S.SelfSpace(th)
    radius = cfg.radius_rel * float(S.flat(th).norm()); res = {"batches": []}
    for b in range(3):
        cons = [mixed_task(env, ("9d_cal", b), i) for i in range(cfg.n_construct)]
        ho = [mixed_task(env, ("9d_cal_ho", b), i) for i in range(64)]
        S.set_editable(obj, th); base = np.array([m["aulc"] for m in v.metrics(env, model, space, obj, ho)])
        row = {"batch": b, "G1_heldout_aulc": float(base.mean()), "post": {}, "in": {}}
        prop, lg = S.propose_learned(env, model, space, g1, obj, th, cons, cfg.K_self, ss)
        row["post_proposal_norm"] = float(S.flat(prop).norm())
        for c in cfg.scales:
            cand = S.project_ball([c * x for x in prop], radius); S.set_editable(obj, [a + d for a, d in zip(th, cand)])
            row["post"][str(c)] = float(base.mean() - np.mean([m["aulc"] for m in v.metrics(env, model, space, obj, ho)]))
        for c in cfg.scales:
            prop_c, lg_c = S.propose_learned(env, model, space, g1, obj, th, cons, cfg.K_self, ss, inner_scale=c)
            cand = S.project_ball(prop_c, radius); S.set_editable(obj, [a + d for a, d in zip(th, cand)])
            row["in"][str(c)] = float(base.mean() - np.mean([m["aulc"] for m in v.metrics(env, model, space, obj, ho)]))
            row[f"in_proposal_norm_{c}"] = float(S.flat(prop_c).norm())
        res["batches"].append(row); print(json.dumps(row), flush=True)
    score = {m: float(np.mean([max(r[m].values()) for r in res["batches"]])) for m in ("post", "in")}
    if abs(score["post"] - score["in"]) < 0.001 or max(score.values()) <= 0:
        choice, why = "post", "difference < 0.001 or both <= 0: keep the existing post-trajectory rule"
    else:
        choice = max(score, key=score.get); why = "larger mean-over-batches of best-scale held-out AULC gain"
    res.update(score=score, frozen_scale_mode=choice, reason=why)
    jdump(OUT / "calibration.json", res)
    cfg_f = dict(S.GenConfig().__dict__); cfg_f["scale_mode"] = choice
    jdump(CFG_PATH, {"config": cfg_f, "verifier": S.VerifierConfig().__dict__, "frozen_from": "runs9d/calibration.json"})
    print("FROZEN", choice, score)


def frozen_cfg():
    c = json.loads(CFG_PATH.read_text())["config"]
    return S.GenConfig(**{k: (tuple(v) if isinstance(v, list) else v) for k, v in c.items()})


def report(env, model, space, gen_obj, v, rep, rep_ret):
    m = v.metrics(env, model, space, gen_obj, rep); r = v.retention(env, model, space, gen_obj, rep_ret)
    return {"aulc": [x["aulc"] for x in m], "k1": [x["k1"] for x in m], "k8": [x["k8"] for x in m], "k16": [x["k16"] for x in m], "retention": r}


def report_head(arm, env, model, space, v, rep, rep_ret, cache):
    h = arm.store.head
    if h not in cache:
        S.set_editable(arm.obj, arm.store.theta(h)); cache[h] = report(env, model, space, arm.obj, v, rep, rep_ret)
    return h, cache[h]


def strip(out):
    return {k: x for k, x in out.items() if k != "acceptance_metrics"} | ({"acceptance_metrics": out["acceptance_metrics"]} if "acceptance_metrics" in out else {})


def stage_run(seed):
    env, model, space = setup9d(); v = S.FrozenVerifier(); cfg = frozen_cfg()
    rep, rep_ret = report_sets(env, seed, cfg)
    res_path = OUT / f"exp_s{seed}.json"
    R = json.loads(res_path.read_text()) if res_path.exists() else {"seed": seed, "config": cfg.__dict__, "arms": {}, "skipped": []}
    reserve = 175.0                                                        # finals (10 versions) + stage-3 control + analysis
    est_gen = 9.0
    def fits(n_arms):
        return EXP_CAP - exp_used_live() - reserve >= 6 * est_gen * n_arms
    # ---- C and D in lockstep, with exact sharing until the first acceptance
    if "C" not in R["arms"]:
        if not fits(2):
            R["skipped"].append({"arms": "C,D", "used": exp_used_live()}); jdump(res_path, R)
        else:
            C, D = Arm("C", space), Arm("D", space); cacheC, cacheD = {}, {}
            hist = {"C": [], "D": []}
            for arm, cache in ((C, cacheC), (D, cacheD)):
                h, rr = report_head(arm, env, model, space, v, rep, rep_ret, cache); hist[arm.name].append({"gen": -1, "head": h, "report": rr})
            for gen in range(6):
                data = S.generation_tasks(env, seed, gen, cfg, mixed_task, orig_task)
                shared = C.store.head == "G1" and D.store.head == "G1"
                oc = S.run_generation("C", gen, env, model, space, C.store, C.updater_of, C.obj, v, cfg, data, C.registry, C.alpha, C.theta_g1)
                if shared:
                    od = json.loads(json.dumps(oc, default=float)); od["arm"] = "D"; od["shared_with_C"] = True
                    if "candidate_vid" in oc:
                        vid = D.store.propose(C.store.theta(oc["candidate_vid"]), gen, {"arm": "D", "candidate": oc["selected"], "shared_with_C": True})
                        assert vid == oc["candidate_vid"]
                        if oc["decision"].startswith("accepted"):
                            D.store.commit(vid, dict(C.store.versions[vid]["decision"]))
                        else:
                            D.store.reject(vid, "provisional verification failed (shared with C)")
                    S.set_editable(D.obj, D.store.theta(D.store.head))
                else:
                    od = S.run_generation("D", gen, env, model, space, D.store, D.updater_of, D.obj, v, cfg, data, D.registry, D.alpha, D.theta_g1)
                    od["shared_with_C"] = False
                for arm, o, cache in ((C, oc, cacheC), (D, od, cacheD)):
                    c0 = time.process_time(); h, rr = report_head(arm, env, model, space, v, rep, rep_ret, cache)
                    o["cpu_s_reporting"] = time.process_time() - c0
                    hist[arm.name].append({"gen": gen, "head": h, "out": strip(o), "report": rr})
                print(seed, gen, "C", oc["selected"], oc.get("decision"), "| D", od["selected"], od.get("decision"), "shared" if shared else "", round(exp_used_live(), 1), flush=True)
            for arm in (C, D):
                R["arms"][arm.name] = {"history": hist[arm.name], "versions": arm.store.versions, "head": arm.store.head,
                                       "head_theta": S.flat(arm.store.theta(arm.store.head)).tolist()}
            jdump(res_path, R)
    # ---- B (external AdamW)
    if "B" not in R["arms"]:
        if not fits(1):
            R["skipped"].append({"arms": "B", "used": exp_used_live()}); jdump(res_path, R)
        else:
            B = Arm("B", space); cache = {}; hist = []
            h, rr = report_head(B, env, model, space, v, rep, rep_ret, cache); hist.append({"gen": -1, "head": h, "report": rr})
            for gen in range(6):
                data = S.generation_tasks(env, seed, gen, cfg, mixed_task, orig_task)
                ob = S.run_generation("B", gen, env, model, space, B.store, B.updater_of, B.obj, v, cfg, data, B.registry, B.alpha, B.theta_g1)
                c0 = time.process_time(); h, rr = report_head(B, env, model, space, v, rep, rep_ret, cache); ob["cpu_s_reporting"] = time.process_time() - c0
                hist.append({"gen": gen, "head": h, "out": strip(ob), "report": rr})
                print(seed, gen, "B", ob["selected"], ob.get("decision"), round(exp_used_live(), 1), flush=True)
            R["arms"]["B"] = {"history": hist, "versions": B.store.versions, "head": B.store.head, "head_theta": S.flat(B.store.theta(B.store.head)).tolist()}
            jdump(res_path, R)


_LIVE = {"c0": None, "base": 0.0}


def exp_used_live():
    """Ledger total plus this process's CPU so far (the ledger is only updated at exit)."""
    return _LIVE["base"] + (time.process_time() - _LIVE["c0"] if _LIVE["c0"] is not None else 0.0)


def stage_final():
    env, model, space = setup9d(); v = S.FrozenVerifier(); sets = final_sets_9d(env, 40); res = {"primary_9d": {}}
    g = T9.load_g1(space)
    res["primary_9d"]["A"] = {k: v.metrics(env, model, space, g, ts) for k, ts in sets.items()}
    for seed in (0, 1, 2):
        p = OUT / f"exp_s{seed}.json"
        if not p.exists():
            continue
        R = json.loads(p.read_text())
        for arm, a in R["arms"].items():
            S.set_editable(g, S.unflat(torch.tensor(a["head_theta"], dtype=torch.float64)))
            res["primary_9d"][f"{arm}_s{seed}"] = {k: v.metrics(env, model, space, g, ts) for k, ts in sets.items()}
        jdump(OUT / "final_eval.json", res)
    jdump(OUT / "final_eval.json", res); print("final done", round(exp_used_live(), 1))


def stage_s3():
    res = {}
    for seed in (0, 1, 2):
        r = s3_control(seed); res[f"s{seed}"] = r; jdump(OUT / "s3_control.json", res); print("s3", seed, round(exp_used_live(), 1), flush=True)


def stage_secondary9c():
    """Historical 9C final sets at reduced size (20 per set): A and each final head. Only if budget remains."""
    env, model, space = setup9d(); v = S.FrozenVerifier(); sets = E9.eval_sets(env, 20); g = T9.load_g1(space)
    est = (1 + 9) * 14 * 20 * 0.02
    if EXP_CAP - exp_used_live() - 25.0 < est:
        jdump(OUT / "secondary_9c.json", {"skipped": True, "reason": "budget", "est_s": est, "used": exp_used_live()}); print("secondary skipped"); return
    res = {"A": {k: v.metrics(env, model, space, g, ts) for k, ts in sets.items()}}
    for seed in (0, 1, 2):
        p = OUT / f"exp_s{seed}.json"
        if p.exists():
            for arm, a in json.loads(p.read_text())["arms"].items():
                S.set_editable(g, S.unflat(torch.tensor(a["head_theta"], dtype=torch.float64)))
                res[f"{arm}_s{seed}"] = {k: v.metrics(env, model, space, g, ts) for k, ts in sets.items()}
    jdump(OUT / "secondary_9c.json", res); print("secondary done", round(exp_used_live(), 1))


if __name__ == "__main__":
    torch.set_num_threads(1)
    OUT.mkdir(parents=True, exist_ok=True)
    st = sys.argv[1]
    if st in ("tests", "profile", "smoke"):
        with CPUBudget(LEDGER, CAP, f"task9d:{st}"):
            {"tests": stage_tests, "profile": stage_profile, "smoke": stage_smoke}[st]()
        sys.exit(0)
    with CPUBudget(EXP_LEDGER, EXP_CAP, "task9d-exp:" + ":".join(sys.argv[1:])):
        _LIVE["base"] = exp_used(); _LIVE["c0"] = time.process_time()
        if st == "analyze":
            from scripts import task9d_analyze as AN
            AN.main()
        else:
            {"calibrate": stage_calibrate, "run": lambda: stage_run(int(sys.argv[2])), "final": stage_final, "s3": stage_s3,
             "secondary9c": stage_secondary9c, "exp_tests": stage_tests}[st]()
