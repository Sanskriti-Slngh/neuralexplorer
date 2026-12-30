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
    """9C mixed distribution (8 structure x rank cells; every structured rank cycles all 6 construction families)."""
    ns = ":".join(map(str, key)); kind, r = E9.MIXED[i % 8]
    fam = E9.NEW_FAMILIES["construct"][(i // 8) % 6] if kind == "structured" else None
    return env.task9(ns, kind, fam, r, i, 0)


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


if __name__ == "__main__":
    torch.set_num_threads(1)
    OUT.mkdir(parents=True, exist_ok=True)
    st = sys.argv[1]
    with CPUBudget(LEDGER, CAP, f"task9d:{st}"):
        {"tests": stage_tests, "profile": stage_profile, "smoke": stage_smoke}[st]()
