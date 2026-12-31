"""Amendment 6: actual-compute accounting and parallel generation with independent verification."""
import sys
from pathlib import Path

import numpy as np
import pytest
import torch

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
torch.set_num_threads(1)
from srsi_gsm import compute as C, diagnose as DG, editors as ED, loop as LP, modification as M, parallel as PL, selector as SEL, system as SY, verify as V  # noqa: E402


@pytest.fixture(scope="module")
def ctx():
    return SY.Ctx("R2")


@pytest.fixture(scope="module")
def tasks(ctx):
    return [ctx.sampler(ctx.env, ("t10_pgtest",), i) for i in range(2)]


def test_actual_view_never_exceeds_and_matches_reserved_for_fixed_cost(ctx, tasks):
    v = V.SystemVerifier()
    for ch in ({}, {"tools.linesearch": True}):                               # fixed cost per step: actual == reserved
        s = ctx.root_system().with_changes(ch)
        assert v.curve_fe(ctx, s, tasks, mode="actual") == v.curve_fe(ctx, s, tasks)
    bt = ctx.root_system().with_changes({"execution.backtrack_retries": 3})  # reserved 7 FE / step; retries rarely used
    spend_r, spend_a = [], []
    v.curve_fe(ctx, bt, tasks, spend=spend_r); v.curve_fe(ctx, bt, tasks, spend=spend_a, mode="actual")
    assert all(x["fe"] <= x["B"] for x in spend_r + spend_a)
    assert all(a["K"] >= r["K"] for a, r in zip(spend_a, spend_r)) and any(a["K"] > r["K"] for a, r in zip(spend_a, spend_r))


def test_in_loop_budget_halts_and_spend_equals_charge(ctx, tasks):
    s = ctx.root_system().with_changes({"execution.backtrack_retries": 3, "learning.log_lr_scale": 2.0})   # retries do happen
    for B in (12, 24, 48):
        a = SY.new_acct(); SY.system_adapt(ctx, s, tasks[0]["support"], 32, None, a, fe_budget=B)
        assert a["budget_spent"] <= B + 1e-9 and a["budget_spent"] == pytest.approx(C.realised_fe(a, s.cfg, 32))
    with pytest.raises(ValueError):
        SY.system_adapt(ctx, s, tasks[0]["support"], 4, None, SY.new_acct(), fe_budget=3)                  # below one step
    assert C.plan_steps_actual(48, 3.0, 3.0) == 16 and C.plan_steps_actual(48, 4.0, 7.0) == 12 and C.plan_steps_actual(3, 1.0, 7.0) == 0


def _run(ctx, choice, editors=None, seed=0):
    data = V.roles(ctx, seed, 0, {"construct": 2, "diag": 2, "experience": 2, "select": 3, "accept": 3, "retain": 2}, prefix=f"t10pgtest_{choice}")
    store = V.SystemVersionStore(ctx.root_system().with_changes({"learning.log_lr_scale": -2.0, "execution.early_stop_tol": 0.3}))
    eds = editors or ED.make_editors(ctx, len(DG.FULL_NAMES))
    preds = {s: PL.EditorPredictor(len(DG.FULL_NAMES)) for s in SEL.STRATS}; log = LP.ExperienceLog()
    row = PL.run_generation_parallel(ctx, store, eds, preds, V.SystemVerifier(), data, 1, np.random.default_rng(seed), log, choice=choice)
    return row, store, preds


class Fix:
    def __init__(self, comp, ch):
        self.comp, self.ch, self.learned = comp, ch, []

    def propose(self, view, system, f, rng, n):
        assert "accept" not in view and "retain" not in view                  # generator side never sees acceptance data
        return [M.config_mod(system, self.comp, f"{self.comp}_editor", self.ch)] if self.ch else []

    def learn(self, records):
        self.learned += records


def fixed_editors():
    return {"weights": Fix("weights", None), "learning": Fix("learning", {"learning.log_lr_scale": 0.0}),
            "execution": Fix("execution", {"execution.early_stop_tol": 0.0}), "tools": Fix("tools", {"tools.ls_subset": 4}),
            "workspace": Fix("workspace", {"workspace.capacity": 8})}


def test_parallel_generation_measures_all_and_commits_at_most_one(ctx):
    eds = fixed_editors(); row, store, preds = _run(ctx, "measured", eds)
    c = row["candidates"]; assert {x["editor"] for x in c} == {"learning", "execution", "tools", "workspace"}
    assert all("predicted_mean" in x and "predicted_sd" in x for x in c)                  # predictions recorded
    best = max((x for x in c if x["select_gain"] > 0 and x["select_k16_gain"] >= -0.005), key=lambda x: x["select_gain"])
    assert row["leader"] == best["editor"]                                              # chosen by measurement
    assert sum(1 for v in store.versions.values() if v["status"] == "committed") <= 2   # root + at most one
    for s, e in eds.items():                                                            # each editor learns its OWN outcome only
        if e.ch:
            assert len(e.learned) == 1 and e.learned[0][2] == next(x["select_gain"] for x in c if x["editor"] == s)
    assert all(p.n == (1 if eds[s].ch else 0) for s, p in preds.items())


def test_choice_rules(ctx):
    row, _, _ = _run(ctx, "fixed:execution", fixed_editors()); assert row.get("leader") in ("execution", None)
    row, _, _ = _run(ctx, "random", fixed_editors()); assert row.get("leader") in (None, "learning", "execution", "tools", "workspace")
    row, _, _ = _run(ctx, "composite", fixed_editors())
    if "composite" in row:
        assert len(row["composite"]["members"]) >= 2 and (row.get("leader") is None or "+" in row["leader"] or row["composite"]["select_gain"] <= 0)


def test_discovery_cost_is_recorded_by_category(ctx):
    SY.COST["by"].clear()
    row, _, _ = _run(ctx, "measured")
    dc = row["discovery_cost"]
    assert {"diagnosis", "proposal", "candidate_evaluation"} <= set(dc) and dc["diagnosis"]["fe"] > 0 and dc["candidate_evaluation"]["fe"] > 0
    assert all(m["cpu_s"] >= 0 for m in dc.values())
    if row["outcome"] != "no_candidate":
        assert dc["verification"]["fe"] > 0
    if "weights" in {c["editor"] for c in row["candidates"]}:
        assert dc["proposal"]["analytic_fe"] > 0                                   # meta-gradient cost of the weight editor


def test_fe_to_target_interpolation():
    from srsi_gsm import analysis_pg as APG
    assert APG.fe_to_target([0.9, 0.5, 0.2, 0.1, 0.05], 0.5) == pytest.approx(6.0)
    assert APG.fe_to_target([0.9, 0.8, 0.7, 0.6, 0.5], 0.1) is None
    assert APG.fe_to_target([0.05, 0.04, 0.03, 0.02, 0.01], 0.1) == 3.0
