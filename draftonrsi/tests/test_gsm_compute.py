"""Amendment 2, section 2: compute-budget allocation edge cases (pure functions; no model)."""
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from srsi_gsm import compute as C, system as SY  # noqa: E402

N = 32


def cfg(**kw):
    c = dict(SY.DEFAULTS); c.update(kw); return c


def test_plain_G1_costs_3_FE_and_matches_the_step_view():
    assert C.step_cost_max(cfg(), N) == 3.0
    assert [C.allocate_steps(b, 3.0) for b in C.BUDGETS] == [1, 2, 4, 8, 16]


def test_zero_steps_when_one_step_exceeds_the_budget():
    c = C.step_cost_max(cfg(**{"tools.linesearch": True}), N)                 # 3 + 3 = 6 FE per step
    assert c == 6.0
    assert C.allocate_steps(3, c) == 0 and C.allocate_steps(5.999, c) == 0 and C.allocate_steps(6, c) == 1
    assert C.allocate_steps(0, 3.0) == 0


def test_worst_case_costs_of_each_operation():
    assert C.step_cost_max(cfg(**{"learning.minibatch_frac": 0.5}), N) == 2.0
    assert C.step_cost_max(cfg(**{"tools.linesearch": True, "tools.ls_grid": "extreme", "tools.ls_subset": 8}), N) == 3.0 + 2 * 0.25
    assert C.step_cost_max(cfg(**{"execution.backtrack_retries": 3}), N) == 3.0 + 1 + 3            # pre-step loss reusable
    assert C.step_cost_max(cfg(**{"execution.early_stop_tol": 0.1, "learning.example_power": 1.0}), N) == 3.0 + 1 + 1


def test_allocation_is_the_largest_feasible_and_never_exceeds():
    rng = np.random.default_rng(0)
    for _ in range(3000):
        c = float(rng.choice([1.5, 2.0, 2.5, 3.0, 3.5, 4.0, 5.0, 6.0, 7.0, 8.5, 11.0])) + float(rng.choice([0.0, 0.25, 0.5]))
        b = float(rng.choice(list(C.BUDGETS) + [0, 1, 2.9, 7.5, 47.9]))
        k = C.allocate_steps(b, c)
        assert 0 <= k <= C.K_MAX and k * c <= b + 1e-12
        assert k == C.K_MAX or (k + 1) * c > b                                  # largest feasible
        C.check_budget(k * c, b)


def test_step_cap_binds_for_cheap_systems():
    assert C.allocate_steps(48, 1.5) == 32 and C.allocate_steps(48, 1.0) == 32


def test_overspend_is_never_silent():
    with pytest.raises(C.BudgetExceeded):
        C.check_budget(12.0001, 12)
    with pytest.raises(ValueError):
        C.allocate_steps(-1, 3.0)


def test_realised_cost_charges_only_active_steps():
    c = cfg(**{"execution.early_stop_tol": 0.1})
    acct = {"gen_steps": 8, "stopped_steps": 5, "cmp_fwd": 3, "retries": 0}
    assert C.realised_fe(acct, c, N) == 3 * 3.0 + 3
    assert C.realised_fe(acct, c, N) <= 8 * C.step_cost_max(c, N)
