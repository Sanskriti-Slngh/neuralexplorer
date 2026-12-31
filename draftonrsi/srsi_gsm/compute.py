"""Forward-equivalent (FE) compute accounting and budget allocation (TASK10_PREREG_AMENDMENT2.md section 2).

1 FE = one forward pass of the solver over the full support set. Per adaptation step, a system's WORST-CASE cost
c_max(config) is known from its configuration alone:
    forward 1 + backward 2q
    + line search: |grid| * (ls_subset / n_S, or 1)
    + backtracking / early stopping: 1 post-step loss + R retries (worst case) + 1 pre-step loss if the step's own
      forward cannot supply it (weighted or minibatch loss)
Allocation under a per-task budget B: K_B = max{K in {0, ..., K_MAX} : K * c_max <= B}. K_B = 0 is allowed (no
adaptation: solver edit 0) when even one step exceeds B. Realised cost <= K_B * c_max <= B by construction;
check_budget() raises if an accounting error ever makes realised cost exceed B (never silently exceeded).
Generator FLOPs are not FE (reported in a separate total-FLOP view); workspace memory builds are lifetime overhead.
"""
from __future__ import annotations

from srsi_gsm.system import LS_GRIDS

K_MAX = 32
BUDGETS = (3, 6, 12, 24, 48)                         # FE per task: what plain G1 spends at K = 1, 2, 4, 8, 16


class BudgetExceeded(RuntimeError):
    pass


def step_cost_max(cfg, n_support):
    q = float(cfg["learning.minibatch_frac"])
    c = 1.0 + 2.0 * q
    if cfg["tools.linesearch"]:
        sub = int(cfg["tools.ls_subset"]); frac = (min(sub, n_support) / n_support) if sub else 1.0
        c += len(LS_GRIDS[cfg["tools.ls_grid"]]) * frac
    bt, es = int(cfg["execution.backtrack_retries"]), float(cfg["execution.early_stop_tol"]) > 0.0
    if bt > 0 or es:
        reusable = float(cfg["learning.example_power"]) == 0.0 and q >= 1.0
        c += 1.0 + bt + (0.0 if reusable else 1.0)
    return c


def allocate_steps(budget, c_max, k_max=K_MAX):
    """Largest K in {0..k_max} with K * c_max <= budget (exact for the binary-representable costs used here)."""
    if budget < 0 or c_max <= 0:
        raise ValueError("budget must be >= 0 and the per-step cost > 0")
    k = int(budget // c_max)
    while k > 0 and k * c_max > budget + 1e-12:                    # guard against floating-point floor error
        k -= 1
    while k + 1 <= k_max and (k + 1) * c_max <= budget + 1e-12:
        k += 1
    return min(k, k_max)


def realised_fe(acct, cfg, n_support):
    """FE actually spent by one adaptation, from system_adapt's operation counts (charged as an implementation that halts
    at an early stop would spend). acct keys: gen_steps, stopped_steps, ls_fwd_fe, cmp_fwd, retries, pre_fwd."""
    q = float(cfg["learning.minibatch_frac"])
    active = acct["gen_steps"] - acct.get("stopped_steps", 0)
    return active * (1.0 + 2.0 * q) + acct.get("ls_fwd_fe", 0.0) + acct.get("cmp_fwd", 0) + acct.get("retries", 0) + acct.get("pre_fwd", 0)


def plan_steps_actual(budget, kappa_hat, c_max, k_max=K_MAX):
    """Actual-compute view (Amendment 6): horizon planned from the measured mean FE per step (support-only calibration),
    never fewer than the reserved allocation; the in-loop hard budget (system_adapt fe_budget) guarantees spend <= budget."""
    k_res = allocate_steps(budget, c_max, k_max)
    if k_res == 0:
        return 0
    k = int(budget // max(kappa_hat, 1e-9))
    return int(min(max(k, k_res), k_max))


def check_budget(spent, budget):
    if spent > budget + 1e-9:
        raise BudgetExceeded(f"spent {spent} FE > budget {budget} FE")
    return True
