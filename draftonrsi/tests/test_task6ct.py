"""Task 6C-T: transfer diagnostics, revised health criteria, meta-lr selection (CPU; linear environment)."""
import numpy as np
import torch

from srsi_meta import linear as L, transfer as X
from srsi_meta.edits import EditSpace
from srsi_meta.generator import UpdateGenerator
from srsi_meta.rules import Adam

CPU = torch.device("cpu")


def _setup():
    env = L.LinearEnv(L.EnvConfig()); m = env.model(); sp = EditSpace(m, rank=1)
    return env, m, sp


def _mon(step, grad, res=0.5, sat=0.0, finite=True):
    return {"step": step, "network_grad_norm": grad, "eval_task_normalised_residual": res, "o1_saturated_share_max_over_inner_steps": sat,
            "o2_saturated_share_max_over_inner_steps": sat, "params_finite": finite, "all_finite": finite,
            "multipliers": {"alpha_x_sigma_max": 2.0, "alpha_bound_saturated_share": 0.0, "sigma_bound_saturated_share": 0.0}}


def test_health_6ct_rules():
    ok = {"monitor": [_mon(s, 0.1, sat=0.9) for s in range(0, 100, 10)]}
    h = X.health_6ct(ok, "G1")
    assert h["healthy"] and h["W_persistent_widespread_output_saturation"] is True          # saturation is only a warning
    dead = {"monitor": [_mon(s, 0.0) for s in range(0, 100, 10)]}
    assert not X.health_6ct(dead, "G1")["healthy"]                                           # collapse while unsolved fails
    solved = {"monitor": [_mon(s, 0.0, res=0.001) for s in range(0, 100, 10)]}
    assert X.health_6ct(solved, "G1")["healthy"]                                             # ...but not once solved
    ref = X.health_6ct(dead, "metasgd")
    assert ref["healthy"] and ref["R2_no_persistent_internal_gradient_collapse"] is None     # not applied to metasgd
    assert not X.health_6ct({"monitor": [_mon(10, 0.1)], "nonfinite_at_step": 5}, "G1")["healthy"]


def test_meta_lr_selection_is_validation_only_and_health_gated():
    c = {1e-3: {"val_residual": 0.30, "healthy": True}, 3e-3: {"val_residual": 0.20, "healthy": True}, 1e-2: {"val_residual": 0.10, "healthy": False}}
    assert X.select_meta_lr(c) == (3e-3, "healthy")
    c2 = {1e-3: {"val_residual": 0.2, "healthy": True}, 3e-3: {"val_residual": 0.2, "healthy": True}}
    assert X.select_meta_lr(c2)[0] == 1e-3                                                   # tie -> smaller lr
    c3 = {1e-3: {"val_residual": 0.4, "healthy": False}, 1e-2: {"val_residual": 0.3, "healthy": False}}
    assert X.select_meta_lr(c3) == (1e-2, "NO HEALTHY CANDIDATE")


def test_transfer_diagnostics_on_a_conventional_rule():
    env, m, sp = _setup(); ts = [env.task("test_in", i) for i in range(4)]
    ct = X.cross_task(env, m, sp, lambda: Adam(0.1), ts, 8, CPU, 0.5)
    M = np.array(ct["matrix"])
    assert M.shape == (4, 4) and ct["matched_mean"] < ct["mismatched_mean"]                  # a real optimiser is task-specific
    sh = X.shuffle_control(env, m, sp, lambda: Adam(0.1), ts, 8, CPU, 0.5)
    assert len(sh) == 4 and all("cos_edit_vs_shuffled_edit" in r for r in sh)
    dv = X.diversity(env, m, sp, lambda: Adam(0.1), ts, 8, CPU, 0.5)
    assert dv["alignment_own_true_mean"] > dv["alignment_unrelated_true_mean_abs"]


def test_ablations_and_component_logging_do_not_alter_the_generator():
    env, m, sp = _setup(); ts = [env.task("test_in", i) for i in range(3)]
    torch.manual_seed(0); g = UpdateGenerator(sp, 3e-2, "G1", rule_dim=env.cfg.d, stabilized=True)
    ab = X.ablations(env, m, sp, g, ts, 8, CPU, 0.5)
    assert all(np.allclose(ab["full"], ab[k]) for k in ab)                                   # zero output layer at init: no effect
    torch.nn.init.normal_(g.coord_out.weight, std=0.5)
    a, _ = L.adapt_linear(m, sp, g, ts[0]["support"], 4, CPU)
    g.log_components, g.log_component_tensors = True, True
    b, lg = L.adapt_linear(m, sp, g, ts[0]["support"], 4, CPU)
    assert all(torch.equal(x, y) for x, y in zip(a["A"] + a["B"], b["A"] + b["B"])) and "learned_vec" in lg["components"][-1][0]
    ab2 = X.ablations(env, m, sp, g, ts, 8, CPU, 0.5)
    assert not np.allclose(ab2["full"], ab2["step_sizes_only"])
    dv = X.diversity(env, m, sp, lambda: g, ts, 8, CPU, 0.5)
    assert 0 <= dv["constant_correction_index"] <= 1 + 1e-9 and 0 <= dv["learned_sign_pattern_hamming_mean"] <= 1
    assert dv["learned_norm_mean"] > 0 and dv["learned_norm_cv_across_tasks"] >= 0


def test_exact_second_order_meta_gradient_is_finite_and_correct_at_initialisation():
    """Regression: identically-zero features at initialisation made the double-backward NaN (d sqrt/dx at 0)."""
    env, m, sp = _setup(); t = env.task("train", 0)
    for stab in (False, True):
        torch.manual_seed(0); g = UpdateGenerator(sp, 1e-2, "G1", rule_dim=env.cfg.d, stabilized=stab)
        cmp = L.compare_meta_gradients(env, m, sp, g, [t], 2, CPU)
        assert np.isfinite(cmp["norm_so"]) and np.isfinite(cmp["norm_fo"]) and cmp["norm_so"] > 0
        J = lambda: (lambda st_lg: L.linear_objective(env, sp, st_lg[0], st_lg[1]["trace"][1], t, st_lg[1]["trace"])[0])(
            L.adapt_linear(m, sp, g, t["support"], 2, CPU, mode="second"))
        p, idx, h = g.log_alpha, 1, 1e-6
        with torch.no_grad():
            p[idx] += h
        jp = float(J())
        with torch.no_grad():
            p[idx] -= 2 * h
        jm = float(J())
        with torch.no_grad():
            p[idx] += h
        g.zero_grad(); J().backward()
        fd = (jp - jm) / (2 * h)
        assert abs(float(p.grad[idx]) - fd) <= 1e-5 * max(1.0, abs(fd))
