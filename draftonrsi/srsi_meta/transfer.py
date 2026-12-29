"""Task 6C-T: transferable-learning diagnostics for the linear environment.

health_6ct          revised PROSPECTIVE health criteria (TASK6CT_PREREG.md section 3): finiteness mandatory; internal
                    meta-gradient collapse while unsolved is a failure ONLY for variants that use the internal network;
                    persistent widespread output saturation is a WARNING, not a failure.
select_meta_lr      validation-only meta-learning-rate selection among healthy candidates.
shuffle_control     support targets permuted across examples (inputs fixed): edit change and held-out error.
cross_task          edits generated from task i's support applied to task j's evaluation data (transfer matrix).
diversity           pairwise alignment of true and generated edits, own vs unrelated true edits, learned-component
                    direction / sign-pattern diversity, a constant-correction (alignment) index and the variability of
                    correction magnitudes across tasks.
ablations           forward-only network ablations on held-out tasks (o2 = 0, o1 = 0, both).
All functions read held data only after the edit is final (same discipline as srsi_meta.linear.edit_metrics).
"""
from __future__ import annotations

import itertools

import numpy as np
import torch

from srsi_meta import linear as L

NETWORK_VARIANTS = ("G1", "conv_blind", "G0")


def health_6ct(log, variant, solved_at=0.01):
    M = log.get("monitor", [])
    late = [m for m in M if m["step"] >= 10]

    def persistent(flags, n=3):
        r = 0
        for f in flags:
            r = r + 1 if f else 0
            if r >= n:
                return True
        return False
    finite = "nonfinite_at_step" not in log and all(m.get("all_finite", True) and m["params_finite"] for m in M)
    uses_net = variant in NETWORK_VARIANTS
    collapse = [m["network_grad_norm"] < 1e-6 and m.get("eval_task_normalised_residual", 1.0) >= solved_at for m in late]
    sat = [max(m.get("o1_saturated_share_max_over_inner_steps", 0), m.get("o2_saturated_share_max_over_inner_steps", 0)) for m in late]
    out = {"R1_finite": bool(finite),
           "R2_no_persistent_internal_gradient_collapse": (not persistent(collapse)) if uses_net else None,
           "W_persistent_widespread_output_saturation": persistent([x > 0.5 for x in sat]) if uses_net else None,
           "W_final_output_saturated_share": sat[-1] if sat else None,
           "W_final_film_gain_bound_saturated_share": late[-1].get("film_gain_bound_saturated_share_max_over_inner_steps") if late else None,
           "W_final_alpha_x_sigma_max": late[-1]["multipliers"]["alpha_x_sigma_max"] if late else None,
           "W_multiplier_bound_saturated": (late[-1]["multipliers"].get("alpha_bound_saturated_share", 0) > 0 or
                                            late[-1]["multipliers"].get("sigma_bound_saturated_share", 0) > 0) if late else None}
    out["healthy"] = bool(finite and (out["R2_no_persistent_internal_gradient_collapse"] in (True, None)))
    return out


def select_meta_lr(candidates):
    """candidates: {lr: {"val_residual": float, "healthy": bool}} -> (selected lr, reason). Lowest validation residual among
    healthy candidates; ties -> smaller lr; if none is healthy, the lowest-residual finite candidate, flagged."""
    healthy = {lr: c for lr, c in candidates.items() if c["healthy"] and np.isfinite(c["val_residual"])}
    pool, reason = (healthy, "healthy") if healthy else ({lr: c for lr, c in candidates.items() if np.isfinite(c["val_residual"])}, "NO HEALTHY CANDIDATE")
    lr = min(pool, key=lambda x: (pool[x]["val_residual"], x))
    return lr, reason


def edit_of(model, space, rule, support, K, dev, tau):
    with torch.enable_grad():
        st, lg = L.adapt_linear(model, space, rule, support, K, dev, tau=tau)
    return L.dense_of(space, st), lg


def shuffle_control(env, model, space, rule_fn, tasks, K, dev, tau, seed=0):
    rows = []
    for t in tasks:
        dW, _ = edit_of(model, space, rule_fn(), t["support"], K, dev, tau)
        dWs, _ = edit_of(model, space, rule_fn(), L.shuffled_support(t, seed), K, dev, tau)
        a, b = L.edit_metrics(env, t, dW), L.edit_metrics(env, t, dWs)
        rows.append({"task": t["i"], "residual": a["normalised_residual"], "residual_shuffled": b["normalised_residual"],
                     "cos_edit_vs_shuffled_edit": L.cos(dW, dWs), "cos_true": a["cos_true"], "cos_true_shuffled": b["cos_true"]})
    return rows


def cross_task(env, model, space, rule_fn, tasks, K, dev, tau):
    """M[i][j] = normalised residual of task j's evaluation data under the edit generated from task i's support."""
    edits = [edit_of(model, space, rule_fn(), t["support"], K, dev, tau)[0] for t in tasks]
    M = np.array([[L.edit_metrics(env, tj, ei)["normalised_residual"] for tj in tasks] for ei in edits])
    n = len(tasks); diag = np.diag(M); off = M[~np.eye(n, dtype=bool)].reshape(n, n - 1)
    pairs = [(i, (i + 1) % n) for i in range(n)]
    return {"matrix": M.tolist(), "matched_mean": float(diag.mean()), "mismatched_mean": float(off.mean()),
            "pairs_matched_better_share": float(np.mean([M[i, i] < M[i, j] for i, j in pairs])),
            "pairs_mismatched_minus_matched": [float(M[i, j] - M[i, i]) for i, j in pairs],
            "row_best_is_own_task_share": float(np.mean(np.argmin(M, axis=0) == np.arange(n)))}


def diversity(env, model, space, gen_fn, tasks, K, dev, tau):
    """Directional diversity of generated edits and of the learned residual component (if the rule logs it)."""
    true = [t["hidden"].get()["dW"] for t in tasks]
    gen, learned = [], []
    for t in tasks:
        g = gen_fn()
        flag = hasattr(g, "log_components")
        if flag:
            g.log_components, g.log_component_tensors = True, True
        dW, lg = edit_of(model, space, g, t["support"], K, dev, tau)
        gen.append(dW)
        if flag and "components" in lg:
            learned.append(torch.cat([c["learned_vec"] for c in lg["components"][-1]]))   # last inner step, both factors
        if flag:
            g.log_components, g.log_component_tensors = False, False
    n = len(tasks)
    pc = lambda xs: [abs(L.cos(xs[i], xs[j])) for i, j in itertools.combinations(range(n), 2)]
    own = [L.cos(gen[i], true[i]) for i in range(n)]
    other = [L.cos(gen[i], true[j]) for i in range(n) for j in range(n) if i != j]
    out = {"true_pairwise_abs_cos_mean": float(np.mean(pc(true))), "generated_pairwise_abs_cos_mean": float(np.mean(pc(gen))),
           "alignment_own_true_mean": float(np.mean(own)), "alignment_unrelated_true_mean_abs": float(np.mean(np.abs(other))),
           "alignment_own_minus_unrelated": float(np.mean(own) - np.mean(np.abs(other)))}
    if learned and all(float(v.norm()) > 0 for v in learned):
        V = torch.stack(learned)
        out["learned_pairwise_abs_cos_mean"] = float(np.mean(pc(list(V))))
        # amendment 1: index = |mean vector| / mean |vector|. 1 means the per-task corrections are positively ALIGNED (same
        # direction); it does not mean equal magnitudes, which are reported separately as a coefficient of variation.
        out["constant_correction_index"] = float(V.mean(0).norm() / V.norm(dim=1).mean())
        nrm = V.norm(dim=1)
        out["learned_norm_mean"] = float(nrm.mean()); out["learned_norm_cv_across_tasks"] = float(nrm.std(unbiased=False) / nrm.mean())
        S = torch.sign(V)
        out["learned_sign_pattern_hamming_mean"] = float(np.mean([(S[i] != S[j]).double().mean().item() for i, j in itertools.combinations(range(n), 2)]))
    return out


def ablations(env, model, space, gen, tasks, K, dev, tau):
    out = {}
    for name, cols in (("full", ()), ("no_learned_residual_o2", (1,)), ("no_step_modulation_o1", (0,)), ("step_sizes_only", (0, 1))):
        h = gen.coord_out.register_forward_hook(lambda m, i, o, cols=cols: o.index_fill(1, torch.tensor(list(cols), dtype=torch.long), 0.0) if cols else o)
        try:
            out[name] = [L.edit_metrics(env, t, edit_of(model, space, gen, t["support"], K, dev, tau)[0])["normalised_residual"] for t in tasks]
        finally:
            h.remove()
    return out
