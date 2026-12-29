"""Task 6C Phase A: a mathematically identifiable linear-regression adaptation environment.

Model:   f(x) = (W0 + dW) x, one frozen d x d AdaptableLinear (no bias); dW is the task-local edit from
         srsi_meta.edits.EditSpace (rank r = B A with fixed seeded A0 and B = 0, or dense D for the dense baselines).
Task:    a hidden edit dW* of rank r and relative norm rho = |dW*|_F / |W0|_F (inside the trust region tau),
         teacher W* = W0 + dW*, noise-free targets y = W* x; support and evaluation inputs drawn independently.
Edits:   "unstructured": u_j, v_j ~ N(0, I_d);  "structured": u_j = U_f a_j, v_j = V_f b_j with a shared latent
         family f (orthonormal U_f, V_f in R^{d x m}) and fresh coefficients a_j, b_j ~ N(0, I_m) per task.
         dW* = c * sum_j u_j v_j^T, c fixing the relative norm.
The adaptation mechanism receives ONLY the support (X, Y); evaluation data and dW* are held (srsi_meta.adapt.Held)
and read only by the objective / diagnostics after the edit is final. The analytical least-squares oracle is a
diagnostic ceiling and environment check, never an input to any adapted method.
"""
from __future__ import annotations

import hashlib
import math
import time
from dataclasses import asdict, dataclass

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from srsi_meta.adapt import Held, adapt_core, edit_penalties
from srsi_model.model import AdaptableLinear


@dataclass(frozen=True)
class EnvConfig:
    d: int = 8
    rank: int = 1
    n_support: int = 16           # >= d: full input rank (checked per task)
    n_eval: int = 64
    rho: tuple = (0.2, 0.4)       # relative norm |dW*| / |W0| ~ U(rho)
    tau: float = 0.5              # trust region: |dW| <= tau |W0| (rho_max < tau)
    m: int = 3                    # latent family dimension (structured edits)
    noise: float = 0.0
    seed: int = 0

    def key(self):
        return asdict(self)


def _rng(*key):
    return np.random.default_rng(int.from_bytes(hashlib.sha256("|".join(map(str, ("srsi-6c",) + key)).encode()).digest()[:8], "little"))


def _orth(rng, d, m):
    q, _ = np.linalg.qr(rng.standard_normal((d, m)))
    return q[:, :m]


class LinearModel(nn.Module):
    def __init__(self, W0):
        super().__init__()
        d = W0.shape[0]
        self.lin = AdaptableLinear(d, d, bias=False)
        with torch.no_grad():
            self.lin.base.weight.copy_(W0)
        self.requires_grad_(False)

    def forward(self, X):
        return self.lin(X)


class LinearEnv:
    """Families: F_train (meta-training and in-family held-out tasks), F_val (validation-only unfamiliar family),
    F_test (held-out unfamiliar family). Task streams are namespaced by split, so no task is shared."""
    SPLITS = {"train": ("structured", "F_train"), "val_in": ("structured", "F_train"), "val_out": ("structured", "F_val"),
              "val_unstr": ("unstructured", None), "test_in": ("structured", "F_train"), "test_out": ("structured", "F_test"),
              "test_unstr": ("unstructured", None),
              # Phase D only (amendment 2): a FRESH, separately seeded final set, never used before architecture selection
              "testD_in": ("structured", "F_train"), "testD_out": ("structured", "F_test"), "testD_unstr": ("unstructured", None)}

    def __init__(self, cfg: EnvConfig, dtype=torch.float64, device="cpu"):
        self.cfg, self.dtype, self.dev = cfg, dtype, torch.device(device)
        r = _rng("W0", cfg.d, cfg.seed)
        self.W0 = torch.tensor(r.standard_normal((cfg.d, cfg.d)) / math.sqrt(cfg.d), dtype=dtype, device=self.dev)
        self.families = {f: (_orth(_rng("fam", f, "U", cfg.d, cfg.seed), cfg.d, cfg.m), _orth(_rng("fam", f, "V", cfg.d, cfg.seed), cfg.d, cfg.m))
                         for f in ("F_train", "F_val", "F_test")}

    def model(self):
        return LinearModel(self.W0).to(self.dev, self.dtype)

    def hidden_edit(self, rng, kind, fam):
        d, r, m = self.cfg.d, self.cfg.rank, self.cfg.m
        if kind == "unstructured":
            U, V = rng.standard_normal((d, r)), rng.standard_normal((d, r))
        else:
            Uf, Vf = self.families[fam]
            U, V = Uf @ rng.standard_normal((m, r)), Vf @ rng.standard_normal((m, r))
        M = U @ V.T
        rho = rng.uniform(*self.cfg.rho)
        return M * (rho * float(self.W0.norm()) / np.linalg.norm(M)), rho

    def task(self, split, i):
        kind, fam = self.SPLITS[split]
        rng = _rng("task", split, i, self.cfg.d, self.cfg.rank, self.cfg.seed)
        dW, rho = self.hidden_edit(rng, kind, fam)
        Ws = self.W0.cpu().numpy() + dW
        XS = rng.standard_normal((self.cfg.n_support, self.cfg.d)); XQ = rng.standard_normal((self.cfg.n_eval, self.cfg.d))
        YS = XS @ Ws.T + self.cfg.noise * rng.standard_normal(XS.shape); YQ = XQ @ Ws.T + self.cfg.noise * rng.standard_normal(XQ.shape)
        sv = np.linalg.svd(XS, compute_uv=False)
        T = lambda a: torch.tensor(a, dtype=self.dtype, device=self.dev)
        return {"split": split, "i": i, "kind": kind, "family": fam, "rho": float(rho),
                "support": {"X": T(XS), "Y": T(YS)},
                "eval": Held({"X": T(XQ), "Y": T(YQ)}), "hidden": Held({"dW": T(dW)}),
                "support_singular_values": sv.tolist(), "support_condition": float(sv[0] / sv[-1]),
                "support_rank": int(np.linalg.matrix_rank(XS))}


# ---------------------------------------------------------------- adaptation on the linear model
def regression_stats(out, prev, keep_graph):
    """8 context statistics (replacing the grid statistics): MSE, log MSE, mean |r|, max |r|, mean |y|^2,
    mean |x|^2, R^2 of the current fit, MSE change since the previous step."""
    sg = (lambda x: x) if keep_graph else (lambda x: x.detach())
    r, Y, X = sg(out["r"]), out["Y"], out["X"]
    mse = r.pow(2).mean()
    var = (Y - Y.mean(0)).pow(2).mean().clamp_min(1e-12)
    z = torch.zeros((), dtype=r.dtype, device=r.device)
    v = [mse, torch.log(mse + 1e-12), r.abs().mean(), r.abs().max(), Y.pow(2).sum(-1).mean(), X.pow(2).sum(-1).mean(),
         1 - mse / var, z if prev is None else mse - prev]
    return torch.stack(v), mse


def adapt_linear(model, space, rule, support, K, dev, mode="first", tau=0.5):
    if isinstance(support, Held) or not (isinstance(support, dict) and set(support) == {"X", "Y"}):
        raise TypeError("adapt_linear() receives the support set only, as {'X', 'Y'}")
    X, Y = support["X"], support["Y"]

    def forward():
        pred = model(X)
        r = pred - Y
        return {"loss": r.pow(2).mean(), "r": r, "X": X, "Y": Y, "rep": r}      # rep: support residuals (task representation)

    return adapt_core(space, rule, K, dev, forward, regression_stats, mode=mode, tau=tau, n_support=X.shape[0])


def frozen_mse(env, XY):
    return float((XY["X"] @ env.W0.T - XY["Y"]).pow(2).mean())


def mse_with(env, dW, XY):
    return (XY["X"] @ (env.W0 + dW).T - XY["Y"]).pow(2).mean()


# ---------------------------------------------------------------- analytical oracle and closed-form baselines
def ls_oracle(env, support, rank=None):
    """argmin_dW |(W0 + dW) X^T - Y^T|  (least squares), optionally truncated to rank r by SVD."""
    X, Y = support["X"], support["Y"]
    Wt = torch.linalg.lstsq(X, Y).solution                                  # [d, d] = W*^T
    dW = Wt.T - env.W0
    if rank is not None:
        U, S, Vh = torch.linalg.svd(dW)
        dW = (U[:, :rank] * S[:rank]) @ Vh[:rank]
    return dW


def projected_gradient_step(env, support, rank):
    """One support gradient at dW = 0, truncated to rank r, with the exact line-search step on the support
    (closed form; uses support data only)."""
    X, Y = support["X"], support["Y"]
    R = X @ env.W0.T - Y                                                    # residuals [n, d]
    G = 2.0 / R.numel() * R.T @ X                                          # dMSE/d(dW)
    U, S, Vh = torch.linalg.svd(-G)
    P = (U[:, :rank] * S[:rank]) @ Vh[:rank]
    PX = X @ P.T
    eta = float(-(R * PX).sum() / PX.pow(2).sum().clamp_min(1e-30))
    return eta * P


# ---------------------------------------------------------------- metrics
def cos(a, b):
    return float(F.cosine_similarity(a.reshape(1, -1), b.reshape(1, -1), eps=1e-30)[0])


def edit_metrics(env, task, dW, dW_conv=None):
    """Diagnostics of a final dense edit (reads held data: call only after adaptation)."""
    Q = task["eval"].get(); dWs = task["hidden"].get()["dW"]; S = task["support"]
    fq = frozen_mse(env, Q)
    out = {"support_mse": float(mse_with(env, dW, S)), "eval_mse": float(mse_with(env, dW, Q)), "frozen_eval_mse": fq,
           "normalised_residual": float(mse_with(env, dW, Q)) / fq,
           "recovery_error": float((dW - dWs).norm() / dWs.norm()), "cos_true": cos(dW, dWs),
           "edit_rel_norm": float(dW.norm() / env.W0.norm())}
    if dW_conv is not None:
        out["cos_conventional"] = cos(dW, dW_conv)
    return out


def dense_of(space, st):
    return space.dense(st)[0].detach()


def evaluate_linear(env, model, space, rule_fn, tasks, Ks, dev, tau, conv_fn=None):
    """Per task and K: metrics of the K-update edit of rule_fn() (rule_fn None = frozen). conv_fn() gives the
    conventional rule whose same-K edit is the reference for cos_conventional."""
    rows = []
    for t in tasks:
        for K in Ks:
            t0 = time.time()
            if rule_fn is None or K == 0:
                dW = torch.zeros_like(env.W0); lg = {"fwd": 0, "bwd": 0, "saturated": []}
            else:
                with torch.enable_grad():
                    st, lg = adapt_linear(model, space, rule_fn(), t["support"], K, dev, tau=tau)
                dW = dense_of(space, st)
            wall = time.time() - t0
            dWc = None
            if conv_fn is not None and K > 0:
                with torch.enable_grad():
                    stc, _ = adapt_linear(model, space, conv_fn(), t["support"], K, dev, tau=tau)
                dWc = dense_of(space, stc)
            m = edit_metrics(env, t, dW, dWc)
            m.update({"task": t["i"], "split": t["split"], "K": K, "fwd": lg["fwd"], "bwd": lg["bwd"], "wall_s": wall,
                      "saturation_rate": float(np.mean([any(s) for s in lg["saturated"]])) if lg["saturated"] else 0.0})
            if "components" in lg:
                c = lg["components"]
                m["conventional_norm"] = float(np.mean([sum(x["conventional"] for x in step) for step in c]))
                m["learned_norm"] = float(np.mean([sum(x["learned"] for x in step) for step in c]))
            rows.append(m)
    return rows


# ---------------------------------------------------------------- meta-objective and meta-training
def linear_objective(env, space, st_K, st_1, task, trace, w_any=0.25, lam_mag=0.1, lam_smooth=0.01):
    """eval MSE(K) / frozen eval MSE + w_any * eval MSE(1) / frozen + update-magnitude + update-smoothness.
    No retention term and no inference-compute term in this environment."""
    Q = task["eval"].get(); fq = frozen_mse(env, Q)
    lq = mse_with(env, space.dense(st_K)[0], Q) / fq
    l1 = mse_with(env, space.dense(st_1)[0], Q) / fq if (w_any and st_1 is not None) else torch.zeros_like(lq)
    mag, smooth = edit_penalties(space, st_K, trace)
    total = lq + w_any * l1 + lam_mag * mag + lam_smooth * smooth
    return total, {k: float(v.detach()) for k, v in (("eval_norm_mse", lq), ("eval_norm_mse_k1", l1), ("mag", mag), ("smooth", smooth))}


def param_groups(gen):
    g = {}
    for n, p in gen.named_parameters():
        g.setdefault(n.split(".")[0], []).append(p)
    return g


def probe_generator(model, space, gen, task, K, dev, tau=0.5):
    """Saturation monitor: one adaptation on a fixed probe task with the generator's monitor on (support only).
    Returns the per-inner-step summaries (activations, FiLM, outputs, derivatives, multipliers, components)."""
    gen.monitor_on, gen.last_monitor = True, None
    try:
        with torch.enable_grad():
            st, lg = adapt_linear(model, space, gen, task["support"], K, dev, tau=tau)
    finally:
        gen.monitor_on = False
    mon = gen.last_monitor or []
    gen.last_monitor = None
    return {"inner_steps": mon, "saturated_steps": [any(x) for x in lg["saturated"]]}


def health_summary(probe, gnorms, gen):
    """Condensed saturation / health record of one monitor check (definitions in TASK6CR_PREREG.md)."""
    steps = [m for m in probe["inner_steps"] if "o1_saturated_share" in m]
    net = {k: v for k, v in gnorms.items() if k not in ("log_alpha", "log_sigma")}
    finite = all(bool(torch.isfinite(p).all()) for p in gen.parameters())
    out = {"params_finite": finite, "network_grad_norm": float(sum(v for v in net.values())),
           "trust_region_saturation_rate": float(np.mean(probe["saturated_steps"])) if probe["saturated_steps"] else 0.0,
           "multipliers": gen.multipliers(), "weight_norms": {n.split(".")[0] + ("." + n.split(".")[1] if "." in n else ""): float(p.detach().norm()) for n, p in gen.named_parameters()}}
    if steps:
        for key in ("o1_saturated_share", "o2_saturated_share", "o1_abs_max", "o2_abs_max", "o1_abs_median", "o2_abs_median",
                    "film_gain_min", "film_gain_max", "film_bias_absmax", "coord_h2_rms", "coord_h2_absmax", "ctx_out_rms", "ctx_out_absmax",
                    "ctx_raw_task_stats_absmax", "ctx_raw_residual_summary_absmax", "ctx_raw_prev_absmax", "features_absmax",
                    "film_raw_gain_absmax", "film_raw_bias_absmax", "film_gain_bound_saturated_share", "film_bias_bound_saturated_share"):
            vals = [m[key] for m in steps if key in m]
            if vals:
                out[key + "_max_over_inner_steps"] = float(np.max(vals))
        comps = [c for m in steps for c in m.get("components", [])]
        learned = [c["learned"] for c in comps]; conv = [c["conventional"] for c in comps]
        out["learned_component_norm_mean"] = float(np.mean(learned)) if learned else 0.0
        out["conventional_component_norm_mean"] = float(np.mean(conv)) if conv else 0.0
        out["learned_component_norm_cv"] = float(np.std(learned) / (np.mean(learned) + 1e-30)) if learned else 0.0
        out["learned_conventional_cos_mean"] = float(np.mean([c["cos"] for c in comps])) if comps else 0.0
        out["all_finite"] = finite and all(np.isfinite(v) for m in steps for k, v in m.items() if isinstance(v, float))
    return out


def meta_train_linear(env, model, space, gen, task_fn, n_steps, K, dev, lr=1e-3, meta_batch=8, mode="first", tau=0.5,
                      log_every=25, ckpt=None, ckpt_every=None, resume=None, time_cap=None, warm=0.05, floor=0.05, stop_at=None,
                      monitor_task=None, monitor_every=None, eval_task=None):
    opt = torch.optim.AdamW(gen.parameters(), lr=lr, weight_decay=0.0, betas=(0.9, 0.95))
    log = {"curve": [], "meta_steps": 0, "adapt_fwd": 0, "adapt_bwd": 0, "wall_s": 0.0, "mode": mode, "K": K}
    start = 0
    if resume:
        s = torch.load(resume, map_location="cpu", weights_only=False)
        gen.load_state_dict(s["gen"]); opt.load_state_dict(s["opt"]); start = s["step"]; log = s["log"]
    t0 = time.time() - log["wall_s"]
    for step in range(start + 1, n_steps + 1):
        w = max(1, int(warm * n_steps)); f = step / w if step <= w else floor + (1 - floor) * 0.5 * (1 + math.cos(math.pi * (step - w) / max(1, n_steps - w)))
        for g in opt.param_groups:
            g["lr"] = lr * f
        opt.zero_grad(set_to_none=True); acc = {}
        for j in range(meta_batch):
            task = task_fn(step, j)
            st, lg = adapt_linear(model, space, gen, task["support"], K, dev, mode=mode, tau=tau)
            obj, parts = linear_objective(env, space, st, lg["trace"][1], task, lg["trace"])
            (obj / meta_batch).backward()
            log["adapt_fwd"] += lg["fwd"]; log["adapt_bwd"] += lg["bwd"]
            for k, v in parts.items():
                acc[k] = acc.get(k, 0.0) + v / meta_batch
        gnorms = {k: float(torch.sqrt(sum(p.grad.pow(2).sum() for p in ps if p.grad is not None))) if any(p.grad is not None for p in ps) else 0.0
                  for k, ps in param_groups(gen).items()}
        if not np.isfinite(sum(acc.values())) or not all(np.isfinite(v) for v in gnorms.values()):
            log["nonfinite_at_step"] = step                                   # numerical failure: stop and record
            break
        gn = float(torch.nn.utils.clip_grad_norm_(gen.parameters(), 1.0))
        opt.step(); log["meta_steps"] = step; log["wall_s"] = time.time() - t0
        if step % log_every == 0 or step == 1:
            log["curve"].append({"step": step, "t": round(log["wall_s"], 2), "grad_norm": gn, "group_grad_norms": gnorms, **acc})
        if monitor_task is not None and monitor_every and (step % monitor_every == 0 or step == 1 or step == n_steps):
            t1 = time.time()
            pr = probe_generator(model, space, gen, monitor_task, K, dev, tau)
            row = {"step": step, "group_grad_norms": gnorms, **health_summary(pr, gnorms, gen)}
            if eval_task is not None:
                with torch.enable_grad():
                    stq, _ = adapt_linear(model, space, gen, eval_task["support"], K, dev, tau=tau)
                row["eval_task_normalised_residual"] = edit_metrics(env, eval_task, dense_of(space, stq))["normalised_residual"]
            log.setdefault("monitor", []).append(row)
            log.setdefault("monitor_raw", []).append({"step": step, "probe": pr["inner_steps"]})
            log["monitor_s"] = log.get("monitor_s", 0.0) + time.time() - t1
        stop = (time_cap is not None and log["wall_s"] > time_cap) or (stop_at is not None and step >= stop_at)
        if ckpt and ((ckpt_every and step % ckpt_every == 0) or step == n_steps or stop):
            torch.save({"gen": gen.state_dict(), "opt": opt.state_dict(), "step": step, "log": log}, ckpt)
        if stop:
            break
    return log


def meta_gradient(env, model, space, gen, tasks, K, dev, mode, tau=0.5):
    gen.zero_grad(set_to_none=True)
    for t in tasks:
        st, lg = adapt_linear(model, space, gen, t["support"], K, dev, mode=mode, tau=tau)
        obj, _ = linear_objective(env, space, st, lg["trace"][1], t, lg["trace"])
        (obj / len(tasks)).backward()
    return {n: (p.grad.detach().clone() if p.grad is not None else torch.zeros_like(p)) for n, p in gen.named_parameters()}


def compare_meta_gradients(env, model, space, gen, tasks, K, dev, tau=0.5):
    """First-order vs exact second-order meta-gradient at the same generator parameters."""
    fo = meta_gradient(env, model, space, gen, tasks, K, dev, "first", tau)
    so = meta_gradient(env, model, space, gen, tasks, K, dev, "second", tau)
    vf = torch.cat([fo[n].reshape(-1) for n in fo]); vs = torch.cat([so[n].reshape(-1) for n in so])
    groups = {}
    for n in fo:
        g = n.split(".")[0]
        groups.setdefault(g, ([], []))
        groups[g][0].append(fo[n].reshape(-1)); groups[g][1].append(so[n].reshape(-1))
    per = {}
    for g, (a, b) in groups.items():
        a, b = torch.cat(a), torch.cat(b)
        per[g] = {"cos": cos(a, b) if float(b.norm()) > 0 else None,
                  "rel_err": float((a - b).norm() / b.norm()) if float(b.norm()) > 0 else None, "norm_so": float(b.norm())}
    return {"cos": cos(vf, vs), "rel_err": float((vf - vs).norm() / vs.norm().clamp_min(1e-30)), "norm_fo": float(vf.norm()),
            "norm_so": float(vs.norm()), "per_group": per}


def shuffled_support(task, seed=0):
    """Support targets permuted across examples (breaks the input-output pairing; same marginal statistics)."""
    p = torch.as_tensor(_rng("shuffle", seed, task["i"]).permutation(task["support"]["Y"].shape[0]))
    return {"X": task["support"]["X"], "Y": task["support"]["Y"][p]}


def penalty_bias(rho, lam_mag=0.1):
    """Minimiser of (1 - s)^2 + lam_mag (s rho)^2 over the scale s of the true edit (eval MSE is exactly
    (1 - s)^2 x frozen for dW = s dW*): s* = 1 / (1 + lam_mag rho^2), residual (1 - s*)^2."""
    s = 1.0 / (1.0 + lam_mag * rho ** 2)
    return {"s_star": s, "recovery_error": 1 - s, "normalised_residual": (1 - s) ** 2}
