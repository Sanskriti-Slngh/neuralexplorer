"""Task 7-PoC-D: supervised diagnostic. Can the generator machinery reproduce C1's known efficient DENSE edit in K = 4
updates from (A0, 0), and which restriction prevents it? (TASK7POCD_AUDIT_PLAN.md sections 3 and 5.)

NOT autonomous learning and NOT recursive self-improvement: the target edit is given.

Arms (2 x 2; each 150 supervised steps, meta-batch 2, AdamW 1e-2, 5% warm-up + cosine; fresh initialisation):
    D-N1  G1 network, sigma0 = 1 (as implemented)        D-N4  G1 network, sigma0 = 4 (existing argument)
    D-T1  free per-coordinate table for o2 (o1 = 0)       D-T4  free table, sigma0 = 4
Training supports: the Task 7-PoC training stream (runs7poc/cache). Evaluation: val_in (8 episodes per family) and
val_ret. No sealed data. Stages: arms (GPU), probes (CPU), smoke (CPU).
"""
import json
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from scripts import task7b as T  # noqa: E402
from scripts import task7poc as PC  # noqa: E402
from srsi_env.flood_store import _load  # noqa: E402
from srsi_meta import flood_adapt as FA  # noqa: E402
from srsi_meta.generator import UpdateGenerator  # noqa: E402
from srsi_meta.meta_train import meta_train  # noqa: E402
from srsi_meta.stats import hier_bootstrap  # noqa: E402
from srsi_meta.transfer import health_6ct  # noqa: E402
from srsi_model.budget import CPUBudget, GPUBudget  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "runs7pocd"
GPU_CAP, CPU_CAP = 600, 300
K, TAU = 4, 0.1
ARMS = {"D-N1": ("network", 1.0), "D-N4": ("network", 4.0), "D-T1": ("table", 1.0), "D-T4": ("table", 4.0)}
D = {"steps": 150, "meta_batch": 2, "lr": 1e-2, "warm": 0.05, "floor": 0.05, "val_per_family": 8, "monitor_every": 25, "log_every": 5}
THR = {"reach_err": 0.45, "reach_W": 3.0, "reach_T": 6, "partial_err": 0.75, "partial_T": 7}
SMOKE = False


def dev():
    return torch.device("cpu") if SMOKE or not torch.backends.mps.is_available() else torch.device("mps")


class TableResidual(UpdateGenerator):
    """Free per-coordinate residual: o1 = 0 and o2 = table[k - 1] (one learned value per coordinate and inner step);
    every other term (conventional Adam step, learned alpha / sigma multipliers, sigma0, softsign bound, trust
    region) is the generator's own. The network still runs but its output is replaced, so it receives no gradient.
    At initialisation (table = 0) the rule is exactly LoRA-Adam (tested)."""

    def __init__(self, space, lr0, K, **kw):
        super().__init__(space, lr0, "G1", **kw)
        self.table = nn.Parameter(torch.zeros(K, space.n_coords(), device=space.dev, dtype=space.dtype))
        self._k = 1
        self.coord_out.register_forward_hook(lambda m, i, o: torch.stack([torch.zeros_like(o[:, 0]), self.table[self._k - 1].to(o.dtype)], 1))

    def step(self, ts, grads, state, feats=None, k=1, **kw):
        self._k = k
        return super().step(ts, grads, state, feats=feats, k=k, **kw)


def make_rule(space, kind, sigma0, lr0):
    torch.manual_seed(0)
    if kind == "network":
        return UpdateGenerator(space, lr0, "G1", sigma0=sigma0, rule_dim=FA.REP_DIM, stabilized=True)
    return TableResidual(space, lr0, K, sigma0=sigma0, rule_dim=FA.REP_DIM, stabilized=True)


def target(space, d):
    c1 = torch.load(ROOT / "runs7poc" / "ckpt" / "C1.pt", weights_only=False)["edit"]
    return [(c1["B"][l] @ c1["A"][l]).to(d, space.dtype) for l in range(space.n)]


def dense_loss(space, st, Dt):
    """Sum over matrices of ||dW_l - dW*_l||^2_F / ||dW*_l||^2_F: invariant to the factorisation (B G, G^-1 A)."""
    return sum((dw - t).pow(2).sum() / t.pow(2).sum() for dw, t in zip(space.dense(st), Dt))


def edit_stats(space, st, Dt):
    dw = [x.detach() for x in space.dense(st)]
    a = torch.cat([x.reshape(-1) for x in dw]); b = torch.cat([x.reshape(-1) for x in Dt])
    return {"rel_err": float((a - b).norm() / b.norm()), "cos": float(torch.nn.functional.cosine_similarity(a, b, 0)),
            "rel_err_per_matrix": [float((x - t).norm() / t.norm()) for x, t in zip(dw, Dt)],
            "cos_per_matrix": [float(torch.nn.functional.cosine_similarity(x.reshape(-1), t.reshape(-1), 0)) for x, t in zip(dw, Dt)],
            "rel_norm_per_matrix": [float(r) for r in space.rel_norms(st)]}


def sup_run_fn(m, space, d, Dt):
    def fn(gen, ep):
        st, lg = FA.adapt_flood(m, space, gen, ep["support"], K, d, tau=TAU)
        loss = dense_loss(space, st, Dt)
        s = edit_stats(space, st, Dt)
        return loss, {"dense_rel_err": s["rel_err"], "dense_cos": s["cos"]}, lg
    return fn


def verdict(err, W, Td):
    if err <= THR["reach_err"] and W <= THR["reach_W"] and Td is not None and Td <= THR["reach_T"]:
        return "reaches"
    if err <= THR["partial_err"] or (Td is not None and Td <= THR["partial_T"]):
        return "partial"
    return "did not reproduce within the diagnostic budget"


def dose_predicted_W(err):
    """Linear interpolation of W on the scaled-C1 dose-response curve (validation; runs7pocd/dose_response_validation.json)."""
    v = json.loads((ROOT / "runs7pocd" / "dose_response_validation.json").read_text())["variants"]
    pts = sorted([(0.0, v["C1"]["W"]), (0.25, v["C1_x0.75"]["W"]), (0.5, v["C1_x0.5"]["W"]), (0.75, v["C1_x0.25"]["W"]), (1.0, v["S0"]["W"])])
    return float(np.interp(min(err, 1.0), [p[0] for p in pts], [p[1] for p in pts]))


def run_arm(name):
    kind, sigma0 = ARMS[name]; d = dev()
    m = T.load_model(T.S0_CKPT, d); sp = PC.edit_space(m); Dt = target(sp, d)
    lr0 = json.loads((ROOT / "runs7poc" / "tune.json").read_text())["lr0_for_generator"]
    gen = make_rule(sp, kind, sigma0, lr0)
    stream = PC.stream(PC.excl())
    Dv = PC.data(); veps, vf = T.val(Dv, "val_in", per_family=D["val_per_family"]); ret = Dv.episodes("val_ret")[0][1]
    ck = OUT / "ckpt" / f"{name}.pt"; ck.parent.mkdir(parents=True, exist_ok=True)
    mon = T.gen_monitor(m, sp, d, veps[0])
    log = meta_train(gen, lambda s, j: stream(s, j), sup_run_fn(m, sp, d, Dt), D["steps"], D["lr"], D["meta_batch"], total_steps=D["steps"],
                     warm=D["warm"], floor=D["floor"], log_every=D["log_every"], ckpt=ck, ckpt_every=50, resume=ck if ck.exists() else None,
                     monitor_fn=mon, monitor_every=D["monitor_every"])
    health = health_6ct(log, "G1" if kind == "network" else "metasgd")         # table arm: no trained network -> R2 not applicable
    a0 = PC.alpha0(); rows, rrows, st_stats = [], [], []
    for sup, q in veps:
        with torch.enable_grad():
            st, _ = FA.adapt_flood(m, sp, gen, sup, K, d, tau=TAU)
        st = {k: [x.detach() for x in v] for k, v in st.items()}
        st_stats.append(edit_stats(sp, st, Dt))
        rows.append(FA.predict_matrix(m, [g for g, _ in q], [y for _, y in q], d, space=sp, st=st))
        rrows.append(FA.predict_matrix(m, [g for g, _ in ret], [y for _, y in ret], d, loops=FA.T_MAX, space=sp, st=st))
    s = T.summarise(rows, vf, a0)
    err = float(np.mean([x["rel_err"] for x in st_stats])); cos = float(np.mean([x["cos"] for x in st_stats]))
    W, Td = s["pooled"]["W"], s["common_target"]["depth"]
    res = {"arm": name, "residual_source": kind, "sigma0": sigma0, "lr0": lr0, "steps": log["meta_steps"], "nonfinite": "nonfinite_at_step" in log,
           "health": health, "val": {"dense_rel_err_mean": err, "dense_rel_err_ci": hier_bootstrap([[x["rel_err"] for x in st_stats]]),
                                     "dense_cos_mean": cos, "rel_err_per_matrix_mean": np.mean([x["rel_err_per_matrix"] for x in st_stats], 0).tolist(),
                                     "cos_per_matrix_mean": np.mean([x["cos_per_matrix"] for x in st_stats], 0).tolist(),
                                     "rel_norm_per_matrix_mean": np.mean([x["rel_norm_per_matrix"] for x in st_stats], 0).tolist(),
                                     "W": W, "W_per_episode": s["W_per_episode"], "acc_by_loop": s["pooled"]["acc_by_loop"], "T_dep": Td,
                                     "W_by_family": {f: float(np.mean(v["W_per_episode"])) for f, v in s["by_family"].items()},
                                     "retention_acc8": float(np.mean([r[0][:, 7].mean() for r in rrows])),
                                     "retention_acc8_three_sided": float(np.mean([r[0][[min(g.shape) == 3 for g, _ in ret], 7].mean() for r in rrows])),
                                     "dose_response_predicted_W": dose_predicted_W(err)},
           "verdict": verdict(err, W, Td), "log": log}
    (OUT / f"arm_{name}.json").write_text(json.dumps(res, indent=1))
    print(name, res["verdict"], "err %.3f cos %.3f W %.2f T_dep %s ret %.3f" % (err, cos, W, Td, res["val"]["retention_acc8"]), flush=True)


def interpret():
    R = {n: json.loads((OUT / f"arm_{n}.json").read_text()) for n in ARMS}
    v = {n: R[n]["verdict"] == "reaches" for n in ARMS}
    pattern = []
    if not v["D-T1"] and v["D-T4"]:
        pattern.append("suggests the update scale is binding (lr0-coupled residual cap) for the free table")
    if v["D-T1"] and v["D-T4"] and not v["D-N1"] and not v["D-N4"]:
        pattern.append("suggests a representational / optimisation limitation of the coordinate-wise network (scale not limiting for the table)")
    if v["D-T4"] and not v["D-N1"] and v["D-N4"]:
        pattern.append("suggests the network can produce the edit once the scale is relaxed (scale binding for the network)")
    if v["D-N1"]:
        pattern.append("suggests the 7-PoC failure is mainly a bilevel / first-order optimisation limitation")
    if not any(v.values()):
        pattern.append("no arm reproduced C1 within the diagnostic budget (not a proof of unreachability)")
    out = {"verdicts": {n: R[n]["verdict"] for n in ARMS}, "pattern_indicative_only": pattern,
           "continuous": {n: {k: R[n]["val"][k] for k in ("dense_rel_err_mean", "dense_cos_mean", "W", "T_dep", "retention_acc8", "dose_response_predicted_W")} for n in ARMS}}
    (OUT / "interpretation.json").write_text(json.dumps(out, indent=1)); print(json.dumps(out, indent=1))


# ---------------------------------------------------------------- CPU probes
def _softmax_cv(X, y, n_cls, folds=5, epochs=300, wd=1e-3, seed=0):
    X = (X - X.mean(0)) / (X.std(0) + 1e-6); g = torch.Generator().manual_seed(seed); idx = torch.randperm(len(y), generator=g); accs = []
    for f in range(folds):
        te = idx[f::folds]; tr = torch.tensor(sorted(set(idx.tolist()) - set(te.tolist())))
        W = torch.zeros(X.shape[1], n_cls, requires_grad=True); b = torch.zeros(n_cls, requires_grad=True)
        opt = torch.optim.Adam([W, b], lr=0.05)
        for _ in range(epochs):
            opt.zero_grad(); loss = torch.nn.functional.cross_entropy(X[tr] @ W + b, y[tr]) + wd * W.pow(2).sum(); loss.backward(); opt.step()
        accs.append(float(((X[te] @ W + b).argmax(1) == y[te]).float().mean()))
    return float(np.mean(accs))


def probe_p1(n_eps):
    """Task-conditioning signal: can the 5-way training family be decoded from the generator's context inputs
    (support representation mean / std + task statistics) and from the trained G1's FiLM outputs at inner step 1?"""
    cpu = torch.device("cpu"); m = T.load_model(T.S0_CKPT, cpu); sp = PC.edit_space(m)
    lr0 = json.loads((ROOT / "runs7poc" / "tune.json").read_text())["lr0_for_generator"]
    g1 = PC.gen_load(sp, ROOT / "runs7poc" / "ckpt" / "main_G1.pt", lr0)
    cache = _load(ROOT / "runs7poc" / "cache" / "generator.pkl.gz")
    eps = [e for st in cache for e in st][:n_eps]
    fam = sorted(set(e["family"] for e in eps)); y = torch.tensor([fam.index(e["family"]) for e in eps])
    ctx, film = [], []
    cap = {}
    h = g1.film.register_forward_hook(lambda mod, i, o: cap.__setitem__("fm", o.detach().reshape(-1)))
    for e in eps:
        b = FA.batch_of([x for x, _ in e["support"]], [t for _, t in e["support"]], cpu)
        with torch.no_grad():
            outs, hT = FA.run_loops(m, b, FA.T_MAX, range(1, FA.T_MAX + 1)); L, _ = FA.per_loop_losses(outs, b, range(1, FA.T_MAX + 1))
            rep = FA.support_rep(m, outs, b, hT, L)
            _, lc, ls = FA.loss_parts(outs[FA.T_MAX], b); stats, _ = FA.task_stats(outs[FA.T_MAX], b, lc, ls, None)
        ctx.append(torch.cat([rep.mean(0), rep.std(0, unbiased=False), stats]).float())
        with torch.enable_grad():
            FA.adapt_flood(m, sp, g1, e["support"], 1, cpu, tau=TAU)
        film.append(cap["fm"].float())
    h.remove()
    Xc, Xf = torch.stack(ctx), torch.stack(film)
    return {"n_episodes": len(eps), "families": fam, "chance": float(max(np.bincount(y.numpy())) / len(y)),
            "acc_from_context_inputs": _softmax_cv(Xc, y, len(fam)), "acc_from_trained_G1_film_outputs_step1": _softmax_cv(Xf, y, len(fam)),
            "note": "5-fold CV softmax regression; linear probe, not an upper bound on nonlinear decodability"}


def probe_p2(n_train, n_test):
    """Coordinate expressiveness: from the generator's per-coordinate features at inner step 1 (fresh G1 = the LoRA-Adam
    trajectory), predict the least-movement factorisation target (c = 2): B values and A - A0. Linear ridge and a small
    MLP (12-32-32-1), trained on n_train episodes' coordinates, R^2 on n_test held-out episodes. Neither is an upper bound."""
    cpu = torch.device("cpu"); m = T.load_model(T.S0_CKPT, cpu); sp = PC.edit_space(m)
    c1 = torch.load(ROOT / "runs7poc" / "ckpt" / "C1.pt", weights_only=False)["edit"]
    tgt = []
    for l in range(sp.n):                                                    # layout order: all A then all B (EditSpace.slot_layout)
        A0 = sp.A0[l].double(); Dl = (c1["B"][l] @ c1["A"][l]).double(); _, _, Vt = torch.linalg.svd(Dl, full_matrices=False); R = Vt[:4]
        Amin = 2.0 * (A0 @ R.T @ R); tgt.append(((Amin - A0).float(), (Dl @ torch.linalg.pinv(Amin)).float()))
    t_flat = torch.cat([t[0].reshape(-1) for t in tgt] + [t[1].reshape(-1) for t in tgt])
    is_B = torch.cat([torch.zeros(t[0].numel()) for t in tgt] + [torch.ones(t[1].numel()) for t in tgt]).bool()
    g = make_rule(sp, "network", 1.0, 1e-2); cap = {}
    h = g.coord1.register_forward_pre_hook(lambda mod, inp: cap.__setitem__("f", inp[0].detach().float()))
    cache = _load(ROOT / "runs7poc" / "cache" / "generator.pkl.gz"); eps = [e for st in cache for e in st][: n_train + n_test]
    F_ = []
    for e in eps:
        with torch.enable_grad():
            FA.adapt_flood(m, sp, g, e["support"], 1, cpu, tau=TAU)
        F_.append(cap["f"])
    h.remove()
    out = {}
    for fac, mask in (("A_delta", ~is_B), ("B", is_B)):
        Xtr = torch.cat([f[mask] for f in F_[:n_train]]); ytr = t_flat[mask].repeat(n_train)
        Xte = torch.cat([f[mask] for f in F_[n_train:]]); yte = t_flat[mask].repeat(n_test)
        keep = Xtr.std(0) > 1e-8                                              # drop constant columns (e.g. A0 / flag for B at step 1)
        mu, sd = Xtr[:, keep].mean(0), Xtr[:, keep].std(0)
        Ztr = ((Xtr[:, keep] - mu) / sd).double(); Zte = ((Xte[:, keep] - mu) / sd).double()
        Za = torch.cat([Ztr, torch.ones(len(Ztr), 1, dtype=torch.float64)], 1)
        w = torch.linalg.solve(Za.T @ Za + 1e-6 * len(Za) * torch.eye(Za.shape[1], dtype=torch.float64), Za.T @ ytr.double())
        pred = (torch.cat([Zte, torch.ones(len(Zte), 1, dtype=torch.float64)], 1) @ w).float()
        r2 = lambda p: float(1 - ((p - yte) ** 2).sum() / ((yte - yte.mean()) ** 2).sum())
        torch.manual_seed(0); net = nn.Sequential(nn.Linear(12, 32), nn.GELU(), nn.Linear(32, 32), nn.GELU(), nn.Linear(32, 1)); opt = torch.optim.Adam(net.parameters(), lr=3e-3)
        for it in range(600):
            ib = torch.randint(0, len(Xtr), (4096,)); opt.zero_grad(); l = (net(Xtr[ib]).squeeze(1) - ytr[ib]).pow(2).mean(); l.backward(); opt.step()
        with torch.no_grad():
            pm = net(Xte).squeeze(1)
        out[fac] = {"n_coords": int(mask.sum()), "n_nonconstant_features": int(keep.sum()), "linear_ridge_R2_heldout": r2(pred), "mlp_R2_heldout": r2(pm), "target_rms": float(yte.pow(2).mean().sqrt())}
    return {"n_train_episodes": n_train, "n_test_episodes": n_test, "features": "the generator's 12 per-coordinate features at inner step 1", **out,
            "note": "neither fit is an upper bound on nonlinear expressiveness; FiLM/slot context is not included in these features"}


def stage_probes():
    res = {"P1": probe_p1(20 if SMOKE else 300)}
    (OUT / "probes.json").write_text(json.dumps(res, indent=1))
    res["P2"] = probe_p2(*((2, 1) if SMOKE else (40, 10)))
    (OUT / "probes.json").write_text(json.dumps(res, indent=1)); print(json.dumps(res, indent=1))


def stage_smoke():
    global OUT, SMOKE
    OUT, SMOKE = ROOT / "runs7pocd" / "smoke", True; OUT.mkdir(parents=True, exist_ok=True)
    D.update({"steps": 2, "val_per_family": 1, "monitor_every": 1, "log_every": 1})
    n_before = len(PC.data().sealed_accesses())
    for n in ARMS:
        run_arm(n)
    interpret(); stage_probes()
    assert len(PC.data().sealed_accesses()) == n_before, "sealed data touched"
    print("smoke complete")


def power():
    """(ok, description). AC power is required unless --battery-approved is given (one-time user exception of
    2026-12-29 for Task 7-PoC-D): then battery is allowed while >= 50% and Low Power Mode is off."""
    import re
    b = subprocess.run(["pmset", "-g", "batt"], capture_output=True, text=True).stdout
    line = " ".join(x.strip() for x in b.strip().splitlines())
    if "AC Power" in b:
        return True, line
    if "--battery-approved" not in sys.argv:
        return False, line
    pct = re.search(r"(\d+)%", b); lpm = re.search(r"lowpowermode\s+(\d)", subprocess.run(["pmset", "-g"], capture_output=True, text=True).stdout)
    ok = pct is not None and int(pct.group(1)) >= 50 and not (lpm and lpm.group(1) == "1")
    return ok, line + f" | battery exception approved; low_power_mode={lpm.group(1) if lpm else '?'}"


if __name__ == "__main__":
    stage = sys.argv[1]; OUT.mkdir(exist_ok=True)
    if stage == "probes":
        ok, line = power()
        if not ok:
            raise SystemExit(f"STOP: power ({line})")
        with open(OUT / "power_log.jsonl", "a") as f:
            f.write(json.dumps({"time": time.strftime("%Y-%m-%dT%H:%M:%S"), "stage": "probes", "power": line}) + "\n")
    if stage in ("probes", "smoke"):
        torch.set_num_threads(4)
        with CPUBudget(OUT / "cpu_ledger.json", CPU_CAP, f"task7pocd:{stage}"):
            {"probes": stage_probes, "smoke": stage_smoke}[stage]()
    elif stage == "arms":
        for n in ARMS:
            if (OUT / f"arm_{n}.json").exists():
                print("skip (done)", n); continue
            ac, line = power()
            if not ac:
                raise SystemExit(f"STOP: AC power required ({line})")
            p = OUT / "gpu_ledger.json"; used = json.loads(p.read_text())["used_s"] if p.exists() else 0.0
            if GPU_CAP - used < 130:
                raise SystemExit(f"STOP: remaining GPU budget {GPU_CAP - used:.0f} s < arm estimate 130 s")
            with open(OUT / "power_log.jsonl", "a") as f:
                f.write(json.dumps({"time": time.strftime("%Y-%m-%dT%H:%M:%S"), "stage": n, "power": line}) + "\n")
            with GPUBudget(p, GPU_CAP, f"task7pocd:{n}"):
                run_arm(n)
            if json.loads((OUT / f"arm_{n}.json").read_text())["nonfinite"]:
                raise SystemExit(f"STOP: non-finite in {n}")
        interpret()
