"""Task 7H-C primary diagnostic (TASK7HC_PLAN.md sections 2 and 4): do families benefit from different rank-4 edits
beyond C1? Arms (each 250 steps x 4 episodes, started from C1's factors, C1's objective, tau = 0.1, AdamW lr 3e-4,
10-step warm-up, cosine to 10%, clip 1.0): E_R, E_SH, E_RM, E_DN (family-only episodes of the 7-PoC cache) and C1mix
(the 5-family mixture, the equal-compute control). Evaluation on validation only; no sealed data.
    run    train arms within (cap - reserved evaluation - used), then the core evaluation (cross-family matrix and
           retention), then val_out / val_hard if they fit
    smoke  CPU, toy size
"""
import itertools
import json
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from scripts import task7b as T  # noqa: E402
from scripts import task7poc as PC  # noqa: E402
from srsi_env.flood_store import _load  # noqa: E402
from srsi_meta import flood_adapt as FA  # noqa: E402
from srsi_meta.meta_train import train_external  # noqa: E402
from srsi_meta.stats import hier_bootstrap, paired_difference  # noqa: E402
from srsi_model.budget import CPUBudget, GPUBudget  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "runs7hc"
GPU_CAP, CPU_CAP = 900, 300
FAMS = ("R", "SH", "RM", "DN")
ARMS = ["E_R", "E_SH", "E_RM", "E_DN", "C1mix"]
P = {"steps": 250, "mb": 4, "lr": 3e-4, "warm": 10, "floor": 0.1, "log_every": 5, "eval_every": 50, "traj_eps": 8, "tau": 0.1, "half": 16}
EST = {"arm": 150, "core_eval": 120, "extra_eval": 60}
THR = {"P1_loops": 0.25, "acc_tol": 0.01, "ret_tol": 0.02, "min_families": 2}
SMOKE = False


def dev():
    return torch.device("cpu") if SMOKE or not torch.backends.mps.is_available() else torch.device("mps")


def wj(n, o):
    (OUT / n).write_text(json.dumps(o, indent=1))


def c1_edit(d):
    e = torch.load(ROOT / "runs7poc" / "ckpt" / "C1.pt", weights_only=False)["edit"]
    return {k: [x.to(d) for x in v] for k, v in e.items()}


def episodes_for(arm):
    """Training episodes from the 7-PoC cache (family labels are read here only to SELECT episodes; they are stripped
    before any method sees an episode)."""
    cache = _load(ROOT / "runs7poc" / "cache" / "generator.pkl.gz")
    flat = [e for st in cache for e in st]
    pool = flat if arm == "C1mix" else [e for e in flat if e["family"] == arm.split("_")[1]]
    strip = lambda e: {k: v for k, v in e.items() if k != "family"}
    return [strip(e) for e in pool]


def batch_fn(pool):
    return lambda s: [pool[((s - 1) * P["mb"] + j) % len(pool)] for j in range(P["mb"])]


def val_family_eps(D, f):
    eps, fams = T.val(D, "val_in")
    return [e for e, x in zip(eps, fams) if x == f]


def W_on(m, sp, st, eps, d, loops=FA.DIAG_LOOPS):
    return [FA.predict_matrix(m, [g for g, _ in q], [y for _, y in q], d, loops=loops, space=sp, st=st) for _, q in eps]


def train_arm(arm):
    d = dev(); m, sp = T.load_model(T.S0_CKPT, d), None
    sp = PC.edit_space(m); c1 = c1_edit(d)
    st = {"A": [a.clone() for a in c1["A"]], "B": [b.clone() for b in c1["B"]]}
    pool = episodes_for(arm); D = PC.data()
    traj_f = FAMS if arm == "C1mix" else (arm.split("_")[1],)
    traj_eps = {f: val_family_eps(D, f)[:P["traj_eps"]] for f in traj_f}      # selection-half episodes only

    def ev():
        cur = sp.project({k: [x.detach() for x in v] for k, v in st.items()}, P["tau"])
        return {f"val_W_{f}": float(np.mean([FA.wrong_loops(E).mean() for E, _ in W_on(m, sp, cur, e, d, loops=FA.T_MAX)])) for f, e in traj_eps.items()}
    ev0 = ev()                                                                # trajectory point at step 0 (= C1)
    log = train_external(st["A"] + st["B"], PC.c1_loss(m, sp, st, d), batch_fn(pool), P["steps"], P["lr"], warm=P["warm"], floor=P["floor"],
                         log_every=P["log_every"], eval_fn=ev, eval_every=P["eval_every"], ckpt=OUT / "ckpt" / f"{arm}.train.pt", ckpt_every=50)
    log["eval_at_step0"] = ev0
    final = sp.project({k: [x.detach().cpu() for x in v] for k, v in st.items()}, P["tau"])
    torch.save({"edit": final, "steps": log["steps"], "arm": arm}, OUT / "ckpt" / f"{arm}.pt")
    wj(f"train_{arm}.json", {"arm": arm, "n_train_episodes_pool": len(pool), "log": log, "nonfinite": "nonfinite_at_step" in log})
    print(arm, log["steps"], "loss", round(log["curve"][0]["loss"], 4), "->", round(log["curve"][-1]["loss"], 4), [round(x[k], 3) for x in log["eval"] for k in x if k != "step"], flush=True)


def stage_core_eval():
    d = dev(); m = T.load_model(T.S0_CKPT, d); sp = PC.edit_space(m); D = PC.data(); a0 = PC.alpha0()
    edits = {"C1": c1_edit(d)}
    for arm in ARMS:
        if (OUT / "ckpt" / f"{arm}.pt").exists():
            edits[arm] = {k: [x.to(d) for x in v] for k, v in torch.load(OUT / "ckpt" / f"{arm}.pt", weights_only=False)["edit"].items()}
    ret = D.episodes("val_ret")[0][1]; three = np.array([min(g.shape) == 3 for g, _ in ret])
    res = {"alpha0": a0, "edits": list(edits), "cross": {}, "retention": {}}
    for e, st in edits.items():
        for f in FAMS:
            rows = W_on(m, sp, st, val_family_eps(D, f), d)
            s_all = T.summarise(rows); s_sel = T.summarise(rows[:P["half"]], None, a0); s_hold = T.summarise(rows[P["half"]:], None, a0)
            Td = s_sel["common_target"]["depth"]; Eh = np.concatenate([x[0] for x in rows[P["half"]:]])
            res["cross"][f"{e}->{f}"] = {"W": s_all["pooled"]["W"], "W_per_episode": s_all["W_per_episode"], "acc_by_loop": s_all["pooled"]["acc_by_loop"],
                                         "acc8_per_episode": [float(x[0][:, 7].mean()) for x in rows], "T_dep_sel": Td,
                                         "hold_acc_at_T_dep": float(Eh[:, Td - 1].mean()) if Td else None, "hold_W": s_hold["pooled"]["W"]}
        Er, _ = FA.predict_matrix(m, [g for g, _ in ret], [y for _, y in ret], d, space=sp, st=st)
        res["retention"][e] = {"acc8": float(Er[:, 7].mean()), "acc8_three_sided": float(Er[three, 7].mean()), "W": float(FA.wrong_loops(Er).mean()),
                               "correct8": Er[:, 7].astype(int).tolist()}
        print("eval", e, {f: round(res["cross"][f"{e}->{f}"]["W"], 3) for f in FAMS}, "ret", round(res["retention"][e]["acc8"], 4), flush=True)
    dense = {e: [x.detach().cpu().double() for x in sp.dense(st)] for e, st in edits.items()}
    cos = lambda a, b: float(torch.nn.functional.cosine_similarity(torch.cat([x.reshape(-1) for x in a]), torch.cat([x.reshape(-1) for x in b]), 0))
    resid = {e: [x - y for x, y in zip(dense[e], dense["C1"])] for e in edits if e != "C1"}
    res["residuals"] = {"rel_norm_vs_C1": {e: float(torch.sqrt(sum((x ** 2).sum() for x in r)) / torch.sqrt(sum((y ** 2).sum() for y in dense["C1"]))) for e, r in resid.items()},
                        "pairwise_cos": {f"{a}|{b}": cos(resid[a], resid[b]) for a, b in itertools.combinations(resid, 2)},
                        "edit_cos_vs_C1": {e: cos(dense[e], dense["C1"]) for e in edits}}
    res["criteria"] = criteria(res)
    wj("core_eval.json", res); print(json.dumps(res["criteria"], indent=1))


def criteria(res):
    X, R = res["cross"], res["retention"]; c = {"P1": {}, "P2": {}}
    if "C1mix" not in res["edits"]:
        return {"note": "C1mix missing: criteria not computable"}
    for f in FAMS:
        e = f"E_{f}"
        if e not in res["edits"]:
            c["P1"][f] = {"computable": False}; continue
        dW = paired_difference([X[f"C1mix->{f}"]["W_per_episode"]], [X[f"{e}->{f}"]["W_per_episode"]])
        dacc = float(np.mean(X[f"{e}->{f}"]["acc8_per_episode"]) - np.mean(X[f"C1mix->{f}"]["acc8_per_episode"]))
        dret = R[e]["acc8"] - R["C1mix"]["acc8"]
        dret_ci = hier_bootstrap([np.array(R[e]["correct8"]) - np.array(R["C1mix"]["correct8"])])
        c["P1"][f] = {"W_C1mix_minus_E": dW, "acc8_E_minus_C1mix": dacc, "retention_E_minus_C1mix": dret, "retention_diff_ci": dret_ci,
                      "W_C1_minus_E": paired_difference([X[f"C1->{f}"]["W_per_episode"]], [X[f"{e}->{f}"]["W_per_episode"]]),
                      "passes": bool(dW["mean"] >= THR["P1_loops"] and dW["lo"] > 0 and dacc >= -THR["acc_tol"] and dret >= -THR["ret_tol"])}
    passing = [f for f in FAMS if c["P1"].get(f, {}).get("passes")]
    c["P1_n_families"] = len(passing); c["headroom_demonstrated"] = len(passing) >= THR["min_families"]
    for g in FAMS:
        if f"E_{g}" not in res["edits"]:
            continue
        others = [f for f in FAMS if f != g and f"E_{f}" in res["edits"]]
        if not others:
            continue
        best = min(others, key=lambda f: X[f"E_{f}->{g}"]["W"])
        ci = paired_difference([X[f"E_{best}->{g}"]["W_per_episode"]], [X[f"E_{g}->{g}"]["W_per_episode"]])
        c["P2"][g] = {"best_mismatched": best, "W_best_mismatched_minus_matched": ci,
                      "matched_beats_all": bool(all(X[f"E_{g}->{g}"]["W"] < X[f"E_{f}->{g}"]["W"] for f in others) and ci["lo"] > 0), "family_passes_P1": g in passing}
    c["P2_n_families"] = sum(1 for g in passing if c["P2"].get(g, {}).get("matched_beats_all"))
    c["specificity_demonstrated"] = c["P2_n_families"] >= THR["min_families"]
    if c["headroom_demonstrated"] and c["specificity_demonstrated"]:
        c["reading"] = "family-specific headroom beyond C1 with matched > mismatched was demonstrated under the tested conditions"
    elif c["headroom_demonstrated"]:
        c["reading"] = "improvement beyond the equal-compute control was demonstrated, but not family specificity, under the tested conditions"
    else:
        c["reading"] = ("meaningful family-specific headroom beyond C1 was not demonstrated under the tested conditions (250 steps from C1, tau = 0.1, "
                        "lr 3e-4, one seed); this does not establish that C1 is near-optimal or that specialisation is impossible")
    return c


def stage_extra_eval():
    d = dev(); m = T.load_model(T.S0_CKPT, d); sp = PC.edit_space(m); D = PC.data(); a0 = PC.alpha0(); res = {}
    edits = {"C1": c1_edit(d), **{a: {k: [x.to(d) for x in v] for k, v in torch.load(OUT / "ckpt" / f"{a}.pt", weights_only=False)["edit"].items()} for a in ARMS if (OUT / "ckpt" / f"{a}.pt").exists()}}
    for split in ("val_out", "val_hard"):
        eps = D.episodes(split)[: (1 if SMOKE else None)]
        for e, st in edits.items():
            s = T.summarise(W_on(m, sp, st, eps, d), None, a0)
            res[f"{e}|{split}"] = {"W": s["pooled"]["W"], "acc8": s["pooled"]["acc_by_loop"]["8"], "W_per_episode": s["W_per_episode"]}
    wj("extra_eval.json", res); print(json.dumps({k: (round(v["W"], 3), round(v["acc8"], 4)) for k, v in res.items()}))


def power():
    b = subprocess.run(["pmset", "-g", "batt"], capture_output=True, text=True).stdout
    return "AC Power" in b, b.strip().splitlines()[0] if b.strip() else ""


def used():
    p = OUT / "gpu_ledger.json"
    return json.loads(p.read_text())["used_s"] if p.exists() else 0.0


def gpu(name, fn):
    if SMOKE:
        return fn()
    ac, line = power()
    if not ac:
        raise SystemExit(f"STOP: AC power required ({line})")
    with open(OUT / "power_log.jsonl", "a") as f:
        f.write(json.dumps({"time": time.strftime("%Y-%m-%dT%H:%M:%S"), "stage": name, "power": line}) + "\n")
    with GPUBudget(OUT / "gpu_ledger.json", GPU_CAP, f"task7hc:{name}"):
        fn()


def run_all():
    (OUT / "ckpt").mkdir(parents=True, exist_ok=True); notes = []
    for arm in ARMS:
        if (OUT / f"train_{arm}.json").exists():
            continue
        if not SMOKE and GPU_CAP - EST["core_eval"] - used() < EST["arm"]:
            notes.append(f"training stopped before {arm}: (cap - reserved core evaluation - used) < arm estimate")
            print("STOP training:", notes[-1]); break
        gpu(arm, lambda arm=arm: train_arm(arm))
        if json.loads((OUT / f"train_{arm}.json").read_text())["nonfinite"] and not SMOKE:
            raise SystemExit(f"STOP: non-finite in {arm}")
    wj("run_notes.json", {"notes": notes})
    gpu("core_eval", stage_core_eval)
    if SMOKE or GPU_CAP - used() >= EST["extra_eval"] + 10:
        gpu("extra_eval", stage_extra_eval)
    else:
        print("stop: val_out / val_hard evaluation does not fit")


def stage_smoke():
    global OUT, SMOKE
    OUT, SMOKE = ROOT / "runs7hc" / "smoke", True; (OUT / "ckpt").mkdir(parents=True, exist_ok=True)
    P.update({"steps": 2, "mb": 2, "warm": 1, "log_every": 1, "eval_every": 1, "traj_eps": 1, "half": 1})
    T.val_orig = T.val
    T.val = lambda D, name, per_family=None: T.val_orig(D, name, per_family=2)
    n0 = len(PC.data().sealed_accesses())
    run_all()
    assert len(PC.data().sealed_accesses()) == n0
    print("smoke complete")


if __name__ == "__main__":
    OUT.mkdir(exist_ok=True)
    if sys.argv[1] == "smoke":
        torch.set_num_threads(4)
        with CPUBudget(OUT / "cpu_ledger.json", CPU_CAP, "task7hc:smoke"):
            stage_smoke()
    else:
        run_all()
