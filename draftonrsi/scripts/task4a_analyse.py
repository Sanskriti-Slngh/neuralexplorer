"""Task 4A analysis (CPU) from runs4/main_report.json (evaluator reports; learner never saw eval targets)."""
import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from srsi_model.budget import CPUBudget  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "runs4"
CFG = json.loads((ROOT / "configs/task4a.json").read_text())
METHODS = ["lora_sgd", "lora_adamw", "full_adamw"]
STEPS = [0, 1, 2, 4, 8, 16]
DEPTHS = list(range(1, 17))


def episode_table(rep, uids, prefix_fn):
    """{(method, step, depth): exact-episode array over uids}, plus cell and query exact."""
    ex, cell, qex = {}, {}, {}
    for m in ["frozen"] + METHODS:
        for s in STEPS:
            if (m == "frozen") != (s == 0):
                continue
            for t in DEPTHS:
                name = prefix_fn(m, s, t)
                ms = [rep[u]["metrics"][name] for u in uids]
                ex[(m, s, t)] = np.array([all(x["exact"] for x in q) for q in ms], float)
                cell[(m, s, t)] = np.array([np.mean([x["cell_pred"] for x in q]) for q in ms])
                qex[(m, s, t)] = float(np.mean([x["exact"] for q in ms for x in q]))
    return ex, cell, qex


def strat_boot(diff, fams, n=5000, seed=0):
    rng = np.random.default_rng(seed)
    groups = [np.where(fams == f)[0] for f in np.unique(fams)]
    bs = np.empty(n)
    for i in range(n):
        idx = np.concatenate([g[rng.integers(0, len(g), len(g))] for g in groups])
        bs[i] = diff[idx].mean()
    return [float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))]


def first_correct(ex, m, s):
    E = np.stack([ex[(m, s, t)] for t in DEPTHS], 1)
    ever = E.any(1)
    return np.where(ever, E.argmax(1) + 1, 0)


def analyse_setting(rep, setting, setup):
    fams_spec = setup[f"setting{setting}"]
    uids = [u for f in sorted(fams_spec) for u in fams_spec[f]["eval"]]
    fam = np.array([f for f in sorted(fams_spec) for _ in fams_spec[f]["eval"]])
    tables = {}
    rules = ["new", "old"] if setting == 1 else [None]
    for rule in rules:
        pf = (lambda m, s, t, r=rule: f"{r}|{m}|{s}|{t}") if rule else (lambda m, s, t: f"{m}|{s}|{t}")
        tables[rule or "exact"] = episode_table(rep, uids, pf)
    main_rule = "new" if setting == 1 else "exact"
    ex, cell, qex = tables[main_rule]
    res = {"n_episodes": len(uids), "n_families": len(fams_spec), "curves": {}, "depth": {}, "primary": {}, "per_family": {},
           "first_correct": {}}
    for key, (e, c, q) in tables.items():
        res["curves"][key] = {f"{m}|{s}|{t}": {"exact_episode": float(e[(m, s, t)].mean()), "cell_pred": float(c[(m, s, t)].mean()),
                                               "exact_query": q[(m, s, t)]} for (m, s, t) in e}
    base_e, base_c = ex[("frozen", 0, 16)], cell[("frozen", 0, 16)]
    for m in METHODS:
        for t in (1, 2, 4, 8, 16):
            de = ex[(m, 16, t)] - ex[("frozen", 0, t)]; dc = cell[(m, 16, t)] - cell[("frozen", 0, t)]
            res["depth"][f"{m}|{t}"] = {"d_exact_episode": float(de.mean()), "ci_exact": strat_boot(de, fam, CFG["n_boot"]),
                                        "d_cell": float(dc.mean()), "ci_cell": strat_boot(dc, fam, CFG["n_boot"])}
        de = ex[(m, 16, 16)] - base_e; dc = cell[(m, 16, 16)] - base_c
        best_s = max(STEPS[1:], key=lambda s: ex[(m, s, 16)].mean() + 1e-3 * cell[(m, s, 16)].mean())
        res["primary"][m] = {"frozen_exact16": float(base_e.mean()), "adapted_exact16": float(ex[(m, 16, 16)].mean()),
                             "d_exact_episode": float(de.mean()), "ci_exact": strat_boot(de, fam, CFG["n_boot"]),
                             "frozen_cell16": float(base_c.mean()), "adapted_cell16": float(cell[(m, 16, 16)].mean()),
                             "d_cell": float(dc.mean()), "ci_cell": strat_boot(dc, fam, CFG["n_boot"]),
                             "best_step_by_exact": best_s, "exact16_at_best_step": float(ex[(m, best_s, 16)].mean()),
                             "max_over_depths_exact_after": float(max(ex[(m, 16, t)].mean() for t in DEPTHS)),
                             "any_depth_exact_after": float(np.stack([ex[(m, 16, t)] for t in DEPTHS], 1).any(1).mean()),
                             "any_depth_exact_frozen": float(np.stack([ex[("frozen", 0, t)] for t in DEPTHS], 1).any(1).mean())}
        if setting == 1:
            oe = tables["old"][0]
            do = oe[(m, 16, 16)] - oe[("frozen", 0, 16)]
            res["primary"][m]["old_rule_frozen16"] = float(oe[("frozen", 0, 16)].mean())
            res["primary"][m]["old_rule_adapted16"] = float(oe[(m, 16, 16)].mean())
            res["primary"][m]["d_old_rule"] = float(do.mean()); res["primary"][m]["ci_old_rule"] = strat_boot(do, fam, CFG["n_boot"])
        fc0, fc1 = first_correct(ex, "frozen", 0), first_correct(ex, m, 16)
        res["first_correct"][m] = {"frozen_hist": {int(k): int(v) for k, v in zip(*np.unique(fc0[fc0 > 0], return_counts=True))},
                                   "adapted_hist": {int(k): int(v) for k, v in zip(*np.unique(fc1[fc1 > 0], return_counts=True))},
                                   "frozen_mean_first_correct": float(fc0[fc0 > 0].mean()) if (fc0 > 0).any() else None,
                                   "adapted_mean_first_correct": float(fc1[fc1 > 0].mean()) if (fc1 > 0).any() else None,
                                   "both_correct_somewhere": int(((fc0 > 0) & (fc1 > 0)).sum()),
                                   "mean_first_correct_shift_on_both": float((fc1 - fc0)[(fc0 > 0) & (fc1 > 0)].mean()) if ((fc0 > 0) & (fc1 > 0)).any() else None}
    for f in sorted(fams_spec):
        sel = fam == f
        row = {"n": int(sel.sum()), "frozen_exact16": float(base_e[sel].mean()), "frozen_cell16": float(base_c[sel].mean())}
        if setting == 1:
            row["frozen_old16"] = float(tables["old"][0][("frozen", 0, 16)][sel].mean())
        for m in METHODS:
            row[f"{m}_exact16"] = float(ex[(m, 16, 16)][sel].mean()); row[f"{m}_cell16"] = float(cell[(m, 16, 16)][sel].mean())
            if setting == 1:
                row[f"{m}_old16"] = float(tables["old"][0][(m, 16, 16)][sel].mean())
        res["per_family"][f] = row
    return res


def main():
    with CPUBudget(ROOT / CFG["cpu_ledger"], CFG["cpu_cap_s"], "task4a:analyse"):
        R = json.loads(__import__("gzip").open(OUT / "main_report.json.gz", "rt").read())
        setup = json.loads((OUT / "setup.json").read_text())
        rep_b, rep_m = R["reports"]["base"], R["reports"]["metatrain"]
        out = {"setting1_changed_rule": analyse_setting(rep_b, 1, setup), "setting2_unfamiliar": analyse_setting(rep_m, 2, setup)}
        # retention (familiar families, instval, 38 episodes)
        ret = setup["retention"]
        def rex(name):
            return np.array([all(x["exact"] for x in rep_b[u]["metrics"][name]) for u in ret], float)
        def rcell(name):
            return np.array([np.mean([x["cell_pred"] for x in rep_b[u]["metrics"][name]]) for u in ret])
        r = {"n_episodes": len(ret), "frozen_exact16": float(rex("ret|frozen|16").mean()), "frozen_cell16": float(rcell("ret|frozen|16").mean()), "by_method": {}}
        for m in METHODS:
            ex16, ce16 = [], []
            for s in (1, 2):
                for f in sorted(setup[f"setting{s}"]):
                    ex16.append(rex(f"ret|setting{s}|{f}|{m}|16").mean()); ce16.append(rcell(f"ret|setting{s}|{f}|{m}|16").mean())
            r["by_method"][m] = {"mean_exact16": float(np.mean(ex16)), "min_exact16": float(np.min(ex16)), "max_exact16": float(np.max(ex16)),
                                 "mean_cell16": float(np.mean(ce16)), "d_exact16_mean": float(np.mean(ex16) - r["frozen_exact16"]),
                                 "d_cell16_mean": float(np.mean(ce16) - r["frozen_cell16"]), "n_sessions": len(ex16)}
        out["retention"] = r
        # compute
        sess = R["sessions"]
        comp = {}
        for m in METHODS:
            ss = [v for k, v in sess.items() if k.endswith(m)]
            comp[m] = {"trainable_params": ss[0]["trainable_params"], "mean_step_s": float(np.mean([np.mean(v["step_s"]) for v in ss])),
                       "adapt_s_per_session_16_steps": float(np.mean([np.sum(v["step_s"]) for v in ss])),
                       "examples_per_session": ss[0]["n_adapt_samples"], "adapt_tokens_per_session": float(np.mean([v["adapt_tokens"] for v in ss])),
                       "peak_driver_MB": float(max(v["peak_driver_MB"] for v in ss)),
                       "online_exact16_during_adaptation": float(np.mean([v["online_exact16"] for v in ss])),
                       "loss_first_last": [float(np.mean([v["loss"][0] for v in ss])), float(np.mean([v["loss"][-1] for v in ss]))],
                       "lr": {k.split("|")[0]: v["lr"] for k, v in sess.items() if k.endswith(m)}}
        out["compute"] = comp
        out["inference"] = {"eval_pass_s_mean": float(np.mean(R["timing"]["eval_pass_s"])), "eval_passes": len(R["timing"]["eval_pass_s"]),
                            "retention_pass_s_mean": float(np.mean(R["timing"]["ret_pass_s"])),
                            "note": "one eval pass = all eval queries of a family, 16 loops with read-outs at every loop"}
        # learned halting (secondary): stop loops from the frozen Task 3 head on frozen / adapted models
        hal = {}
        for s, rep in ((1, rep_b), (2, rep_m)):
            prefix = "new|" if s == 1 else ""
            for f in sorted(setup[f"setting{s}"]):
                for tag in ["frozen"] + METHODS:
                    st = R["halting"][f"setting{s}|{f}|{tag}"]
                    step = 0 if tag == "frozen" else 16
                    for tau, stops in st.items():
                        acc = []
                        loops = []
                        for key, t in stops.items():
                            u, k = key.split("|"); k = int(k)
                            acc.append(rep[u]["metrics"][f"{prefix}{tag}|{step}|{t}"][k]["exact"]); loops.append(t)
                        hal.setdefault(f"setting{s}|{tag}|tau={tau}", {"exact_query": [], "loops": []})
                        hal[f"setting{s}|{tag}|tau={tau}"]["exact_query"] += acc
                        hal[f"setting{s}|{tag}|tau={tau}"]["loops"] += loops
        out["halting_secondary"] = {k: {"exact_query": float(np.mean(v["exact_query"])), "mean_loops": float(np.mean(v["loops"]))} for k, v in hal.items()}
        out["selected_lr"] = R["selected_lr"]
        (OUT / "analysis.json").write_text(json.dumps(out, indent=1, default=float))
        for key in ("setting1_changed_rule", "setting2_unfamiliar"):
            print(key, json.dumps({m: {k: (round(v, 4) if isinstance(v, float) else v) for k, v in p.items()} for m, p in out[key]["primary"].items()}, indent=0))
        print("retention", json.dumps(out["retention"], indent=0))
        print("compute", json.dumps(out["compute"], indent=0))


if __name__ == "__main__":
    main()
