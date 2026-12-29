"""Task 4A: weight-adaptation headroom of the frozen Task 2B backbone.

    .venv/bin/python scripts/task4a_run.py profile   # time a few sessions (GPU)
    .venv/bin/python scripts/task4a_run.py sweep     # dev-only learning-rate sweep, frozen to runs4/selected_lr.json
    .venv/bin/python scripts/task4a_run.py main      # all families x methods, evaluated once (GPU)
    .venv/bin/python scripts/task4a_run.py analyse   # CPU: metrics, CIs, figures input

Learner side: adaptation targets only (TargetGate: revealed after prediction). Dev and evaluation
targets are scored by the out-of-process evaluator; changed-rule items are submitted as
pi^-1(prediction) ('new rule') and prediction ('old rule') and scored against the original target.
"""
import hashlib
import json
import random
import sys
import time
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from srsi_data.evaluator import start_evaluator  # noqa: E402
from srsi_data.loader import ARCData, V2_ROOT  # noqa: E402
from srsi_model.adapt import TargetGate, mem, predict, run_session, sync  # noqa: E402
from srsi_model.budget import CPUBudget, GPUBudget  # noqa: E402
from srsi_model.data import collate, episode_samples, token_budget_batches  # noqa: E402
from srsi_model.halting import HaltingHead, loop_features  # noqa: E402
from scripts.task3_run import load_model  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "runs4"
CFG = json.loads((ROOT / "configs/task4a.json").read_text())
SETUP = json.loads((OUT / "setup.json").read_text())
PI = np.array(SETUP["pi"]); PI_INV = np.argsort(PI)
LOOPS = list(range(1, 17))
METHODS = ["lora_sgd", "lora_adamw", "full_adamw"]
CHECKPOINTS = [0, 1, 2, 4, 8, 16]


def budgets(name):
    return GPUBudget(ROOT / CFG["gpu_ledger"], CFG["gpu_cap_s"], name), CPUBudget(ROOT / CFG["cpu_ledger"], CFG["cpu_cap_s"], name)


def cf(demos):
    return tuple((a, PI[b].astype(np.int8)) for a, b in demos)


class Family:
    """Learner-side view of one adaptation session's data (no dev/eval targets)."""

    def __init__(self, d, setting, fam, spec, role_eval):
        self.setting, self.fam, self.split = setting, fam, spec["split"]
        eps = d.episodes(self.split, uids=spec["adapt"])
        tg = d.training_targets(self.split, "train", uids=spec["adapt"])
        samples, targets = [], {}
        for e in eps:
            demos = cf(e.demos) if setting == 1 else e.demos
            for k, q in enumerate(e.queries):
                samples.append((e.uid, k, demos, q))
                t = tg[e.uid][k]
                targets[(e.uid, k)] = PI[t].astype(np.int8) if setting == 1 else t
        rng = random.Random(int(hashlib.sha256(f"t4a-order|{fam}".encode()).hexdigest(), 16) % 2 ** 32)
        rng.shuffle(samples)
        n = CFG["steps"] * CFG["batch"]
        self.adapt = samples[:n]
        self.batches = [self.adapt[i * CFG["batch"]:(i + 1) * CFG["batch"]] for i in range(CFG["steps"])]
        self.targets = targets
        ev = d.episodes(self.split, uids=spec[role_eval])
        self.eval = [(e.uid, k, cf(e.demos) if setting == 1 else e.demos, q) for e in ev for k, q in enumerate(e.queries)]
        self.eval_batches = token_budget_batches([(*s, None) for s in self.eval], 10, CFG["max_tokens"])

    def gate(self):
        return TargetGate(self.targets)


def variants_from(preds, tag, setting, depths=LOOPS):
    """preds: {depth: grid} -> {variant: grid}. Setting 1 adds pi^-1 ('new rule') and raw ('old rule')."""
    out = {}
    for t in depths:
        g = preds[t]
        if setting == 1:
            out[f"new|{tag}|{t}"] = PI_INV[g].astype(np.int8)
            out[f"old|{tag}|{t}"] = g
        else:
            out[f"{tag}|{t}"] = g
    return out


def submit_all(split, store):
    """store: {uid: {variant: [grid per query]}} -> evaluator report (scores only after close)."""
    learner, control = start_evaluator(V2_ROOT, split)
    try:
        for u, v in store.items():
            learner.submit(u, v)
        control.close()
        return control.report()
    finally:
        control.shutdown()


def add(store, sample, variants):
    u, k = sample[0], sample[1]
    slot = store.setdefault(u, {})
    for name, g in variants.items():
        slot.setdefault(name, {})[k] = g


def finalize(store):
    return {u: {name: [qs[k] for k in sorted(qs)] for name, qs in v.items()} for u, v in store.items()}


@torch.no_grad()
def halting_stops(model, fam, head, dev):
    stops = {}
    for b in fam.eval_batches:
        batch = collate([(*fam.eval[i], None) for i in b], 10, dev)
        feats = torch.stack([f for f, *_ in loop_features(model, batch)], 1)   # [B, 16, D]
        h = head(feats.reshape(-1, feats.shape[-1])).view(len(b), 16).cpu().numpy()
        for tau in CFG["halting_taus"]:
            ok = h[:, :15] >= tau
            st = np.where(ok.any(1), ok.argmax(1) + 1, 16)
            for j, i in enumerate(b):
                stops.setdefault(str(tau), {})[f"{fam.eval[i][0]}|{fam.eval[i][1]}"] = int(st[j])
    return stops


def load_head(dev):
    ck = torch.load(ROOT / "runs3/halting_heads.pt", weights_only=False)
    h = HaltingHead().to(dev); h.load_state_dict(ck["heads"][str(CFG["halting_lambda"])]); h.eval()
    return h


# ---------------------------------------------------------------- stages
def stage_profile():
    gb, cb = budgets("task4a:profile")
    with gb, cb:
        dev = torch.device(CFG["device"]); model = load_model(dev); d = ARCData(V2_ROOT)
        f = sorted(SETUP["setting2"])[0]
        fam = Family(d, 2, f, SETUP["setting2"][f], "eval")
        res = {"family": f, "n_eval_queries": len(fam.eval), "sessions": {}}
        for m in METHODS:
            def ev(model_, step):
                predict(model_, fam.eval, dev, CFG["max_tokens"], batches=fam.eval_batches)
            info = run_session(model, m, 1e-3, fam.batches, fam.gate(), dev, set(CHECKPOINTS), ev, CFG["max_tokens"])
            res["sessions"][m] = {k: info[k] for k in ("trainable_params", "peak_driver_MB")} | {
                "mean_step_s": float(np.mean(info["step_s"])), "eval_pass_s": float(np.mean(list(info["eval_s"].values()))),
                "session_s": float(sum(info["step_s"]) + sum(info["eval_s"].values()))}
            gb.heartbeat(); cb.heartbeat()
        (OUT / "profile.json").write_text(json.dumps(res, indent=1))
        print(json.dumps(res, indent=1))


def stage_sweep():
    gb, cb = budgets("task4a:sweep")
    with gb, cb:
        dev = torch.device(CFG["device"]); model = load_model(dev); d = ARCData(V2_ROOT)
        fams = [(1, f) for f in CFG["sweep_families"]["setting1"]] + [(2, f) for f in CFG["sweep_families"]["setting2"]]
        stores = {"base": {}, "metatrain": {}}
        losses = {}
        for setting, f in fams:
            spec = SETUP[f"setting{setting}"][f]
            fam = Family(d, setting, f, spec, "dev")
            for m in METHODS:
                for lr in CFG["lrs"]:
                    tag = f"{m}|{lr}"
                    def ev(model_, step, fam=fam, tag=tag):
                        for s, p in zip(fam.eval, predict(model_, fam.eval, dev, CFG["max_tokens"], read_at=(16,), batches=fam.eval_batches)):
                            add(stores[fam.split], s, variants_from(p, f"{tag}|{step}", fam.setting, depths=(16,)))
                    inf = run_session(model, m, lr, fam.batches, fam.gate(), dev, {16}, ev, CFG["max_tokens"])
                    losses[f"setting{setting}|{f}|{tag}"] = inf["loss"]
                    gb.heartbeat(); cb.heartbeat()
        reps = {sp: submit_all(sp, finalize(st)) for sp, st in stores.items() if st}
        (OUT / "sweep_reports.json").write_text(json.dumps({"reports": reps, "losses": losses}, default=float))
        fam_of = {u: (s, f) for s in (1, 2) for f, v in SETUP[f"setting{s}"].items() for u in v["dev"]}
        ex, cell = defaultdict(list), defaultdict(list)
        for sp, rep in reps.items():
            for u, r in rep.items():
                s, f = fam_of[u]
                for name, ms in r["metrics"].items():
                    parts = name.split("|")
                    if s == 1 and parts[0] != "new":
                        continue
                    m, lr = (parts[1], parts[2]) if s == 1 else (parts[0], parts[1])
                    ex[(s, m, lr)].append(all(x["exact"] for x in ms)); cell[(s, m, lr)].append(np.mean([x["cell_pred"] for x in ms]))
        table = {f"setting{s}|{m}|{lr}": {"exact_episode": float(np.mean(ex[(s, m, lr)])), "cell_pred": float(np.mean(cell[(s, m, lr)]))}
                 for (s, m, lr) in ex}
        selected = {}
        for s in (1, 2):
            for m in METHODS:
                cand = [(table[f"setting{s}|{m}|{lr}"]["exact_episode"], table[f"setting{s}|{m}|{lr}"]["cell_pred"], -float(lr), lr)
                        for lr in map(str, CFG["lrs"])]
                selected[f"setting{s}|{m}"] = float(max(cand)[3])
        out = {"dev_step16_depth16": table, "selected_lr": selected,
               "rule": "max dev exact episode (setting 1: new rule) at step 16, depth 16; ties -> max dev cell_pred; then smaller lr",
               "rule_change_note": "first sweep (exact only, ties -> smaller lr) tied at 0 almost everywhere; tie-break by dev cell accuracy "
                                   "added after seeing dev results only (no evaluation data touched); first file kept",
               "frozen_at": time.time()}
        (OUT / "selected_lr.json").write_text(json.dumps(out, indent=1))
        print(json.dumps(out, indent=1))


def stage_main():
    gb, cb = budgets("task4a:main")
    with gb, cb:
        dev = torch.device(CFG["device"]); model = load_model(dev); d = ARCData(V2_ROOT)
        head = load_head(dev)
        sel = json.loads((OUT / "selected_lr.json").read_text())["selected_lr"]
        stores = {"base": {}, "metatrain": {}}
        ret_eps = d.episodes("base", uids=SETUP["retention"])
        ret = [(e.uid, k, e.demos, q) for e in ret_eps for k, q in enumerate(e.queries)]
        ret_batches = token_budget_batches([(*s, None) for s in ret], 10, CFG["max_tokens"])
        info_all, halting, timing = {}, {}, {"eval_pass_s": [], "ret_pass_s": []}

        def retention(model_, tag):
            sync(dev); t0 = time.time()
            for s, p in zip(ret, predict(model_, ret, dev, CFG["max_tokens"], read_at=(8, 16), batches=ret_batches)):
                add(stores["base"], s, {f"ret|{tag}|{t}": p[t] for t in (8, 16)})
            sync(dev); timing["ret_pass_s"].append(time.time() - t0)

        retention(model, "frozen")
        for setting in (1, 2):
            for f, spec in sorted(SETUP[f"setting{setting}"].items()):
                fam = Family(d, setting, f, spec, "eval")
                key = f"setting{setting}|{f}"

                def ev(model_, step, fam=fam, tag="frozen"):
                    sync(dev); t0 = time.time()
                    for s, p in zip(fam.eval, predict(model_, fam.eval, dev, CFG["max_tokens"], batches=fam.eval_batches)):
                        add(stores[fam.split], s, variants_from(p, f"{tag}|{step}", fam.setting))
                    sync(dev); timing["eval_pass_s"].append(time.time() - t0)
                ev(model, 0)
                halting[f"{key}|frozen"] = halting_stops(model, fam, head, dev)
                for m in METHODS:
                    lr = sel[f"setting{setting}|{m}"]

                    def ev_m(model_, step, fam=fam, m=m, key=key):
                        ev(model_, step, fam, m)
                        if step == CFG["steps"]:
                            retention(model_, f"{key}|{m}")
                            halting[f"{key}|{m}"] = halting_stops(model_, fam, head, dev)
                    info = run_session(model, m, lr, fam.batches, fam.gate(), dev, set(CHECKPOINTS) - {0}, ev_m, CFG["max_tokens"])
                    info_all[f"{key}|{m}"] = {k: info[k] for k in ("method", "lr", "trainable_params", "peak_driver_MB", "online_exact16", "loss")} | {
                        "step_s": info["step_s"], "n_adapt_samples": len(fam.adapt),
                        "adapt_tokens": int(sum(collate([(*x, None) for x in b], 10, "cpu")["n_tokens"] for b in fam.batches))}
                    gb.heartbeat(); cb.heartbeat()
        reps = {sp: submit_all(sp, finalize(st)) for sp, st in stores.items()}
        import gzip
        with gzip.open(OUT / "main_report.json.gz", "wt") as fh:
            fh.write(json.dumps({"reports": reps, "sessions": info_all, "halting": halting, "timing": timing, "selected_lr": sel}, default=float))
        print("sessions", len(info_all), "eval passes", len(timing["eval_pass_s"]), "mean eval pass s", np.mean(timing["eval_pass_s"]))


if __name__ == "__main__":
    st = sys.argv[1]
    if st == "analyse":
        from scripts.task4a_analyse import main as analyse
        analyse()
    else:
        {"profile": stage_profile, "sweep": stage_sweep, "main": stage_main}[st]()
