"""Task 5B: backbone rule-induction pilot on srsi-env-p0-v1 (experimenter orchestrator).

    .venv/bin/python scripts/task5b_train.py p1        # overfit sanity check (<= 3 GPU-min)
    .venv/bin/python scripts/task5b_train.py p2        # profile + main pilot (<= 50 GPU-min)

Model: unchanged 409k LoopedReasoner, fresh init (seed 0), no earlier checkpoint.
Training data: fresh episodes from srsi_env.stream (background producer process).
Loss: per-example cell CE (mean over that example's target cells) + 0.5 * (CE_h + CE_w), averaged
over examples (one query per episode -> equal episode weighting); one depth d ~ U{1..16} per batch,
supervised at d only; no adaptive loss scaling.
Optimiser: AdamW (0.9, 0.95), weight decay 0.05, clip 1.0, warm-up 5% then cosine 1e-3 -> 1e-4.
Dev evaluation (every 10 min) through the out-of-process evaluator: original / removed / shuffled
demonstrations at loops 1, 2, 4, 8, 16. The sealed eval pool is never touched.
"""
import hashlib
import json
import math
import multiprocessing as mp
import random
import sys
import time
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from srsi_data.evaluator import start_evaluator  # noqa: E402
from srsi_data.loader import ARCData  # noqa: E402
from srsi_env.stream import Stream, producer  # noqa: E402
from srsi_model.budget import CPUBudget, GPUBudget  # noqa: E402
from srsi_model.data import collate, sample_length  # noqa: E402
from srsi_model.model import LoopedReasoner, ModelConfig, count_parameters, decode  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data" / "env_p0_v1"
OUT = ROOT / "runs5b"
CFG = json.loads((ROOT / "configs/task5b.json").read_text())
DEPTHS = [1, 2, 4, 8, 16]


def cpu_now():
    import resource
    s = resource.getrusage(resource.RUSAGE_SELF); c = resource.getrusage(resource.RUSAGE_CHILDREN)
    return s.ru_utime + s.ru_stime + c.ru_utime + c.ru_stime


def ledger_used(path):
    p = ROOT / path
    return json.loads(p.read_text())["used_s"] if p.exists() else 0.0


# ---------------------------------------------------------------- loss and batching
def loss_per_example(out, batch):
    cells, hl, wl = out
    t = batch["target_cells"]
    ce = F.cross_entropy(cells.permute(0, 3, 1, 2), t, ignore_index=-100, reduction="none")   # [B, C, C]
    n = (t != -100).sum((1, 2)).clamp_min(1)
    cell = ce.sum((1, 2)) / n
    size = F.cross_entropy(hl, batch["target_h"], reduction="none") + F.cross_entropy(wl, batch["target_w"], reduction="none")
    per = cell + 0.5 * size
    return per.mean(), cell.mean().detach(), size.mean().detach()


def pack_units(units, max_tokens, rng, n_buckets=8):
    """Randomised length buckets over UNITS (a group is atomic); returns list of sample lists."""
    lens = [max(sample_length(s, 10) for s in u) for u in units]
    order = np.argsort(lens)
    buckets = np.array_split(order, n_buckets)
    batches = []
    for b in buckets:
        b = list(b); rng.shuffle(b)
        cur, cur_max = [], 0
        for i in b:
            u = units[i]; L = lens[i]
            if cur and max(cur_max, L) * (sum(len(x) for x in cur) + len(u)) > max_tokens:
                batches.append([s for x in cur for s in x]); cur, cur_max = [], 0
            cur.append(u); cur_max = max(cur_max, L)
        if cur:
            batches.append([s for x in cur for s in x])
    rng.shuffle(batches)
    return batches


def lr_at(step, planned, peak, final, warm_frac):
    w = max(1, int(warm_frac * planned))
    if step < w:
        return peak * (step + 1) / w
    f = min(1.0, (step - w) / max(1, planned - w))
    return final + (peak - final) * 0.5 * (1 + math.cos(math.pi * f))


# ---------------------------------------------------------------- dev evaluation
def derange(n, seed):
    r = np.random.default_rng(seed)
    while True:
        p = r.permutation(n)
        if (p != np.arange(n)).all():
            return p


@torch.no_grad()
def dev_predictions(model, d, dev, max_tokens):
    """{uid: {cond|depth: [grid]}} plus learner-side predicted grids (for change analysis)."""
    model.eval()
    eps = d.episodes("dev")
    samples, keys = [], []
    for e in eps:
        p = derange(len(e.demos), int(hashlib.sha256(e.uid.encode()).hexdigest()[:8], 16))
        conds = {"original": e.demos, "removed": (), "shuffled": tuple((e.demos[i][0], e.demos[p[i]][1]) for i in range(len(e.demos)))}
        for c, dm in conds.items():
            samples.append((e.uid, 0, dm, e.queries[0], None)); keys.append((e.uid, c))
    from srsi_model.data import token_budget_batches
    preds = {}
    for b in token_budget_batches(samples, 10, max_tokens):
        batch = collate([samples[i] for i in b], 10, dev, dim_aware=model.cfg.dim_aware)
        outs = model(batch, 16, read_at=DEPTHS)
        dec = {t: decode(*outs[t], 10)[0] for t in DEPTHS}
        for j, i in enumerate(b):
            u, c = keys[i]
            for t in DEPTHS:
                preds.setdefault(u, {})[f"{c}|{t}"] = [dec[t][j]]
    model.train()
    return preds


def dev_score(preds):
    learner, control = start_evaluator(DATA, "dev")
    try:
        for u, v in preds.items():
            learner.submit(u, v)
        control.close()
        return control.report()
    finally:
        control.shutdown()


def summarise(rep, preds, meta):
    """Episode, group, per-op, held-out and demonstration-use metrics from an evaluator report."""
    out = {}
    def ex(u, c, t):
        return rep[u]["metrics"][f"{c}|{t}"][0]["exact"]
    groups = defaultdict(list)
    for u, m in meta.items():
        groups[m["unit"]].append(u)
    for t in DEPTHS:
        r = {}
        for c in ("original", "removed", "shuffled"):
            r[f"{c}:exact_episode"] = float(np.mean([ex(u, c, t) for u in meta]))
        for kind in ("single", "contrastive", "pairing"):
            us = [u for u, m in meta.items() if m["kind"] == kind]
            r[f"{kind}:exact_episode"] = float(np.mean([ex(u, "original", t) for u in us]))
            if kind != "single":
                gs = [g for g in groups.values() if meta[g[0]]["kind"] == kind]
                r[f"{kind}:complete_group"] = float(np.mean([all(ex(u, "original", t) for u in g) for g in gs]))
                r[f"{kind}:shuffled_exact_episode"] = float(np.mean([ex(u, "shuffled", t) for u in us]))
        for op in ("R", "H", "V", "S", "C", "RECOL"):
            us = [u for u, m in meta.items() if m["op_type"] == op]
            r[f"op:{op}"] = float(np.mean([ex(u, "original", t) for u in us]))
        rec = [u for u, m in meta.items() if m["op_type"] == "RECOL"]
        r["recol_seen"] = float(np.mean([ex(u, "original", t) for u in rec if not meta[u]["heldout_param"]]))
        r["recol_heldout"] = float(np.mean([ex(u, "original", t) for u in rec if meta[u]["heldout_param"]]))
        r["dims"] = float(np.mean([rep[u]["metrics"][f"original|{t}"][0]["dims"] for u in meta]))
        r["cell"] = float(np.mean([rep[u]["metrics"][f"original|{t}"][0]["cell_pred"] for u in meta]))
        # valid counterfactual swaps: demos of member j (same group, same query) -> member j's answer
        for kind in ("contrastive", "pairing"):
            pairs_all, pairs_cond, changed = [], [], []
            for g in groups.values():
                if meta[g[0]]["kind"] != kind:
                    continue
                for i in g:
                    for j in g:
                        if i == j:
                            continue
                        cj = ex(j, "original", t); ci = ex(i, "original", t)
                        pairs_all.append(cj)
                        if ci:
                            pairs_cond.append(cj)
                        pi, pj = preds[i][f"original|{t}"][0], preds[j][f"original|{t}"][0]
                        changed.append(not (pi.shape == pj.shape and np.array_equal(pi, pj)))
            r[f"{kind}:counterfactual_unconditional"] = float(np.mean(pairs_all))
            r[f"{kind}:counterfactual_given_original_correct"] = float(np.mean(pairs_cond)) if pairs_cond else None
            r[f"{kind}:n_counterfactual_given_correct"] = len(pairs_cond)
            r[f"{kind}:prediction_changes_with_demos"] = float(np.mean(changed))
        out[str(t)] = r
    return out


# ---------------------------------------------------------------- training loop
def make_model(dev):
    torch.manual_seed(0); random.seed(0); np.random.seed(0)
    mcfg = ModelConfig(**CFG["model"])
    return LoopedReasoner(mcfg).to(dev), mcfg


def train_steps(model, opt, batches, dev, rng, sched, state, log, max_steps=None, deadline=None, cpu_limit=None):
    for samples in batches:
        if (max_steps and state["step"] >= max_steps) or (deadline and time.time() >= deadline):
            return "budget"
        if cpu_limit and cpu_now() + state.get("producer_cpu", 0.0) >= cpu_limit:
            return "cpu_budget"
        ts = time.time()
        batch = collate(samples, 10, dev, dim_aware=model.cfg.dim_aware)
        dd = int(rng.integers(1, 17))
        for g in opt.param_groups:
            g["lr"] = sched(state["step"])
        out = model(batch, dd, read_at=[dd])[dd]
        loss, lc, ls = loss_per_example(out, batch)
        if not torch.isfinite(loss):
            return "nonfinite"
        opt.zero_grad(set_to_none=True); loss.backward()
        gn = float(torch.nn.utils.clip_grad_norm_(model.parameters(), CFG["clip"]))
        opt.step()
        state["step"] += 1; state["examples"] += len(samples); state["tokens"] += batch["n_tokens"]
        state["depth_counts"][dd] = state["depth_counts"].get(dd, 0) + 1
        dt = time.time() - ts; state["step_times"].append(dt)
        if state["step"] % CFG["log_every"] == 0 or state["step"] == 1:
            log.append({"step": state["step"], "t": round(time.time() - state["t0"], 1), "loss": float(loss), "cell_loss": float(lc),
                        "size_loss": float(ls), "depth": dd, "grad_norm": gn, "lr": sched(state["step"] - 1),
                        "examples": state["examples"], "tokens": state["tokens"], "step_s": float(np.mean(state["step_times"][-CFG["log_every"]:])),
                        "mps_driver_MB": torch.mps.driver_allocated_memory() / 2 ** 20 if dev.type == "mps" else None,
                        "cpu_s": round(cpu_now() + state.get("producer_cpu", 0.0), 1)})
            print(json.dumps(log[-1]), flush=True)
    return "exhausted"


@torch.no_grad()
def exact_on(model, samples, dev, depths=DEPTHS, max_tokens=None, canvas_side=10):
    """Exact (0/1) per sample at each depth; res[t][i] belongs to samples[i]. canvas_side must match
    the canvas the model was trained with (10 in Task 5B; 6 in the controlled comparison).

    token_budget_batches forms batches in LENGTH order, so results are scattered back by sample
    index. (Fixed after the review of 0dd8120: the earlier version appended them in batch order,
    which mis-assigned results to groups in stage_p1; the per-depth means were unaffected.)"""
    from srsi_model.data import token_budget_batches
    from srsi_model.train import batch_metrics
    model.eval()
    res = {t: [None] * len(samples) for t in depths}
    for b in token_budget_batches(samples, canvas_side, max_tokens or CFG["max_tokens"]):
        batch = collate([samples[i] for i in b], canvas_side, dev, dim_aware=model.cfg.dim_aware)
        outs = model(batch, max(depths), read_at=depths)
        for t in depths:
            ex = batch_metrics(outs[t], batch)["exact"].cpu().tolist()
            for j, i in enumerate(b):
                res[t][i] = ex[j]
    model.train()
    return res


def stage_p1():
    dev = torch.device(CFG["device"])
    with GPUBudget(ROOT / CFG["p1_ledger"], CFG["p1_cap_s"], "task5b:p1") as gb, \
            CPUBudget(ROOT / CFG["cpu_ledger"], CFG["cpu_cap_s"], "task5b:p1"):
        t0 = time.time(); c0 = cpu_now()
        st = Stream(DATA, seed_offset=1)
        units = []
        while sum(len(u) for u in units) < CFG["p1_episodes"]:
            units.append(st.next_unit()[0])
        samples = [s for u in units for s in u]
        group_index = [i for i, u in enumerate(units) for _ in u]
        model, mcfg = make_model(dev)
        opt = torch.optim.AdamW(model.parameters(), lr=CFG["p1_lr"], weight_decay=CFG["weight_decay"], betas=(0.9, 0.95))
        rng = np.random.default_rng(0); prng = random.Random(0)
        state = {"step": 0, "examples": 0, "tokens": 0, "depth_counts": {}, "step_times": [], "t0": t0}
        log, evals = [], []
        deadline = t0 + CFG["p1_train_s"]
        sched = lambda s: CFG["p1_lr"] * min(1.0, (s + 1) / 20)
        why = None
        while time.time() < deadline:
            why = train_steps(model, opt, pack_units(units, CFG["max_tokens"], prng), dev, rng, sched, state, log, deadline=deadline)
            if why == "nonfinite":
                break
            if state["step"] % 50 < 5 or time.time() >= deadline:
                pass
        res = exact_on(model, samples, dev)
        ep = {t: float(np.mean(v)) for t, v in res.items()}
        best_t = max(ep, key=ep.get)
        grp = defaultdict(list)
        for i, gi in enumerate(group_index):
            grp[gi].append(res[best_t][i])
        kinds = [("single" if len(u) == 1 else "group") for u in units]
        out = {"n_episodes": len(samples), "n_units": len(units), "unit_kinds": dict(st.report()["episodes_by_kind"]),
               "steps": state["step"], "stop": why, "exact_by_depth": ep, "best_depth": best_t,
               "complete_group_accuracy_best_depth": float(np.mean([all(v) for gi, v in grp.items() if len(units[gi]) > 1])),
               "exact16_complete_group": float(np.mean([all(res[16][i] for i in range(len(samples)) if group_index[i] == gi)
                                                         for gi in grp if len(units[gi]) > 1])),
               "wall_s": round(time.time() - t0, 1), "cpu_s": round(cpu_now() - c0, 1),
               "step_s_median": float(np.median(state["step_times"])), "depth_counts": state["depth_counts"], "log": log,
               "n_params": count_parameters(model)}
        (OUT / "p1.json").write_text(json.dumps(out, indent=1, default=float))
        torch.save({"model": model.state_dict(), "model_config": mcfg.__dict__, "note": "P1 overfit only; not used for P2"}, OUT / "p1_overfit.pt")
        print(json.dumps({k: v for k, v in out.items() if k != "log"}, indent=1, default=float))


def stage_p2():
    dev = torch.device(CFG["device"])
    d = ARCData(DATA)
    meta = d.research_metadata("dev")
    with GPUBudget(ROOT / CFG["p2_ledger"], CFG["p2_cap_s"], "task5b:p2") as gb, \
            CPUBudget(ROOT / CFG["cpu_ledger"], CFG["cpu_cap_s"], "task5b:p2"):
        t0 = time.time(); c0 = cpu_now()
        cpu_limit = c0 + (CFG["cpu_cap_s"] - ledger_used(CFG["cpu_ledger"])) - CFG["cpu_reserve_s"]
        ctx = mp.get_context("spawn")
        q = ctx.Queue(maxsize=CFG["queue_shards"]); stop = ctx.Event()
        proc = ctx.Process(target=producer, args=(str(DATA), q, 10 ** 6, CFG["shard_episodes"], 2, stop), daemon=True)
        proc.start()
        state = {"step": 0, "examples": 0, "tokens": 0, "depth_counts": {}, "step_times": [], "t0": t0, "producer_cpu": 0.0,
                 "wait_s": 0.0, "shards": 0}
        rng = np.random.default_rng(0); prng = random.Random(0)

        def get_shard():
            tw = time.time()
            kind, shard, rep = q.get()
            state["wait_s"] += time.time() - tw; state["shards"] += 1
            state["producer_cpu"] = rep.get("producer_cpu", state["producer_cpu"]); state["stream"] = rep
            return shard
        # profile on a throwaway model to set the schedule
        pm, _ = make_model(dev)
        popt = torch.optim.AdamW(pm.parameters(), lr=1e-4)
        shard = get_shard()
        ptimes = []
        pstate = {"step": 0, "examples": 0, "tokens": 0, "depth_counts": {}, "step_times": ptimes, "t0": t0}
        train_steps(pm, popt, pack_units(shard, CFG["max_tokens"], prng)[:CFG["profile_steps"]], dev, rng, lambda s: 1e-4, pstate, [])
        step_s = float(np.mean(ptimes[3:]))
        del pm, popt
        prof = {"profile_steps": len(ptimes), "mean_step_s": step_s, "examples_per_step": pstate["examples"] / max(1, pstate["step"]),
                "profile_wall_s": round(time.time() - t0, 1), "cpu_ratio_so_far": (cpu_now() - c0) / max(1e-6, time.time() - t0)}
        # wall budget for training: GPU cap minus profile, evals and margin
        n_evals = int(CFG["train_s"] // (CFG["eval_every_min"] * 60)) + 1
        planned = int((CFG["train_s"] - 0) / step_s)
        prof["planned_steps"] = planned; prof["n_evals"] = n_evals
        print("PROFILE", json.dumps(prof), flush=True)
        (OUT / "p2_profile.json").write_text(json.dumps(prof, indent=1))
        model, mcfg = make_model(dev)
        opt = torch.optim.AdamW(model.parameters(), lr=CFG["lr"], weight_decay=CFG["weight_decay"], betas=(0.9, 0.95))
        sched = lambda s: lr_at(s, planned, CFG["lr"], CFG["final_lr"], CFG["warmup_frac"])
        log, evals = [], []
        t_train0 = time.time(); trained_s = 0.0
        deadline = t_train0 + CFG["train_s"]
        next_eval = CFG["eval_every_min"] * 60
        why = None

        def do_eval(tag):
            te = time.time()
            preds = dev_predictions(model, d, dev, CFG["max_tokens"])
            rep = dev_score(preds)
            s = summarise(rep, preds, meta)
            ev = {"tag": tag, "step": state["step"], "train_s": round(trained_s, 1), "examples": state["examples"], "eval_s": round(time.time() - te, 1),
                  "cpu_s": round(cpu_now() + state["producer_cpu"], 1), "metrics": s}
            evals.append(ev)
            print("EVAL", json.dumps({"step": ev["step"], "t": ev["train_s"], **{k: s["16"][k] for k in ("original:exact_episode", "single:exact_episode",
                  "contrastive:complete_group", "pairing:complete_group", "pairing:counterfactual_given_original_correct", "removed:exact_episode")}}), flush=True)
            torch.save({"model": model.state_dict(), "model_config": mcfg.__dict__, "step": state["step"], "optimizer": opt.state_dict(),
                        "provenance": {"dataset": "srsi-env-p0-v1", "created_by": "scripts/task5b_train.py", "init": "scratch"}},
                       OUT / f"ckpt_step{state['step']}.pt")
            gb.heartbeat()
        period = CFG["eval_every_min"] * 60
        while True:
            if trained_s >= CFG["train_s"]:
                why = "budget"; break
            shard = get_shard()
            tb = time.time()
            seg = min(next_eval, CFG["train_s"]) - trained_s
            batches = [bt for _ in range(CFG["passes_per_shard"]) for bt in pack_units(shard, CFG["max_tokens"], prng)]
            state["unique_episodes"] = state.get("unique_episodes", 0) + sum(len(u) for u in shard)
            why = train_steps(model, opt, batches, dev, rng, sched, state, log, deadline=tb + seg, cpu_limit=cpu_limit)
            trained_s += time.time() - tb
            if why in ("nonfinite", "cpu_budget"):
                break
            if trained_s >= next_eval - 0.5:
                do_eval("periodic"); next_eval += period
        if why != "nonfinite" and (not evals or evals[-1]["step"] != state["step"]):
            do_eval("final")
        stop.set()
        try:
            while True:
                kind, _, rep = q.get(timeout=5)
                state["stream"] = rep
                if kind == "done":
                    break
        except Exception:
            pass
        proc.join(timeout=20)
        if proc.is_alive():
            proc.terminate()
        summary = {"stop_reason": why, "steps": state["step"], "examples": state["examples"], "tokens": state["tokens"],
                   "train_s": round(trained_s, 1), "wall_s": round(time.time() - t0, 1), "depth_counts": state["depth_counts"],
                   "median_step_s": float(np.median(state["step_times"])), "producer_wait_s": round(state["wait_s"], 1),
                   "shards": state["shards"], "stream": state.get("stream"), "cpu_s_process_and_children": round(cpu_now() - c0, 1),
                   "planned_steps": planned, "final_lr": sched(state["step"]), "n_params": count_parameters(model),
                   "unique_episodes_fetched": state.get("unique_episodes"), "passes_per_shard": CFG["passes_per_shard"]}
        torch.save({"model": model.state_dict(), "model_config": mcfg.__dict__, "step": state["step"],
                    "provenance": {"dataset": "srsi-env-p0-v1", "created_by": "scripts/task5b_train.py", "init": "scratch"}}, OUT / "final.pt")
        (OUT / "p2.json").write_text(json.dumps({"summary": summary, "profile": prof, "train_log": log, "evals": evals}, indent=1, default=float))
        print("DONE", json.dumps(summary, default=float))


if __name__ == "__main__":
    {"p1": stage_p1, "p2": stage_p2}[sys.argv[1]]()
