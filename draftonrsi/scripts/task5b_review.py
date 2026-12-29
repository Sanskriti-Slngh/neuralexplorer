"""Diagnostics requested by the independent review of Task 5B (commit 0dd8120). CPU only.

    .venv/bin/python scripts/task5b_review.py p1fix    # P1 re-scored with the order fix + execution metrics
    .venv/bin/python scripts/task5b_review.py exec     # controlled execution probe over the saved checkpoints
    .venv/bin/python scripts/task5b_review.py loops    # recurrent-state audit (norms, changes per loop)
    .venv/bin/python scripts/task5b_review.py ladder   # tiny overfit ladder (trainability; CPU, capped)

Data: training-distribution episodes from srsi_env.stream (fresh seeds, dev / eval episodes and
queries excluded by public hashes). Dev and the sealed eval pool are NOT scored here. No model
input carries targets or metadata; metadata (op type) is used only to group results.
All stages share one CPU ledger (runs5b_review/cpu_ledger.json, 900 CPU-s cap); no GPU is used.
"""
import hashlib
import json
import sys
import time
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from scripts.task5b_train import exact_on, loss_per_example, pack_units  # noqa: E402
from srsi_env import sample as SM  # noqa: E402
from srsi_env.build import ep_hash  # noqa: E402
from srsi_env.stream import Stream, q_hash  # noqa: E402
from srsi_model.budget import CPUBudget  # noqa: E402
from srsi_model.data import collate, token_budget_batches  # noqa: E402
from srsi_model.diagnostics import loop_trace, mean_metric, per_sample_metrics  # noqa: E402
from srsi_model.model import LoopedReasoner, ModelConfig  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data" / "env_p0_v1"
RUNS = ROOT / "runs5b"
OUT = ROOT / "runs5b_review"
CPU_LEDGER, CPU_CAP = OUT / "cpu_ledger.json", 900
DEV = torch.device("cpu")
ALL_DEPTHS = list(range(1, 17))
DEPTHS = [1, 2, 4, 8, 16]
CKPTS = ["init", "ckpt_step2378", "ckpt_step4802", "ckpt_step7162", "ckpt_step9460", "p1_overfit"]
KEYS = ("exact", "dims", "exact_true_dims", "cell_pred", "cell_true_region", "bg_frac", "bg_acc",
        "fg_precision", "fg_recall", "fg_detect_prec", "fg_detect_rec")
torch.set_num_threads(4)


def op_of(prog):
    t = prog[0]
    return "RECOL" if isinstance(t, tuple) else t


def load(name):
    torch.manual_seed(0)
    if name == "init":            # exactly the P1 / P2 initialisation (make_model: seed 0)
        return LoopedReasoner(ModelConfig(d_model=128, n_heads=4, d_ffn=512, n_blocks=2, max_loops=16)).to(DEV).eval()
    ck = torch.load(RUNS / f"{name}.pt", map_location="cpu", weights_only=False)
    cfg = dict(ck["model_config"]); cfg["checkpoint_loops"] = False
    m = LoopedReasoner(ModelConfig(**cfg)); m.load_state_dict(ck["model"])
    return m.to(DEV).eval()


def controlled_singles(seed_offset, per_op):
    """per_op fresh single-op episodes for each op type (same acceptance and exclusions as the stream)."""
    st = Stream(DATA, seed_offset=seed_offset)
    out = []
    for op in SM.OPTYPES:
        k, n = 0, 0
        while n < per_op:
            k += 1
            rng = np.random.default_rng(int.from_bytes(hashlib.sha256(f"review5b|{seed_offset}|{op}|{k}".encode()).digest()[:8], "little"))
            ms, _ = st._single(rng, op)
            if ms is None:
                continue
            m = ms[0]
            h = ep_hash(m["demos"], m["query"])
            if h in st.ex_eps or h in st.seen or q_hash(m["query"]) in st.ex_q:
                continue
            st.seen.add(h)
            out.append(((f"c{seed_offset}-{op}-{n}", 0, tuple(m["demos"]), m["query"], m["answer"]), op))
            n += 1
    return [s for s, _ in out], [o for _, o in out]


def baselines(samples):
    """Model-free references on the true-dimension region: all-background, and copy-the-query."""
    from srsi_data.metrics import query_metrics
    rows = []
    for s in samples:
        q, t = s[3], s[4]
        bg = query_metrics(np.zeros_like(t), t, np.zeros((10, 10), np.int8), extended=True)
        c = np.zeros((10, 10), np.int8); c[:q.shape[0], :q.shape[1]] = q
        cp = query_metrics(q, t, c, extended=True)
        rows.append({"allbg_cell_true_region": bg["cell_true_region"], "copy_exact": float(cp["exact"]),
                     "copy_cell_true_region": cp["cell_true_region"]})
    return {k: float(np.mean([r[k] for r in rows])) for k in rows[0]}


def summarise_rows(rows):
    return {k: mean_metric(rows, k) for k in KEYS}


@torch.no_grad()
def copy_similarity(model, samples, depths):
    """Does the model copy its input? Per sample: fraction of the query region reproduced unchanged
    (copy_query_match) and the colour-correct recall of the QUERY's foreground (query_fg_recall);
    compare with fg_recall against the target."""
    from srsi_data.metrics import execution_metrics
    out = {t: [None] * len(samples) for t in depths}
    for b in token_budget_batches(samples, 10, 8192):
        batch = collate([(*samples[i][:4], None) for i in b], 10, DEV, dim_aware=model.cfg.dim_aware)
        outs = model(batch, max(depths), read_at=depths)
        for t in depths:
            cv = outs[t][0].argmax(-1).numpy()
            for j, i in enumerate(b):
                q = samples[i][3]
                out[t][i] = {"copy_query_match": float((cv[j, :q.shape[0], :q.shape[1]] == q).mean()),
                             "query_fg_recall": execution_metrics(q, cv[j])["fg_recall"]}
    return out


@torch.no_grad()
def loss_by_depth(model, samples, depths):
    """Mean per-example training loss (the 5B objective) on `samples` when read at each depth."""
    tot = {t: [0.0, 0.0] for t in depths}; n = 0
    for b in token_budget_batches(samples, 10, 8192):
        batch = collate([samples[i] for i in b], 10, DEV, dim_aware=model.cfg.dim_aware)
        outs = model(batch, max(depths), read_at=depths)
        for t in depths:
            _, c, s = loss_per_example(outs[t], batch)
            tot[t][0] += float(c) * len(b); tot[t][1] += float(s) * len(b)
        n += len(b)
    return {t: {"cell_ce": v[0] / n, "size_ce": v[1] / n} for t, v in tot.items()}


# ---------------------------------------------------------------- stages
def stage_p1fix():
    p1 = json.loads((RUNS / "p1.json").read_text())
    st = Stream(DATA, seed_offset=1)                      # exactly the stage_p1 construction
    units, metas = [], []
    while sum(len(u) for u in units) < 256:
        u, m = st.next_unit(); units.append(u); metas.append(m)
    samples = [s for u in units for s in u]
    gi = [i for i, u in enumerate(units) for _ in u]
    rebuilt = {"n_episodes": len(samples), "n_units": len(units), "unit_kinds": dict(st.report()["episodes_by_kind"])}
    assert rebuilt == {k: p1[k] for k in rebuilt}, (rebuilt, {k: p1[k] for k in rebuilt})
    model = load("p1_overfit")
    ex = exact_on(model, samples, DEV, depths=ALL_DEPTHS)
    ps = per_sample_metrics(model, samples, DEV, ALL_DEPTHS, 8192)
    assert all(float(ps[t][i]["exact"]) == ex[t][i] for t in ALL_DEPTHS for i in range(len(samples)))
    kind = [metas[g]["kind"] for g in gi]
    op = [op_of(metas[g]["programs"][k]) for g, u in zip(range(len(units)), units) for k in range(len(u))]
    res = {"rebuilt_matches_p1_json": True, "by_depth": {}}
    for t in ALL_DEPTHS:
        r = {"all": summarise_rows(ps[t])}
        for kd in ("single", "contrastive", "pairing"):
            idx = [i for i in range(len(samples)) if kind[i] == kd]
            r[kd] = summarise_rows([ps[t][i] for i in idx])
            if kd != "single":
                gs = sorted({gi[i] for i in idx})
                r[kd]["complete_group"] = float(np.mean([all(ex[t][i] for i in range(len(samples)) if gi[i] == g) for g in gs]))
        for o in SM.OPTYPES:
            idx = [i for i in range(len(samples)) if kind[i] == "single" and op[i] == o]
            r[f"single_op:{o}"] = {"n": len(idx), **summarise_rows([ps[t][i] for i in idx])}
        res["by_depth"][str(t)] = r
    res["loss_by_depth"] = {str(k): v for k, v in loss_by_depth(model, samples, ALL_DEPTHS).items()}
    res["baselines"] = baselines(samples)
    prng = __import__("random").Random(0)
    nb = len(pack_units(units, 8192, prng))
    log = p1["log"]
    res["training"] = {"steps": p1["steps"], "batches_per_pass": nb, "passes": p1["steps"] / nb,
                       "updates_per_depth_mean": p1["steps"] / 16,
                       "logged_steps_clipped_frac": float(np.mean([r["grad_norm"] > 1.0 for r in log])),
                       "logged_grad_norm_median": float(np.median([r["grad_norm"] for r in log])),
                       "loss_last5": [round(r["loss"], 3) for r in log[-5:]], "cell_loss_last5": [round(r["cell_loss"], 3) for r in log[-5:]]}
    res["p1_json_reported_group_metrics"] = {k: p1[k] for k in ("complete_group_accuracy_best_depth", "exact16_complete_group", "best_depth")}
    (OUT / "p1_corrected.json").write_text(json.dumps(res, indent=1))
    a = res["by_depth"]["16"]
    print(json.dumps({"exact@16": a["all"]["exact"], "exact_true_dims@16": a["all"]["exact_true_dims"],
                      "cell_true_region": a["all"]["cell_true_region"], "bg_frac": a["all"]["bg_frac"],
                      "fg_recall": a["all"]["fg_recall"], "training": res["training"]}, indent=1))


def stage_exec():
    samples, ops = controlled_singles(77, 32)
    res = {"n_per_op": 32, "seed_offset": 77, "baselines": {}, "checkpoints": {}}
    for o in SM.OPTYPES:
        res["baselines"][o] = baselines([s for s, oo in zip(samples, ops) if oo == o])
    for name in CKPTS:
        model = load(name)
        ps = per_sample_metrics(model, samples, DEV, DEPTHS, 8192)
        cs = copy_similarity(model, samples, DEPTHS)
        r = {}
        for t in DEPTHS:
            r[str(t)] = {"all": summarise_rows(ps[t])}
            for o in SM.OPTYPES:
                idx = [i for i, oo in enumerate(ops) if oo == o]
                r[str(t)][o] = {**summarise_rows([ps[t][i] for i in idx]), **{k: mean_metric([cs[t][i] for i in idx], k) for k in ("copy_query_match", "query_fg_recall")}}
        res["checkpoints"][name] = r
        print(name, json.dumps({o: {k: round(v, 3) for k, v in r["16"][o].items() if k in ("exact", "exact_true_dims", "cell_true_region", "bg_frac", "fg_recall", "fg_detect_rec", "copy_query_match", "query_fg_recall") and v is not None} for o in SM.OPTYPES}), flush=True)
    (OUT / "exec_probe.json").write_text(json.dumps(res, indent=1))


def stage_loops():
    samples, ops = controlled_singles(78, 8)              # 48 episodes, 8 per op
    res = {"n": len(samples), "checkpoints": {}}
    for name in ["init", "p1_overfit", "ckpt_step2378", "ckpt_step9460"]:
        model = load(name)
        acc = []
        for b in token_budget_batches(samples, 10, 8192):
            batch = collate([(*samples[i][:4], None) for i in b], 10, DEV, dim_aware=model.cfg.dim_aware)
            rows, _ = loop_trace(model, batch, 16)
            acc.append((len(b), rows))
        w = np.array([n for n, _ in acc], float); w /= w.sum()

        def avg(get):
            v = [get(rows) for _, rows in acc]
            return None if any(x is None for x in v) else float(np.dot(w, v))
        out = []
        for t in range(16):
            row = {"loop": t + 1}
            for g in acc[0][1][t]:
                if g == "loop":
                    continue
                if g == "readout_change":
                    row[g] = avg(lambda rows: rows[t]["readout_change"]); continue
                row[g] = {k: avg(lambda rows, k=k, g=g: rows[t][g][k]) for k in acc[0][1][t][g]}
            out.append(row)
        res["checkpoints"][name] = out
        a = out
        print(name, " ".join(f"t{r['loop']}:|h|={r['all']['h_norm']:.1f},|x|/|h-1|={r['all'].get('x_over_hprev') or 0:.3f},dh={r['all'].get('dh_rel') or 0:.3f}" for r in a[::3]), flush=True)
    (OUT / "loop_audit.json").write_text(json.dumps(res, indent=1))


def stage_ladder():
    """Tiny overfit ladder: can the unchanged model memorise a handful of fixed episodes?
    Full-batch AdamW, no weight decay, 5B objective. Runs differ in ONE factor each."""
    six, ops6 = controlled_singles(55, 1)                 # one episode per op type
    t24, ops24 = controlled_singles(56, 4)                # four per op type
    runs = [("A_6ep_depth8_lr1e-3", six, ops6, 8, 1e-3),
            ("B_6ep_uniformdepth_lr1e-3", six, ops6, None, 1e-3),
            ("C_6ep_depth8_lr3e-3", six, ops6, 8, 3e-3),
            ("D_24ep_depth8_lr1e-3", t24, ops24, 8, 1e-3)]
    max_steps, eval_every, run_cpu_cap = 400, 50, 150
    torch.set_num_threads(2)
    res = {"max_steps": max_steps, "runs": {}}
    import resource

    def cpu():
        s = resource.getrusage(resource.RUSAGE_SELF); return s.ru_utime + s.ru_stime
    for name, samples, ops, depth, lr in runs:
        torch.manual_seed(0); np.random.seed(0)
        model = LoopedReasoner(ModelConfig(d_model=128, n_heads=4, d_ffn=512, n_blocks=2, max_loops=16)).train()
        opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.0, betas=(0.9, 0.95))
        rng = np.random.default_rng(0)
        batch = collate(samples, 10, DEV, dim_aware=model.cfg.dim_aware)
        log, c0, t0 = [], cpu(), time.time()
        stop = "max_steps"
        for step in range(1, max_steps + 1):
            d = depth or int(rng.integers(1, 17))
            sched = lr * min(1.0, step / 20)
            for g in opt.param_groups:
                g["lr"] = sched
            loss, lc, ls = loss_per_example(model(batch, d, read_at=[d])[d], batch)
            opt.zero_grad(set_to_none=True); loss.backward()
            gn = float(torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)); opt.step()
            if step % eval_every == 0 or step == 1:
                ex = exact_on(model, samples, DEV, depths=DEPTHS, max_tokens=8192)
                e = {"step": step, "loss": float(loss), "cell_ce": float(lc), "size_ce": float(ls), "grad_norm": gn,
                     "exact": {t: float(np.mean(v)) for t, v in ex.items()},
                     "exact_by_op@train_depth": {o: float(np.mean([ex[depth or 16][i] for i, oo in enumerate(ops) if oo == o])) for o in SM.OPTYPES},
                     "cpu_s": round(cpu() - c0, 1)}
                log.append(e); print(name, json.dumps(e), flush=True)
                if e["exact"][depth or 16] == 1.0:
                    stop = "memorised"; break
            if cpu() - c0 > run_cpu_cap:
                stop = "cpu_cap"; break
        ps = per_sample_metrics(model, samples, DEV, DEPTHS, 8192)
        t = depth or 16
        res["runs"][name] = {"n_episodes": len(samples), "depth": depth or "U{1..16}", "lr": lr, "stop": stop, "steps": step,
                             "wall_s": round(time.time() - t0, 1), "cpu_s": round(cpu() - c0, 1), "log": log,
                             "final_by_op": {o: summarise_rows([ps[t][i] for i, oo in enumerate(ops) if oo == o]) for o in SM.OPTYPES}}
        (OUT / "overfit_ladder.json").write_text(json.dumps(res, indent=1))


if __name__ == "__main__":
    OUT.mkdir(exist_ok=True)
    stage = sys.argv[1]
    with CPUBudget(CPU_LEDGER, CPU_CAP, f"review5b:{stage}"):
        {"p1fix": stage_p1fix, "exec": stage_exec, "loops": stage_loops, "ladder": stage_ladder}[stage]()
