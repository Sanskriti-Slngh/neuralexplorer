"""Controlled execution comparison: original vs dimension-aware backbone (Task 5B review, round 2).

    .venv/bin/python scripts/task5b_controlled.py time          # cost of a few steps per model (sets the step count)
    .venv/bin/python scripts/task5b_controlled.py run STEPS     # all 4 tasks x {original, dim_aware}

Isolated execution only: each dataset applies ONE fixed operation, and samples carry NO
demonstrations, so no demonstration-based rule selection is needed or possible:
    copy          output = query                    sides H, W ~ U{2..6}
    fliph_fixed   output = FLIPH(query)             H = W = 6
    fliph_var     output = FLIPH(query)             H, W ~ U{2..6}
    rot90_var     output = ROT90(query) (clockwise) H, W ~ U{2..6}   (output W x H)
Operations are srsi_env.ops (the environment's exact semantics). Grids: background 0, density
U(0.3, 0.8), 1-3 colours from 1..9; for flips / rotations, grids the operation leaves unchanged
are rejected (so copying the input is never correct there). Fresh training batches every step;
a fixed held-out evaluation set (128) whose grids are excluded from training.

Pairing: both models are built from torch seed 0. The dim-aware model's extra projection is
built in a forked RNG (srsi_model.model), so all shared parameters start identical (asserted);
both see the identical batch sequence. Only the extent encoding differs (+16,384 parameters).
Objective: the 5B per-example loss, supervised at a fixed loop depth. AdamW (0.9, 0.95), lr 1e-3,
20-step warm-up, no weight decay, clip 1.0. Logged: loss, held-out execution metrics, and
pre-clip gradient norms per parameter group (attention per block, FFN, embeddings, extent, heads).
CPU only; shared ledger runs5b_review/cpu_ledger.json (900 CPU-s cap). No dev / eval data.
"""
import hashlib
import json
import resource
import sys
import time
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from scripts.task5b_train import exact_on, loss_per_example  # noqa: E402
from srsi_env.ops import fliph, rot90  # noqa: E402
from srsi_model.budget import CPUBudget  # noqa: E402
from srsi_model.data import collate  # noqa: E402
from srsi_model.diagnostics import mean_metric, per_sample_metrics  # noqa: E402
from srsi_model.model import LoopedReasoner, ModelConfig, count_parameters  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "runs5b_review"
CPU_LEDGER, CPU_CAP = OUT / "cpu_ledger.json", 900
CANVAS, DEPTH, BATCH, EVAL_N = 6, 2, 32, 128
FULL = dict(d_model=128, n_heads=4, d_ffn=512, n_blocks=2, max_loops=16)
TASKS = {
    "copy": (lambda g: g.copy(), None),
    "fliph_fixed": (fliph, (6, 6)),
    "fliph_var": (fliph, None),
    "rot90_var": (rot90, None),
}
EVAL_KEYS = ("exact", "exact_true_dims", "dims", "cell_true_region", "bg_frac", "fg_precision", "fg_recall")


def _rng(*key):
    return np.random.default_rng(int.from_bytes(hashlib.sha256("|".join(map(str, ("ctrl5b",) + key)).encode()).digest()[:8], "little"))


def _ghash(g):
    return hashlib.sha1(np.array(g.shape, np.int16).tobytes() + g.astype(np.int8).tobytes()).hexdigest()


def sample_task(task, rng, exclude=frozenset()):
    op, fixed = TASKS[task]
    while True:
        H, W = fixed or (int(rng.integers(2, 7)), int(rng.integers(2, 7)))
        cols = rng.choice(np.arange(1, 10), size=int(rng.integers(1, 4)), replace=False)
        g = np.where(rng.random((H, W)) < rng.uniform(0.3, 0.8), rng.choice(cols, size=(H, W)), 0).astype(np.int8)
        if not g.any():
            continue
        y = op(g)
        if task != "copy" and y.shape == g.shape and np.array_equal(y, g):
            continue
        if _ghash(g) in exclude:
            continue
        return g, y.astype(np.int8)


def eval_set(task, n=EVAL_N):
    rng = _rng(task, "eval"); out, seen = [], set()
    while len(out) < n:
        g, y = sample_task(task, rng, exclude=seen)
        seen.add(_ghash(g)); out.append((f"{task}-e{len(out)}", 0, (), g, y))
    return out, frozenset(seen)


def train_batch(task, step, exclude, batch=BATCH):
    rng = _rng(task, "train", step)
    return [(f"{task}-t{step}-{i}", 0, (), *sample_task(task, rng, exclude)) for i in range(batch)]


def build(dim_aware, cfg=None):
    torch.manual_seed(0)
    return LoopedReasoner(ModelConfig(**{**(cfg or FULL), "dim_aware": dim_aware}))


def grad_groups(model):
    """Pre-clip gradient L2 norm per parameter group."""
    groups = {}
    for n, p in model.named_parameters():
        if p.grad is None:
            continue
        if n.startswith("blocks."):
            b = n.split(".")[1]
            g = f"block{b}_attn" if (".qkv." in n or ".proj." in n) else f"block{b}_ffn" if ".ff" in n else f"block{b}_ln"
        elif n.startswith(("colour", "role", "pair")):
            g = "embeddings"
        elif n.startswith("extent"):
            g = "extent"
        elif n.startswith(("cell_head", "h_head", "w_head", "ln_f")):
            g = n.split(".")[0]
        else:
            g = "other"
        groups[g] = groups.get(g, 0.0) + float(p.grad.detach().pow(2).sum())
    return {k: v ** 0.5 for k, v in groups.items()}


def cpu():
    s = resource.getrusage(resource.RUSAGE_SELF); return s.ru_utime + s.ru_stime


def evaluate(model, ev):
    ps = per_sample_metrics(model, ev, "cpu", [DEPTH], 8192, canvas_side=CANVAS)[DEPTH]
    return {k: mean_metric(ps, k) for k in EVAL_KEYS}


def run_one(task, dim_aware, steps, eval_every=50, cfg=None, batch=BATCH, eval_n=EVAL_N, lr=1e-3, cpu_cap=None, ref_state=None):
    """Train one model on one isolated-execution task; returns the log. Deterministic given arguments."""
    model = build(dim_aware, cfg).train()
    if ref_state is not None:                               # paired start: shared weights identical
        sd = model.state_dict()
        assert set(sd) - set(ref_state) <= {"extent.weight"}
        assert all(torch.equal(sd[k], ref_state[k]) for k in ref_state)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.0, betas=(0.9, 0.95))
    ev, ex_hash = eval_set(task, eval_n)
    log = {"task": task, "dim_aware": dim_aware, "n_params": count_parameters(model), "depth": DEPTH, "canvas": CANVAS,
           "batch": batch, "steps_planned": steps, "curve": []}
    acc, nacc, c0, t0 = {}, 0, cpu(), time.time()
    log["curve"].append({"step": 0, **evaluate(model, ev)})
    stop = "steps"
    for step in range(1, steps + 1):
        b = collate(train_batch(task, step, ex_hash, batch), CANVAS, "cpu", dim_aware=model.cfg.dim_aware)
        for g in opt.param_groups:
            g["lr"] = lr * min(1.0, step / 20)
        loss, lc, ls = loss_per_example(model(b, DEPTH, read_at=[DEPTH])[DEPTH], b)
        opt.zero_grad(set_to_none=True); loss.backward()
        for k, v in grad_groups(model).items():
            acc[k] = acc.get(k, 0.0) + v
        nacc += 1
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0); opt.step()
        if step % eval_every == 0 or step == steps:
            row = {"step": step, "loss": float(loss), "cell_ce": float(lc), "size_ce": float(ls),
                   "grad_norm_mean": {k: v / nacc for k, v in acc.items()}, **evaluate(model, ev), "cpu_s": round(cpu() - c0, 1)}
            log["curve"].append(row); acc, nacc = {}, 0
            print(json.dumps({"task": task, "dim_aware": dim_aware, **{k: (round(v, 3) if isinstance(v, float) else v) for k, v in row.items() if k != "grad_norm_mean"}}), flush=True)
        if cpu_cap and cpu() - c0 > cpu_cap:
            stop = "cpu_cap"; break
    log.update({"stop": stop, "steps": step, "cpu_s": round(cpu() - c0, 1), "wall_s": round(time.time() - t0, 1),
                "final_exact_all_depths": {t: float(np.mean(v)) for t, v in exact_on(model, ev, "cpu", depths=[1, 2, 4], max_tokens=8192, canvas_side=CANVAS).items()}})
    log["model"] = model
    return log


def stage_time():
    res = {}
    for da in (False, True):
        for task in ("fliph_var", "rot90_var"):
            m = build(da).train(); opt = torch.optim.AdamW(m.parameters(), lr=1e-3)
            _, ex = eval_set(task, 8)
            c0 = cpu()
            for s in range(1, 6):
                b = collate(train_batch(task, 10_000 + s, ex), CANVAS, "cpu", dim_aware=m.cfg.dim_aware)
                loss = loss_per_example(m(b, DEPTH, read_at=[DEPTH])[DEPTH], b)[0]
                opt.zero_grad(); loss.backward(); opt.step()
            res[f"{task}|dim_aware={da}"] = round((cpu() - c0) / 5, 3)
    print(json.dumps(res)); (OUT / "controlled_timing.json").write_text(json.dumps(res, indent=1))


def stage_run(steps):
    ref = build(False).state_dict()
    out = {"steps": steps, "depth": DEPTH, "canvas": CANVAS, "batch": BATCH, "eval_n": EVAL_N,
           "n_params": {"original": count_parameters(build(False)), "dim_aware": count_parameters(build(True))}, "runs": {}}
    out["n_params"]["difference"] = out["n_params"]["dim_aware"] - out["n_params"]["original"]
    for task in TASKS:
        for da in (False, True):
            r = run_one(task, da, steps, ref_state=ref, cpu_cap=None)
            r.pop("model")
            out["runs"][f"{task}|{'dim_aware' if da else 'original'}"] = r
            (OUT / "controlled_comparison.json").write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    OUT.mkdir(exist_ok=True)
    torch.set_num_threads(1)
    stage = sys.argv[1]
    with CPUBudget(CPU_LEDGER, CPU_CAP, f"review5b:controlled_{stage}"):
        stage_time() if stage == "time" else stage_run(int(sys.argv[2]))
