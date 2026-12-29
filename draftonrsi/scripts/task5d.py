"""Task 5D: conditional execution. One shared backbone, explicit learned operation token.

    .venv/bin/python scripts/task5d.py profile        # step cost (separate ledger)
    .venv/bin/python scripts/task5d.py train STEPS    # training + periodic evaluation (training ledger, 900 GPU-s cap)

Operations (srsi_env.ops semantics): 0 COPY, 1 FLIPH, 2 FLIPV, 3 ROT90 (clockwise; output W x H).
Model: the unchanged 409,030-parameter LoopedReasoner (original recurrence, original positional
encoding) plus ModelConfig(n_ops=4): ONE extra input token per sample whose whole embedding is a
learned vector op_embed[op] (+512 parameters, built in a forked RNG so the shared weights equal
the seed-0 original). The transformations are not implemented in the architecture.

Data: grids with sides H, W ~ U{2..6}, background 0, density U(0.3, 0.8), 1-3 colours from 1..9.
A grid is accepted only if its four outputs are pairwise different. The grid is drawn FIRST and
WITHOUT reference to an operation; operations are then assigned to batch slots in rotation
(8 of each per 32), so the input distribution is identical for every operation and the operation
cannot be inferred from the input. Fresh grids every step; no demonstrations.
Held-out: 128 grids, each evaluated under all four tokens (matched), excluded from training.
Training: canvas 6, loss read at loop 2 only, AdamW (0.9, 0.95) lr 1e-3 (20-step warm-up, then
constant), no weight decay, clip 1.0, the 5B per-example loss, batch 32.
Evaluation every ~5% of training: per-op exact / fg precision / fg recall, complete-group,
token-changed (all 12 ordered pairs) and token-removed conditions, and an output confusion matrix.
"""
import hashlib
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from scripts.task5b_train import loss_per_example  # noqa: E402
from srsi_data.metrics import query_metrics  # noqa: E402
from srsi_env.ops import fliph, flipv, rot90  # noqa: E402
from srsi_model.budget import GPUBudget  # noqa: E402
from srsi_model.data import collate  # noqa: E402
from srsi_model.model import LoopedReasoner, ModelConfig, count_parameters, decode  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "runs5d"
LEDGERS = {"profile": (OUT / "gpu_ledger_profile.json", 120), "train": (OUT / "gpu_ledger_train.json", 900)}
OPS = ["COPY", "FLIPH", "FLIPV", "ROT90"]
FN = [lambda g: g.copy(), fliph, flipv, rot90]
FULL = dict(d_model=128, n_heads=4, d_ffn=512, n_blocks=2, max_loops=16, n_ops=4)
CANVAS, DEPTH, BATCH, LR, WARMUP, CLIP, N_EVAL = 6, 2, 32, 1e-3, 20, 1.0, 128
EXEC = ("exact", "exact_true_dims", "dims", "cell_true_region", "fg_precision", "fg_recall")


def _rng(*key):
    return np.random.default_rng(int.from_bytes(hashlib.sha256("|".join(map(str, ("t5d",) + key)).encode()).digest()[:8], "little"))


def _ghash(g):
    return hashlib.sha1(np.array(g.shape, np.int16).tobytes() + g.astype(np.int8).tobytes()).hexdigest()


def _same(a, b):
    return a.shape == b.shape and np.array_equal(a, b)


def sample_grid(rng, exclude=frozenset()):
    """A grid drawn without reference to any operation; its 4 outputs are pairwise different."""
    while True:
        H, W = int(rng.integers(2, 7)), int(rng.integers(2, 7))
        cols = rng.choice(np.arange(1, 10), size=int(rng.integers(1, 4)), replace=False)
        g = np.where(rng.random((H, W)) < rng.uniform(0.3, 0.8), rng.choice(cols, size=(H, W)), 0).astype(np.int8)
        if not g.any() or _ghash(g) in exclude:
            continue
        outs = [f(g) for f in FN]
        if all(not _same(outs[i], outs[j]) for i in range(4) for j in range(i + 1, 4)):
            return g


def eval_grids(n=N_EVAL):
    rng = _rng("eval"); grids, seen = [], set()
    while len(grids) < n:
        g = sample_grid(rng, frozenset(seen)); seen.add(_ghash(g)); grids.append(g)
    return grids, frozenset(seen)


def train_batch(step, exclude, batch=BATCH):
    """(samples, ops): grids first, then operations assigned to slots in rotation (balanced, independent)."""
    rng = _rng("train", step)
    grids = [sample_grid(rng, exclude) for _ in range(batch)]
    ops = [(i + step) % 4 for i in range(batch)]
    return [(f"t{step}-{i}", 0, (), g, FN[o](g).astype(np.int8)) for i, (g, o) in enumerate(zip(grids, ops))], ops


def build(cfg=None):
    torch.manual_seed(0)
    return LoopedReasoner(ModelConfig(**(cfg or FULL)))


def device():
    return torch.device("mps" if torch.backends.mps.is_available() else "cpu")


def sync(dev):
    if dev.type == "mps":
        torch.mps.synchronize()


@torch.no_grad()
def predict(model, grids, op, dev, depths=(DEPTH,)):
    """{t: [(grid, canvas)]} for every grid with operation token `op` (None = token removed)."""
    was = model.training; model.eval()
    b = collate([(f"e{i}", 0, (), g, None) for i, g in enumerate(grids)], CANVAS, dev, ops=[op] * len(grids))
    outs = model(b, max(depths), read_at=list(depths))
    res = {}
    for t in depths:
        gr, _, _ = decode(*outs[t], CANVAS)
        cv = outs[t][0].argmax(-1).cpu().numpy().astype(np.int8)
        res[t] = list(zip(gr, cv))
    model.train(was)
    return res


def evaluate(model, grids, dev, depth=DEPTH):
    targets = [[FN[a](g) for g in grids] for a in range(4)]
    P = [predict(model, grids, a, dev, (depth,))[depth] for a in range(4)]
    R = predict(model, grids, None, dev, (depth,))[depth]
    n = len(grids)
    per_op, correct = {}, np.zeros((4, n), bool)
    for a in range(4):
        rows = [query_metrics(P[a][i][0], targets[a][i], P[a][i][1], extended=True) for i in range(n)]
        correct[a] = [bool(r["exact"]) for r in rows]
        per_op[OPS[a]] = {k: (float(np.mean([r[k] for r in rows if r[k] is not None])) if any(r[k] is not None for r in rows) else None) for k in EXEC}
    conf = {OPS[a]: {**{OPS[c]: float(np.mean([_same(P[a][i][0], targets[c][i]) for i in range(n)])) for c in range(4)},
                     "none": float(np.mean([not any(_same(P[a][i][0], targets[c][i]) for c in range(4)) for i in range(n)]))} for a in range(4)}
    change = {}
    for a in range(4):
        for b in range(4):
            if a == b:
                continue
            idx = np.where(correct[a])[0]
            change[f"{OPS[a]}->{OPS[b]}"] = {
                "n_original_correct": int(len(idx)),
                "follows_new_token_given_original_correct": float(np.mean([correct[b][i] for i in idx])) if len(idx) else None,
                "output_changed_given_original_correct": float(np.mean([not _same(P[a][i][0], P[b][i][0]) for i in idx])) if len(idx) else None,
                "still_old_op_output": float(np.mean([_same(P[b][i][0], targets[a][i]) for i in range(n)])),
                "follows_new_token_unconditional": float(correct[b].mean())}
    fv = [v["follows_new_token_given_original_correct"] for v in change.values() if v["follows_new_token_given_original_correct"] is not None]
    cv = [v["output_changed_given_original_correct"] for v in change.values() if v["output_changed_given_original_correct"] is not None]
    removed = {**{OPS[c]: float(np.mean([_same(R[i][0], targets[c][i]) for i in range(n)])) for c in range(4)},
               "none": float(np.mean([not any(_same(R[i][0], targets[c][i]) for c in range(4)) for i in range(n)]))}
    return {"per_op": per_op, "complete_group": float(correct.all(0).mean()), "mean_exact": float(correct.mean()),
            "confusion": conf, "token_changed": change,
            "token_changed_summary": {"mean_follows_given_correct": float(np.mean(fv)) if fv else None,
                                      "min_follows_given_correct": float(np.min(fv)) if fv else None,
                                      "mean_output_changed_given_correct": float(np.mean(cv)) if cv else None},
            "token_removed": {"output_matches_op": removed, "exact_vs_assigned_op_mean": float(np.mean([removed[o] for o in OPS]))}}


def grad_groups(model):
    groups = {}
    for n, p in model.named_parameters():
        if p.grad is None:
            continue
        if n.startswith("blocks."):
            b = n.split(".")[1]
            g = f"block{b}_attn" if (".qkv." in n or ".proj." in n) else f"block{b}_ffn" if ".ff" in n else f"block{b}_ln"
        elif n.startswith(("colour", "role", "pair")):
            g = "embeddings"
        else:
            g = n.split(".")[0]
        groups[g] = groups.get(g, 0.0) + float(p.grad.detach().pow(2).sum())
    return {k: v ** 0.5 for k, v in groups.items()}


def stage_profile():
    dev = device(); m = build().to(dev).train(); opt = torch.optim.AdamW(m.parameters(), lr=1e-4)
    _, ex = eval_grids(8)
    ts, gen = [], []
    for s in range(20):
        t0 = time.time(); smp, ops = train_batch(10_000 + s, ex); b = collate(smp, CANVAS, dev, ops=ops); gen.append(time.time() - t0)
        sync(dev); t = time.time()
        loss = loss_per_example(m(b, DEPTH, read_at=[DEPTH])[DEPTH], b)[0]
        opt.zero_grad(); loss.backward(); opt.step(); sync(dev); ts.append(time.time() - t)
    grids, _ = eval_grids()
    sync(dev); t = time.time(); evaluate(m, grids, dev); sync(dev); ev = time.time() - t
    res = {"gpu_step_s_median": float(np.median(ts[3:])), "batch_gen_s_median": float(np.median(gen[3:])), "eval_s": round(ev, 3)}
    print(json.dumps(res)); (OUT / "profile.json").write_text(json.dumps(res, indent=1))


def stage_train(steps):
    dev = device()
    grids, ex = eval_grids()
    model = build().to(dev).train()
    ref = build(dict(FULL, n_ops=0)).state_dict()
    sd = model.state_dict()
    assert all(torch.equal(sd[k].cpu(), ref[k]) for k in ref), "shared initial weights differ from the original model"
    opt = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=0.0, betas=(0.9, 0.95))
    eval_every = max(50, steps // 20)
    save_at = {int(steps * f / 10) for f in range(1, 10)} | {steps}
    log = {"steps": steps, "n_params": count_parameters(model), "n_params_original": count_parameters(build(dict(FULL, n_ops=0))),
           "depth": DEPTH, "canvas": CANVAS, "batch": BATCH, "lr": LR, "n_eval_grids": len(grids), "eval_every": eval_every, "curve": []}
    log["curve"].append({"step": 0, "train_s": 0.0, **evaluate(model, grids, dev)})
    acc, nacc, train_s = {}, 0, 0.0
    sync(dev); t0 = time.time()
    for step in range(1, steps + 1):
        smp, ops = train_batch(step, ex)
        b = collate(smp, CANVAS, dev, ops=ops)
        for g in opt.param_groups:
            g["lr"] = LR * min(1.0, step / WARMUP)
        loss, lc, ls = loss_per_example(model(b, DEPTH, read_at=[DEPTH])[DEPTH], b)
        opt.zero_grad(set_to_none=True); loss.backward()
        if step % 10 == 0:
            for k, v in grad_groups(model).items():
                acc[k] = acc.get(k, 0.0) + v
            nacc += 1
        torch.nn.utils.clip_grad_norm_(model.parameters(), CLIP); opt.step()
        if step % eval_every == 0 or step in save_at:
            sync(dev); train_s += time.time() - t0
            if step % eval_every == 0 or step == steps:
                e = evaluate(model, grids, dev)
                log["curve"].append({"step": step, "train_s": round(train_s, 2), "loss": float(loss), "cell_ce": float(lc), "size_ce": float(ls),
                                     "grad_norm_mean": {k: v / max(1, nacc) for k, v in acc.items()}, **e})
                acc, nacc = {}, 0
                print(json.dumps({"step": step, "train_s": round(train_s, 1), "loss": round(float(loss), 4),
                                  "exact": {o: round(e["per_op"][o]["exact"], 3) for o in OPS}, "group": round(e["complete_group"], 3),
                                  "follow": e["token_changed_summary"]["mean_follows_given_correct"],
                                  "removed": {k: round(v, 2) for k, v in e["token_removed"]["output_matches_op"].items()}}), flush=True)
            if step in save_at:
                torch.save({"model": model.state_dict(), "optimizer": opt.state_dict(), "step": step,
                            "model_config": model.cfg.__dict__, "ops": OPS}, OUT / "ckpt" / f"step{step:06d}.pt")
            (OUT / "train.json").write_text(json.dumps(log, indent=1))
            sync(dev); t0 = time.time()
    log["train_s"] = round(train_s, 2)
    log["final_by_depth"] = {str(t): {o: v["exact"] for o, v in evaluate(model, grids, dev, t)["per_op"].items()} for t in (1, 2, 4)}
    (OUT / "train.json").write_text(json.dumps(log, indent=1))


if __name__ == "__main__":
    (OUT / "ckpt").mkdir(parents=True, exist_ok=True)
    stage = sys.argv[1]
    ledger, cap = LEDGERS[stage]
    with GPUBudget(ledger, cap, f"task5d:{stage}"):
        stage_profile() if stage == "profile" else stage_train(int(sys.argv[2]))
