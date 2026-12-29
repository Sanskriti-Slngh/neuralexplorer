"""Task 5D-R: repair and evaluate recurrent computation (variants A original / B norm / C gated).

    .venv/bin/python scripts/task5dr.py profile          # step cost per variant (separate ledger)
    .venv/bin/python scripts/task5dr.py competence       # isolated execution, 4 tasks x 3 variants (training ledger)
    .venv/bin/python scripts/task5dr.py flood STEPS      # multi-step flood fill, 3 variants, STEPS each (training ledger)
    .venv/bin/python scripts/task5dr.py analyse          # loop-wise metrics, gradients, latency (analysis ledger)

Stage 1, basic execution (unchanged from the Task 5B review, scripts/task5b_controlled.py): copy,
FLIPH 6x6, FLIPH variable, ROT90 variable; no demonstrations; canvas 6; supervision at loop 2;
600 steps of 32 fresh grids; AdamW (0.9, 0.95) lr 1e-3, 20-step warm-up, no weight decay, clip 1.0.

Stage 2, multi-step computation: FLOOD FILL. A grid (sides 3-6) holds walls (colour 5) and one seed
(colour 2); the output turns every background cell 4-connected to the seed into colour 2. It is the
fixed point of a one-cell spreading step, so its composition depth is the seed's largest geodesic
distance d to a filled cell (difficulty). Training batches are stratified over the bins
d = 1-2, 3-4, 5-6, 7-8, >= 9 (equal shares); held-out 64 per bin, excluded from training.
Supervision at loop 8 only (all variants); evaluated at loops 1, 2, 4, 8, 16. No loop is tied to
a spreading step. No demonstrations, no conditioning token.

Matched across variants: torch seed 0 with identical shared initial weights (asserted), identical
batch sequence, optimiser, schedule, supervision depth and steps. Matched compute: training wall
time is logged with every evaluation, so variants can also be compared at equal training time.
All runs: Apple M5 GPU (MPS); GPU wall time ledgers: profile / training (900 s cap) / analysis.
No ARC data, no dev or sealed evaluation data, no generator, no verifier, no recursive updates.
"""
import hashlib
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from scripts.task5b_controlled import TASKS as ISO_TASKS  # noqa: E402
from scripts.task5b_controlled import eval_set as iso_eval_set  # noqa: E402
from scripts.task5b_controlled import train_batch as iso_train_batch  # noqa: E402
from scripts.task5b_train import loss_per_example  # noqa: E402
from srsi_data.metrics import query_metrics  # noqa: E402
from srsi_model.budget import GPUBudget  # noqa: E402
from srsi_model.data import collate, token_budget_batches  # noqa: E402
from srsi_model.diagnostics import loop_trace, mean_metric  # noqa: E402
from srsi_model.model import RECURRENCES, LoopedReasoner, ModelConfig, count_parameters, decode  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "runs5dr"
LEDGERS = {"profile": (OUT / "gpu_ledger_profile.json", 120), "train": (OUT / "gpu_ledger_train.json", 900),
           "analysis": (OUT / "gpu_ledger_analysis.json", 300)}
FULL = dict(d_model=128, n_heads=4, d_ffn=512, n_blocks=2, max_loops=16)
CANVAS, BATCH, LR, WARMUP, CLIP = 6, 32, 1e-3, 20, 1.0
ISO_DEPTH, ISO_STEPS = 2, 600
FLOOD_DEPTH = 8
DEPTHS = [1, 2, 4, 8, 16]
BINS = [(1, 2), (3, 4), (5, 6), (7, 8), (9, 99)]
WALL, SEED_C, FILL = 5, 2, 2
KEYS = ("exact", "exact_true_dims", "dims", "cell_true_region", "bg_frac", "fg_precision", "fg_recall")


def device():
    return torch.device("mps" if torch.backends.mps.is_available() else "cpu")


def sync(dev):
    if dev.type == "mps":
        torch.mps.synchronize()


def _rng(*key):
    return np.random.default_rng(int.from_bytes(hashlib.sha256("|".join(map(str, ("t5dr",) + key)).encode()).digest()[:8], "little"))


def _ghash(g):
    return hashlib.sha1(np.array(g.shape, np.int16).tobytes() + g.astype(np.int8).tobytes()).hexdigest()


# ---------------------------------------------------------------- flood fill
def flood(g):
    """(output, difficulty): fill the background component of the seed; difficulty = max BFS distance."""
    H, W = g.shape
    (r, c), = np.argwhere(g == SEED_C)
    dist = -np.ones((H, W), int); dist[r, c] = 0; q = [(r, c)]
    for a, b in q:
        for da, db in ((1, 0), (-1, 0), (0, 1), (0, -1)):
            x, y = a + da, b + db
            if 0 <= x < H and 0 <= y < W and g[x, y] == 0 and dist[x, y] < 0:
                dist[x, y] = dist[a, b] + 1; q.append((x, y))
    out = g.copy(); out[(dist > 0)] = FILL
    return out, int(dist.max())


def bin_of(d):
    return next(i for i, (lo, hi) in enumerate(BINS) if lo <= d <= hi)


def sample_flood(rng, b, exclude=frozenset()):
    lo, hi = BINS[b]
    while True:
        H, W = int(rng.integers(3, 7)), int(rng.integers(3, 7))
        g = np.where(rng.random((H, W)) < rng.uniform(0.15, 0.5), WALL, 0).astype(np.int8)
        free = np.argwhere(g == 0)
        if len(free) < 2:
            continue
        r, c = free[rng.integers(len(free))]; g[r, c] = SEED_C
        y, d = flood(g)
        if lo <= d <= hi and _ghash(g) not in exclude:
            return g, y.astype(np.int8), d


def flood_eval_set(per_bin=64):
    rng = _rng("flood", "eval"); out, diff, seen = [], [], set()
    for b in range(len(BINS)):
        for k in range(per_bin):
            g, y, d = sample_flood(rng, b, exclude=seen)
            seen.add(_ghash(g)); out.append((f"fl-e{b}-{k}", 0, (), g, y)); diff.append(d)
    return out, diff, frozenset(seen)


def flood_train_batch(step, exclude, batch=BATCH):
    rng = _rng("flood", "train", step)
    return [(f"fl-t{step}-{i}", 0, (), *sample_flood(rng, i % len(BINS), exclude)[:2]) for i in range(batch)]


# ---------------------------------------------------------------- model, gradients, evaluation
def build(variant, cfg=None):
    torch.manual_seed(0)
    return LoopedReasoner(ModelConfig(**{**(cfg or FULL), "recurrence": variant}))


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


@torch.no_grad()
def predict(model, samples, depths, dev):
    """{t: [(grid, metrics)]} in sample order. Targets never enter the batch."""
    was = model.training; model.eval()
    out = {t: [None] * len(samples) for t in depths}
    for b in token_budget_batches(samples, CANVAS, 16384, max_batch=256):
        batch = collate([(*samples[i][:4], None) for i in b], CANVAS, dev, dim_aware=model.cfg.dim_aware)
        outs = model(batch, max(depths), read_at=depths)
        for t in depths:
            grids, _, _ = decode(*outs[t], CANVAS)
            canv = outs[t][0].argmax(-1).cpu().numpy().astype(np.int8)
            for j, i in enumerate(b):
                out[t][i] = (grids[j], query_metrics(grids[j], samples[i][4], canv[j], extended=True))
    model.train(was)
    return out


def summary(rows):
    return {k: mean_metric(rows, k) for k in KEYS}


def depth_report(pred, diff=None):
    """Exact by depth (and difficulty bin), transitions and prediction changes between measured loops."""
    ts = sorted(pred)
    rep = {"by_depth": {str(t): summary([m for _, m in pred[t]]) for t in ts}}
    if diff is not None:
        rep["exact_by_bin"] = {str(t): {f"{lo}-{hi}": float(np.mean([pred[t][i][1]["exact"] for i, d in enumerate(diff) if lo <= d <= hi]))
                                        for lo, hi in BINS} for t in ts}
    tr = {}
    for a, b in zip(ts, ts[1:]):
        ea = np.array([m["exact"] for _, m in pred[a]]); eb = np.array([m["exact"] for _, m in pred[b]])
        ch = np.array([not (ga.shape == gb.shape and np.array_equal(ga, gb)) for (ga, _), (gb, _) in zip(pred[a], pred[b])])
        tr[f"{a}->{b}"] = {"wrong_to_correct": float((~ea & eb).mean()), "correct_to_wrong": float((ea & ~eb).mean()),
                           "prediction_changed": float(ch.mean())}
    rep["transitions"] = tr
    return rep


def train(variant, name, batch_fn, steps, depth, eval_fn, dev, ckpt_dir, save_at=(), eval_every=50, ref=None):
    model = build(variant).to(dev).train()
    if ref is not None:
        sd = model.state_dict()
        assert all(torch.equal(sd[k].cpu(), ref[k]) for k in ref), "shared initial weights differ"
    opt = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=0.0, betas=(0.9, 0.95))
    log = {"variant": variant, "name": name, "n_params": count_parameters(model), "depth": depth, "steps": steps, "curve": []}
    acc, nacc, train_s = {}, 0, 0.0
    log["curve"].append({"step": 0, "train_s": 0.0, **eval_fn(model)})
    sync(dev); t0 = time.time()
    for step in range(1, steps + 1):
        b = collate(batch_fn(step), CANVAS, dev, dim_aware=model.cfg.dim_aware)
        for g in opt.param_groups:
            g["lr"] = LR * min(1.0, step / WARMUP)
        loss, lc, ls = loss_per_example(model(b, depth, read_at=[depth])[depth], b)
        opt.zero_grad(set_to_none=True); loss.backward()
        if step % 10 == 0 or step <= 3:                  # gradient norms sampled every 10 steps (each costs a sync)
            for k, v in grad_groups(model).items():
                acc[k] = acc.get(k, 0.0) + v
            nacc += 1
        torch.nn.utils.clip_grad_norm_(model.parameters(), CLIP); opt.step()
        if step % eval_every == 0 or step == steps or step in save_at:
            sync(dev); train_s += time.time() - t0
            if step % eval_every == 0 or step == steps:
                row = {"step": step, "train_s": round(train_s, 2), "loss": float(loss), "cell_ce": float(lc), "size_ce": float(ls),
                       "grad_norm_mean": {k: v / max(1, nacc) for k, v in acc.items()}, **eval_fn(model)}
                log["curve"].append(row); acc, nacc = {}, 0
                print(json.dumps({"run": name, **{k: (round(v, 3) if isinstance(v, float) else v) for k, v in row.items()
                                                  if k in ("step", "train_s", "loss", "exact")}}), flush=True)
            if step in save_at or step == steps:
                torch.save({"model": model.state_dict(), "optimizer": opt.state_dict(), "step": step,
                            "model_config": model.cfg.__dict__, "variant": variant, "run": name},
                           ckpt_dir / f"{name}_step{step}.pt")
            sync(dev); t0 = time.time()
    log["train_s"] = round(train_s, 2)
    return model, log


# ---------------------------------------------------------------- stages
def stage_profile():
    dev = device(); res = {}
    for variant in RECURRENCES:
        for depth in (ISO_DEPTH, FLOOD_DEPTH):
            m = build(variant).to(dev).train(); opt = torch.optim.AdamW(m.parameters(), lr=1e-4)
            _, _, ex = flood_eval_set(4)
            ts = []
            for s in range(12):
                b = collate(flood_train_batch(10_000 + s, ex), CANVAS, dev)
                sync(dev); t = time.time()
                loss = loss_per_example(m(b, depth, read_at=[depth])[depth], b)[0]
                opt.zero_grad(); loss.backward(); opt.step(); sync(dev)
                ts.append(time.time() - t)
            res[f"{variant}|depth{depth}"] = round(float(np.median(ts[2:])), 4)
    print(json.dumps(res)); (OUT / "profile.json").write_text(json.dumps(res, indent=1))


def stage_competence():
    dev = device(); ref = build("original").state_dict()
    out = {"steps": ISO_STEPS, "depth": ISO_DEPTH, "runs": {}}
    for task in ISO_TASKS:
        ev, ex = iso_eval_set(task)
        for variant in RECURRENCES:
            ef = lambda m, ev=ev: summary([mm for _, mm in predict(m, ev, [ISO_DEPTH], dev)[ISO_DEPTH]])
            model, log = train(variant, f"iso_{task}_{variant}", lambda s, task=task, ex=ex: iso_train_batch(task, s, ex),
                               ISO_STEPS, ISO_DEPTH, ef, dev, OUT / "ckpt", ref=ref)
            log["final_depths"] = depth_report(predict(model, ev, DEPTHS, dev))
            out["runs"][f"{task}|{variant}"] = log
            (OUT / "competence.json").write_text(json.dumps(out, indent=1))


def stage_flood(steps):
    dev = device(); ref = build("original").state_dict()
    ev, diff, ex = flood_eval_set()
    out = {"steps": steps, "depth": FLOOD_DEPTH, "bins": BINS, "n_eval": len(ev), "runs": {}}
    save_at = tuple(int(steps * f) for f in (0.25, 0.5, 0.75))
    for variant in RECURRENCES:
        def ef(m):
            p = predict(m, ev, [FLOOD_DEPTH], dev)[FLOOD_DEPTH]
            return {**summary([mm for _, mm in p]), "exact_by_bin": {f"{lo}-{hi}": float(np.mean([p[i][1]["exact"] for i, d in enumerate(diff) if lo <= d <= hi])) for lo, hi in BINS}}
        model, log = train(variant, f"flood_{variant}", lambda s: flood_train_batch(s, ex), steps, FLOOD_DEPTH, ef, dev,
                           OUT / "ckpt", save_at=save_at, eval_every=max(50, steps // 12), ref=ref)
        log["final_depths"] = depth_report(predict(model, ev, DEPTHS, dev), diff)
        out["runs"][variant] = log
        (OUT / "flood.json").write_text(json.dumps(out, indent=1))


def load_ckpt(path, dev):
    ck = torch.load(path, map_location="cpu", weights_only=False)
    m = LoopedReasoner(ModelConfig(**ck["model_config"])); m.load_state_dict(ck["model"])
    return m.to(dev).eval()


def loop_gradients(model, batch, depth):
    """||dL/dh_t|| for t = 1..depth with the loss read at `depth` (gradient flow back through loops)."""
    model.eval()
    x = model.embed(batch); mask = batch["valid"][:, None, None, :]
    h = torch.zeros_like(x); hs = []
    for _ in range(depth):
        h = model._loop(h, x, mask); h.retain_grad(); hs.append(h)
    loss = loss_per_example(model.read(h, batch, CANVAS), batch)[0]
    model.zero_grad(set_to_none=True); loss.backward()
    v = batch["valid"]
    return [float(t.grad.norm(dim=-1)[v].mean()) for t in hs]


# ---------------------------------------------------------------- flood-fill baselines and splits (review of d819e3e)
def has_unreachable(g):
    """True if some empty cell is NOT 4-connected to the seed (fill-everything is then wrong)."""
    y, _ = flood(g)
    return bool(((g == 0) & (y == 0)).any())


def baseline_preds(g):
    """Model-free predictions: copy, fill every empty cell, fill empty cells within Manhattan distance k
    of the seed (walls ignored), and k-step geodesic spreading (the flood truncated at distance k)."""
    H, W = g.shape
    (r, c), = np.argwhere(g == SEED_C)
    rr, cc = np.mgrid[:H, :W]; man = np.abs(rr - r) + np.abs(cc - c)
    out = {"copy": g.copy(), "fill_all_empty": np.where(g == 0, FILL, g).astype(np.int8)}
    dist = -np.ones((H, W), int); dist[r, c] = 0; q = [(r, c)]
    for a, b in q:
        for da, db in ((1, 0), (-1, 0), (0, 1), (0, -1)):
            x, y = a + da, b + db
            if 0 <= x < H and 0 <= y < W and g[x, y] == 0 and dist[x, y] < 0:
                dist[x, y] = dist[a, b] + 1; q.append((x, y))
    for k in range(1, 11):
        out[f"manhattan_le{k}"] = np.where((g == 0) & (man <= k), FILL, g).astype(np.int8)
        out[f"geodesic_le{k}"] = np.where((g == 0) & (dist >= 1) & (dist <= k), FILL, g).astype(np.int8)
    return out


def subsets(ev, diff):
    unr = [has_unreachable(s[3]) for s in ev]
    hard = [d >= 5 for d in diff]
    return {"all": [True] * len(ev), "hard_d>=5": hard, "easy_d<=4": [not h for h in hard],
            "has_unreachable": unr, "all_reachable": [not u for u in unr],
            "hard_and_unreachable": [h and u for h, u in zip(hard, unr)]}


def flood_baselines(ev, diff):
    S = subsets(ev, diff)
    preds = [baseline_preds(s[3]) for s in ev]
    out = {"n": {k: int(sum(v)) for k, v in S.items()}, "exact": {}}
    for name in preds[0]:
        ex = [bool(np.array_equal(p[name], s[4])) for p, s in zip(preds, ev)]
        out["exact"][name] = {k: float(np.mean([e for e, m in zip(ex, v) if m])) for k, v in S.items()}
        out["exact"][name]["by_bin"] = {f"{lo}-{hi}": float(np.mean([e for e, d in zip(ex, diff) if lo <= d <= hi])) for lo, hi in BINS}
    for fam in ("manhattan", "geodesic"):
        best = max(range(1, 11), key=lambda k: out["exact"][f"{fam}_le{k}"]["all"])
        out[f"best_{fam}_k"] = best
    return out


def depth_gains(pred, ev, diff):
    """Within one model: exact per loop on each subset, supervised (8) vs unsupervised loops, and
    wrong->correct / correct->wrong transitions between measured loops on each subset."""
    S = subsets(ev, diff); ts = sorted(pred)
    ex = {t: np.array([bool(m["exact"]) for _, m in pred[t]]) for t in ts}
    out = {"supervised_loop": FLOOD_DEPTH, "unsupervised_loops": [t for t in ts if t != FLOOD_DEPTH], "subsets": {}}
    for k, v in S.items():
        msk = np.array(v)
        row = {"n": int(msk.sum()), "exact_by_loop": {str(t): float(ex[t][msk].mean()) for t in ts}}
        row["transitions"] = {f"{a}->{b}": {"wrong_to_correct": float((~ex[a] & ex[b])[msk].mean()),
                                             "correct_to_wrong": float((ex[a] & ~ex[b])[msk].mean())} for a, b in zip(ts, ts[1:])}
        row["gain_1_to_8"] = row["exact_by_loop"]["8"] - row["exact_by_loop"]["1"]
        row["gain_2_to_8"] = row["exact_by_loop"]["8"] - row["exact_by_loop"]["2"]
        row["change_8_to_16"] = row["exact_by_loop"]["16"] - row["exact_by_loop"]["8"]
        out["subsets"][k] = row
    out["exact_by_bin_by_loop"] = {str(t): {f"{lo}-{hi}": float(np.mean([ex[t][i] for i, d in enumerate(diff) if lo <= d <= hi])) for lo, hi in BINS} for t in ts}
    return out


def stage_analyse():
    dev = device()
    fl = json.loads((OUT / "flood.json").read_text())
    ev, diff, _ = flood_eval_set()
    res = {"flood": {}, "iso_fliph_var": {}, "flood_baselines": flood_baselines(ev, diff)}
    print("baselines", json.dumps({k: v["all"] for k, v in res["flood_baselines"]["exact"].items() if not k[-1].isdigit() or k.endswith(("le4", "le6", "le8"))}), flush=True)
    for variant in RECURRENCES:
        m = load_ckpt(OUT / "ckpt" / f"flood_{variant}_step{fl['steps']}.pt", dev)
        dg = depth_gains(predict(m, ev, DEPTHS, dev), ev, diff)
        mid = {}
        for st in (int(fl["steps"] * f) for f in (0.25, 0.5, 0.75)):           # within-model depth use during training
            mm = load_ckpt(OUT / "ckpt" / f"flood_{variant}_step{st}.pt", dev)
            mid[str(st)] = depth_gains(predict(mm, ev, DEPTHS, dev), ev, diff)["subsets"]["hard_d>=5"]["exact_by_loop"]
        batch = collate([(*s[:4], None) for s in ev], CANVAS, dev)          # all 320 held-out grids, one batch
        r, _ = loop_trace(m, batch, 16)
        trace = {str(t): {"all": r[t - 1]["all"], "readout_change": r[t - 1].get("readout_change")} for t in DEPTHS}
        tb = collate([ev[i] for i in range(0, len(ev), 5)], CANVAS, dev)
        lg = {str(d): loop_gradients(m, tb, d) for d in (FLOOD_DEPTH, 16)}
        lat = {}
        batch = collate([(*ev[i][:4], None) for i in range(len(ev))], CANVAS, dev)
        with torch.no_grad():
            for t in DEPTHS:
                ts = []
                for _ in range(7):
                    sync(dev); t0 = time.time(); m(batch, t, read_at=[t]); sync(dev); ts.append(time.time() - t0)
                lat[str(t)] = {"batch_s_median": float(np.median(ts[2:])), "per_example_ms": float(np.median(ts[2:]) / len(ev) * 1e3)}
        res["flood"][variant] = {"depth_gains": dg, "hard_exact_by_loop_at_checkpoints": mid,
                                 "trace": trace, "loop_grad_norms": lg, "latency": lat, "n_eval": len(ev)}
        print(variant, json.dumps({t: {k: round(v, 3) for k, v in trace[t]["all"].items() if k in ("h_norm", "dh_rel", "cos_h_hprev", "input_over_state", "gate_mean", "gate_saturated") and v is not None} for t in trace}), flush=True)
    # loop audit of the stage-1 models on the hardest isolated task, for the same quantities
    ev2, _ = iso_eval_set("fliph_var")
    batch = collate([(*s[:4], None) for s in ev2], CANVAS, dev)
    for variant in RECURRENCES:
        m = load_ckpt(OUT / "ckpt" / f"iso_fliph_var_{variant}_step{ISO_STEPS}.pt", dev)
        r, _ = loop_trace(m, batch, 16)
        res["iso_fliph_var"][variant] = {str(t): r[t - 1]["all"] | {"readout_change": r[t - 1].get("readout_change")} for t in DEPTHS}
    (OUT / "analysis.json").write_text(json.dumps(res, indent=1))


if __name__ == "__main__":
    (OUT / "ckpt").mkdir(parents=True, exist_ok=True)
    stage = sys.argv[1]
    ledger, cap = LEDGERS["profile" if stage == "profile" else "analysis" if stage == "analyse" else "train"]
    with GPUBudget(ledger, cap, f"task5dr:{stage}"):
        {"profile": stage_profile, "competence": stage_competence, "analyse": stage_analyse,
         "flood": lambda: stage_flood(int(sys.argv[2]))}[stage]()
