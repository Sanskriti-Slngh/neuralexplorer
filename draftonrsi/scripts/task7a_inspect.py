"""Task 7A inspection: INFERENCE ONLY on CPU (no training, no gradient step, no edit). Charges runs7a/cpu_ledger_checks.json.

1. checkpoint integrity: sha256, strict load, parameter count, config
2. reproduction of the Task 5D-R depth behaviour on its 320 held-out grids at EVERY loop 1-16 (5D-R measured 1, 2, 4, 8, 16):
   exact by loop and difficulty bin, first-correct depth, sustained-correct depth, transitions
3. probes of CANDIDATE structural families (design exploration; probe seeds are namespaced "t7a-probe" and these
   probe grids are never used as sealed evaluation): serpentine corridors (horizontal / vertical), rooms with doors,
   diagonal walls, dense random, and larger grids / canvases (canvas 8)
4. latency per loop on CPU (batch 1 and 64; 1 thread and default threads) and FLOPs (analytic, cross-checked with
   torch.utils.flop_counter on one forward)
Output: runs7a/inspect.json
"""
import hashlib
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
from torch.utils.flop_counter import FlopCounterMode

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from scripts import task5dr as R  # noqa: E402
from srsi_model.budget import CPUBudget  # noqa: E402
from srsi_model.data import collate  # noqa: E402
from srsi_model.model import decode  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "runs7a"
CKPT = ROOT / "runs5dr" / "ckpt" / "flood_original_step5000.pt"
LOOPS = list(range(1, 17))
WALL, SEED = R.WALL, R.SEED_C


def rng(*k):
    return np.random.default_rng(int.from_bytes(hashlib.sha256("|".join(map(str, ("t7a-probe",) + k)).encode()).digest()[:8], "little"))


# ---------------------------------------------------------------- candidate structural families (probe only)
def place_seed(r, g):
    free = np.argwhere(g == 0)
    if len(free) < 2:
        return None
    a, b = free[r.integers(len(free))]; g = g.copy(); g[a, b] = SEED
    return g


def serpentine(r, H, W, vertical=False):
    if vertical:
        H, W = W, H
    g = np.zeros((H, W), np.int8)
    for j, row in enumerate(range(1, H, 2)):
        g[row, :] = WALL
        gap = W - 1 - int(r.integers(0, 2)) if j % 2 == 0 else int(r.integers(0, 2))
        if r.random() > 0.2:                       # 20%: a closed corridor (unreachable region)
            g[row, gap] = 0
    return g.T.copy() if vertical else g


def rooms(r, H, W):
    g = np.where(r.random((H, W)) < 0.08, WALL, 0).astype(np.int8)
    c = int(r.integers(2, W - 2)); g[:, c] = WALL
    if r.random() < 0.8:
        g[int(r.integers(0, H)), c] = 0
    if r.random() < 0.6:
        rr = int(r.integers(2, H - 2)); g[rr, :] = WALL
        for side in (slice(0, c), slice(c + 1, W)):
            idx = np.arange(W)[side]
            if len(idx) and r.random() < 0.7:
                g[rr, int(r.choice(idx))] = 0
    return g


def diagonal(r, H, W):
    rr, cc = np.mgrid[:H, :W]
    k = int(r.integers(3, 5)); off = int(r.integers(0, k))
    g = np.where(((rr - cc + off) % k == 0) & (r.random((H, W)) > 0.2), WALL, 0).astype(np.int8)
    return g if r.random() < 0.5 else g[:, ::-1].copy()


def dense(r, H, W):
    return np.where(r.random((H, W)) < r.uniform(0.45, 0.6), WALL, 0).astype(np.int8)


def random_5dr(r, H, W):
    return np.where(r.random((H, W)) < r.uniform(0.15, 0.5), WALL, 0).astype(np.int8)


FAMILIES = {"random_5dr": random_5dr, "serp_h": lambda r, H, W: serpentine(r, H, W), "serp_v": lambda r, H, W: serpentine(r, H, W, True),
            "rooms": rooms, "diagonal": diagonal, "dense": dense}


def probe_set(fam, n, sides, exclude):
    r = rng(fam, sides); out = []
    while len(out) < n:
        H, W = int(r.integers(sides[0], sides[1] + 1)), int(r.integers(sides[0], sides[1] + 1))
        g = place_seed(r, FAMILIES[fam](r, H, W))
        if g is None:
            continue
        y, d = R.flood(g)
        if d < 1 or R._ghash(g) in exclude:
            continue
        out.append((g, y.astype(np.int8), d, R.has_unreachable(g)))
    return out


# ---------------------------------------------------------------- evaluation
@torch.no_grad()
def exact_by_loop(model, items, canvas, bs=64):
    """[n, 16] bool: exact match of the decoded grid at every loop. Targets never enter the batch."""
    E = np.zeros((len(items), len(LOOPS)), bool)
    for s in range(0, len(items), bs):
        chunk = items[s:s + bs]
        b = collate([(f"p{s + i}", 0, (), it[0], None) for i, it in enumerate(chunk)], canvas, torch.device("cpu"))
        outs = model(b, 16, read_at=LOOPS)
        for j, t in enumerate(LOOPS):
            grids, _, _ = decode(*outs[t], canvas)
            for i, (gp, it) in enumerate(zip(grids, chunk)):
                E[s + i, j] = gp.shape == it[1].shape and np.array_equal(gp, it[1])
    return E


def depth_stats(E, d, unr):
    first = np.array([int(np.argmax(e)) + 1 if e.any() else 99 for e in E])
    sust = np.array([next((t for t in range(1, 17) if e[t - 1:].all()), 99) for e in E])
    hard = d >= 5
    res = {"n": int(len(E)), "d_mean": float(d.mean()), "d_max": int(d.max()), "share_has_unreachable": float(unr.mean()),
           "exact_by_loop": {str(t): float(E[:, t - 1].mean()) for t in LOOPS},
           "exact_by_loop_hard": {str(t): float(E[hard, t - 1].mean()) for t in LOOPS} if hard.any() else None,
           "exact_by_loop_unreachable": {str(t): float(E[unr, t - 1].mean()) for t in LOOPS} if unr.any() else None,
           "first_correct_depth": {"mean_if_any": float(first[first < 99].mean()) if (first < 99).any() else None,
                                   "never_correct_share": float((first == 99).mean()),
                                   "hist": {str(t): int((first == t).sum()) for t in sorted(set(first.tolist()))}},
           "sustained_correct_depth": {"mean_if_any": float(sust[sust < 99].mean()) if (sust < 99).any() else None,
                                       "never_sustained_share": float((sust == 99).mean())},
           "correct_to_wrong_any_8_to_16": float(np.mean([E[i, 7] and not E[i, 8:].all() for i in range(len(E))])),
           "first_correct_by_d": {str(k): float(first[(d == k) & (first < 99)].mean()) for k in sorted(set(d.tolist())) if ((d == k) & (first < 99)).any()}}
    ok = first < 99
    if ok.sum() > 3:
        res["spearman_first_correct_vs_d"] = float(np.corrcoef(np.argsort(np.argsort(first[ok])), np.argsort(np.argsort(d[ok])))[0, 1])
    return res


def flops_analytic(cfg, L, n_canvas, n_reads=1):
    d, f = cfg["d_model"], cfg["d_ffn"]
    lin = 2 * (d * 3 * d + d * d + d * f + f * d)            # per token per block
    att = 2 * 2 * L * d                                        # QK^T and AV per token
    per_loop = cfg["n_blocks"] * L * (lin + att)
    read = 2 * (n_canvas * d * 10 + d * 30 * 2)
    return per_loop, read


def main():
    OUT.mkdir(exist_ok=True)
    res = {"note": "inference only; CPU; no training, no gradient step, no edit"}
    # 1
    ck = torch.load(CKPT, map_location="cpu", weights_only=False)
    model = R.LoopedReasoner(R.ModelConfig(**ck["model_config"])); model.load_state_dict(ck["model"], strict=True); model.eval()
    res["checkpoint"] = {"path": str(CKPT.relative_to(ROOT)), "sha256": hashlib.sha256(CKPT.read_bytes()).hexdigest(), "step": ck["step"],
                         "variant": ck["variant"], "config": ck["model_config"], "n_params": R.count_parameters(model), "strict_load": True}
    # 2
    ev, diff, ex = R.flood_eval_set()
    items = [(s[3], s[4], d, R.has_unreachable(s[3])) for s, d in zip(ev, diff)]
    E = exact_by_loop(model, items, R.CANVAS)
    d = np.array(diff); unr = np.array([it[3] for it in items])
    res["dev_5dr_heldout"] = depth_stats(E, d, unr)
    res["dev_5dr_heldout"]["exact_by_bin_by_loop"] = {str(t): {f"{lo}-{hi}": float(E[(d >= lo) & (d <= hi), t - 1].mean()) for lo, hi in R.BINS} for t in LOOPS}
    res["dev_5dr_heldout"]["reported_5dr"] = {"1": 0.0, "2": 0.0, "4": 0.444, "8": 0.978, "16": 0.966}
    print("dev exact by loop", {t: round(v, 3) for t, v in res["dev_5dr_heldout"]["exact_by_loop"].items()}, flush=True)
    # 3
    res["probes"] = {}
    for fam in FAMILIES:
        it = probe_set(fam, 96, (5, 6) if fam.startswith(("serp", "rooms")) else (4, 6), ex)
        Ef = exact_by_loop(model, it, R.CANVAS)
        res["probes"][f"{fam}|canvas6"] = depth_stats(Ef, np.array([x[2] for x in it]), np.array([x[3] for x in it]))
        print(fam, {t: round(res["probes"][f"{fam}|canvas6"]["exact_by_loop"][str(t)], 2) for t in (2, 4, 6, 8, 12, 16)}, flush=True)
    for sides, canvas in (((3, 6), 8), ((7, 8), 8)):
        it = probe_set("random_5dr", 96, sides, ex)
        Ef = exact_by_loop(model, it, canvas)
        k = f"random_5dr|sides{sides[0]}-{sides[1]}|canvas{canvas}"
        res["probes"][k] = depth_stats(Ef, np.array([x[2] for x in it]), np.array([x[3] for x in it]))
        print(k, {t: round(res["probes"][k]["exact_by_loop"][str(t)], 2) for t in (4, 8, 16)}, flush=True)
    # 4
    lat = {}
    b64 = collate([(f"l{i}", 0, (), ev[i][3], None) for i in range(64)], R.CANVAS, torch.device("cpu"))
    b1 = collate([("l0", 0, (), ev[300][3], None)], R.CANVAS, torch.device("cpu"))
    for threads in (1, torch.get_num_threads()):
        torch.set_num_threads(threads)
        with torch.no_grad():
            for name, b in (("batch1", b1), ("batch64", b64)):
                for t in (1, 2, 4, 8, 16):
                    ts = []
                    for _ in range(7):
                        t0 = time.perf_counter(); model(b, t, read_at=[t]); ts.append(time.perf_counter() - t0)
                    lat[f"threads{threads}|{name}|loops{t}_ms"] = float(np.median(ts[2:]) * 1e3)
    res["latency_cpu"] = lat
    L = int(b1["n_tokens"]); per_loop, read = flops_analytic(ck["model_config"], L, R.CANVAS ** 2)
    with FlopCounterMode(display=False) as fc, torch.no_grad():
        model(b1, 8, read_at=[8])
    res["flops"] = {"tokens_example": L, "analytic_per_loop": per_loop, "analytic_read": read, "analytic_8_loops_1_read": 8 * per_loop + read,
                    "flop_counter_8_loops_1_read": int(fc.get_total_flops()),
                    "lora_rank4_unmerged_overhead_per_loop": 2 * 4 * sum(i + o for i, o in ((128, 384), (128, 128), (128, 512), (512, 128))) * 2 * L}
    print(json.dumps(res["flops"]), flush=True)
    (OUT / "inspect.json").write_text(json.dumps(res, indent=1))


if __name__ == "__main__":
    torch.set_num_threads(1)
    with CPUBudget(OUT / "cpu_ledger_checks.json", 120, "task7a:inspect"):
        main()
