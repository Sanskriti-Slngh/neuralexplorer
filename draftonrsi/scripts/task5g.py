"""Task 5G: discovery of unfamiliar compositional rules (zero-shot, then few-update adaptation).

    .venv/bin/python scripts/task5g.py profile           # step costs (profile ledger)
    .venv/bin/python scripts/task5g.py zeroshot          # Phase A on the fresh final sets (evaluation ledger)
    .venv/bin/python scripts/task5g.py select            # Phase B learning-rate selection on the ADAPT-VAL set (training ledger)
    .venv/bin/python scripts/task5g.py adapt             # Phase B main: 3 arms x 3 seeds, 0..32 updates (training ledger)

Model: Task 5F Phase B encoder (runs5f/ckpt/phaseB_final.pt) + unchanged Task 5D backbone
(runs5d/ckpt/step040000.pt). No operation ids, target embeddings or programs anywhere.

Transformations (exact semantics; D4 indices 0-3 = the familiar Task 5D operations):
  familiar   0 COPY, 1 FLIPH, 2 FLIPV, 3 ROT90 (clockwise)
  unfamiliar 4 ROT180, 5 ROT270 (= counter-clockwise), 6 TRANSPOSE O[r,c] = G[c,r],
             7 ANTITRANSPOSE O[r,c] = G[H-1-c, W-1-r]
Semantic uniqueness: every unfamiliar-rule grid (demonstration inputs and query) has 8 pairwise-
different D4 images, so ONE demonstration identifies its transformation among all 8, and the
query's 8 possible answers differ. Square (H = W) and rectangular grids, sides 2-6, canvas 6.
Unfamiliar sets: counterfactual groups (same inputs and query, the 4 unfamiliar rules), and verified
pairing-dependent episodes for the 6 unfamiliar pairs (inputs = orbits of a^-1 o b; unordered
demonstrations consistent with >= 2 of the 8 D4 rules, ordered with exactly one).
Familiar retention set: the Task 5F generator (fresh grids).
Every set excludes every earlier evaluation grid (Tasks 5B-review to 5F) and every other set.

Phase B arms (every run starts from the identical Phase B weights; query loss only):
  enc    encoder trainable, backbone frozen
  lora   encoder + rank-4 LoRA on every backbone AdaptableLinear (B = 0 at start), base frozen
  full   encoder + every backbone weight (diagnostic ceiling)
Adaptation batch (32): 24 unfamiliar-rule episodes (6 per rule; square / rectangular; 1 or 3-4
demonstrations) + 8 familiar episodes (replay), fresh per update; identical across arms for a seed.
AdamW (0.9, 0.95), constant lr, no weight decay, clip 1.0. Learning rate per arm from a
preregistered grid, selected on a separate ADAPT-VAL set; then 3 seeds on the final sets.
"""
import hashlib
import json
import sys
import time
from collections import Counter
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from scripts.task5b_train import loss_per_example  # noqa: E402
from scripts.task5d import _ghash, _same  # noqa: E402
from scripts import task5e as E5, task5f as F5  # noqa: E402
from scripts.task5e import CANVAS, DEPTH, build_inducer, file_sha, predict_inducer, samples_of, state_hash  # noqa: E402
from srsi_data.metrics import query_metrics  # noqa: E402
from srsi_env.ops import fliph, flipv, rot90  # noqa: E402
from srsi_model.adapt import attach_lora  # noqa: E402
from srsi_model.budget import GPUBudget  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "runs5g"
ENC_5F = ROOT / "runs5f" / "ckpt" / "phaseB_final.pt"
ENC_5F_SHA = "7c2c788102476f144f59"                                    # prefix, checked
LEDGERS = {"profile": (OUT / "gpu_ledger_profile.json", 120), "train": (OUT / "gpu_ledger_train.json", 900),
           "evaluate": (OUT / "gpu_ledger_eval.json", 300)}
NAMES = ["COPY", "FLIPH", "FLIPV", "ROT90", "ROT180", "ROT270", "TRANSPOSE", "ANTITRANSPOSE"]
D4 = [lambda g: g.copy(), fliph, flipv, rot90,
      lambda g: np.ascontiguousarray(g[::-1, ::-1]), lambda g: np.ascontiguousarray(np.rot90(g, 1)),
      lambda g: np.ascontiguousarray(g.T), lambda g: np.ascontiguousarray(g[::-1, ::-1].T)]
INV8 = [0, 1, 2, 5, 4, 3, 6, 7]                                          # index of the inverse element
NEW = [4, 5, 6, 7]
NEW_PAIRS = [(a, b) for a in NEW for b in NEW if a < b]
UPDATES = [0, 1, 2, 4, 8, 16, 32]
LR_GRID = {"enc": [1e-3, 3e-3, 1e-2], "lora": [1e-3, 3e-3, 1e-2], "full": [1e-4, 3e-4, 1e-3]}
SEEDS = [0, 1, 2]
EXEC = ("exact", "cell_true_region", "cell_pred", "dims", "fg_precision", "fg_recall")


def _rng(*key):
    return np.random.default_rng(int.from_bytes(hashlib.sha256("|".join(map(str, ("t5g",) + key)).encode()).digest()[:8], "little"))


def unique8(g):
    return len({_ghash(f(g)) for f in D4}) == 8


def grid8(rng, exclude, square):
    while True:
        H = int(rng.integers(2, 7)); W = H if square else int(rng.integers(2, 7))
        if not square and H == W:
            continue
        cols = rng.choice(np.arange(1, 10), size=int(rng.integers(1, 4)), replace=False)
        g = np.where(rng.random((H, W)) < rng.uniform(0.3, 0.8), rng.choice(cols, size=(H, W)), 0).astype(np.int8)
        if g.any() and _ghash(g) not in exclude and unique8(g):
            return g


def ep8(op, xs, q, kind, square, group=None, pair=None):
    return {"op": op, "demos": tuple((x, D4[op](x)) for x in xs), "query": q, "target": D4[op](q), "kind": kind,
            "group": group, "pair": pair, "xs": xs, "square": square, "n_demos": len(xs)}


def consistent8(xs, ys, ordered):
    if ordered:
        return {c for c in range(8) if all(_same(D4[c](x), y) for x, y in zip(xs, ys))}
    want = Counter(_ghash(y) for y in ys)
    return {c for c in range(8) if Counter(_ghash(D4[c](x)) for x in xs) == want}


def new_group(rng, exclude, gid, square, n):
    xs = [grid8(rng, exclude, square) for _ in range(n)]; q = grid8(rng, exclude, square)
    return [ep8(o, xs, q, "group", square, group=gid) for o in NEW]


def new_single(rng, exclude, op, square, n):
    return ep8(op, [grid8(rng, exclude, square) for _ in range(n)], grid8(rng, exclude, square), "single", square)


def new_pairing(rng, exclude, k):
    a, b = NEW_PAIRS[k]
    h = lambda x: D4[INV8[a]](D4[b](x))
    while True:
        sq = bool(rng.random() < 0.5)
        base = grid8(rng, exclude, sq)
        if _same(h(h(base)), base):
            x2 = grid8(rng, exclude, sq); xs = [base, h(base), x2, h(x2)]
        else:
            if base.shape[0] != base.shape[1]:
                continue
            xs = [base, h(base), h(h(base)), h(h(h(base)))]
        if len({_ghash(x) for x in xs}) != 4 or any(_ghash(x) in exclude for x in xs) or not all(unique8(x) for x in xs):
            continue
        true = a if rng.random() < 0.5 else b
        xs = [xs[i] for i in rng.permutation(4)]
        ys = [D4[true](x) for x in xs]
        if {a, b} <= consistent8(xs, ys, False) and consistent8(xs, ys, True) == {true}:
            q = grid8(rng, exclude, bool(rng.random() < 0.5))
            e = ep8(true, xs, q, "pairing", all(x.shape[0] == x.shape[1] for x in xs + [q]), pair=(a, b))
            e["unordered_consistent"] = sorted(consistent8(xs, ys, False))
            return e


def unfamiliar_set(name, n_groups_sq, n_groups_rect, n_pairing_per, exclude):
    rng = _rng(name); eps = []
    for g in range(n_groups_sq):
        eps += new_group(rng, exclude, f"{name}-s{g}", True, int(rng.integers(3, 5)))
    for g in range(n_groups_rect):
        eps += new_group(rng, exclude, f"{name}-r{g}", False, int(rng.integers(3, 5)))
    for k in range(6):
        for _ in range(n_pairing_per):
            eps.append(new_pairing(rng, exclude, k))
    return eps


def familiar_set(name, exclude):
    rng = F5._rng("5g-" + name); eps = []
    for g in range(24):
        eps += F5.make_group(rng, exclude, f"{name}-m{g}", square=False, n=int(rng.integers(3, 5)))
    for g in range(24):
        eps += F5.make_group(rng, exclude, f"{name}-s{g}", square=True, n=int(rng.integers(3, 5)))
    for k in range(6):
        for _ in range(6):
            eps.append(F5.make_pair_ep(rng, exclude, k))
    return eps


def hashes(eps):
    return {_ghash(x) for e in eps for x in list(e["xs"]) + [e["query"]]}


def all_sets():
    ex = set(F5.previous_eval_hashes())
    m5f, f5f, _, _ = F5.all_sets(); ex |= hashes(m5f) | hashes(f5f)
    sets = {}
    for name, fn in (("unf_final", lambda e: unfamiliar_set("unf_final", 32, 32, 10, e)),
                     ("fam_final", lambda e: familiar_set("fam_final", e)),
                     ("unf_val", lambda e: unfamiliar_set("unf_val", 12, 12, 4, e)),
                     ("fam_val", lambda e: familiar_set("fam_val", e))):
        sets[name] = fn(frozenset(ex)); ex |= hashes(sets[name])
    return sets, frozenset(ex)


def adapt_batch(seed, step, exclude):
    """24 unfamiliar (6 per rule) + 8 familiar episodes; seeded by (seed, step); identical across arms."""
    rng = _rng("adapt", seed, step); out = []
    for i in range(24):
        op = NEW[i % 4]; sq = bool(i % 8 < 4)
        out.append(new_single(rng, exclude, op, sq, 1 if rng.random() < 1 / 3 else int(rng.integers(3, 5))))
    frng = F5._rng("5g-adapt", seed, step)
    for i in range(8):
        e = F5.make_single(frng, exclude, i % 4); out.append(e)
    return out


# ---------------------------------------------------------------- scoring
def score8(eps, pred, expected=None):
    rows = []
    for i, e in enumerate(eps):
        op = e["op"] if expected is None else expected[i]
        r = query_metrics(pred[i][0], D4[op](e["query"]), pred[i][1], extended=True)
        r["op"] = op
        r["matches"] = next((c for c in range(8) if _same(pred[i][0], D4[c](e["query"]))), None)
        rows.append(r)
    return rows


def agg8(rows):
    out = {k: float(np.mean([r[k] for r in rows if r[k] is not None])) for k in EXEC}
    out["per_rule"] = {}
    for o in sorted({r["op"] for r in rows}):
        rs = [r for r in rows if r["op"] == o]
        out["per_rule"][NAMES[o]] = {**{k: float(np.mean([r[k] for r in rs if r[k] is not None])) for k in EXEC},
                                     "output_is": {**{NAMES[c]: float(np.mean([r["matches"] == c for r in rs])) for c in range(8)},
                                                   "none": float(np.mean([r["matches"] is None for r in rs]))}, "n": len(rs)}
    return out


def group_stats8(eps, rows, pred):
    G = {}
    for i, e in enumerate(eps):
        if e["kind"] == "group":
            G.setdefault(e["group"], []).append(i)
    if not G:
        return None
    fol = [bool(rows[j]["exact"]) for g in G.values() for i in g for j in g if i != j and rows[i]["exact"]]
    return {"complete_group": float(np.mean([all(rows[i]["exact"] for i in g) for g in G.values()])),
            "changed_rule_given_correct": float(np.mean(fol)) if fol else None, "n_groups": len(G)}


def evaluate(ind, eps, dev, depths=(DEPTH,), detail=True):
    P = predict_inducer(ind, eps, dev, depths=depths); rows = score8(eps, P[DEPTH])
    res = {"all": agg8(rows)}
    for name, pred in (("square", lambda e: e["square"]), ("rectangular", lambda e: not e["square"]),
                       ("groups", lambda e: e["kind"] == "group"), ("pairing", lambda e: e["kind"] == "pairing")):
        idx = [i for i, e in enumerate(eps) if pred(e)]
        if idx:
            res[name] = agg8([rows[i] for i in idx]) if detail else {"exact": float(np.mean([rows[i]["exact"] for i in idx]))}
    gs = group_stats8(eps, rows, P[DEPTH])
    if gs:
        res["group_stats"] = gs
    if len(depths) > 1:
        res["by_loop"] = {str(t): float(np.mean([r["exact"] for r in score8(eps, P[t])])) for t in depths}
    return res


@torch.no_grad()
def latents(ind, eps, dev):
    ind.eval()
    r = ind.encoder([e["demos"] for e in eps], dev).cpu()
    E = ind.backbone.op_embed.weight.detach().cpu()
    ops = np.array([e["op"] for e in eps]); d = torch.cdist(r, E).numpy()
    present = sorted(set(ops.tolist()))
    means = {o: r[torch.from_numpy(ops == o)].mean(0) for o in present}
    return {"norm_mean": float(r.norm(dim=-1).mean()),
            "by_rule": {NAMES[o]: {"norm": float(r[torch.from_numpy(ops == o)].norm(dim=-1).mean()),
                                   "dist_to_embeddings": {NAMES[c]: float(d[ops == o, c].mean()) for c in range(4)},
                                   "nearest_embedding_share": {NAMES[c]: float((d[ops == o].argmin(1) == c).mean()) for c in range(4)},
                                   "within_spread": float(r[torch.from_numpy(ops == o)].std(0).norm())} for o in present},
            "between_rule_mean_distance": {f"{NAMES[a]}|{NAMES[b]}": float((means[a] - means[b]).norm()) for a in present for b in present if a < b}}


# ---------------------------------------------------------------- models and adaptation
def base_inducer(dev):
    assert file_sha(E5.CKPT_5D) == E5.CKPT_5D_SHA and file_sha(ENC_5F).startswith(ENC_5F_SHA)
    enc = torch.load(ENC_5F, map_location="cpu", weights_only=False)["encoder"]
    return build_inducer("5d", enc).to(dev)


def make_arm(arm, dev, seed):
    ind = base_inducer(dev)
    ind.backbone.requires_grad_(False)
    params = list(ind.encoder.parameters())
    if arm == "lora":
        params += attach_lora(ind.backbone, rank=4, seed=seed)
    elif arm == "full":
        ind.backbone.requires_grad_(True); params += list(ind.backbone.parameters())
    return ind, params


def run_adapt(arm, lr, seed, dev, exclude, evals, steps=32, save=None):
    """evals: {name: eps}. Returns curves at UPDATES and compute."""
    torch.manual_seed(seed)
    ind, params = make_arm(arm, dev, seed)
    h0 = state_hash(ind.backbone)
    opt = torch.optim.AdamW(params, lr=lr, weight_decay=0.0, betas=(0.9, 0.95))
    seen = []                                                              # adaptation episodes (memorisation control)
    out = {"arm": arm, "lr": lr, "seed": seed, "trainable_params": int(sum(p.numel() for p in params)), "curve": {}, "update_s": []}

    def do_eval(k):
        out["curve"][str(k)] = {name: evaluate(ind, eps, dev, detail=(k in (0, steps))) for name, eps in evals.items()}
        if seen:
            out["curve"][str(k)]["adaptation_episodes_seen"] = {"exact": float(np.mean([r["exact"] for r in score8(seen[-96:], predict_inducer(ind, seen[-96:], dev)[DEPTH])]))}
    do_eval(0)
    for step in range(1, steps + 1):
        bt = adapt_batch(seed, step, exclude); seen += [e for e in bt if e["op"] >= 4]
        ind.train(); E5.sync(dev); t = time.time()
        outs, b = ind(samples_of(bt), DEPTH, CANVAS, dev, read_at=[DEPTH])
        loss = loss_per_example(outs[DEPTH], b)[0]
        opt.zero_grad(set_to_none=True); loss.backward()
        torch.nn.utils.clip_grad_norm_(params, 1.0); opt.step(); E5.sync(dev)
        out["update_s"].append(time.time() - t)
        if step in UPDATES:
            do_eval(step)
    out["update_s_median"] = float(np.median(out["update_s"])); out["update_s_total"] = float(np.sum(out["update_s"]))
    out["backbone_base_unchanged"] = (state_hash(ind.backbone) == h0) if arm != "full" else None
    if arm == "lora":                                                      # LoRA must not touch the base weights
        ind.backbone.clear_deltas(); out["backbone_base_unchanged"] = state_hash(ind.backbone) == h0
    if save:
        state = {"encoder": ind.encoder.state_dict(), "optimizer": opt.state_dict(), "arm": arm, "lr": lr, "seed": seed, "updates": steps}
        if arm == "full":
            state["backbone"] = ind.backbone.state_dict()
        if arm == "lora":
            state["lora"] = [p.detach().cpu() for p in params[len(list(ind.encoder.parameters())):]]
        torch.save(state, save)
    return out


# ---------------------------------------------------------------- stages
def stage_profile():
    dev = E5.device(); sets, ex = all_sets()
    res = {k: len(v) for k, v in sets.items()}
    for arm in ("enc", "lora", "full"):
        r = run_adapt(arm, 1e-3, 99, dev, ex, {}, steps=6)
        res[arm] = {"update_s_median": r["update_s_median"], "trainable_params": r["trainable_params"]}
    ind = base_inducer(dev); E5.sync(dev); t = time.time()
    evaluate(ind, sets["unf_final"], dev); evaluate(ind, sets["fam_final"], dev); E5.sync(dev); res["eval_final_sets_s"] = time.time() - t
    print(json.dumps(res)); (OUT / "profile.json").write_text(json.dumps(res, indent=1))


def stage_zeroshot():
    dev = E5.device(); sets, _ = all_sets(); ind = base_inducer(dev)
    res = {"n": {k: len(v) for k, v in sets.items()},
           "unfamiliar": evaluate(ind, sets["unf_final"], dev, depths=(1, 2, 4)),
           "familiar": evaluate(ind, sets["fam_final"], dev, depths=(1, 2, 4)),
           "latents_unfamiliar": latents(ind, sets["unf_final"], dev), "latents_familiar": latents(ind, sets["fam_final"], dev)}
    p = [e for e in sets["unf_final"] if e["kind"] == "pairing"]
    res["pairing_unordered_baseline"] = float(np.mean([1 / len(e["unordered_consistent"]) for e in p]))
    res["zero_shot_exact"] = res["unfamiliar"]["all"]["exact"]
    res["phase_B_required"] = res["zero_shot_exact"] <= 0.80
    (OUT / "zeroshot.json").write_text(json.dumps(res, indent=1))
    print(json.dumps({"zero_shot_exact": res["zero_shot_exact"], "per_rule": {k: round(v["exact"], 3) for k, v in res["unfamiliar"]["all"]["per_rule"].items()},
                      "familiar_exact": res["familiar"]["all"]["exact"]}))


def stage_select():
    dev = E5.device(); sets, ex = all_sets()
    res = {"criterion": "unfamiliar ADAPT-VAL exact after 32 updates (seed 0); tie -> higher familiar ADAPT-VAL exact; tie -> smaller lr", "runs": {}}
    for arm, grid in LR_GRID.items():
        for lr in grid:
            r = run_adapt(arm, lr, 0, dev, ex, {"unf_val": sets["unf_val"], "fam_val": sets["fam_val"]})
            c = r["curve"]["32"]
            res["runs"][f"{arm}|{lr}"] = {"unf_val": c["unf_val"]["all"]["exact"], "fam_val": c["fam_val"]["all"]["exact"],
                                         "unf_val_curve": {k: v["unf_val"]["all"]["exact"] for k, v in r["curve"].items()}}
            print(arm, lr, json.dumps(res["runs"][f"{arm}|{lr}"]), flush=True)
        best = max(grid, key=lambda lr: (res["runs"][f"{arm}|{lr}"]["unf_val"], res["runs"][f"{arm}|{lr}"]["fam_val"], -lr))
        res[f"selected_{arm}"] = best
    (OUT / "select.json").write_text(json.dumps(res, indent=1))


def stage_adapt():
    dev = E5.device(); sets, ex = all_sets()
    sel = json.loads((OUT / "select.json").read_text())
    zs = json.loads((OUT / "zeroshot.json").read_text())
    res = {"zero_shot_exact": zs["zero_shot_exact"], "familiar_initial_exact": zs["familiar"]["all"]["exact"], "runs": {}}
    for arm in LR_GRID:
        for seed in SEEDS:
            r = run_adapt(arm, sel[f"selected_{arm}"], seed, dev, ex, {"unfamiliar": sets["unf_final"], "familiar": sets["fam_final"]},
                          save=OUT / "ckpt" / f"{arm}_seed{seed}.pt")
            res["runs"][f"{arm}|{seed}"] = r
            c = r["curve"]["32"]
            print(arm, seed, json.dumps({"unf": round(c["unfamiliar"]["all"]["exact"], 3), "fam": round(c["familiar"]["all"]["exact"], 3),
                                         "per_rule": {k: round(v["exact"], 2) for k, v in c["unfamiliar"]["all"]["per_rule"].items()}}), flush=True)
            (OUT / "adapt.json").write_text(json.dumps(res, indent=1))
    res["summary"] = summarise(res)
    (OUT / "adapt.json").write_text(json.dumps(res, indent=1))


def summarise(res):
    zs, fam0 = res["zero_shot_exact"], res["familiar_initial_exact"]
    out = {}
    for arm in LR_GRID:
        rs = [res["runs"][f"{arm}|{s}"] for s in SEEDS]
        unf = {k: float(np.mean([r["curve"][k]["unfamiliar"]["all"]["exact"] for r in rs])) for k in map(str, UPDATES)}
        fam = {k: float(np.mean([r["curve"][k]["familiar"]["all"]["exact"] for r in rs])) for k in map(str, UPDATES)}
        per_rule = {NAMES[o]: float(np.mean([r["curve"]["32"]["unfamiliar"]["all"]["per_rule"][NAMES[o]]["exact"] for r in rs])) for o in NEW}
        seen = float(np.mean([r["curve"]["32"]["adaptation_episodes_seen"]["exact"] for r in rs]))
        crit = {"unfamiliar_exact_at_32>=0.70": unf["32"] >= 0.70,
                "improvement_over_zero_shot>=0.20": (unf["32"] - zs >= 0.20) if zs <= 0.80 else True,
                "familiar_retention_within_0.05": fam["32"] >= fam0 - 0.05}
        out[arm] = {"unfamiliar_exact_by_updates_mean3": unf, "familiar_exact_by_updates_mean3": fam,
                    "unfamiliar_exact_at_32_by_seed": [r["curve"]["32"]["unfamiliar"]["all"]["exact"] for r in rs],
                    "per_rule_at_32_mean3": per_rule, "seen_adaptation_episodes_exact_at_32": seen,
                    "generalisation_gap_seen_minus_fresh": seen - unf["32"],
                    "update_s_median": float(np.median([r["update_s_median"] for r in rs])),
                    "update_s_total_per_run": float(np.mean([r["update_s_total"] for r in rs])),
                    "trainable_params": rs[0]["trainable_params"], "criteria": crit, "success": all(crit.values())}
    return out


if __name__ == "__main__":
    (OUT / "ckpt").mkdir(parents=True, exist_ok=True)
    stage = sys.argv[1]
    ledger, cap = LEDGERS["profile" if stage == "profile" else "evaluate" if stage == "zeroshot" else "train"]
    with GPUBudget(ledger, cap, f"task5g:{stage}"):
        {"profile": stage_profile, "zeroshot": stage_zeroshot, "select": stage_select, "adapt": stage_adapt}[stage]()
