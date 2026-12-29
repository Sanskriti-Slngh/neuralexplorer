"""Task 5F: scaffolded relationship learning (encoder -> pretrained operation embeddings, then removal).

    .venv/bin/python scripts/task5f.py profile              # step costs (profile ledger)
    .venv/bin/python scripts/task5f.py overfit              # gate 0: memorise 64 balanced episodes (training ledger)
    .venv/bin/python scripts/task5f.py phaseA STEPS         # direct representation supervision (training ledger)
    .venv/bin/python scripts/task5f.py phaseB STEPS         # representation + query loss, coefficient -> 0 (training ledger)
    .venv/bin/python scripts/task5f.py evaluate             # fresh final set, once (evaluation ledger)

Encoder: the UNCHANGED Task 5E DemoEncoder (2 blocks, d = 64, 76,736 params), fresh initialisation.
Target (Phase A): the frozen 5D embedding E[op] (runs5d/ckpt/step040000.pt); the op id is used
ONLY to look the target up, never as an encoder input. Loss: normalised MSE ||r - E[op]||^2 / ||E[op]||^2.
Backbone: the frozen 5D backbone (original recurrence), used for query execution with the rule
vector in its conditioning slot; never updated.
Phase B: L = lam(t) * nMSE + query loss (5B per-example loss, loop 2); lam = 1 -> 0 linearly over the
first 60% of steps, then 0 (no representation supervision) for the last 40%. Rule vector unconstrained.

Episodes (COPY, FLIPH, FLIPV, ROT90; sides 2-6; canvas 6): every demonstration input and query has four
pairwise-different outputs. Kinds: counterfactual groups, singles, verified pairing-dependent (Task 5E
construction). Square-only episodes (every grid H = W, so ROT90 keeps the shape) and demonstration
count 1 or 3-4 are drawn per unit. Training batch (32): 4 groups (16) + 12 singles (3 per op) + 4
pairing; each group / single: square-only with p = 0.5, 1 demonstration with p = 1/3.
Fresh monitor / final sets exclude every grid of every earlier evaluation set (5B-review / 5D-R isolated
tasks, 5D-R flood fill, 5D, 5E monitor + final) and each other; training excludes all of them.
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
from scripts.task5d import FN, OPS, _ghash, _same  # noqa: E402
from scripts import task5e as E5  # noqa: E402
from scripts.task5e import (CANVAS, DEPTH, PAIRS, agg, build_inducer, derange_demos, file_sha, group_stats,  # noqa: E402
                            load_5d, lr_factor, make_pairing, predict_inducer, samples_of, score, state_hash)
from srsi_model.budget import GPUBudget  # noqa: E402
from srsi_model.model import count_parameters  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "runs5f"
CKPT_5D, CKPT_5D_SHA = E5.CKPT_5D, E5.CKPT_5D_SHA
LEDGERS = {"profile": (OUT / "gpu_ledger_profile.json", 120), "train": (OUT / "gpu_ledger_train.json", 900),
           "evaluate": (OUT / "gpu_ledger_eval.json", 300)}
BATCH, CLIP = 32, 1.0
LR_A, LR_B, LAMBDA0, LAMBDA_END_FRAC = 1e-3, 3e-4, 1.0, 0.6


def _rng(*key):
    return np.random.default_rng(int.from_bytes(hashlib.sha256("|".join(map(str, ("t5f",) + key)).encode()).digest()[:8], "little"))


# ---------------------------------------------------------------- grids and episodes
def grid(rng, exclude, square=False):
    """As task5d.sample_grid (four pairwise-different outputs), optionally square."""
    while True:
        H = int(rng.integers(2, 7)); W = H if square else int(rng.integers(2, 7))
        cols = rng.choice(np.arange(1, 10), size=int(rng.integers(1, 4)), replace=False)
        g = np.where(rng.random((H, W)) < rng.uniform(0.3, 0.8), rng.choice(cols, size=(H, W)), 0).astype(np.int8)
        if not g.any() or _ghash(g) in exclude:
            continue
        outs = [f(g) for f in FN]
        if all(not _same(outs[i], outs[j]) for i in range(4) for j in range(i + 1, 4)):
            return g


def _n_demos(rng):
    return 1 if rng.random() < 1 / 3 else int(rng.integers(3, 5))


def make_group(rng, exclude, gid, square=None, n=None):
    square = bool(rng.random() < 0.5) if square is None else square
    n = _n_demos(rng) if n is None else n
    xs = [grid(rng, exclude, square) for _ in range(n)]; q = grid(rng, exclude, square)
    out = [E5.ep(a, xs, q, "group", group=gid) for a in range(4)]
    for e in out:
        e["square"], e["n_demos"] = square, n
    return out


def make_single(rng, exclude, op, square=None, n=None):
    square = bool(rng.random() < 0.5) if square is None else square
    n = _n_demos(rng) if n is None else n
    e = E5.ep(op, [grid(rng, exclude, square) for _ in range(n)], grid(rng, exclude, square), "single")
    e["square"], e["n_demos"] = square, n
    return e


def make_pair_ep(rng, exclude, k):
    e = make_pairing(rng, exclude, k)
    e["square"] = all(x.shape[0] == x.shape[1] for x in list(e["xs"]) + [e["query"]]); e["n_demos"] = 4
    return e


def train_batch(step, exclude):
    rng = _rng("train", step); out = []
    for g in range(4):
        out += make_group(rng, exclude, f"t{step}-{g}")
    out += [make_single(rng, exclude, (i + step) % 4) for i in range(12)]
    out += [make_pair_ep(rng, exclude, (4 * step + i) % 6) for i in range(4)]
    return out


def previous_eval_hashes():
    """Every grid of every earlier evaluation set in this environment family."""
    hs = set()
    from scripts import task5b_controlled as C, task5d as D, task5dr as R
    for t in C.TASKS:
        ev, _ = C.eval_set(t); hs |= {_ghash(s[3]) for s in ev}
    fl, _, _ = R.flood_eval_set(); hs |= {_ghash(s[3]) for s in fl}
    g5d, _ = D.eval_grids(); hs |= {_ghash(g) for g in g5d}
    _, _, ex5e = E5.monitor_and_final_sets(); hs |= set(ex5e)
    return frozenset(hs)


def eval_set(name, n_groups_mixed, n_groups_square, n_single1_per_op, n_pairing_per, exclude):
    rng = _rng(name); eps = []
    for g in range(n_groups_mixed):
        eps += make_group(rng, exclude, f"{name}-m{g}", square=False, n=int(rng.integers(3, 5)))
    for g in range(n_groups_square):
        eps += make_group(rng, exclude, f"{name}-s{g}", square=True, n=int(rng.integers(3, 5)))
    for o in range(4):
        for _ in range(n_single1_per_op):
            eps.append(make_single(rng, exclude, o, square=bool(rng.random() < 0.5), n=1))
    for k in range(6):
        for _ in range(n_pairing_per):
            eps.append(make_pair_ep(rng, exclude, k))
    return eps, frozenset({_ghash(x) for e in eps for x in list(e["xs"]) + [e["query"]]})


def all_sets():
    prev = previous_eval_hashes()
    mon, hm = eval_set("monitor", 16, 16, 8, 6, prev)
    fin, hf = eval_set("final", 64, 64, 32, 20, prev | hm)
    return mon, fin, prev | hm | hf, len(prev)


def overfit_set(exclude):
    rng = _rng("overfit"); eps = []
    for o in range(4):
        for i in range(16):
            eps.append(make_single(rng, exclude, o, square=bool(i % 2), n=1 if i % 4 == 0 else 3))
    return eps


# ---------------------------------------------------------------- representation metrics
def targets(ops, Emb):
    return Emb[torch.as_tensor(ops, device=Emb.device)]


def nmse(r, t):
    return ((r - t).pow(2).sum(-1) / t.pow(2).sum(-1))


@torch.no_grad()
def rep_metrics(ind, eps, Emb, dev, demos=None):
    ind.eval()
    r = ind.encoder([e["demos"] for e in eps] if demos is None else demos, dev)
    ops = np.array([e["op"] for e in eps]); t = targets(ops, Emb)
    d = torch.cdist(r, Emb).cpu().numpy()
    near = d.argmin(1)
    return {"nearest_acc": float((near == ops).mean()), "nmse": float(nmse(r, t).mean()),
            "cosine": float(torch.nn.functional.cosine_similarity(r, t, dim=-1).mean()),
            "rule_norm": float(r.norm(dim=-1).mean()),
            "nearest_by_op": {OPS[a]: float((near[ops == a] == a).mean()) for a in range(4) if (ops == a).any()},
            "mean_dist_by_true_op": {OPS[a]: {OPS[c]: float(d[ops == a, c].mean()) for c in range(4)} for a in range(4) if (ops == a).any()},
            "nearest": near.tolist()}


def subsets(eps):
    S = {"groups_mixed": [e["kind"] == "group" and not e["square"] for e in eps],
         "groups_square": [e["kind"] == "group" and e["square"] for e in eps],
         "single_1demo": [e["kind"] == "single" and e["n_demos"] == 1 for e in eps],
         "pairing": [e["kind"] == "pairing" for e in eps]}
    S["groups_all"] = [a or b for a, b in zip(S["groups_mixed"], S["groups_square"])]
    S["all"] = [True] * len(eps)
    return {k: [e for e, m in zip(eps, v) if m] for k, v in S.items() if any(v)}


def full_eval(ind, eps, Emb, dev, depths=(DEPTH,)):
    """Representation + query metrics on each subset; re-pairing and controls on pairing / groups."""
    out = {}
    for name, sub in subsets(eps).items():
        rm = rep_metrics(ind, sub, Emb, dev); rm.pop("nearest")
        P = predict_inducer(ind, sub, dev, depths=depths); rows = score(sub, P[DEPTH])
        row = {"rep": rm, "query": agg(rows)}
        if any(e["kind"] == "group" for e in sub) and name.startswith("groups"):
            row["groups"] = group_stats(sub, rows, P[DEPTH])
        if len(depths) > 1:
            row["query_by_loop"] = {str(t): agg(score(sub, P[t]))["exact"] for t in depths}
        out[name] = row
    p = [e for e in eps if e["kind"] == "pairing"]
    if p:
        pp = predict_inducer(ind, p, dev)[DEPTH]; ok = [bool(r["exact"]) for r in score(p, pp)]
        other = [e["pair"][0] if e["op"] == e["pair"][1] else e["pair"][1] for e in p]
        rep = [tuple((x, FN[o](x)) for x in e["xs"]) for e, o in zip(p, other)]
        prp = predict_inducer(ind, p, dev, demos=rep)[DEPTH]; rok = [bool(r["exact"]) for r in score(p, prp, other)]
        rrm = rep_metrics(ind, [dict(e, op=o) for e, o in zip(p, other)], Emb, dev, demos=rep)
        out["pairing_repaired"] = {"follows_other_op": float(np.mean(rok)),
                                   "follows_other_given_original_correct": float(np.mean([r for r, o in zip(rok, ok) if o])) if any(ok) else None,
                                   "prediction_changed": float(np.mean([not _same(a[0], b[0]) for a, b in zip(pp, prp)])),
                                   "nearest_is_other_op": rrm["nearest_acc"], "unordered_baseline": 0.5,
                                   "by_pair": {f"{OPS[a]}/{OPS[b]}": float(np.mean([x for x, e in zip(ok, p) if e["pair"] == (a, b)])) for a, b in PAIRS}}
    g = [e for e in eps if e["kind"] == "group"]
    if g:
        out["controls_groups"] = {"removed": agg(score(g, predict_inducer(ind, g, dev, demos=[()] * len(g))[DEPTH]))["exact"],
                                  "shuffled": agg(score(g, predict_inducer(ind, g, dev, demos=derange_demos(g, 5))[DEPTH]))["exact"]}
    return out


def criteria(ev, phase_a_query=None):
    c = {"nearest_embedding_acc>=0.90": ev["all"]["rep"]["nearest_acc"] >= 0.90,
         "query_exact>=0.85": ev["all"]["query"]["exact"] >= 0.85,
         "pairing_exact>=0.80": ev["pairing"]["query"]["exact"] >= 0.80,
         "repairing_correct_given_original_correct>=0.80": (ev["pairing_repaired"]["follows_other_given_original_correct"] or 0) >= 0.80,
         "square_only_query_exact>=0.85": ev["groups_square"]["query"]["exact"] >= 0.85}
    if phase_a_query is not None:
        c["phaseB_retention: query_exact>=0.85 and >= phaseA-0.05"] = ev["all"]["query"]["exact"] >= max(0.85, phase_a_query - 0.05)
        c.pop("nearest_embedding_acc>=0.90")                          # Phase A criterion; reported for B, not required
    return c


def lambda_at(step, steps):
    """Representation-loss coefficient in Phase B: 1 -> 0 linearly over the first 60%, then 0."""
    return LAMBDA0 * max(0.0, 1.0 - step / (LAMBDA_END_FRAC * steps))


def grad_parts(enc):
    g = {}
    for n, p in enc.named_parameters():
        if p.grad is None:
            continue
        k = n.split(".")[0] if not n.startswith("blocks.") else f"block{n.split('.')[1]}_{'attn' if ('.qkv.' in n or '.proj.' in n) else 'ffn' if '.ff' in n else 'ln'}"
        g[k] = g.get(k, 0.0) + float(p.grad.pow(2).sum())
    return {k: v ** 0.5 for k, v in g.items()}


# ---------------------------------------------------------------- stages
def setup(dev, encoder_state=None):
    assert file_sha(CKPT_5D) == CKPT_5D_SHA
    ind = build_inducer("5d", encoder_state).to(dev)
    ind.backbone.requires_grad_(False)
    Emb = ind.backbone.op_embed.weight.detach().clone()
    return ind, Emb


def stage_profile():
    dev = E5.device(); mon, fin, ex, _ = all_sets()
    ind, Emb = setup(dev); opt = torch.optim.AdamW(ind.encoder.parameters(), lr=1e-4)
    res = {}
    for phase in ("A", "B"):
        ts, gen = [], []
        for s in range(15):
            t0 = time.time(); bt = train_batch(90_000 + s, ex); gen.append(time.time() - t0)
            E5.sync(dev); t = time.time()
            if phase == "A":
                r = ind.encoder([e["demos"] for e in bt], dev); loss = nmse(r, targets([e["op"] for e in bt], Emb)).mean()
            else:
                outs, b = ind(samples_of(bt), DEPTH, CANVAS, dev, read_at=[DEPTH]); loss = loss_per_example(outs[DEPTH], b)[0]
            opt.zero_grad(); loss.backward(); opt.step(); E5.sync(dev); ts.append(time.time() - t)
        res[phase] = {"gpu_step_s_median": float(np.median(ts[3:])), "batch_gen_s_median": float(np.median(gen[3:]))}
    E5.sync(dev); t = time.time(); full_eval(ind, mon, Emb, dev); E5.sync(dev); res["monitor_eval_s"] = time.time() - t
    res["n_monitor"], res["n_final"] = len(mon), len(fin)
    print(json.dumps(res)); (OUT / "profile.json").write_text(json.dumps(res, indent=1))


def stage_overfit(max_steps=1500):
    dev = E5.device(); _, _, ex, _ = all_sets()
    ind, Emb = setup(dev)
    data = overfit_set(ex); ops = [e["op"] for e in data]; t = targets(ops, Emb)
    opt = torch.optim.AdamW(ind.encoder.parameters(), lr=1e-3, weight_decay=0.0, betas=(0.9, 0.95))
    log = {"n": len(data), "by_op": {o: ops.count(i) for i, o in enumerate(OPS)}, "curve": []}
    ind.train(); passed = False
    for step in range(1, max_steps + 1):
        r = ind.encoder([e["demos"] for e in data], dev); loss = nmse(r, t).mean()
        opt.zero_grad(); loss.backward(); torch.nn.utils.clip_grad_norm_(ind.encoder.parameters(), CLIP); opt.step()
        if step % 50 == 0 or step == 1:
            m = rep_metrics(ind, data, Emb, dev); m.pop("nearest"); ind.train()
            log["curve"].append({"step": step, "loss": float(loss), **{k: m[k] for k in ("nearest_acc", "nmse", "cosine", "rule_norm")}, "nearest_by_op": m["nearest_by_op"]})
            print(json.dumps(log["curve"][-1]), flush=True)
            if m["nearest_acc"] == 1.0 and m["nmse"] < 0.05:
                passed = True; break
    log.update({"passed": passed, "steps": step, "criterion": "nearest_acc == 1.0 and nmse < 0.05 on the 64 training episodes"})
    (OUT / "overfit.json").write_text(json.dumps(log, indent=1))
    torch.save({"encoder": ind.encoder.state_dict(), "optimizer": opt.state_dict(), "step": step}, OUT / "ckpt" / "overfit.pt")


def train_loop(phase, steps, ind, Emb, dev, mon, ex, opt, log):
    bb_hash = state_hash(ind.backbone)
    eval_every = max(100, steps // 10); save_at = {steps // 4, steps // 2, 3 * steps // 4, steps}
    log["curve"].append({"step": 0, "train_s": 0.0, "lambda": None, **slim(full_eval(ind, mon, Emb, dev))})
    peak = LR_A if phase == "A" else LR_B
    train_s = 0.0; ind.train(); E5.sync(dev); t0 = time.time()
    for step in range(1, steps + 1):
        bt = train_batch(step + (0 if phase == "A" else 1_000_000), ex)   # Phase B continues on UNSEEN episodes
        for g in opt.param_groups:
            g["lr"] = peak * lr_factor(step, steps)
        tgt = targets([e["op"] for e in bt], Emb)
        if phase == "A":
            r = ind.encoder([e["demos"] for e in bt], dev); lr_ = nmse(r, tgt).mean(); lq = None; lam = 1.0; loss = lr_
        else:
            lam = lambda_at(step, steps)
            outs, b = ind(samples_of(bt), DEPTH, CANVAS, dev, read_at=[DEPTH])
            lq = loss_per_example(outs[DEPTH], b)[0]; lr_ = nmse(b["rule_vec"], tgt).mean()
            loss = lq + lam * lr_
        opt.zero_grad(set_to_none=True); loss.backward()
        if step % 20 == 0:
            log["grad"].append({"step": step, **grad_parts(ind.encoder), "rep_loss": float(lr_), "query_loss": None if lq is None else float(lq), "lambda": lam})
        torch.nn.utils.clip_grad_norm_(ind.encoder.parameters(), CLIP); opt.step()
        if step % eval_every == 0 or step in save_at:
            E5.sync(dev); train_s += time.time() - t0
            if step % eval_every == 0 or step == steps:
                ev = full_eval(ind, mon, Emb, dev); ind.train()
                log["curve"].append({"step": step, "train_s": round(train_s, 2), "lambda": lam, "rep_loss": float(lr_),
                                     "query_loss": None if lq is None else float(lq), **slim(ev)})
                c = log["curve"][-1]
                print(json.dumps({"phase": phase, "step": step, "t": round(train_s, 1), "lam": round(lam, 3), "near": round(c["nearest_acc"], 3),
                                  "nmse": round(c["nmse"], 3), "q": round(c["query_exact"], 3), "sq": round(c["square_query_exact"], 3),
                                  "pair": round(c["pairing_exact"], 3), "repair|ok": c["repair_given_correct"], "ops": c["per_op"]}), flush=True)
            if step in save_at:
                tag = "final" if step == steps else f"step{step:05d}"
                torch.save({"encoder": ind.encoder.state_dict(), "optimizer": opt.state_dict(), "step": step, "phase": phase},
                           OUT / "ckpt" / f"phase{phase}_{tag}.pt")
            (OUT / f"phase{phase}.json").write_text(json.dumps(log, indent=1))
            E5.sync(dev); t0 = time.time()
    log["train_s"] = round(train_s, 2)
    log["backbone_unchanged"] = state_hash(ind.backbone) == bb_hash
    assert log["backbone_unchanged"]
    ev = full_eval(ind, mon, Emb, dev)
    log["monitor_final"] = ev; log["monitor_criteria"] = criteria(ev)
    (OUT / f"phase{phase}.json").write_text(json.dumps(log, indent=1))
    assert file_sha(CKPT_5D) == CKPT_5D_SHA


def slim(ev):
    a = ev["all"]
    return {"nearest_acc": a["rep"]["nearest_acc"], "nmse": a["rep"]["nmse"], "cosine": a["rep"]["cosine"], "rule_norm": a["rep"]["rule_norm"],
            "query_exact": a["query"]["exact"], "per_op": {o: round(a["query"][o]["exact"], 3) for o in OPS if o in a["query"]},
            "square_query_exact": ev["groups_square"]["query"]["exact"], "square_nearest": ev["groups_square"]["rep"]["nearest_acc"],
            "single1_query_exact": ev["single_1demo"]["query"]["exact"], "pairing_exact": ev["pairing"]["query"]["exact"],
            "pairing_nearest": ev["pairing"]["rep"]["nearest_acc"],
            "complete_group": ev["groups_all"]["groups"]["complete_group"],
            "repair_given_correct": ev["pairing_repaired"]["follows_other_given_original_correct"]}


def stage_phase(phase, steps):
    dev = E5.device(); mon, _, ex, nprev = all_sets()
    enc_state = None
    if phase == "B":
        a = json.loads((OUT / "phaseA.json").read_text())
        assert all(a["monitor_criteria"].values()), "Phase B runs only if Phase A passes on the monitor set"
        enc_state = torch.load(OUT / "ckpt" / "phaseA_final.pt", map_location="cpu", weights_only=False)["encoder"]
    else:
        o = json.loads((OUT / "overfit.json").read_text())
        assert o["passed"], "Phase A runs only if the overfit gate passed"
    ind, Emb = setup(dev, enc_state)
    opt = torch.optim.AdamW(ind.encoder.parameters(), lr=LR_A if phase == "A" else LR_B, weight_decay=0.0, betas=(0.9, 0.95))
    log = {"phase": phase, "steps": steps, "n_prev_eval_grids_excluded": nprev, "n_params_encoder": count_parameters(ind.encoder),
           "presentations": steps * BATCH, "stream_steps": f"{1 if phase == 'A' else 1_000_001}-{steps if phase == 'A' else 1_000_000 + steps}",
           "curve": [], "grad": []}
    train_loop(phase, steps, ind, Emb, dev, mon, ex, opt, log)


def stage_evaluate():
    dev = E5.device(); _, fin, _, _ = all_sets()
    out = {"n_final": {k: len(v) for k, v in subsets(fin).items()}, "phases": {}}
    bb = load_5d().to(dev)
    g = [e for e in fin if e["kind"] == "group"]
    tok = E5.predict_token(bb, fin, dev, [e["op"] for e in fin])[DEPTH]
    out["reference_explicit_token"] = {"all": agg(score(fin, tok))["exact"],
                                       "groups_square": agg(score([e for e in fin if e["kind"] == "group" and e["square"]],
                                                                  [p for p, e in zip(tok, fin) if e["kind"] == "group" and e["square"]]))["exact"]}
    a_q = None
    for phase in ("A", "B"):
        f = OUT / "ckpt" / f"phase{phase}_final.pt"
        if not f.exists():
            out["phases"][phase] = "not run"; continue
        ind, Emb = setup(dev, torch.load(f, map_location="cpu", weights_only=False)["encoder"])
        ev = full_eval(ind, fin, Emb, dev, depths=(1, 2, 4))
        crit = criteria(ev, a_q if phase == "B" else None)
        out["phases"][phase] = {"eval": ev, "criteria": crit, "success": all(crit.values())}
        if phase == "A":
            a_q = ev["all"]["query"]["exact"]
        print(phase, json.dumps(crit), flush=True)
    (OUT / "final_eval.json").write_text(json.dumps(out, indent=1))
    assert file_sha(CKPT_5D) == CKPT_5D_SHA


if __name__ == "__main__":
    (OUT / "ckpt").mkdir(parents=True, exist_ok=True)
    stage = sys.argv[1]
    ledger, cap = LEDGERS["profile" if stage == "profile" else "evaluate" if stage == "evaluate" else "train"]
    with GPUBudget(ledger, cap, f"task5f:{stage}"):
        {"profile": stage_profile, "overfit": stage_overfit, "evaluate": stage_evaluate,
         "phaseA": lambda: stage_phase("A", int(sys.argv[2])), "phaseB": lambda: stage_phase("B", int(sys.argv[2]))}[stage]()
