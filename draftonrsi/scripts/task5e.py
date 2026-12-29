"""Task 5E: demonstration-conditioned rule induction on top of the Task 5D execution backbone.

    .venv/bin/python scripts/task5e.py profile            # step cost (profile ledger)
    .venv/bin/python scripts/task5e.py train ARM STEPS    # ARM in frozen | joint | scratch (training ledger, 900 GPU-s shared)
    .venv/bin/python scripts/task5e.py evaluate           # fresh final set, all arms + references (evaluation ledger)

Arms (configs/task5e_prereg.json):
  frozen   5D backbone (runs5d/ckpt/step040000.pt) frozen; fresh DemoEncoder trained by the query loss
  joint    limited joint fine-tuning, run only if `frozen` fails the criteria on the MONITOR set:
           starts from the 5D backbone and the frozen arm's final encoder; backbone lr 1e-4, encoder 3e-4
  scratch  seed-0 backbone + fresh encoder, all trained, same episodes and steps as `frozen`
References (no training): explicit operation token on the 5D backbone; no token / no demonstrations.

Episodes (operations COPY, FLIPH, FLIPV, ROT90; sides 2-6; canvas 6; srsi_env.ops semantics):
  every demonstration input and query has four pairwise-different outputs, so one demonstration
  identifies the operation and the four query answers differ;
  counterfactual group: identical demonstration inputs and query, demonstration outputs from each
  of the 4 operations (4 episodes);
  pairing-dependent: for an operation pair (a, b), demonstration inputs form orbits of
  h = a^-1 o b (two 2-orbits, or one 4-orbit for COPY/ROT90), so the UNORDERED inputs and outputs
  are consistent with both a and b; only the input-output pairing identifies the operation.
  Verified by brute force for every such episode.
Training batch (32): 4 counterfactual groups (16) + 12 singles (3 per op) + 4 pairing-dependent;
3-4 demonstrations (pairing: 4). Fresh every step; monitor and final grids are excluded.
Loss: the 5B per-example loss at loop 2. AdamW (0.9, 0.95), no weight decay, clip 1.0, 5% warm-up
then cosine to 5% of the peak.
"""
import hashlib
import json
import math
import sys
import time
from collections import Counter
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from scripts.task5b_train import loss_per_example  # noqa: E402
from scripts.task5d import FN, OPS, _ghash, _same, sample_grid  # noqa: E402
from srsi_data.metrics import query_metrics  # noqa: E402
from srsi_env.ops import fliph, flipv  # noqa: E402
from srsi_model.budget import GPUBudget  # noqa: E402
from srsi_model.data import collate  # noqa: E402
from srsi_model.model import LoopedReasoner, ModelConfig, count_parameters, decode  # noqa: E402
from srsi_model.rule_encoder import DemoEncoder, RuleInducer  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "runs5e"
CKPT_5D = ROOT / "runs5d" / "ckpt" / "step040000.pt"
CKPT_5D_SHA = "852a0e4208494286f7014d3d0ee7b34619248272cbf09058bfcf476405acf7f3"
LEDGERS = {"profile": (OUT / "gpu_ledger_profile.json", 120), "train": (OUT / "gpu_ledger_train.json", 900),
           "evaluate": (OUT / "gpu_ledger_eval.json", 300)}
CANVAS, DEPTH, BATCH, CLIP, WARM, FLOOR = 6, 2, 32, 1.0, 0.05, 0.05
ARMS = {"frozen": {"enc_lr": 1e-3, "bb_lr": 0.0, "init": "5d"},
        "joint": {"enc_lr": 3e-4, "bb_lr": 1e-4, "init": "5d"},
        "scratch": {"enc_lr": 1e-3, "bb_lr": 1e-3, "init": "scratch"}}
INV = [lambda g: g.copy(), fliph, flipv, lambda g: np.ascontiguousarray(np.rot90(g, 1))]
PAIRS = [(a, b) for a in range(4) for b in range(a + 1, 4)]
EXEC = ("exact", "fg_precision", "fg_recall", "exact_true_dims", "dims")


def _rng(*key):
    return np.random.default_rng(int.from_bytes(hashlib.sha256("|".join(map(str, ("t5e",) + key)).encode()).digest()[:8], "little"))


def file_sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


# ---------------------------------------------------------------- episodes
def ep(op, xs, q, kind, group=None, pair=None):
    return {"op": op, "demos": tuple((x, FN[op](x)) for x in xs), "query": q, "target": FN[op](q), "kind": kind,
            "group": group, "pair": pair, "xs": xs}


def consistent_unordered(xs, ys):
    """Operations whose outputs on the inputs equal the given outputs as MULTISETS (pairing ignored)."""
    want = Counter(_ghash(y) for y in ys)
    return {c for c in range(4) if Counter(_ghash(FN[c](x)) for x in xs) == want}


def consistent_ordered(xs, ys):
    return {c for c in range(4) if all(_same(FN[c](x), y) for x, y in zip(xs, ys))}


def make_group(rng, exclude, gid):
    n = int(rng.integers(3, 5))
    xs = [sample_grid(rng, exclude) for _ in range(n)]; q = sample_grid(rng, exclude)
    return [ep(a, xs, q, "group", group=gid) for a in range(4)]


def make_single(rng, exclude, op):
    n = int(rng.integers(3, 5))
    return ep(op, [sample_grid(rng, exclude) for _ in range(n)], sample_grid(rng, exclude), "single")


def make_pairing(rng, exclude, k):
    """Verified pairing-dependent episode for operation pair PAIRS[k]; true op chosen at random."""
    a, b = PAIRS[k]
    h = lambda x: INV[a](FN[b](x))
    while True:
        base = sample_grid(rng, exclude)
        if _same(h(h(base)), base):                                    # involution: two 2-orbits
            x2 = sample_grid(rng, exclude)
            xs = [base, h(base), x2, h(x2)]
        else:                                                          # COPY / ROT90: one 4-orbit (square grid)
            if base.shape[0] != base.shape[1]:
                continue
            xs = [base, h(base), h(h(base)), h(h(h(base)))]
        hs = [_ghash(x) for x in xs]
        if len(set(hs)) != 4 or any(x in exclude for x in hs):
            continue
        if not all(len({_ghash(FN[c](x)) for c in range(4)}) == 4 for x in xs):
            continue
        true = a if rng.random() < 0.5 else b
        order = rng.permutation(4); xs = [xs[i] for i in order]
        ys = [FN[true](x) for x in xs]
        U = consistent_unordered(xs, ys)
        if {a, b} <= U and consistent_ordered(xs, ys) == {true}:
            e = ep(true, xs, sample_grid(rng, exclude), "pairing", pair=(a, b))
            e["unordered_consistent"] = sorted(U)
            return e


def train_batch(step, exclude):
    rng = _rng("train", step); out = []
    for g in range(4):
        out += make_group(rng, exclude, f"t{step}-{g}")
    for i in range(12):
        out.append(make_single(rng, exclude, (i + step) % 4))
    for i in range(4):
        out.append(make_pairing(rng, exclude, (4 * step + i) % 6))
    return out


def eval_set(name, n_groups, n_pairing_per, exclude=frozenset()):
    rng = _rng(name); eps = []
    for g in range(n_groups):
        eps += make_group(rng, exclude, f"{name}-{g}")
    for k in range(6):
        for _ in range(n_pairing_per):
            eps.append(make_pairing(rng, exclude, k))
    hashes = {_ghash(x) for e in eps for x in list(e["xs"]) + [e["query"]]}
    return eps, frozenset(hashes)


def samples_of(eps):
    return [(f"e{i}", 0, e["demos"], e["query"], e["target"].astype(np.int8)) for i, e in enumerate(eps)]


# ---------------------------------------------------------------- models
def load_5d():
    ck = torch.load(CKPT_5D, map_location="cpu", weights_only=False)
    m = LoopedReasoner(ModelConfig(**ck["model_config"])); m.load_state_dict(ck["model"])
    return m


def build_inducer(init, encoder_state=None):
    if init == "5d":
        bb = load_5d()
    else:
        torch.manual_seed(0); bb = LoopedReasoner(ModelConfig(d_model=128, n_heads=4, d_ffn=512, n_blocks=2, max_loops=16, n_ops=4))
    torch.manual_seed(1)
    enc = DemoEncoder(d_out=bb.cfg.d_model)
    with torch.no_grad():                                              # start at the centre of the op-token cloud
        enc.out.bias.copy_(bb.op_embed.weight.mean(0))
    if encoder_state is not None:
        enc.load_state_dict(encoder_state)
    return RuleInducer(bb, enc)


def state_hash(module):
    h = hashlib.sha256()
    for k, v in sorted(module.state_dict().items()):
        h.update(k.encode()); h.update(v.detach().cpu().contiguous().numpy().tobytes())
    return h.hexdigest()


def device():
    return torch.device("mps" if torch.backends.mps.is_available() else "cpu")


def sync(dev):
    if dev.type == "mps":
        torch.mps.synchronize()


def lr_factor(step, total):
    w = max(1, int(WARM * total))
    if step <= w:
        return step / w
    f = (step - w) / max(1, total - w)
    return FLOOR + (1 - FLOOR) * 0.5 * (1 + math.cos(math.pi * f))


# ---------------------------------------------------------------- prediction and metrics
@torch.no_grad()
def predict_inducer(ind, eps, dev, depths=(DEPTH,), demos=None):
    ind.eval()
    s = samples_of(eps)
    outs, _ = ind([(*x[:4], None) for x in s], max(depths), CANVAS, dev, read_at=list(depths),
                  demos_override=demos)
    res = {}
    for t in depths:
        gr, _, _ = decode(*outs[t], CANVAS)
        res[t] = list(zip(gr, outs[t][0].argmax(-1).cpu().numpy().astype(np.int8)))
    return res


@torch.no_grad()
def predict_token(bb, eps, dev, ops, depths=(DEPTH,)):
    """5D backbone, query only, with operation token ops[i] (None = no token)."""
    bb.eval()
    b = collate([(f"e{i}", 0, (), e["query"], None) for i, e in enumerate(eps)], CANVAS, dev, ops=ops)
    outs = bb(b, max(depths), read_at=list(depths))
    res = {}
    for t in depths:
        gr, _, _ = decode(*outs[t], CANVAS)
        res[t] = list(zip(gr, outs[t][0].argmax(-1).cpu().numpy().astype(np.int8)))
    return res


def score(eps, pred, expected_op=None):
    """Per-episode metric rows against FN[expected op](query) (default: the episode's own op)."""
    rows = []
    for i, e in enumerate(eps):
        op = e["op"] if expected_op is None else expected_op[i]
        rows.append({**query_metrics(pred[i][0], FN[op](e["query"]), pred[i][1], extended=True), "op": op})
    return rows


def agg(rows):
    out = {"exact": float(np.mean([r["exact"] for r in rows]))}
    for o in range(4):
        rs = [r for r in rows if r["op"] == o]
        if rs:
            out[OPS[o]] = {k: (float(np.mean([r[k] for r in rs if r[k] is not None])) if any(r[k] is not None for r in rs) else None) for k in EXEC}
    return out


def group_stats(eps, rows, pred):
    groups = {}
    for i, e in enumerate(eps):
        if e["kind"] == "group":
            groups.setdefault(e["group"], []).append(i)
    complete = float(np.mean([all(rows[i]["exact"] for i in g) for g in groups.values()]))
    follow, changed = [], []
    for g in groups.values():
        for i in g:
            for j in g:
                if i != j and rows[i]["exact"]:
                    follow.append(bool(rows[j]["exact"])); changed.append(not _same(pred[i][0], pred[j][0]))
    return {"n_groups": len(groups), "complete_group": complete,
            "changed_rule_follows_given_correct": float(np.mean(follow)) if follow else None,
            "changed_rule_output_changes_given_correct": float(np.mean(changed)) if changed else None,
            "n_pairs_given_correct": len(follow)}


def derange_demos(eps, seed):
    rng = _rng("derange", seed); out = []
    for e in eps:
        n = len(e["demos"])
        while True:
            p = rng.permutation(n)
            if (p != np.arange(n)).all():
                break
        out.append(tuple((e["demos"][i][0], e["demos"][p[i]][1]) for i in range(n)))
    return out


def monitor(ind, mon, dev):
    g = [e for e in mon if e["kind"] == "group"]; p = [e for e in mon if e["kind"] == "pairing"]
    pg = predict_inducer(ind, g, dev)[DEPTH]; rg = score(g, pg)
    pp = predict_inducer(ind, p, dev)[DEPTH]; rp = score(p, pp)
    return {"groups": {**agg(rg), **group_stats(g, rg, pg)}, "pairing": agg(rp)}


def criteria(r):
    g = r["original"]["groups"]
    per = [g[o]["exact"] for o in OPS]
    return {"overall_exact>=0.90": g["exact"] >= 0.90, "every_op>=0.80": min(per) >= 0.80,
            "complete_group>=0.75": g["complete_group"] >= 0.75,
            "changed_rule_given_correct>=0.85": (g["changed_rule_follows_given_correct"] or 0) >= 0.85,
            "no_demo_matched_groups<=0.25": r["removed"]["groups"]["exact"] <= 0.25}


# ---------------------------------------------------------------- stages
def stage_profile():
    dev = device(); mon, ex = eval_set("monitor", 8, 2)
    res = {}
    for arm in ("frozen", "scratch"):
        ind = build_inducer(ARMS[arm]["init"]).to(dev)
        if arm == "frozen":
            ind.backbone.requires_grad_(False)
        opt = torch.optim.AdamW([p for p in ind.parameters() if p.requires_grad], lr=1e-4)
        gen, ts = [], []
        for s in range(15):
            t0 = time.time(); bt = samples_of(train_batch(50_000 + s, ex)); gen.append(time.time() - t0)
            sync(dev); t = time.time()
            outs, b = ind(bt, DEPTH, CANVAS, dev, read_at=[DEPTH])
            loss = loss_per_example(outs[DEPTH], b)[0]; opt.zero_grad(); loss.backward(); opt.step(); sync(dev)
            ts.append(time.time() - t)
        res[arm] = {"gpu_step_s_median": float(np.median(ts[3:])), "batch_gen_s_median": float(np.median(gen[3:]))}
    sync(dev); t = time.time(); monitor(ind, mon, dev); sync(dev); res["monitor_eval_s_16groups"] = time.time() - t
    print(json.dumps(res)); (OUT / "profile.json").write_text(json.dumps(res, indent=1))


def monitor_and_final_sets():
    mon, ex_m = eval_set("monitor", 32, 8)                             # 128 group episodes + 48 pairing
    fin, ex_f = eval_set("final", 128, 20, exclude=ex_m)               # 512 group episodes + 120 pairing
    return mon, fin, ex_m | ex_f


def stage_train(arm, steps):
    assert file_sha(CKPT_5D) == CKPT_5D_SHA, "Task 5D checkpoint changed"
    dev = device(); cfg = ARMS[arm]
    mon, fin, exclude = monitor_and_final_sets()
    enc_state = None
    if arm == "joint":
        enc_state = torch.load(OUT / "ckpt" / "frozen_final.pt", map_location="cpu", weights_only=False)["encoder"]
    ind = build_inducer(cfg["init"], enc_state).to(dev)
    frozen = cfg["bb_lr"] == 0.0
    if frozen:
        ind.backbone.requires_grad_(False)
    bb_hash0 = state_hash(ind.backbone)
    groups = [{"params": list(ind.encoder.parameters()), "lr": cfg["enc_lr"], "peak": cfg["enc_lr"]}]
    if not frozen:
        groups.append({"params": list(ind.backbone.parameters()), "lr": cfg["bb_lr"], "peak": cfg["bb_lr"]})
    opt = torch.optim.AdamW(groups, weight_decay=0.0, betas=(0.9, 0.95))
    trainable = [p for g in groups for p in g["params"]]
    log = {"arm": arm, "steps": steps, "config": cfg, "n_params": {"backbone": count_parameters(ind.backbone), "encoder": count_parameters(ind.encoder),
           "trainable": sum(p.numel() for p in trainable)}, "backbone_hash_start": bb_hash0, "curve": [], "grad": []}
    log["curve"].append({"step": 0, "train_s": 0.0, **monitor(ind, mon, dev)})
    eval_every = max(50, steps // 10); save_at = {steps // 4, steps // 2, 3 * steps // 4, steps}
    train_s = 0.0; ind.train(); sync(dev); t0 = time.time()
    for step in range(1, steps + 1):
        bt = samples_of(train_batch(step, exclude))
        f = lr_factor(step, steps)
        for g in opt.param_groups:
            g["lr"] = g["peak"] * f
        outs, b = ind(bt, DEPTH, CANVAS, dev, read_at=[DEPTH])
        if step % 20 == 0:
            b["rule_vec"].retain_grad()
        loss, lc, ls = loss_per_example(outs[DEPTH], b)
        opt.zero_grad(set_to_none=True); loss.backward()
        if step % 20 == 0:
            gr = {"step": step, "rule_vec_grad": float(b["rule_vec"].grad.norm(dim=-1).mean()),
                  "encoder_grad": float(torch.sqrt(sum(p.grad.pow(2).sum() for p in ind.encoder.parameters() if p.grad is not None))),
                  "encoder_out_grad": float(ind.encoder.out.weight.grad.norm()),
                  "backbone_grad": (float(torch.sqrt(sum(p.grad.pow(2).sum() for p in ind.backbone.parameters() if p.grad is not None)))
                                    if not frozen else None),
                  "backbone_params_with_grad": sum(p.grad is not None for p in ind.backbone.parameters()),
                  "rule_vec_norm": float(b["rule_vec"].norm(dim=-1).mean()), "loss": float(loss)}
            log["grad"].append(gr)
        torch.nn.utils.clip_grad_norm_(trainable, CLIP); opt.step()
        if step % eval_every == 0 or step in save_at:
            sync(dev); train_s += time.time() - t0
            if step % eval_every == 0 or step == steps:
                m = monitor(ind, mon, dev); ind.train()
                log["curve"].append({"step": step, "train_s": round(train_s, 2), "loss": float(loss), "lr_factor": f, **m})
                print(json.dumps({"arm": arm, "step": step, "t": round(train_s, 1), "loss": round(float(loss), 4),
                                  "exact": round(m["groups"]["exact"], 3), "ops": {o: round(m["groups"][o]["exact"], 2) for o in OPS},
                                  "group": round(m["groups"]["complete_group"], 3), "pairing": round(m["pairing"]["exact"], 3)}), flush=True)
            if step in save_at:
                tag = "final" if step == steps else f"step{step:05d}"
                torch.save({"encoder": ind.encoder.state_dict(), "backbone": ind.backbone.state_dict(), "optimizer": opt.state_dict(),
                            "step": step, "arm": arm, "backbone_config": ind.backbone.cfg.__dict__}, OUT / "ckpt" / f"{arm}_{tag}.pt")
            (OUT / f"train_{arm}.json").write_text(json.dumps(log, indent=1))
            sync(dev); t0 = time.time()
    log["train_s"] = round(train_s, 2)
    log["backbone_hash_end"] = state_hash(ind.backbone)
    log["backbone_unchanged"] = log["backbone_hash_end"] == bb_hash0
    if frozen:
        assert log["backbone_unchanged"], "frozen backbone changed"
    log["monitor_criteria"] = criteria({"original": log["curve"][-1], "removed": monitor_removed(ind, mon, dev)})
    (OUT / f"train_{arm}.json").write_text(json.dumps(log, indent=1))
    assert file_sha(CKPT_5D) == CKPT_5D_SHA


def monitor_removed(ind, mon, dev):
    g = [e for e in mon if e["kind"] == "group"]
    return {"groups": agg(score(g, predict_inducer(ind, g, dev, demos=[()] * len(g))[DEPTH]))}


def evaluate_inducer(ind, fin, dev):
    g = [e for e in fin if e["kind"] == "group"]; p = [e for e in fin if e["kind"] == "pairing"]
    P = predict_inducer(ind, g, dev, depths=(1, 2, 4)); rg = score(g, P[DEPTH])
    res = {"original": {"groups": {**agg(rg), **group_stats(g, rg, P[DEPTH])}},
           "original_by_loop": {str(t): agg(score(g, P[t])) for t in (1, 2, 4)}}
    res["removed"] = {"groups": agg(score(g, predict_inducer(ind, g, dev, demos=[()] * len(g))[DEPTH]))}
    sh = predict_inducer(ind, g, dev, demos=derange_demos(g, 0))[DEPTH]
    res["shuffled"] = {"groups": agg(score(g, sh))}
    # mismatched: demonstrations of a DIFFERENT group's member whose op is (a + 1) % 4
    gids = sorted({e["group"] for e in g}); by = {(e["group"], e["op"]): e for e in g}
    mm_demos = [by[(gids[(gids.index(e["group"]) + 1) % len(gids)], (e["op"] + 1) % 4)]["demos"] for e in g]
    pm = predict_inducer(ind, g, dev, demos=mm_demos)[DEPTH]
    res["mismatched"] = {"follows_demonstrated_op": agg(score(g, pm, [(e["op"] + 1) % 4 for e in g]))["exact"],
                         "answers_original_op": agg(score(g, pm))["exact"]}
    pp = predict_inducer(ind, p, dev, depths=(1, 2, 4)); rp = score(p, pp[DEPTH])
    other = [e["pair"][0] if e["op"] == e["pair"][1] else e["pair"][1] for e in p]
    rep = [tuple((x, FN[o](x)) for x in e["xs"]) for e, o in zip(p, other)]      # same inputs, outputs re-paired
    prp = predict_inducer(ind, p, dev, demos=rep)[DEPTH]
    base = [1.0 / len(e["unordered_consistent"]) for e in p]          # best unordered-demonstration policy
    orig_ok = [bool(r["exact"]) for r in rp]
    changed = [not _same(a[0], b[0]) for a, b in zip(pp[DEPTH], prp)]
    rep_ok = [bool(r["exact"]) for r in score(p, prp, other)]
    res["pairing"] = {"original": agg(rp), "by_loop": {str(t): agg(score(p, pp[t]))["exact"] for t in (1, 2, 4)},
                      "unordered_baseline_expected_exact": float(np.mean(base)),
                      "n_consistent_unordered": dict(Counter(len(e["unordered_consistent"]) for e in p)),
                      "advantage_over_unordered_baseline": agg(rp)["exact"] - float(np.mean(base)),
                      "repaired_prediction_changed": float(np.mean(changed)),
                      "repaired_follows_other_given_original_correct": (float(np.mean([r for r, o in zip(rep_ok, orig_ok) if o])) if any(orig_ok) else None),
                      "n_original_correct": int(sum(orig_ok)),
                      "by_pair": {f"{OPS[a]}/{OPS[b]}": float(np.mean([r["exact"] for r, e in zip(rp, p) if e["pair"] == (a, b)])) for a, b in PAIRS},
                      "repaired_follows_other_op": agg(score(p, prp, other))["exact"],
                      "repaired_answers_original_op": agg(score(p, prp))["exact"],
                      "shuffled": agg(score(p, predict_inducer(ind, p, dev, demos=derange_demos(p, 1))[DEPTH]))["exact"]}
    res["rule_vectors"] = rule_vector_diagnostics(ind, g, dev)
    res["criteria"] = criteria(res); res["success"] = all(res["criteria"].values())
    return res


@torch.no_grad()
def rule_vector_diagnostics(ind, g, dev):
    """Diagnostic only (the representation is NOT constrained): rule-vector norms and distances to the
    pretrained operation embeddings, by the episode's true operation."""
    ind.eval()
    r = ind.encoder([e["demos"] for e in g], dev).cpu()
    E = load_5d().op_embed.weight.detach()                              # the pretrained (5D) embeddings
    d = torch.cdist(r, E).numpy(); ops = np.array([e["op"] for e in g])
    means = torch.stack([r[torch.from_numpy(ops == a)].mean(0) for a in range(4)])
    return {"rule_norm_mean": float(r.norm(dim=-1).mean()), "op_embed_norms": [float(x) for x in E.norm(dim=-1)],
            "op_embed_mean_pairwise_distance": float(torch.pdist(E).mean()),
            "mean_distance_to_op_embeds_by_true_op": {OPS[a]: {OPS[c]: float(d[ops == a, c].mean()) for c in range(4)} for a in range(4)},
            "nearest_embedding_is_true_op": float(np.mean(d.argmin(1) == ops)),
            "between_op_mean_distance": float(torch.pdist(means).mean()),
            "within_op_std_norm": float(np.mean([float(r[torch.from_numpy(ops == a)].std(0).norm()) for a in range(4)]))}


def stage_evaluate():
    assert file_sha(CKPT_5D) == CKPT_5D_SHA
    dev = device(); _, fin, _ = monitor_and_final_sets()
    g = [e for e in fin if e["kind"] == "group"]; p = [e for e in fin if e["kind"] == "pairing"]
    out = {"n_final": {"group_episodes": len(g), "groups": len(g) // 4, "pairing": len(p)}, "arms": {}, "references": {}}
    bb = load_5d().to(dev)
    tok = predict_token(bb, g, dev, [e["op"] for e in g], (1, 2, 4)); rt = score(g, tok[DEPTH])
    out["references"]["explicit_token"] = {"groups": {**agg(rt), **group_stats(g, rt, tok[DEPTH])},
                                           "pairing": agg(score(p, predict_token(bb, p, dev, [e["op"] for e in p])[DEPTH]))["exact"],
                                           "by_loop": {str(t): agg(score(g, tok[t]))["exact"] for t in (1, 2, 4)}}
    nt = predict_token(bb, g, dev, [None] * len(g))[DEPTH]
    out["references"]["no_token_no_demos"] = {"groups": agg(score(g, nt)),
                                              "output_matches": {OPS[c]: float(np.mean([_same(nt[i][0], FN[c](e["query"])) for i, e in enumerate(g)])) for c in range(4)}}
    for arm in ARMS:
        f = OUT / "ckpt" / f"{arm}_final.pt"
        if not f.exists():
            out["arms"][arm] = "not run"; continue
        ck = torch.load(f, map_location="cpu", weights_only=False)
        ind = build_inducer(ARMS[arm]["init"]); ind.encoder.load_state_dict(ck["encoder"]); ind.backbone.load_state_dict(ck["backbone"])
        out["arms"][arm] = evaluate_inducer(ind.to(dev), fin, dev)
        print(arm, json.dumps({k: v for k, v in out["arms"][arm]["criteria"].items()}), flush=True)
    (OUT / "final_eval.json").write_text(json.dumps(out, indent=1))
    assert file_sha(CKPT_5D) == CKPT_5D_SHA


if __name__ == "__main__":
    (OUT / "ckpt").mkdir(parents=True, exist_ok=True)
    stage = sys.argv[1]
    ledger, cap = LEDGERS[stage]
    with GPUBudget(ledger, cap, f"task5e:{stage}" + (f":{sys.argv[2]}" if stage == "train" else "")):
        {"profile": stage_profile, "evaluate": stage_evaluate,
         "train": lambda: stage_train(sys.argv[2], int(sys.argv[3]))}[stage]()
