"""Task 5H: the conventional learning ceiling for unfamiliar rules (long adaptation trajectories).

    .venv/bin/python scripts/task5h.py profile                    # step costs (profile ledger)
    .venv/bin/python scripts/task5h.py sweep                      # lr sweep on ADAPT-VAL only (training ledger)
    .venv/bin/python scripts/task5h.py main ARM REPLAY            # one main run to 4,096 updates (training ledger)
    .venv/bin/python scripts/task5h.py extend ARM                 # resume ARM|balanced from 4,096 to 8,192 (training ledger)
    .venv/bin/python scripts/task5h.py control                    # explicit-token execution control (training ledger)

Start: Task 5F Phase B encoder + unchanged Task 5D backbone (runs5f/ckpt/phaseB_final.pt, runs5d/ckpt/step040000.pt).
Rules, uniqueness, episode builders, scoring and the three arms are Task 5G's (scripts/task5g.py):
  enc (encoder only), lora (encoder + rank-4 LoRA, base frozen), full (encoder + all backbone weights).
Query loss only; no representation supervision; no new components in the primary arms.
Replay configurations (batch 32, fresh grids every update):
  balanced  16 unfamiliar (4 per rule) + 16 familiar (4 per op)
  r25       24 unfamiliar (6 per rule) +  8 familiar (2 per op)       (= Task 5G)
Schedule: AdamW (0.9, 0.95), no weight decay, clip 1.0; linear warm-up over 5% of the schedule, then
cosine to 5% of the peak. Main runs share ONE schedule of length 8,192 (so trajectories are comparable
at every update count) and are evaluated at 0, 64, 128, ..., 4,096; one run may continue to 8,192.
Sets (fresh; exclude every earlier evaluation set INCLUDING the Task 5G final and ADAPT-VAL sets):
  unfamiliar / familiar FINAL (trajectories; never used for any choice), unfamiliar / familiar
  ADAPT-VAL (every choice). See configs/task5h_prereg.json for the decision rules.
"""
import hashlib
import json
import math
import sys
import time
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from scripts.task5b_train import loss_per_example  # noqa: E402
from scripts.task5d import _ghash, sample_grid  # noqa: E402
from scripts import task5e as E5, task5f as F5, task5g as G5  # noqa: E402
from scripts.task5e import CANVAS, DEPTH, predict_inducer, samples_of, state_hash  # noqa: E402
from scripts.task5g import D4, NAMES, NEW, evaluate, grid8, make_arm, new_single, score8  # noqa: E402
from srsi_data.metrics import query_metrics  # noqa: E402
from srsi_model.budget import GPUBudget  # noqa: E402
from srsi_model.data import collate  # noqa: E402
from srsi_model.model import LoopedReasoner, ModelConfig, decode  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "runs5h"
LEDGERS = {"profile": (OUT / "gpu_ledger_profile.json", 120), "train": (OUT / "gpu_ledger_train.json", 900)}
SCHEDULE_T, MAIN_STOP, EXT_STOP = 8192, 4096, 8192
CHECKPOINTS = [0, 64, 128, 256, 512, 1024, 2048, 4096, 8192]
SAVE_AT = {1024, 4096, 8192}
SWEEP_T, SWEEP_LRS = 256, [1e-5, 1e-4, 1e-3]
ARMS = ["enc", "lora", "full"]
REPLAY = {"balanced": (16, 16), "r25": (24, 8)}
WARM, FLOOR = 0.05, 0.05
SEED = 0


def _rng(*key):
    return np.random.default_rng(int.from_bytes(hashlib.sha256("|".join(map(str, ("t5h",) + key)).encode()).digest()[:8], "little"))


def lr_mult(step, T):
    w = max(1, int(WARM * T))
    if step <= w:
        return step / w
    f = min(1.0, (step - w) / max(1, T - w))
    return FLOOR + (1 - FLOOR) * 0.5 * (1 + math.cos(math.pi * f))


# ---------------------------------------------------------------- sets and batches
def all_sets():
    g5, ex = G5.all_sets()                                                 # 5G sets + everything earlier, all excluded
    ex = set(ex)
    sets = {}
    for name, fn in (("unf_final", lambda e: G5.unfamiliar_set("h-unf_final", 32, 32, 10, e)),
                     ("fam_final", lambda e: G5.familiar_set("h-fam_final", e)),
                     ("unf_val", lambda e: G5.unfamiliar_set("h-unf_val", 12, 12, 4, e)),
                     ("fam_val", lambda e: G5.familiar_set("h-fam_val", e))):
        sets[name] = fn(frozenset(ex)); ex |= G5.hashes(sets[name])
    return sets, frozenset(ex)


def batch(replay, step, exclude, stream="main"):
    n_new, n_fam = REPLAY[replay]
    rng = _rng(stream, replay, step); out = []
    for i in range(n_new):
        out.append(new_single(rng, exclude, NEW[i % 4], bool(i % 8 < 4), 1 if rng.random() < 1 / 3 else int(rng.integers(3, 5))))
    frng = F5._rng("5h", stream, replay, step)
    for i in range(n_fam):
        out.append(F5.make_single(frng, exclude, i % 4))
    return out


def ep_key(e):
    return hashlib.sha1(("|".join(_ghash(x) + _ghash(y) for x, y in e["demos"]) + "#" + _ghash(e["query"])).encode()).hexdigest()


# ---------------------------------------------------------------- diagnostics
@torch.no_grad()
def rule_vectors(ind, eps, dev):
    ind.eval()
    return ind.encoder([e["demos"] for e in eps], dev).cpu()


def latent_report(r, r0, eps):
    ops = np.array([e["op"] for e in eps])
    present = sorted(set(ops.tolist()))
    means = {o: r[torch.from_numpy(ops == o)].mean(0) for o in present}
    pairs = [(a, b) for a in present for b in present if a < b]
    return {"between_rule_mean_distance": float(np.mean([float((means[a] - means[b]).norm()) for a, b in pairs])),
            "within_rule_spread": float(np.mean([float(r[torch.from_numpy(ops == o)].std(0).norm()) for o in present])),
            "displacement_from_start": float((r - r0).norm(dim=-1).mean()), "norm": float(r.norm(dim=-1).mean())}


def flat(params):
    return torch.cat([p.detach().reshape(-1) for p in params])


def thresholds(curve):
    out = {}
    for th in (0.5, 0.7, 0.9):
        out[str(th)] = next((int(k) for k in sorted(curve, key=int) if curve[k] >= th), None)
    return out


# ---------------------------------------------------------------- one trajectory
def run(arm, replay, lr, T, stop, dev, exclude, evals, probe, tag, resume=None, ckpt_every=SAVE_AT, val=None):
    torch.manual_seed(SEED)
    ind, params = make_arm(arm, dev, SEED)
    opt = torch.optim.AdamW(params, lr=lr, weight_decay=0.0, betas=(0.9, 0.95))
    log = {"arm": arm, "replay": replay, "lr": lr, "schedule_T": T, "trainable_params": int(sum(p.numel() for p in params)),
           "curve": {}, "norms": [], "update_s": 0.0, "eval_s": 0.0, "presentations": 0, "unique": 0}
    seen, recent = set(), []
    start = 0
    if resume:
        st = torch.load(resume, map_location="cpu", weights_only=False)
        ind.encoder.load_state_dict(st["encoder"])
        if arm == "full":
            ind.backbone.load_state_dict(st["backbone"])
        if arm == "lora":
            with torch.no_grad():
                for p, q in zip(params[len(list(ind.encoder.parameters())):], st["lora"]):
                    p.copy_(q.to(dev))
        opt.load_state_dict(st["optimizer"]); start = st["step"]; log = st["log"]; seen = set(st["seen"])
        log["update_s_before"] = log["update_s"]                        # compute already spent up to the checkpoint
    theta0 = flat(params).cpu() if not resume else torch.load(resume, map_location="cpu", weights_only=False)["theta0"]
    r0 = st["r0"] if resume else {k: rule_vectors(ind, v, dev) for k, v in probe.items()}
    bb_h0 = state_hash(ind.backbone)

    def do_eval(k):
        E5.sync(dev); t = time.time()
        row = {name: evaluate(ind, eps, dev, detail=True) for name, eps in evals.items()}
        if recent:
            row["adaptation_training"] = {"exact": float(np.mean([r["exact"] for r in score8(recent, predict_inducer(ind, recent, dev)[DEPTH])])),
                                          "unfamiliar_exact": float(np.mean([r["exact"] for r in score8([e for e in recent if e["op"] >= 4],
                                                                                                          predict_inducer(ind, [e for e in recent if e["op"] >= 4], dev)[DEPTH])]))}
        row["latents"] = {k2: latent_report(rule_vectors(ind, v, dev), r0[k2], v) for k2, v in probe.items()}
        row["param_displacement"] = float((flat(params).cpu() - theta0).norm()); row["param_norm0"] = float(theta0.norm())
        row["presentations"], row["unique"] = log["presentations"], len(seen)
        log["curve"][str(k)] = row
        E5.sync(dev); log["eval_s"] += time.time() - t
        u = row["unfamiliar"]["all"]
        print(json.dumps({"tag": tag, "k": k, "unf": round(u["exact"], 3), "unf_cell": round(u["cell_true_region"], 3),
                          "fam": round(row["familiar"]["all"]["exact"], 3), "per_rule": {r: round(v["exact"], 2) for r, v in u["per_rule"].items()},
                          "train_acc": row.get("adaptation_training", {}).get("unfamiliar_exact")}), flush=True)

    if not resume:
        do_eval(0)
    ind.train()
    save_s = 0.0; eval_before = log["eval_s"]; E5.sync(dev); t_loop = time.time()
    for step in range(start + 1, stop + 1):
        bt = batch(replay, step, exclude)
        for e in bt:
            seen.add(ep_key(e))
        log["presentations"] += len(bt); recent = (recent + bt)[-96:]
        for g in opt.param_groups:
            g["lr"] = lr * lr_mult(step, T)
        outs, b = ind(samples_of(bt), DEPTH, CANVAS, dev, read_at=[DEPTH])
        loss = loss_per_example(outs[DEPTH], b)[0]
        opt.zero_grad(set_to_none=True); loss.backward()
        if step % 16 == 0:
            before = flat(params)
            gn = float(torch.nn.utils.clip_grad_norm_(params, 1.0)); opt.step()
            un = float((flat(params) - before).norm()); E5.sync(dev)
            log["norms"].append({"step": step, "loss": float(loss), "grad_norm": gn, "update_norm": un, "lr": lr * lr_mult(step, T)})
        else:
            torch.nn.utils.clip_grad_norm_(params, 1.0); opt.step()
        if step in CHECKPOINTS:
            E5.sync(dev); do_eval(step); ind.train()
        if step in ckpt_every and step <= stop:
            E5.sync(dev); ts = time.time()
            log["update_s"] = log.get("update_s_before", 0.0) + (time.time() - t_loop) - (log["eval_s"] - eval_before) - save_s
            state = {"encoder": ind.encoder.state_dict(), "optimizer": opt.state_dict(), "step": step, "arm": arm, "replay": replay,
                     "lr": lr, "schedule_T": T, "log": log, "seen": sorted(seen), "theta0": theta0, "r0": r0}
            if arm == "full":
                state["backbone"] = ind.backbone.state_dict()
            if arm == "lora":
                state["lora"] = [p.detach().cpu() for p in params[len(list(ind.encoder.parameters())):]]
            torch.save(state, OUT / "ckpt" / f"{tag}_step{step:05d}.pt")
            save_s += time.time() - ts
    E5.sync(dev)
    # adaptation compute = loop wall time minus in-loop evaluation and checkpoint saving (includes batch generation)
    log["update_s"] = log.get("update_s_before", 0.0) + (time.time() - t_loop) - (log["eval_s"] - eval_before) - save_s
    log["update_s_before"] = log["update_s"]; log["save_s"] = log.get("save_s", 0.0) + save_s
    if arm == "lora":
        ind.backbone.clear_deltas()
    log["backbone_base_unchanged"] = (state_hash(ind.backbone) == bb_h0) if arm != "full" else None
    log["thresholds_unfamiliar_final"] = thresholds({k: v["unfamiliar"]["all"]["exact"] for k, v in log["curve"].items()})
    log["per_rule_thresholds"] = {r: thresholds({k: v["unfamiliar"]["all"]["per_rule"][r]["exact"] for k, v in log["curve"].items()}) for r in [NAMES[o] for o in NEW]}
    if val:
        log["val_at_stop"] = {name: evaluate(ind, eps, dev, detail=False)["all"]["exact"] for name, eps in val.items()}
    return log


# ---------------------------------------------------------------- stages
def probe_sets(sets):
    return {"unfamiliar": [e for e in sets["unf_final"] if e["kind"] == "group"][:128], "familiar": [e for e in sets["fam_final"] if e["kind"] == "group"][:96]}


def stage_profile():
    dev = E5.device(); sets, ex = all_sets(); res = {k: len(v) for k, v in sets.items()}
    for arm in ARMS:
        torch.manual_seed(0); ind, params = make_arm(arm, dev, 0); opt = torch.optim.AdamW(params, lr=1e-5)
        ts, gen = [], []
        for s in range(12):
            t0 = time.time(); bt = batch("balanced", 90_000 + s, ex, "profile"); gen.append(time.time() - t0)
            E5.sync(dev); t = time.time()
            outs, b = ind(samples_of(bt), DEPTH, CANVAS, dev, read_at=[DEPTH]); loss = loss_per_example(outs[DEPTH], b)[0]
            opt.zero_grad(); loss.backward(); opt.step(); E5.sync(dev); ts.append(time.time() - t)
        res[arm] = {"update_s": float(np.median(ts[3:])), "batch_gen_s": float(np.median(gen[3:]))}
    ind, _ = make_arm("enc", dev, 0); E5.sync(dev); t = time.time()
    evaluate(ind, sets["unf_final"], dev); evaluate(ind, sets["fam_final"], dev); E5.sync(dev); res["checkpoint_eval_s"] = time.time() - t
    print(json.dumps(res)); (OUT / "profile.json").write_text(json.dumps(res, indent=1))


def stage_sweep():
    dev = E5.device(); sets, ex = all_sets()
    evals = {"unfamiliar": sets["unf_val"], "familiar": sets["fam_val"]}
    probe = {"unfamiliar": [e for e in sets["unf_val"] if e["kind"] == "group"][:64]}
    res = {"schedule_T": SWEEP_T, "replay": "balanced", "criterion": "unfamiliar ADAPT-VAL exact at 256; tie -> familiar ADAPT-VAL; tie -> smaller lr", "runs": {}}
    global CHECKPOINTS
    saved = CHECKPOINTS; CHECKPOINTS = [0, 64, 128, 256]
    for arm in ARMS:
        for lr in SWEEP_LRS:
            log = run(arm, "balanced", lr, SWEEP_T, SWEEP_T, dev, ex, evals, probe, f"sweep_{arm}_{lr}", ckpt_every=set())
            c = log["curve"]["256"]
            res["runs"][f"{arm}|{lr}"] = {"unf_val": c["unfamiliar"]["all"]["exact"], "fam_val": c["familiar"]["all"]["exact"],
                                         "unf_val_cell": c["unfamiliar"]["all"]["cell_true_region"],
                                         "curve_unf": {k: v["unfamiliar"]["all"]["exact"] for k, v in log["curve"].items()},
                                         "curve_fam": {k: v["familiar"]["all"]["exact"] for k, v in log["curve"].items()},
                                         "update_s": log["update_s"]}
        best = max(SWEEP_LRS, key=lambda lr: (res["runs"][f"{arm}|{lr}"]["unf_val"], res["runs"][f"{arm}|{lr}"]["fam_val"], -lr))
        res[f"selected_{arm}"] = best
    CHECKPOINTS = saved
    sc = {arm: (res["runs"][f"{arm}|{res[f'selected_{arm}']}"]["unf_val"], res["runs"][f"{arm}|{res[f'selected_{arm}']}"]["unf_val_cell"], arm == "full") for arm in ARMS}
    res["replay_comparison_arm"] = max(ARMS, key=lambda a: sc[a])     # unf val exact, then unf val cell, then prefer full
    (OUT / "sweep.json").write_text(json.dumps(res, indent=1))
    print(json.dumps({k: v for k, v in res.items() if k != "runs"}))


def stage_main(arm, replay):
    dev = E5.device(); sets, ex = all_sets(); sw = json.loads((OUT / "sweep.json").read_text())
    log = run(arm, replay, sw[f"selected_{arm}"], SCHEDULE_T, MAIN_STOP, dev, ex,
              {"unfamiliar": sets["unf_final"], "familiar": sets["fam_final"]}, probe_sets(sets), f"{arm}_{replay}",
              val={"unf_val": sets["unf_val"], "fam_val": sets["fam_val"]})
    (OUT / f"main_{arm}_{replay}.json").write_text(json.dumps(log, indent=1))


def stage_extend(arm):
    dev = E5.device(); sets, ex = all_sets(); sw = json.loads((OUT / "sweep.json").read_text())
    log = run(arm, "balanced", sw[f"selected_{arm}"], SCHEDULE_T, EXT_STOP, dev, ex,
              {"unfamiliar": sets["unf_final"], "familiar": sets["fam_final"]}, probe_sets(sets), f"{arm}_balanced",
              resume=OUT / "ckpt" / f"{arm}_balanced_step04096.pt", val={"unf_val": sets["unf_val"], "fam_val": sets["fam_val"]})
    (OUT / f"extend_{arm}_balanced.json").write_text(json.dumps(log, indent=1))


# ---------------------------------------------------------------- explicit-token execution control
def build_control(dev):
    """5D backbone with 4 extra operation-token rows (diagnostic control only; not a primary arm)."""
    ck = torch.load(E5.CKPT_5D, map_location="cpu", weights_only=False)
    cfg = dict(ck["model_config"]); cfg["n_ops"] = 8
    m = LoopedReasoner(ModelConfig(**cfg))
    sd = dict(ck["model"]); emb = m.op_embed.weight.detach().clone(); emb[:4] = sd["op_embed.weight"]; sd["op_embed.weight"] = emb
    m.load_state_dict(sd)
    return m.to(dev)


def control_batch(step, exclude):
    rng = _rng("control", step); g, o = [], []
    for i in range(32):
        op = i % 8
        x = grid8(rng, exclude, bool(i % 16 < 8)) if op >= 4 else sample_grid(rng, exclude)
        g.append((f"c{step}-{i}", 0, (), x, D4[op](x).astype(np.int8))); o.append(op)
    return g, o


@torch.no_grad()
def control_eval(m, eps, dev):
    m.eval()
    b = collate([(f"e{i}", 0, (), e["query"], None) for i, e in enumerate(eps)], CANVAS, dev, ops=[e["op"] for e in eps])
    out = m(b, DEPTH)[DEPTH]; gr, _, _ = decode(*out, CANVAS); cv = out[0].argmax(-1).cpu().numpy()
    rows = [dict(query_metrics(gr[i], D4[e["op"]](e["query"]), cv[i], extended=True), op=e["op"]) for i, e in enumerate(eps)]
    m.train()
    return {"exact": float(np.mean([r["exact"] for r in rows])),
            "per_rule": {NAMES[o]: float(np.mean([r["exact"] for r in rows if r["op"] == o])) for o in sorted({r["op"] for r in rows})}}


def stage_control(T=2048, lr=1e-3):
    dev = E5.device(); sets, ex = all_sets()
    m = build_control(dev); m.train()
    opt = torch.optim.AdamW(m.parameters(), lr=lr, weight_decay=0.0, betas=(0.9, 0.95))
    log = {"T": T, "lr": lr, "batch": "32 = 4 per rule x 8 rules (explicit op token; no demonstrations)", "curve": {}, "update_s": 0.0}
    ev = {"unfamiliar": sets["unf_final"], "familiar": sets["fam_final"]}
    log["curve"]["0"] = {k: control_eval(m, v, dev) for k, v in ev.items()}
    for step in range(1, T + 1):
        s, o = control_batch(step, ex); b = collate(s, CANVAS, dev, ops=o)
        for g in opt.param_groups:
            g["lr"] = lr * lr_mult(step, T)
        t = time.time()
        loss = loss_per_example(m(b, DEPTH, read_at=[DEPTH])[DEPTH], b)[0]
        opt.zero_grad(set_to_none=True); loss.backward(); torch.nn.utils.clip_grad_norm_(m.parameters(), 1.0); opt.step()
        log["update_s"] += time.time() - t
        if step in (64, 128, 256, 512, 1024, 2048):
            log["curve"][str(step)] = {k: control_eval(m, v, dev) for k, v in ev.items()}
            print(json.dumps({"control": step, "unf": round(log["curve"][str(step)]["unfamiliar"]["exact"], 3),
                              "fam": round(log["curve"][str(step)]["familiar"]["exact"], 3),
                              "per_rule": log["curve"][str(step)]["unfamiliar"]["per_rule"]}), flush=True)
    log["thresholds_unfamiliar"] = thresholds({k: v["unfamiliar"]["exact"] for k, v in log["curve"].items()})
    torch.save({"model": m.state_dict(), "optimizer": opt.state_dict(), "model_config": m.cfg.__dict__}, OUT / "ckpt" / "control_final.pt")
    (OUT / "control.json").write_text(json.dumps(log, indent=1))


if __name__ == "__main__":
    (OUT / "ckpt").mkdir(parents=True, exist_ok=True)
    stage = sys.argv[1]
    ledger, cap = LEDGERS["profile" if stage == "profile" else "train"]
    with GPUBudget(ledger, cap, f"task5h:{stage}" + "".join(f":{a}" for a in sys.argv[2:])):
        {"profile": stage_profile, "sweep": stage_sweep, "control": stage_control,
         "main": lambda: stage_main(sys.argv[2], sys.argv[3]), "extend": lambda: stage_extend(sys.argv[2])}[stage]()
