"""HyperLoRA as the learner's optimizer: one runner for Stage 1 and Stage 2 (docs/PERSISTENT_HYPERLORA_DESIGN.md).

Arms (identical concepts, batches and evaluation items):
  gen     HyperLoRA (--state none for Stage 1; reset / persist for Stage 2), meta-trained online through post-edit lookahead loss
  const   the same network in const mode (never reads the learner): a learned constant edit, meta-trained identically
  adamw   the evaluator baseline (mrsi/learner.py BASELINE)
  noedit  no training: the base model

The stream is one learner's training:
- train phase: units of gen_zoo. The generator's parameters phi are updated every --window passes.
- eval phase: units of gen_select. phi frozen; the same learner (and in Stage 2 the same state) continues.

Data hygiene:
- The lookahead batch comes from 32 extra *training* examples of the concept, train[64:96] of make_data(c, unit, 96, ...).
- Its first 64 examples are checked identical to the 64-example stream; make_data's exclusion makes all 96 disjoint from the iid/ood tests.
- The tests are only ever passed to reasoner.accuracy (generation, no gradient).

Usage:
  python scripts/hyperlora_run.py --arm gen --out DIR [--state none --window 1 --train-units 300 301 --eval-units 300 301]
"""
import argparse
import json
import os
import pickle
import sys
import time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import mlx.core as mx
import mlx.nn as nn
import mlx.optimizers as optim
from mlx.utils import tree_flatten, tree_unflatten

from mrsi import evaluate as E
from mrsi import tasks2 as T
from mrsi.gen import hyperlora as H
from mrsi.ledger import Ledger, OverBudget, append  # noqa: F401  (OverBudget: tests)
from mrsi.learner import BASELINE, Learner
from mrsi.lifetime import Budget, aulc

BUD = Budget(n_iid=E.N, n_ood=E.N)          # 4 chunks x 16 examples, 6 updates per chunk, batch 8: the evaluator's budget
N_TRAIN = BUD.chunks * BUD.chunk
N_LOOK = 32


def concept_data(c, unit):
    """(train, look, iid, ood). The 64-example training stream is exactly the evaluator's; look is disjoint from all of it and from the tests."""
    base, iid, ood = T.make_data(c, unit, N_TRAIN, BUD.n_iid, BUD.n_ood)
    for extra in (N_LOOK, 24, 16):
        try:
            allt, iid2, ood2 = T.make_data(c, unit, N_TRAIN + extra, BUD.n_iid, BUD.n_ood)
            break
        except RuntimeError:
            continue
    else:
        raise RuntimeError(f"no held-out training examples for {c.fingerprint()}")
    assert [e.prompt for e in allt[:N_TRAIN]] == [e.prompt for e in base], "prefix of the training stream changed"
    assert [e.prompt for e in iid2 + ood2] == [e.prompt for e in iid + ood]
    tests, seen = {e.prompt for e in iid + ood}, {e.prompt for e in base}
    # tasks2 de-duplicates by problem key, not prompt text, so an extra example can repeat a training prompt (gen_zoo unit 303,
    # math/ops: 1 of 32): drop any such example, so the lookahead set is disjoint by prompt from the stream and the tests
    look = [e for e in allt[N_TRAIN:] if e.prompt not in seen and e.prompt not in tests]
    assert len(look) >= 16, f"too few held-out training examples: {len(look)}"
    assert not tests & {e.prompt for e in look} and not tests & seen and not {e.prompt for e in look} & seen
    return base, look, iid, ood


def look_batch(look, k):
    n = len(look) // BUD.chunks
    return look[k * n:(k + 1) * n]


def loss_only(R, exs):
    b = R.collate([R.encode(e) for e in exs])
    l, _ = R._loss(*b, mx.ones((len(exs),)))
    mx.eval(l)
    return float(l)


def ctx_vector(G, feats, per, look_now, last_gain, p, k, u):
    """Global context. Memory terms only in Stage 2 states (zero in Stage 1): the lookahead loss now, and the realised gain of the
    previous edit (its lookahead loss before minus after: the observed consequence of the last transformation)."""
    if feats is None:
        return mx.zeros((H.N_CTX,))
    s = mx.concatenate([feats[t]["s"].reshape(-1, feats[t]["s"].shape[-1]) for t in feats], axis=0)   # [n, 2*kinds] log-RMS
    m = [float(x) for x in mx.mean(s, axis=0)[:4]]                                                    # P_A, P_B, G_A, G_B
    mem = G._prev
    v = [float(np.mean(per)), look_now if mem else 0.0, last_gain if mem else 0.0, p / (BUD.chunks * BUD.updates), k / BUD.chunks,
         float(u == 0), float(k == 0 and u == 0), m[2], m[3], m[0], m[1], 1.0]
    return mx.array(v, dtype=mx.float32)


def momentum_fit(d, ng, pd):
    """How the update relates to the current negative gradient and the previous update (no Adam assumption):
    cosines, and the least-squares fit d ~ a * (-g) + b * d_prev (b: a momentum-like coefficient), with its R^2."""
    nd = float(mx.linalg.norm(d))
    out = {"cos_negg": float((d * ng).sum()) / (nd * float(mx.linalg.norm(ng)) + 1e-30)}
    if pd is None or nd == 0:
        return out
    gg, pp, gp = float((ng * ng).sum()), float((pd * pd).sum()), float((ng * pd).sum())
    dg, dp = float((d * ng).sum()), float((d * pd).sum())
    out["cos_prev"] = dp / (nd * np.sqrt(pp) + 1e-30)
    det = gg * pp - gp * gp
    if det > 1e-30 * gg * pp and pp > 0:
        a_, b_ = (dg * pp - dp * gp) / det, (dp * gg - dg * gp) / det
        res = d - a_ * ng - b_ * pd
        out.update(fit_a=a_, fit_b=b_, fit_r2=1 - float((res * res).sum()) / (nd * nd))
    return out


def flat(tree):
    return dict(tree_flatten(tree))


def to_np(x):
    """Nested dict/tuple/list of mx arrays -> numpy (for the boundary checkpoint)."""
    if x is None or isinstance(x, (int, float, str)):
        return x
    if isinstance(x, dict):
        return {k: to_np(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return type(x)(to_np(v) for v in x)
    return np.array(x)


def to_mx(x):
    if x is None or isinstance(x, (int, float, str)):
        return x
    if isinstance(x, dict):
        return {k: to_mx(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return type(x)(to_mx(v) for v in x)
    return mx.array(x)


def tiny_reasoner():
    """The tests' tiny random Qwen3 (tests/conftest.py), for plumbing runs."""
    from pathlib import Path
    from huggingface_hub import snapshot_download
    from mlx_lm.models import qwen3
    from mlx_lm.utils import load_tokenizer
    from mrsi.model import BASE, BASE_REV, Reasoner
    tok = load_tokenizer(Path(snapshot_download(BASE, revision=BASE_REV, allow_patterns=["*.json", "*.txt"],
                                                ignore_patterns=["*.safetensors*"], local_files_only=True)))
    mx.random.seed(0)
    m = qwen3.Model(qwen3.ModelArgs(model_type="qwen3", hidden_size=64, num_hidden_layers=2, intermediate_size=128, num_attention_heads=4,
                                    num_key_value_heads=2, head_dim=16, rms_norm_eps=1e-6, vocab_size=151936, max_position_embeddings=2048,
                                    rope_theta=1e6, tie_word_embeddings=True))
    mx.eval(m.parameters())
    return Reasoner(loaded=(m, tok), layers=2)


def main():
    global BUD
    ap = argparse.ArgumentParser()
    ap.add_argument("--arm", required=True, choices=["gen", "const", "adamw", "noedit", "normgrad"])
    ap.add_argument("--out", required=True)
    ap.add_argument("--state", default="none", choices=list(H.STATES))
    ap.add_argument("--window", type=int, default=1)
    ap.add_argument("--stride", type=int, default=0, help="meta-update every STRIDE passes over the last WINDOW passes (default = window: disjoint windows)")
    ap.add_argument("--allow-overlap", action="store_true", help="permit stride < window. Overlapping windows replay features and lookahead gradients "
                    "produced under OLDER generator parameters (a stale-trajectory approximation on top of the first-order one); not validated")
    ap.add_argument("--resume", action="store_true", help="continue from OUT/boundary.pkl (the train/eval boundary checkpoint)")
    ap.add_argument("--train-units", type=int, nargs="*", default=[300, 301, 302, 303])
    ap.add_argument("--eval-units", type=int, nargs="*", default=[300, 301])
    ap.add_argument("--meta-lr", type=float, default=1e-3)
    ap.add_argument("--d", type=int, default=128)
    ap.add_argument("--cap", type=float, default=1e-2)
    ap.add_argument("--ledger", default=None)
    ap.add_argument("--cap-s", type=float, default=1800)
    ap.add_argument("--max-concepts", type=int, default=0, help="smoke: stop after this many concepts")
    ap.add_argument("--score-every", type=int, default=1, help="training phase: score accuracy only at every N-th training concept "
                    "(N-1, 2N-1, ...); held-out (eval) scoring and per-pass losses are unaffected")
    ap.add_argument("--tiny", action="store_true", help="tiny random model (tests and plumbing only)")
    ap.add_argument("--updates", type=int, default=BUD.updates, help="updates per chunk; adamw with 12 = AdamW-2x, the equal-compute control "
                    "(the generator's training passes cost two learner forward+backward passes)")
    a = ap.parse_args()
    a.stride = a.stride or a.window
    if a.stride < a.window and not a.allow_overlap:
        ap.error("stride < window replays stale trajectories; pass --allow-overlap to use it (unvalidated)")
    BUD = Budget(n_iid=E.N, n_ood=E.N, updates=a.updates)
    os.makedirs(a.out, exist_ok=True)
    ledger = Ledger(a.ledger or f"{a.out}/ledger.jsonl", a.cap_s)
    t_start = time.perf_counter()

    if a.tiny:
        R = tiny_reasoner()
    else:
        from mrsi.model import Reasoner
        R = Reasoner()
    R.reset(0)
    sel = Learner(BASELINE, 0)                       # example selection (random rule; identical across arms) and, for adamw, the update
    G = opt = vg = None
    if a.arm in ("gen", "const"):
        G = H.HyperLoRA(R.adapter(), state=a.state, mode="full" if a.arm == "gen" else "const", d=a.d, cap=a.cap)
        mx.eval(G.parameters())
        opt = optim.Adam(learning_rate=a.meta_lr)
        vg = nn.value_and_grad(G, lambda window, Z0: H.window_meta_loss(G, window, Z0))
    shadow = {k: np.array(v, dtype=np.float64) for k, v in flat(R.adapter()).items()}      # float64 sum of all applied edits
    concepts = [("train", u, c) for u in a.train_units for c in E.concepts_for("gen_zoo", u)] + \
               [("eval", u, c) for u in a.eval_units for c in E.concepts_for("gen_select", u)]
    if a.max_concepts:
        concepts = concepts[:a.max_concepts]
    meta = {"arm": a.arm, "state": a.state, "window": a.window, "stride": a.stride, "score_every": a.score_every, "train_units": a.train_units, "eval_units": a.eval_units,
            "meta_lr": a.meta_lr, "d": a.d, "updates": a.updates, "cap": a.cap, "tiny": a.tiny, "budget": BUD.__dict__,
            "gen_params": G.n_params() if G else 0, "lora_params": sum(v.size for v in flat(R.adapter()).values()),
            "started": time.strftime("%Y-%m-%dT%H:%M:%S")}
    json.dump(meta, open(f"{a.out}/meta.json", "w"), indent=1)
    rows_path, summ = f"{a.out}/passes.jsonl", {"concepts": [], "meta_steps": 0}
    if os.path.exists(rows_path) and not a.resume:
        os.remove(rows_path)
    timing = {k: 0.0 for k in ("learner_grad", "gen_forward", "apply", "look_grad", "look_loss", "meta_backward", "scoring", "checks")}
    TRAIN_KEYS = ("learner_grad", "gen_forward", "apply", "look_grad", "meta_backward")   # training compute (measured); the rest is measurement
    Z = G.initial_state() if G else None
    window, since = [], 0
    # Stage 2 inputs at a cold start: the previous edit is all zeros (there was none), never missing
    prev_edit = tree_unflatten([(kk, mx.zeros_like(v)) for kk, v in tree_flatten(R.adapter())]) if G is not None and G._prev else None
    last_gain, step, taken, done = 0.0, 0, set(), {}      # done: ci -> (concept, iid, ood), for retention
    prev_delta = None                               # the previous applied update as one vector (momentum diagnostics; every arm)
    stash, stash_now = None, None                   # features of an earlier concept (input-dependence check)
    start_ci = 0
    if a.resume:
        b = pickle.load(open(f"{a.out}/boundary.pkl", "rb"))
        R.set_adapter(tree_unflatten([(kk, mx.array(v)) for kk, v in b["adapter"].items()]))
        if G is not None:
            G.update(tree_unflatten([(kk, mx.array(v)) for kk, v in b["phi"].items()]))
        Z = None if b["Z"] is None else mx.array(b["Z"])
        prev_edit = None if b["prev_edit"] is None else tree_unflatten([(kk, mx.array(v)) for kk, v in b["prev_edit"].items()])
        prev_delta = None if b["prev_delta"] is None else mx.array(b["prev_delta"])
        stash = to_mx(b["stash"])
        last_gain, step, taken, start_ci = b["last_gain"], b["step"], set(b["taken"]), b["next_ci"]
        sel.rng.setstate(b["sel_rng"]); sel.memory = b["sel_memory"]
        sel.opt = to_mx(b["sel_opt"])          # AdamW state (the baseline resets it at every concept start, so at the boundary it is reset anyway)
        shadow, summ, timing = b["shadow"], b["summ"], b["timing"]
        assert b["concepts"] == [list(map(str, x)) for x in concepts], "resume: different stream"
        print(f"resumed at concept {start_ci}, step {step}", flush=True)
    mx.reset_peak_memory()

    def score(c, iid, ood):
        t0 = time.perf_counter()
        _, ok, _ = R.accuracy(c, iid + ood)
        timing["scoring"] += time.perf_counter() - t0
        return sum(ok[:len(iid)]) / len(iid), sum(ok[len(iid):]) / len(ood)

    for ci, (phase, unit, (fam, split, cs, kind)) in enumerate(concepts):
        if ci < start_ci:
            continue
        ledger.check(30)
        t_c = time.perf_counter()
        c = T.make_concept(fam, split, cs, kind, tuple(sorted(taken)))
        taken |= set(c.names)
        train, look, iid, ood = concept_data(c, unit)
        sel.begin_concept()
        history = [[] for _ in train]
        curve = [(0, *score(c, iid, ood))] if phase == "eval" else []
        losses, p = [], 0
        chunk_pre, chunk_post = [], []                         # interference / recovery: lookahead loss at each chunk start and end
        for k in range(BUD.chunks):
            pool, lb = train[:(k + 1) * BUD.chunk], look_batch(look, k)
            t0 = time.perf_counter()
            pre = loss_only(R, lb)
            timing["look_loss"] += time.perf_counter() - t0
            chunk_pre.append(round(pre, 5))
            for u in range(BUD.updates):
                idx, mem = sel.select_examples(pool, history, BUD.batch)
                exs = [pool[i] for i in idx] + mem
                row = {"ci": ci, "phase": phase, "k": k, "u": u, "step": step, "look_pre": pre}
                if a.arm == "noedit":
                    row.update(train_loss=None, look_post=pre)
                else:
                    t0 = time.perf_counter()
                    per, g = R.grads(exs, [1.0] * len(exs))
                    timing["learner_grad"] += time.perf_counter() - t0
                    theta = R.adapter()
                    if a.arm == "normgrad":                                                   # -lr * g / RMS(g), per LoRA tensor: the matrix-level
                        t0 = time.perf_counter()                                              # normalisation the generator's inputs use, no learning
                        lr = sel.adapt_learning_rate(step, losses)
                        th = flat(theta)
                        delta = {kk: -lr * v / mx.sqrt(mx.mean(v * v) + 1e-30) for kk, v in flat(g).items()}
                        R.set_adapter(tree_unflatten(H.apply_edit(theta, delta)))
                        timing["apply"] += time.perf_counter() - t0
                    elif a.arm == "adamw":
                        t0 = time.perf_counter()
                        lr = sel.adapt_learning_rate(step, losses)
                        new, _ = sel.update_weights(theta, g, lr)
                        th = flat(theta)
                        delta = {kk: v - th[kk] for kk, v in flat(new).items()}
                        R.set_adapter(new)
                        timing["apply"] += time.perf_counter() - t0
                    else:
                        t0 = time.perf_counter()
                        feats = H.features(G._lay, theta, g, prev_edit if G._prev else None)
                        ctx = ctx_vector(G, feats, per, pre, last_gain, p, k, u)
                        edit, Z_new, info = G(feats, ctx, Z)
                        mx.eval(edit, Z_new, info["bound"])
                        timing["gen_forward"] += time.perf_counter() - t0
                        bad = [kk for kk, v in edit.items() if not bool(mx.isfinite(v).all())]
                        if bad:
                            raise FloatingPointError(f"non-finite edit at pass {step}: {bad[:3]}")
                        if phase == "eval" and u == 0 and stash is not None:           # input dependence: an earlier concept's inputs at this state
                            t0 = time.perf_counter()
                            e2, _, _ = G(stash["feats"], stash["ctx"], Z)
                            R.set_adapter(tree_unflatten(H.apply_edit(theta, e2)))
                            mis = loss_only(R, lb)
                            v1 = mx.concatenate([edit[kk].reshape(-1) for kk in G._lay.keys]); v2 = mx.concatenate([e2[kk].reshape(-1) for kk in G._lay.keys])
                            cos = float((v1 * v2).sum() / (mx.linalg.norm(v1) * mx.linalg.norm(v2) + 1e-30))
                            row.update(look_mismatched=mis, cos_mismatched=cos)
                            timing["checks"] += time.perf_counter() - t0
                        if phase == "eval" and u == 0 and G._prev:                          # what the memory contributes at this state
                            t0 = time.perf_counter()
                            zero_prev = tree_unflatten([(kk, mx.zeros_like(v)) for kk, v in tree_flatten(prev_edit)]) if prev_edit is not None else None
                            probes = {"look_noprev": (H.features(G._lay, theta, g, zero_prev), ctx, Z)} if zero_prev is not None else {}
                            if G._state == "persist":
                                probes["look_resetstate"] = (feats, ctx, None)
                            for name, (f2, c2, z2) in probes.items():
                                e3, _, _ = G(f2, c2, z2)
                                R.set_adapter(tree_unflatten(H.apply_edit(theta, e3)))
                                row[name] = loss_only(R, lb)
                            timing["checks"] += time.perf_counter() - t0
                        t0 = time.perf_counter()
                        R.set_adapter(tree_unflatten(H.apply_edit(theta, edit)))
                        timing["apply"] += time.perf_counter() - t0
                        row["mix_diag"] = [round(float(x), 5) for x in info["mix_diag"]] if "mix_diag" in info else None
                        if step < 3 or step % 50 == 0:                                       # the learner really holds theta + edit
                            t0 = time.perf_counter()
                            now, th = flat(R.adapter()), flat(theta)
                            row["apply_err"] = max(float(mx.abs(now[kk] - (th[kk] + edit[kk])).max()) for kk in edit)
                            timing["checks"] += time.perf_counter() - t0
                        delta = edit
                        row.update(edit_rms={str(t): float(mx.sqrt(mx.mean(mx.concatenate([edit[G._lay.mats[i][0] + s].reshape(-1) for i in G._lay.by_type[t] for s in (".lora_a", ".lora_b")]) ** 2)))
                                             for t in G._lay.types},
                                   bound_frac=float(mx.mean(info["bound"].astype(mx.float32))))
                        if G._state == "persist":
                            row["state_change"] = float(mx.sqrt(mx.mean((Z_new - (G.Z0 if Z is None else Z)) ** 2)))
                        if phase == "train":
                            t0 = time.perf_counter()
                            lper, lg = R.grads(lb, [1.0] * len(lb))                          # lookahead gradient AT THE POST-EDIT WEIGHTS
                            timing["look_grad"] += time.perf_counter() - t0
                            post = float(np.mean(lper))
                            window.append({"feats": feats, "ctx": ctx, "g_look": lg, "Z_in": Z})   # Z_in: the (detached) state this pass started from
                            window = window[-a.window:]
                            since += 1
                            if len(window) == a.window and since >= a.stride:
                                t0 = time.perf_counter()
                                cots = H.cotangents([w["g_look"] for w in window])
                                win = [{"feats": w["feats"], "ctx": w["ctx"], "cot": cc} for w, cc in zip(window, cots)]
                                mloss, gphi = vg(win, window[0]["Z_in"])
                                gphi, gnorm = optim.clip_grad_norm(gphi, 1.0)
                                opt.update(G, gphi)
                                mx.eval(G.parameters(), opt.state)
                                timing["meta_backward"] += time.perf_counter() - t0
                                row.update(meta_grad_norm=float(gnorm))
                                summ["meta_steps"] += 1
                                since = 0
                        else:
                            t0 = time.perf_counter()
                            post = loss_only(R, lb)
                            timing["look_loss"] += time.perf_counter() - t0
                        Z = mx.stop_gradient(Z_new) if G._state == "persist" else Z
                        prev_edit = tree_unflatten(list(edit.items()))
                        stash_now = {"feats": feats, "ctx": ctx}
                    if a.arm in ("adamw", "normgrad"):
                        t0 = time.perf_counter()
                        post = loss_only(R, lb)
                        timing["look_loss"] += time.perf_counter() - t0
                    for kk, v in delta.items():
                        shadow[kk] += np.array(v, dtype=np.float64)
                    t0 = time.perf_counter()
                    keys = sorted(delta)
                    dv = mx.concatenate([delta[kk].reshape(-1) for kk in keys]).astype(mx.float32)
                    gf = flat(g)
                    ng = -mx.concatenate([gf[kk].reshape(-1) for kk in keys]).astype(mx.float32)
                    row.update(momentum_fit(dv, ng, prev_delta))
                    prev_delta = dv
                    timing["checks"] += time.perf_counter() - t0
                    row.update(train_loss=float(np.mean(per)), look_post=post)
                    losses.append(float(np.mean(per)))
                    for i, l in zip(idx, per):
                        history[i].append((step, l))
                    last_gain, pre = pre - post, post
                row["t_train"] = round(sum(timing[x] for x in TRAIN_KEYS), 3)        # cumulative measured training compute
                append(rows_path, row)
                step += 1
                p += 1
            chunk_post.append(round(pre, 5))                    # after the chunk's last update (pre now holds its post loss)
            if phase == "eval":
                curve.append((step, *score(c, iid, ood)))
        sel.update_memory(train, history)
        n_train_seen = sum(1 for x in concepts[:ci + 1] if x[0] == "train")
        if phase == "train" and n_train_seen % a.score_every == 0:
            curve.append((step, *score(c, iid, ood)))
        if G is not None:
            stash = stash_now
        now = flat(R.adapter())
        drift = max(float(np.abs(np.array(now[kk], dtype=np.float64) - shadow[kk]).max()) for kk in shadow)
        scale = max(float(np.sqrt(np.mean(shadow[kk] ** 2))) for kk in shadow)
        rec = {"ci": ci, "phase": phase, "unit": unit, "family": fam, "kind": kind, "curve": curve,
               "final_iid": curve[-1][1] if curve else None, "final_ood": curve[-1][2] if curve else None,
               "look_initial": chunk_pre[0], "look_final": chunk_post[-1], "chunk_pre": chunk_pre, "chunk_post": chunk_post,
               "train_initial": losses[0] if losses else None, "train_final": losses[-1] if losses else None,
               "aulc_iid": aulc([(s, i) for s, i, _ in curve]) if len(curve) > 1 else None,
               "aulc_ood": aulc([(s, o) for s, _, o in curve]) if len(curve) > 1 else None,
               "shadow_drift": drift, "param_rms_max": scale, "finite": all(bool(mx.isfinite(v).all()) for v in now.values()),
               "seconds": round(time.perf_counter() - t_c, 1)}
        summ["concepts"].append(rec)
        json.dump({**summ, "partial": True, "timing": timing}, open(f"{a.out}/summary.json", "w"), indent=1)   # a crash keeps finished concepts
        done[ci] = (c, iid, ood)
        ledger.charge(f"{a.arm}/{phase}/c{ci}", time.perf_counter() - t_c)
        print(f"[{a.arm} {phase} c{ci} {fam}/{kind}] curve {[(s, round(i, 2), round(o, 2)) for s, i, o in curve]} drift {drift:.2e} {rec['seconds']} s", flush=True)
        if phase == "train" and ci + 1 < len(concepts) and concepts[ci + 1][0] == "eval":
            if G is not None:
                mx.save_safetensors(f"{a.out}/phi_after_train.safetensors", dict(tree_flatten(G.parameters())))
            npd = lambda tr: None if tr is None else {kk: np.array(v) for kk, v in tree_flatten(tr)}
            ck = {"adapter": npd(R.adapter()), "phi": npd(G.parameters()) if G is not None else None,
                  "Z": None if Z is None else np.array(Z), "prev_edit": npd(prev_edit), "prev_delta": None if prev_delta is None else np.array(prev_delta),
                  "stash": to_np(stash), "last_gain": last_gain, "step": step, "taken": sorted(taken), "next_ci": ci + 1,
                  "sel_rng": sel.rng.getstate(), "sel_memory": sel.memory, "sel_opt": to_np(getattr(sel, "opt", None)), "shadow": shadow, "summ": summ, "timing": dict(timing),
                  "concepts": [list(map(str, x)) for x in concepts]}
            pickle.dump(ck, open(f"{a.out}/boundary.pkl.tmp", "wb"))
            os.replace(f"{a.out}/boundary.pkl.tmp", f"{a.out}/boundary.pkl")
    t0 = time.perf_counter()
    for rec in summ["concepts"]:                                            # retention at the end of the stream (eval concepts), matched by ci
        if rec["phase"] == "eval":
            if rec["ci"] not in done:                                       # a resumed run rebuilds every eval concept itself (they follow the boundary)
                raise RuntimeError(f"no data for eval concept {rec['ci']}")
            c, iid, ood = done[rec["ci"]]
            rec["end_iid"], rec["end_ood"] = score(c, iid, ood)
    ledger.charge(f"{a.arm}/retention", time.perf_counter() - t0)
    summ.update(timing={k: round(v, 2) for k, v in timing.items()}, wall_s=round(time.perf_counter() - t_start, 1),
                peak_memory_gb=round(mx.get_peak_memory() / 1e9, 3), counters=R.counters, passes=step)
    if G is not None:
        mx.save_safetensors(f"{a.out}/phi_final.safetensors", dict(tree_flatten(G.parameters())))
    json.dump(summ, open(f"{a.out}/summary.json", "w"), indent=1)
    print(json.dumps({"timing": summ["timing"], "wall_s": summ["wall_s"], "peak_gb": summ["peak_memory_gb"]}), flush=True)


if __name__ == "__main__":
    main()
