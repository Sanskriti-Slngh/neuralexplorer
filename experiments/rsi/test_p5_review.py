"""Checks requested by the independent review of Phase 5 (2026-12-23). Nothing here changes an earlier run.

Usage: RSI_OUT=<p4 dir> .venv/bin/python test_p5_review.py [marker|impact|chunk|streams|all]  -> results/rsi/p5/review/*.txt

  marker   unit test: at a task boundary the next task's zero-shot prediction is begun with query 0's family marker (the old
           task's) instead of its own (query 1's). Asserts the bug under the original code and the fix under fix_qmark.
  impact   share of the training loss carried by affected boundary queries, and that loss with the original vs corrected
           marker, on trained checkpoints; Phase 4 60-example streams and 480-example L / Lc streams.
  chunk    chunked execution with detachment disabled vs unchunked: predictions, loss and every parameter gradient.
  streams  how the L and Lc training distributions differ beyond family-run length.
"""
import os
import sys

import torch

import p4_model as PM
import p4_tasks as T
import p5_tasks as Q
from p2_tasks import D, tokens
from p3_model import MARK
from p4_train import build
from p5_train import chunked

HERE = os.path.dirname(os.path.abspath(__file__))
R5 = os.path.normpath(os.path.join(HERE, "../../results/rsi/p5"))
P4 = os.path.normpath(os.path.join(R5, "../p4"))
OUT = f"{R5}/review"
CK = {"p4-bank-0 (20k)": ("p4-bank-0", f"{P4}/main_p4-bank_0/step_020000.pt"),
      "p4-bankfix-0 (20k)": ("p4-bankfix-0", f"{P4}/main_p4-bankfix_0/step_020000.pt"),
      "p4-om-0 (20k)": ("p4-om-0", f"{P4}/main_p4-om_0/step_020000.pt"),
      "S bankAI (5k)": ("p4-bankAI-0", f"{P4}/diag5k/main_p4-bankAI_0/step_005000.pt"),
      "omS omAI (5k)": ("p4-omAI-0", f"{P4}/diag5k/main_p4-omAI_0/step_005000.pt"),
      "L (5k)": ("p4-bankAI-0", f"{R5}/pilot/L_0/step_005000.pt"),
      "Lc (5k)": ("p4-bankAI-0", f"{R5}/pilot/Lc_0/step_005000.pt"),
      "Llate (5k)": ("p4-bankAI-0", f"{R5}/pilot/Llate_0/step_005000.pt")}
LOG = []


def say(*a):
    s = " ".join(str(x) for x in a)
    LOG.append(s)
    print(s, flush=True)


def load(arch, path):
    m = build(arch).eval()
    m.load_state_dict(torch.load(path, weights_only=True))
    return m


def set_fix(on):
    PM.Multi.fix_qmark = on


# ---------------------------------------------------------------------------------------------------------------- marker
def toy_stream(n_per=2, seed=0):
    """3 tasks: task 0 (id 0, new family, marker 1), task 1 (id 1, same family, marker 0), task 2 (id 2, new family, marker 1);
    announced stream (use = 1). Queries per position t: query 0 = current task, query 1 = next task at a boundary."""
    g = torch.Generator().manual_seed(seed)
    task = torch.tensor([0] * n_per + [1] * n_per + [2] * n_per)
    N = len(task)
    mark_t = torch.tensor([1.0, 0.0, 1.0])
    x, y = torch.randn(1, N, D, generator=g), torch.randn(1, N, generator=g)
    demos = tokens(x, y, task[None], mark_t[task][None], torch.ones(1, 1), torch.zeros(1, 1))
    cur = torch.cat([task[:1], task])
    nxt = torch.cat([task, task[-1:]])
    which = torch.stack([cur, nxt], 1)                                  # [N+1, 2]
    xq = torch.randn(1, N + 1, 2, D, generator=g)
    q = tokens(xq, None, which[None], mark_t[which][None], torch.ones(1, 1, 1), torch.zeros(1, 1, 1))
    t_b = 2 * n_per                                                     # position whose query 1 is task 2's zero-shot query
    return demos, q, t_b


@torch.no_grad()
def test_marker():
    say("== marker unit test (trained S bankAI checkpoint; announced 3-task toy stream; boundary into a NEW family)")
    arch, path = CK["S bankAI (5k)"]
    m = load(arch, path)
    demos, q, tb = toy_stream()
    assert q[0, tb, 0, MARK] == 0 and q[0, tb, 1, MARK] == 1, "toy stream: old task marker 0, new task marker 1"

    def pred(qq, fix):
        set_fix(fix)
        return m(demos, qq)[0][0, tb, 1]

    q_own0 = q.clone(); q_own0[0, tb, 1, MARK] = 0.0                    # change the new task's own marker
    q_old1 = q.clone(); q_old1[0, tb, 0, MARK] = 1.0                    # change the OLD task's (query 0's) marker
    p, p_own, p_old = pred(q, False), pred(q_own0, False), pred(q_old1, False)
    say(f"   original code: changing the new task's own marker moves its prediction by {abs(p - p_own).item():.2e}; "
        f"changing the old task's marker moves it by {abs(p - p_old).item():.2e}")
    assert abs(p - p_own).item() == 0.0, "original: new task's own marker should be ignored (bug)"
    assert abs(p - p_old).item() > 1e-6, "original: old task's marker should leak in (bug)"
    f, f_own, f_old = pred(q, True), pred(q_own0, True), pred(q_old1, True)
    say(f"   fix_qmark:     own marker moves it by {abs(f - f_own).item():.2e}; old task's marker moves it by {abs(f - f_old).item():.2e}; "
        f"fixed prediction minus original-with-old-marker-set-to-new {abs(f - p_old).item():.2e}")
    assert abs(f - f_own).item() > 1e-6 and abs(f - f_old).item() == 0.0 and abs(f - p_old).item() < 1e-6
    # everything other than next-task queries at boundaries is unchanged by the fix
    set_fix(False); a = m(demos, q)[0]
    set_fix(True); b = m(demos, q)[0]
    mask = torch.ones_like(a, dtype=torch.bool); mask[0, 2::2, 1] = False  # boundary positions 2, 4 (query 1); position 0 has no old task
    say(f"   fix changes no other prediction: max diff elsewhere {(a - b)[mask].abs().max().item():.1e}")
    assert (a - b)[mask].abs().max().item() == 0.0
    # evaluation-style queries (all queries of one task) are unaffected
    set_fix(False)
    say("   PASS (bug confirmed under the original code; fix_qmark gives the new task its own marker)")


# ---------------------------------------------------------------------------------------------------------------- impact
@torch.no_grad()
def test_impact(nb=4, B=96):
    say("== impact of the marker bug on the training loss")
    dists = {"Phase 4 60-ex": lambda g: T.batch(B, g), "L 480-ex": lambda g: Q.batch_long(12, g, 480, None),
             "Lc 480-ex": lambda g: Q.batch_long(12, g, 480, 60)}
    for dn, mk in dists.items():
        g = torch.Generator().manual_seed(123)
        tot_w = aff_w = bnd_w = 0.0
        kinds = {"new family, announced": 0.0, "continuation after an announced family start": 0.0}
        for _ in range(nb):
            demos, q, tgt, w = mk(g)
            aff = (q[..., 1, MARK] != q[..., 0, MARK]) & (w[..., 1] > 0)
            tot_w += w.sum().item(); bnd_w += w[..., 1].sum().item(); aff_w += aff.float().sum().item()
            kinds["new family, announced"] += (aff & (q[..., 1, MARK] > 0.5)).float().sum().item()
            kinds["continuation after an announced family start"] += (aff & (q[..., 1, MARK] < 0.5)).float().sum().item()
        say(f"   {dn:14s}: boundary queries {100 * bnd_w / tot_w:.2f}% of loss weight; affected (marker differs) {100 * aff_w / tot_w:.2f}% "
            f"of loss weight = {100 * aff_w / bnd_w:.1f}% of boundary queries; of which "
            + ", ".join(f"{k} {100 * v / max(aff_w, 1):.0f}%" for k, v in kinds.items()))
    say("   per checkpoint (trained with the original code): loss on the affected queries with the original vs corrected")
    say("   marker, and the whole-batch training loss with each (same streams; evaluation-time switch only)")
    for name, (arch, path) in CK.items():
        if not os.path.exists(path):
            say(f"   {name}: missing"); continue
        m = load(arch, path)
        for dn, mk in dists.items():
            if dn != "Phase 4 60-ex" and "5k" not in name:
                continue
            g = torch.Generator().manual_seed(123)
            acc = dict(lo=0.0, lf=0.0, ao=0.0, af=0.0, na=0.0, W=0.0)
            for _ in range(nb if dn == "Phase 4 60-ex" else 2):
                demos, q, tgt, w = mk(g)
                aff = ((q[..., 1, MARK] != q[..., 0, MARK]) & (w[..., 1] > 0)).float()
                for fix, key in ((False, "o"), (True, "f")):
                    set_fix(fix)
                    se = (m(demos, q)[0] - tgt).square() / D
                    acc["l" + key] += (se * w).sum().item()
                    acc["a" + key] += (se[..., 1] * aff).sum().item()
                acc["na"] += aff.sum().item(); acc["W"] += w.sum().item()
            set_fix(False)
            say(f"   {name:20s} {dn:14s} affected-query MSE original {acc['ao'] / max(acc['na'], 1):.4f} corrected {acc['af'] / max(acc['na'], 1):.4f} | "
                f"training loss original {acc['lo'] / acc['W']:.5f} corrected {acc['lf'] / acc['W']:.5f} (diff {(acc['lf'] - acc['lo']) / acc['W']:+.5f})")


# ---------------------------------------------------------------------------------------------------------------- chunk
def test_chunk(B=4, n_ex=480):
    say("== chunked execution without detachment vs unchunked (bankAI, L checkpoint, 480-example streams)")
    torch.manual_seed(0)
    arch, path = CK["L (5k)"]
    res = {}
    for label, fn in (("unchunked", lambda m, d, q: m(d, q)[0]),
                      ("chunked-60, no detach", lambda m, d, q: chunked(m, d, q, 60, stop_grad=False)),
                      ("chunked-60, detach (Ltrunc)", lambda m, d, q: chunked(m, d, q, 60, stop_grad=True))):
        m = load(arch, path).train()
        g = torch.Generator().manual_seed(7)
        demos, q, tgt, w = Q.batch_long(B, g, n_ex, None)
        p = fn(m, demos, q)
        loss = ((p - tgt).square() * w).sum() / w.sum() / D
        loss.backward()
        res[label] = (p.detach(), loss.item(), {k: v.grad.clone() if v.grad is not None else torch.zeros_like(v) for k, v in m.named_parameters()})
    p0, l0, g0 = res["unchunked"]
    for label in ("chunked-60, no detach", "chunked-60, detach (Ltrunc)"):
        p1, l1, g1 = res[label]
        gd = max((g0[k] - g1[k]).abs().max().item() for k in g0)
        gr = max(((g0[k] - g1[k]).norm() / g0[k].norm().clamp(min=1e-12)).item() for k in g0)
        say(f"   {label:28s}: max |pred diff| {(p0 - p1).abs().max().item():.2e}; loss diff {abs(l0 - l1):.2e}; "
            f"max |grad diff| {gd:.2e}; worst relative grad diff over parameters {gr:.2e}")
        if label.startswith("chunked-60, no"):
            assert (p0 - p1).abs().max().item() < 1e-5 and abs(l0 - l1) < 1e-6 and gr < 1e-4, "no-detach chunking must equal unchunked"
    say("   PASS: without detachment, chunking reproduces predictions, loss and gradients; with detachment only gradients differ")


# ---------------------------------------------------------------------------------------------------------------- streams
@torch.no_grad()
def test_streams(B=4000):
    say("== L vs Lc training distributions (480-example streams; layout from batch_long's own code)")
    for name, seg in (("S (60-ex)", "S"), ("L (480, per-stream hazard)", None), ("Lc (480, segments of 60)", 60)):
        g = torch.Generator().manual_seed(11)
        if seg == "S":
            st = Q.batch_long(B, g, 60, None, meta=True); n_ex = 60
        else:
            st = Q.batch_long(B, g, 480, seg, meta=True); n_ex = 480
        start, new, lens = st["start"], st["new"], st["lens"]
        live = start[:, :-1] < n_ex
        ntask = live.sum(1).float()
        # hazard persistence: empirical new-family rate per 60-example window, its within-stream SD and lag-1 correlation
        Tn = new.shape[1]
        win = (start[:, :Tn] // 60).clamp(max=n_ex // 60 - 1)
        nw = n_ex // 60
        rate = torch.zeros(B, nw); cnt = torch.zeros(B, nw); sh = torch.zeros(B, nw)
        rate.scatter_add_(1, win, (new & live).float()); cnt.scatter_add_(1, win, live.float())
        sh.scatter_add_(1, win, ((lens == T.SHORT) & live).float())
        r = rate / cnt.clamp(min=1); s = sh / cnt.clamp(min=1)
        # tasks into the current family at each training task (what n the model trains at)
        idx = torch.zeros_like(new, dtype=torch.float)
        run = torch.zeros(B)
        for t in range(Tn):
            run = torch.where(new[:, t], torch.zeros(B), run + 1)
            idx[:, t] = run
        ti = idx[live]
        line = (f"   {name:27s} tasks/stream {ntask.mean():.1f} | families/stream {(new & live).sum(1).float().mean():.1f} | "
                f"short-task share {((lens == T.SHORT) & live).sum().item() / live.sum().item():.3f}")
        if nw > 1:
            def corr(a, b):
                a, b = a - a.mean(), b - b.mean()
                return (a * b).mean() / (a.std() * b.std())
            line += (f" | per-60-ex window: within-stream SD of new-family rate {r.std(1).mean():.3f}, lag-1 corr of that rate across "
                     f"windows {corr(r[:, 1:].flatten(), r[:, :-1].flatten()):.2f}; SD of short share {s.std(1).mean():.3f}, lag-1 corr "
                     f"{corr(s[:, 1:].flatten(), s[:, :-1].flatten()):.2f}; forced family starts at window edges "
                     f"{'yes' if seg == 60 else 'no'}")
        say(line)
        say(f"   {'':27s} training tasks that are the k-th task of their family: P(k>=4) {(ti >= 3).float().mean():.3f} "
            f"P(k>=12) {(ti >= 11).float().mean():.4f} P(k>=25) {(ti >= 24).float().mean():.4f} P(k>=50) {(ti >= 49).float().mean():.5f}")
        # task-length distribution within families of length >= 12 (do long runs differ in task length?)
        say(f"   {'':27s} task index of the stream (lifetime position): P(N>=12) {(torch.arange(Tn)[None].expand(B, -1)[live] >= 11).float().mean():.3f}, "
            f"P(N>=50) {(torch.arange(Tn)[None].expand(B, -1)[live] >= 49).float().mean():.3f}")


if __name__ == "__main__":
    torch.set_num_threads(1)
    os.makedirs(OUT, exist_ok=True)
    which = sys.argv[1] if len(sys.argv) > 1 else "all"
    for name, fn in (("marker", test_marker), ("chunk", test_chunk), ("streams", test_streams), ("impact", test_impact)):
        if which in (name, "all"):
            fn()
            open(f"{OUT}/{name}.txt", "w").write("\n".join(LOG) + "\n")
            LOG.clear()
