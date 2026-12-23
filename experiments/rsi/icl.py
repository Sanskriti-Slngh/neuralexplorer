"""E3: sequence learners on streams of linear tasks.

Usage: .venv/bin/python icl.py ARCH MODE SEED STEPS [LR] OUT.json
  ARCH  srwm | delta | tf, with 2 layers; srwm4 | delta4 | tf4 with 4
  MODE  fwd     two unrelated tasks, loss on the current task only      (ACL "No")
        bwd     the same, plus a loss on the earlier task               (ACL "Yes")
        stream  six tasks from one family, loss on the current task; a third of streams of each kind
        sub     the same, but only `subspace` streams, so nothing competes with learning to adapt
        .venv/bin/python icl.py time ARCH MODE
"""
import json
import math
import sys
import time

import torch

from fwp import Learner
from streams import KINDS, Family, examples

D, R, K, IDS = 4, 1, 6, 8
T_TRAIN = {"fwd": 2, "bwd": 2, "stream": 6, "sub": 6}
D_IN = D + 2 + IDS  # x, y, is-example flag, one-hot task id (as in Javed & White 2019)


def tokens(x, y, ids):
    """x [..., D], y [...] or None for a query, ids [...]"""
    flag = torch.zeros(*x.shape[:-1], 2)
    if y is not None:
        flag = torch.stack([y, torch.ones_like(y)], -1)
    return torch.cat([x, flag, torch.nn.functional.one_hot(ids, IDS).float()], -1)


def stream_w(kind, B, T, g):
    fam = Family(kind, B, D, R, g)
    return fam, fam.tasks(T)


def demos_for(w, ids, g):
    """w [B, T, D] -> tokens [B, T*K, D_IN], tasks in order"""
    x, y = examples(w, K, g)
    return tokens(x, y, ids[:, :, None].expand(-1, -1, K)).flatten(1, 2)


def random_ids(B, g):
    return torch.rand(B, IDS, generator=g).argsort(1)


def batch(mode, B, g):
    T = T_TRAIN[mode]
    N = T * K
    if mode in ("stream", "sub"):
        kinds = KINDS if mode == "stream" else ("subspace",)
        w = torch.cat([stream_w(k, B // len(kinds), T, g)[1] for k in kinds])
    else:
        w = stream_w("none", B, T, g)[1]
    B = w.shape[0]
    ids = random_ids(B, g)
    n = torch.arange(N + 1)
    cur = ((n - 1).clamp(min=0) // K).expand(B, -1)  # task of the latest example, 1..K shots
    # second query: the next task with 0 shots at a boundary, otherwise a random finished task
    old = (torch.rand(B, N + 1, generator=g) * cur).long()
    boundary = (n % K == 0) & (n < N)
    nxt = torch.where(boundary, n // K, 0).expand(B, -1)
    second = torch.where(boundary, nxt, old)
    which = torch.stack([cur, second], 2)  # [B, N+1, 2]
    weight = torch.stack([(n > 0).float().expand(B, -1),
                          torch.where(boundary, 1.0, ((cur > 0) & (mode == "bwd")).float())], 2)
    xq = torch.randn(B, N + 1, 2, D, generator=g)
    wq = w.gather(1, which.flatten(1)[..., None].expand(-1, -1, D)).view(xq.shape)
    q = tokens(xq, None, ids.gather(1, which.flatten(1)).view(which.shape))
    return demos_for(w, ids[:, :T], g), q, (xq * wq).sum(-1), weight


def train(arch, mode, seed, steps, B=96, lr=1e-3, log=0):
    torch.manual_seed(seed)
    g = torch.Generator().manual_seed(seed)
    model = Learner(arch.rstrip("4"), D_IN, layers=4 if arch.endswith("4") else 2)
    opt = torch.optim.Adam(model.parameters(), lr)
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: min(1, (s + 1) / 200) * 0.5 * (1 + math.cos(math.pi * s / steps)))
    hist = []
    for step in range(steps):
        demos, q, target, weight = batch(mode, B, g)
        loss = ((model(demos, q)[0] - target).square() * weight).sum() / weight.sum() / D
        opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        sched.step()
        if step % 100 == 0:
            hist.append(round(loss.item(), 4))
            if log and step % log == 0:
                print(arch, mode, seed, step, hist[-1], flush=True)
    return model.eval(), hist


# ---------------------------------------------------------------- evaluation

NT = 600  # test streams


def mean_se(a):
    return [a.mean().item(), a.std().item() / len(a) ** 0.5]


@torch.no_grad()
def forgetting(model, T_max, seed=5001):
    """err[s][i]: error on task i after s+1 tasks of unrelated streams, K examples each."""
    g = torch.Generator().manual_seed(seed)
    _, w = stream_w("none", NT, T_max, g)
    ids, M = random_ids(NT, g)[:, :T_max], 16
    demos, state, out = demos_for(w, ids, g), None, []
    for s in range(T_max):
        xq = torch.randn(NT, K + 1, T_max * M, D, generator=g)
        wi, idi = w.repeat_interleave(M, 1), ids.repeat_interleave(M, 1)
        q = tokens(xq, None, idi[:, None].expand(-1, K + 1, -1))
        p, state = model(demos[:, s * K:(s + 1) * K], q, state)
        e = (p[:, K] - (xq[:, K] * wi).sum(-1)).square().view(NT, T_max, M).mean(2) / D
        out.append([mean_se(e[:, i]) for i in range(s + 1)])
    return out


def swap_state(tgt, ed, E):
    """SRWM only: output block W_y from one state, update-choosing blocks W_q, W_k, w_b from another."""
    return [torch.cat([a[..., :E], b[..., E:]], -1) for a, b in zip(tgt, ed)]


@torch.no_grad()
def learn_new(model, state, w, idx, seed, resid_of=None):
    """Error on new tasks w [B, D] after 0..K examples, [B, K+1], starting from `state`.

    resid_of: a state B. Then the task is this learner's own starting prediction plus the error that
    B's starting prediction still makes on w (the matched-headroom probe)."""
    g = torch.Generator().manual_seed(seed)  # same examples and test points for all learners compared
    n, M = w.shape[0], 32
    x, y = examples(w, K, g)
    xq = torch.randn(n, M, D, generator=g)
    yq = (xq @ w[..., None])[..., 0]
    if resid_of is not None:
        pts = tokens(torch.cat([x, xq], 1), None, idx[:, None].expand(-1, K + M))[:, None]
        empty = torch.zeros(n, 0, D_IN)
        shift = model(empty, pts, state)[0][:, 0] - model(empty, pts, resid_of)[0][:, 0]
        y, yq = y + shift[:, :K], yq + shift[:, K:]
    q = tokens(xq, None, idx[:, None].expand(-1, M))[:, None].expand(-1, K + 1, -1, -1)
    p, _ = model(tokens(x, y, idx[:, None].expand(-1, K)), q, state)
    return (p - yq[:, None]).square().mean(2) / D


def stats(a):
    return {"mean": a.mean(0).tolist(), "se": (a.std(0) / len(a) ** 0.5).tolist()}


@torch.no_grad()
def stream_eval(model, arch, seed=6001):
    res = {}
    for kind in KINDS:
        g = torch.Generator().manual_seed(seed)
        fam, w = stream_w(kind, NT, 6, g)
        _, w_new = stream_w(kind, NT, 1, g)
        ids = random_ids(NT, g)
        demos = demos_for(w, ids[:, :6], g)
        dummy = torch.zeros(NT, K + 1, 1, D_IN)
        states = [model.init_state(NT)]
        for s in range(5):
            states.append(model(demos[:, s * K:(s + 1) * K], dummy, states[-1])[1])
        r = {"curve": [stats(learn_new(model, states[s], w[:, s], ids[:, s], 71)) for s in range(6)]}
        s0, sm, sT, idx = states[0], states[3], states[5], ids[:, 5]
        for where, wt in (("same", w[:, 5]), ("new", w_new[:, 0])):
            e0, eT = learn_new(model, s0, wt, idx, 72), learn_new(model, sT, wt, idx, 72)
            o = {"fresh": stats(e0), "experienced": stats(eT), "usual": stats(e0 - eT)}
            pr = [learn_new(model, s0, wt, idx, 72, b) - learn_new(model, sT, wt, idx, 72, b) for b in (s0, sm, sT)]
            o["probe"], o["probe_by_target"] = stats(torch.stack(pr).mean(0)), [stats(a) for a in pr]
            if arch.startswith("srwm"):
                E = model.mix[0].E
                sw = [learn_new(model, swap_state(b, s0, E), wt, idx, 72)
                      - learn_new(model, swap_state(b, sT, E), wt, idx, 72) for b in (s0, sm, sT)]
                o["swap"], o["swap_by_target"] = stats(torch.stack(sw).mean(0)), [stats(a) for a in sw]
                # the reverse swap: initial editor, change only the target
                kn = [learn_new(model, swap_state(s0, e, E), wt, idx, 72)
                      - learn_new(model, swap_state(sT, e, E), wt, idx, 72) for e in (s0, sT)]
                o["swap_target"] = stats(torch.stack(kn).mean(0))
            r[where] = o
        res[kind] = r
    return res


def main():
    torch.set_num_threads(1)
    if sys.argv[1] == "time":
        t = time.time()
        train(sys.argv[2], sys.argv[3], 0, 60)
        print(sys.argv[2], sys.argv[3], "seconds per 1000 steps:", round((time.time() - t) / 0.06, 1))
        return
    arch, mode, seed, steps, out = sys.argv[1], sys.argv[2], int(sys.argv[3]), int(sys.argv[4]), sys.argv[-1]
    lr = float(sys.argv[5]) if len(sys.argv) > 6 else 1e-3
    t = time.time()
    model, hist = train(arch, mode, seed, steps, lr=lr, log=1000)
    secs = time.time() - t
    torch.save(model.state_dict(), out.replace(".json", ".pt"))
    r = {"arch": arch, "mode": mode, "seed": seed, "steps": steps, "lr": lr, "train_seconds": secs, "loss": hist,
         "params": sum(p.numel() for p in model.parameters()),
         "state_floats": sum(s[:model.mix[0].H if arch[:2] != "tf" else 1].numel() for s in model.init_state(1)),
         "state_floats_per_example": 64 * len(model.mix) if arch[:2] == "tf" else 0}
    r.update(stream=stream_eval(model, arch) if mode in ("stream", "sub") else None,
             forgetting=forgetting(model, 6))
    json.dump(r, open(out, "w"))
    print("done", arch, mode, seed, round(secs), "s", hist[-1], flush=True)


if __name__ == "__main__":
    main()
