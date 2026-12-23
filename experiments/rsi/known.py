"""E1: does the evaluation label learners correctly when the answer is known by construction?

A learner's state is (m, P, lam). On a new task it predicts
    w = m + P X' (X P X' + lam I)^-1 (y - X m)
m is the target (current prediction); P and lam are the editor (how examples change it).
After each task of the stream, a learner consolidates only the parts it is built to change.

Usage: .venv/bin/python known.py OUT.json
"""
import json
import sys
import time

import torch

from streams import KINDS, NOISE, Family, examples

D, R, T, K_EXP = 8, 2, 12, 16  # input size, subspace size, tasks in stream, examples per task
KS = (0, 1, 2, 4, 8)
LAMS = torch.tensor([0.01, 0.03, 0.1, 0.3, 1, 3, 10, 30])
# what each learner is built to change across tasks
LEARNERS = {"fixed": "", "knowledge": "m", "editor": "P", "both": "mP", "tuner": "l"}


def fit(state, x, y):
    m, P, lam = state
    xP = x @ P
    S = xP @ x.mT + lam[:, None, None] * torch.eye(x.shape[1])
    return m + (xP.mT @ torch.linalg.solve(S, (y - (x @ m[..., None])[..., 0])[..., None]))[..., 0]


def run_stream(parts, w, gen):
    """Returns the state after 0..T tasks."""
    B = w.shape[0]
    lam0 = 10.0 if "l" in parts else NOISE**2  # the tuner starts over-regularised
    state = (torch.zeros(B, D), torch.eye(D).expand(B, D, D), torch.full((B,), lam0))
    states, ws, score = [state], [], torch.zeros(B, len(LAMS))
    sharp = (torch.zeros(B, D), torch.eye(D).expand(B, D, D), torch.full((B,), NOISE**2))
    for t in range(T):
        x, y = examples(w[:, t], K_EXP, gen)
        ws.append(fit(sharp, x, y))  # 16 examples for 8 unknowns: an accurate estimate of w
        W, (m, P, lam) = torch.stack(ws, 1), state
        n = W.shape[1]
        if "m" in parts:
            m = W.sum(1) / (n + 0.1)
        if "P" in parts:
            dev = W - m[:, None]
            P = (0.1 * torch.eye(D) + dev.mT @ dev) / (n + 0.1)
        if "l" in parts:  # choose lam by held-out error: fit on 4 examples, score on the other 12
            for i, l in enumerate(LAMS):
                wh = fit((m, P, l.expand(B)), x[:, :4], y[:, :4])
                score[:, i] += ((x[:, 4:] @ wh[..., None])[..., 0] - y[:, 4:]).square().mean(1)
            lam = LAMS[score.argmin(1)]
        state = (m, P, lam)
        states.append(state)
    return states


def error(state, w, gen_seed, k):
    """Error on tasks w [B, n, d] after k examples, as a fraction of the size of a task."""
    g = torch.Generator().manual_seed(gen_seed)  # same examples for every learner compared
    B, n, _ = w.shape
    x, y = examples(w, k, g)
    s = tuple(a.repeat_interleave(n, 0) for a in state)
    wh = fit(s, x.flatten(0, 1), y.flatten(0, 1)) if k else s[0]
    return (wh - w.flatten(0, 1)).square().sum(-1).view(B, n).mean(1) / D


def probe_error(state, f, seed, k):
    """Matched headroom: the task is the learner's own starting prediction plus f."""
    return error(state, state[0][:, None] + f, seed, k)


def ci(a, base):
    """Mean and 95% interval of a per-stream difference, and whether it counts (plan's rule)."""
    m, h = a.mean().item(), 1.96 * a.std().item() / len(a) ** 0.5
    return {"mean": m, "lo": m - h, "hi": m + h, "frac": m / base,
            "counts": "yes" if m - h > 0 and m >= 0.05 * base else
                      "worse" if m + h < 0 and m <= -0.05 * base else "no"}


def evaluate(states, same, new, k, seed):
    """All four measures at k examples, for experienced-family and new-family tasks."""
    s0, sm, sT = states[0], states[T // 2], states[T]
    out = {}
    for where, fam in (("same", same), ("new", new)):
        w, f = fam.tasks(8), fam.deviations(8)
        e0, eT = error(s0, w, seed, k), error(sT, w, seed, k)
        base = e0.mean().item()
        r = {"usual": ci(e0 - eT, base), "start": ci(error(s0, w, seed, 0) - error(sT, w, seed, 0), 1.0)}
        # swap: targets m from three points of the lineage, editors (P, lam) from start and end
        adv = [error((tg[0], *s0[1:]), w, seed, k) - error((tg[0], *sT[1:]), w, seed, k)
               for tg in (s0, sm, sT)]
        r["swap"] = ci(torch.stack(adv).mean(0), base)
        r["swap_by_target"] = [a.mean().item() for a in adv]
        # probe: the same targets seen from outside. Each learner gets the error target tg still
        # makes on w, added to its own starting prediction. Needs only predictions, not components.
        pr = [probe_error(s0, w - tg[0][:, None], seed, k) - probe_error(sT, w - tg[0][:, None], seed, k)
              for tg in (s0, sm, sT)]
        r["probe"] = ci(torch.stack(pr).mean(0), base)
        p0, pT = probe_error(s0, f, seed, k), probe_error(sT, f, seed, k)
        r["probe_v1"] = ci(p0 - pT, p0.mean().item())  # first version; see the plan's change log
        out[where] = r
    return out


def main():
    t0, res = time.time(), {}
    for kind in KINDS:
        for name, parts in LEARNERS.items():
            g = torch.Generator().manual_seed(1)
            same, new = Family(kind, 1000, D, R, g), Family(kind, 1000, D, R, g)
            states = run_stream(parts, same.tasks(T), g)
            w = same.tasks(8)
            res[f"{kind}/{name}"] = {
                "curve_k2": [error(s, w, 7, 2).mean().item() for s in states],
                **{f"k{k}": evaluate(states, same, new, k, 100 + k) for k in KS if k}}
    res["_meta"] = {"seconds": time.time() - t0, "streams": 1000, "d": D, "r": R, "T": T}
    json.dump(res, open(sys.argv[1], "w"), indent=1)

    k = "k2"
    print("k=2 examples. Error after/before along the stream, then who counts as improved.")
    print(f"{'stream/learner':20s} {'err t=0':>7s} {'t=12':>6s} | {'usual':>6s} {'start':>6s} "
          f"| {'swap':>6s} {'probe':>6s} | {'swap new':>8s} {'probe new':>9s}")
    for name, r in res.items():
        if name[0] == "_":
            continue
        a, b = r[k]["same"], r[k]["new"]
        f = lambda q: f"{q['counts']}{q['frac']:+.2f}" if q["counts"] != "no" else "no"
        print(f"{name:20s} {r['curve_k2'][0]:7.3f} {r['curve_k2'][-1]:6.3f} | {f(a['usual']):>9s} {f(a['start']):>9s}"
              f" | {f(a['swap']):>9s} {f(a['probe']):>9s} | {f(b['swap']):>10s} {f(b['probe']):>10s}")
    print("seconds", round(res["_meta"]["seconds"], 1))


if __name__ == "__main__":
    main()
