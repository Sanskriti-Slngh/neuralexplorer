"""Phase 2 measurements for one set of weights.

Usage: .venv/bin/python p2_eval.py ARCH SHORT WEIGHTS OUT.pt [quick]
Every number is an error as a fraction of the size of a task, kept per test stream. `tri` = error before any
example, early error (mean after 1, 2, 3 examples) and settled error (after 6).
"""
import sys
import time

import torch

from p2_tasks import (FAMS, HELD_OUT, LONG, N_AFTER, N_HIST, N_OLD, PER_FAM, TRAIN_KINDS, D, test_linked, test_switch,
                      test_within, tokens)
from p2_train import build

M, CHUNK = 16, 500
WITHIN_N, SWITCH_N, AFTER_R, LINK_F = (0, 1, 2, 3, 4, 8, 12), (0, 1, 2, 3, 4, 8), (1, 2, 4), (0, 1, 2, 4)
OLD, NEW = ("mean", "line", "plane"), HELD_OUT + ("line",)
WINDOW = 16  # examples the windowed Transformer may see


def tri(e):
    return torch.stack([e[..., 0], e[..., 1:4].mean(-1), e[..., 6]], -1)


class Net:
    def __init__(self, arch, weights=None):
        self.arch, self.model = arch, build(arch).eval()
        if weights:
            self.model.load_state_dict(torch.load(weights, weights_only=True))

    def fresh(self, n):
        return self.model.init_state(n)

    def read(self, state, x, y, ids, mark, use, linked):
        """Take in one task's examples and return the new memory."""
        d = tokens(x, y, ids[:, None], mark, use, linked)
        return self.model(d, d.new_zeros(len(x), x.shape[1] + 1, 1, d.shape[-1]), state)[1]

    def start(self, state, pts, ids, mark, use, linked):
        """Prediction at pts [n, m, D] before any example."""
        q = tokens(pts, None, ids[:, None], mark, use, linked)[:, None]
        return self.model(q.new_zeros(len(pts), 0, q.shape[-1]), q, state)[0][:, 0]

    def learn(self, state, w, x, y, xq, ids, mark, use, linked, target=None):
        """Error after 0..6 examples. target = (memory, mark): the matched probe, where this learner starts with the
        error that the target's starting prediction makes on w. Also returns each probe task's rms size."""
        yq = (xq @ w[..., None])[..., 0]
        if target is not None:
            pts = torch.cat([x, xq], 1)
            shift = self.start(state, pts, ids, mark, use, linked) - self.start(target[0], pts, ids, target[1], use, linked)
            y, yq = y + shift[:, :x.shape[1]], yq + shift[:, x.shape[1]:]
        q = tokens(xq, None, ids[:, None], mark, use, linked)[:, None].expand(-1, LONG + 1, -1, -1)
        p = self.model(tokens(x, y, ids[:, None], mark, use, linked), q, state)[0]
        return (p - yq[:, None]).square().mean(2) / D, yq.square().mean(1).sqrt()


def queries(n, seed):
    return torch.randn(n, M, D, generator=torch.Generator().manual_seed(seed))


def history(net, t, marks, use, linked, short, keep):
    """Memories after each number of tasks in keep."""
    n, out = len(t["w_hist"]), {}
    s = net.fresh(n)
    for i in range(max(keep) + 1):
        if i in keep:
            out[i] = s
        if i < max(keep):
            s = net.read(s, t["x"][:, i, :short], t["y"][:, i, :short], t["ids"][:, i], marks[i] * use, use, linked)
    return out


def window_state(net, t, n, marks, use, linked, short):
    """A Transformer that sees the last WINDOW examples only, counting the probe's own six."""
    left, s = WINDOW - LONG, net.fresh(len(t["w_hist"]))
    parts = []
    for i in reversed(range(n)):
        k = min(left, short)
        if k:
            parts.append((i, k))
        left -= k
    for i, k in reversed(parts):
        s = net.read(s, t["x"][:, i, short - k:short], t["y"][:, i, short - k:short], t["ids"][:, i], marks[i] * use, use, linked)
    return s


def curve_and_probe(net, t, points, targets, marks, probe_mark, use, linked, short, xq):
    """Errors at every history length, and the matched probe against the fresh learner for each target."""
    st = history(net, t, marks, use, linked, short, set(points) | set(targets))
    ids = t["ids"][:, N_HIST]
    mk = lambda n: (1.0 if n == 0 else probe_mark) * use
    go = lambda n, target=None: net.learn(st[n], t["w_new"], t["xn"], t["yn"], xq, ids, mk(n), use, linked, target)
    err = torch.stack([go(n)[0] for n in points], 1)
    mech, big = [], []
    for b in targets:
        tg = (st[b], mk(b))
        e0, s0 = go(0, tg)
        row = [go(n, tg) for n in points if n]
        mech.append(torch.stack([tri(e0) - tri(e) for e, _ in row], 1))
        big.append(torch.stack([s0] + [s for _, s in row], 1))
    return st, err, torch.stack(mech, 2), torch.stack(big, 2)


def cat(parts):
    if isinstance(parts[0], dict):
        return {k: cat([p[k] for p in parts]) for k in parts[0]}
    return torch.cat(parts)


def chunks(t, fn):
    n = len(t["w_new"])
    return cat([fn({k: v[i:i + CHUNK] for k, v in t.items()}, i) for i in range(0, n, CHUNK)])


@torch.no_grad()
def evaluate(net, short, N=4000, quick=False, switch_news=NEW):
    res = {"within": {}, "linked": {}, "switch": {}}
    tf = net.arch == "tf"

    def pack(err, mech, big):
        return {"tri": tri(err), "all": err, "mech": mech, "size": big}

    for kind in (("line", "plane", "ellipsoid", "two-lines") if quick else TRAIN_KINDS[:3] + HELD_OUT + ("none",)):
        def one(t, i):
            marks, xq = [1.0] + [0.0] * N_HIST, queries(len(t["w_new"]), i + 1)
            pts, tg = ((0, 4, 12), ()) if quick else (WITHIN_N, (0, 4, 12))
            if not tg:
                st = history(net, t, marks, 1.0, 0.0, short, set(pts))
                return {"all": torch.stack([net.learn(st[n], t["w_new"], t["xn"], t["yn"], xq, t["ids"][:, N_HIST], float(n == 0), 1.0,
                                                      0.0)[0] for n in pts], 1)}
            st, *r = curve_and_probe(net, t, pts, tg, marks, 0.0, 1.0, 0.0, short, xq)
            out = pack(*r)
            if tf:
                s = window_state(net, t, N_HIST, marks, 1.0, 0.0, short)
                out["window"] = tri(net.learn(s, t["w_new"], t["xn"], t["yn"], xq, t["ids"][:, N_HIST], 0.0, 1.0, 0.0)[0])
            return out
        res["within"][kind] = chunks(test_within(kind, N), one)

    for kind in ("mix", "ellipse"):
        def one(t, i):
            marks, xq = [float(j % PER_FAM == 0) for j in range(N_HIST)] + [1.0], queries(len(t["w_new"]), i + 2)
            pts = tuple(f * PER_FAM for f in ((0, 1, 4) if quick else LINK_F))
            _, *r = curve_and_probe(net, t, pts, () if quick else (0, 6, 12), marks, 1.0, 1.0, 1.0, short, xq) if not quick else (
                None, *quick_linked(net, t, pts, marks, short, xq))
            return pack(*r) if not quick else {"all": r[0]}
        res["linked"][kind] = chunks(test_linked(kind, N), one)

    for old in (("line",) if quick else OLD):
        for new in switch_news:
            t_all = test_switch(old, new, N)
            for use in (1.0, 0.0):
                def one(t, i):
                    marks, n = [1.0] + [0.0] * N_HIST, len(t["w_new"])
                    xq, xq2, ids = queries(n, i + 3), queries(n, i + 4), t["ids"][:, N_HIST]
                    if quick:
                        st = history(net, t, marks, use, 0.0, short, {0, N_OLD})
                        return {"all": torch.stack([net.learn(st[k], t["w_new"], t["xn"], t["yn"], xq, ids, use, use, 0.0)[0]
                                                    for k in (0, N_OLD)], 1)}
                    st = history(net, t, marks, use, 0.0, short, set(SWITCH_N))
                    go = lambda s, tg=None: net.learn(s, t["w_new"], t["xn"], t["yn"], xq, ids, use, use, 0.0, tg)
                    err = torch.stack([go(st[k])[0] for k in SWITCH_N], 1)
                    mech, big = [], []
                    for b in (0, 4, N_OLD):
                        (e0, z0), (e1, z1) = go(st[0], (st[b], use)), go(st[N_OLD], (st[b], use))
                        mech.append(tri(e0) - tri(e1)), big.append(torch.stack([z0, z1], 1))
                    out = {"tri": tri(err), "all": err, "mech": torch.stack(mech, 1), "size": torch.stack(big, 2)}
                    # recovery: both learners take in the new family's first task, then 1, 2 and 4 more short ones
                    after = []
                    for s in (st[N_OLD], st[0]):
                        s, row = net.read(s, t["xn"], t["yn"], ids, use, use, 0.0), []
                        for r in range(1, N_AFTER + 1):
                            s = net.read(s, t["x_after"][:, r - 1, :short], t["y_after"][:, r - 1, :short], t["ids"][:, N_HIST + r],
                                         0.0, use, 0.0)
                            if r in AFTER_R:
                                row.append(tri(net.learn(s, t["w_new2"], t["xn2"], t["yn2"], xq2, t["ids"][:, N_HIST + 6], 0.0, use, 0.0)[0]))
                        after.append(torch.stack(row, 1))
                    out["after"] = torch.stack(after, 1)  # [n, (experienced, fresh), r, 3]
                    if tf:
                        out["window"] = tri(go(window_state(net, t, N_OLD, marks, use, 0.0, short))[0])
                    return out
                res["switch"][f"{old}/{new}/{'announced' if use else 'unannounced'}"] = chunks(t_all, one)
    return res


def quick_linked(net, t, pts, marks, short, xq):
    st = history(net, t, marks, 1.0, 1.0, short, set(pts))
    return (torch.stack([net.learn(st[n], t["w_new"], t["xn"], t["yn"], xq, t["ids"][:, N_HIST], 1.0, 1.0, 1.0)[0] for n in pts], 1),)


def main():
    torch.set_num_threads(1)
    arch, short, weights, out = sys.argv[1], int(sys.argv[2]), sys.argv[3], sys.argv[4]
    quick, t = sys.argv[-1] == "quick", time.time()
    res = evaluate(Net(arch, weights), short, 1000 if quick else 4000, quick)
    if quick:  # curves need averages only
        res = {g: {k: v["all"].mean(0) for k, v in d.items()} for g, d in res.items()}
    torch.save(res, out + ".tmp")
    import os
    os.replace(out + ".tmp", out)
    print("done", weights, round(time.time() - t), "s")


if __name__ == "__main__":
    main()
