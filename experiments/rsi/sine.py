"""E2: MAML against MALTML (Devos & Dandi 2021, Algorithm 1) on sine families.

Family = phase in [0, pi], task = amplitude in [0.1, 5], x in [-5, 5], noiseless.
Usage: .venv/bin/python sine.py METHOD SEED STEPS OUT.json      METHOD: maml | maltml | maltml_mean | joint
       .venv/bin/python sine.py time METHOD                     seconds per 1000 steps
       .venv/bin/python sine.py eval OUT.json                   re-evaluate saved weights
"""
import json
import math
import sys
import time

import torch

SIZES = [1, 40, 40, 1]
ALPHA, BETA, GAMMA, ETA = 0.001, 0.01, 0.001, 0.001  # paper, section 4.1
FAMS, L, K, Q, GOALS = 10, 5, 5, 5, 2


def init(gen):
    ps = []
    for i, o in zip(SIZES[:-1], SIZES[1:]):  # PyTorch's default nn.Linear initialisation
        b = 1 / math.sqrt(i)
        ps += [(torch.rand(i, o, generator=gen) * 2 - 1) * b, (torch.rand(1, o, generator=gen) * 2 - 1) * b]
    return [p.requires_grad_() for p in ps]


def net(ps, x):
    """ps may carry leading batch dimensions; x: [*batch, n, 1]"""
    for i in range(0, len(ps), 2):
        x = x @ ps[i] + ps[i + 1]
        if i < len(ps) - 2:
            x = x.relu()
    return x


def mse(ps, x, y):
    """Mean over points, kept per task."""
    return (net(ps, x) - y).square().mean((-1, -2))


def grad_step(ps, loss_per_task, lr, create):
    g = torch.autograd.grad(loss_per_task.sum(), ps, create_graph=create)
    return [p - lr * d for p, d in zip(ps, g)]


def spread(ps, n):
    """Copy family-level weights [F, ...] to n tasks each: [F, n, ...]"""
    return [p[:, None].expand(p.shape[0], n, *p.shape[1:]) for p in ps]


def meta_update(fam, xs, ys, xq, yq, alpha, beta, create=True):
    """V in Eq. 2: one meta-step on L related tasks, through one inner step on each."""
    th = spread(fam, xs.shape[1])
    adapted = grad_step(th, mse(th, xs, ys), alpha, True)
    return grad_step(fam, mse(adapted, xq, yq), beta, create)


def sample_x(*shape, gen):
    return torch.rand(*shape, 1, generator=gen) * 10 - 5


def amp(*shape, gen):
    return torch.rand(*shape, 1, 1, generator=gen) * 4.9 + 0.1


def train(method, seed, steps, log=None):
    g = torch.Generator().manual_seed(seed)
    ps = init(g)
    opt = torch.optim.Adam(ps, ETA)
    n = L + GOALS
    for step in range(steps):
        phase = torch.rand(FAMS, 1, 1, 1, generator=g) * math.pi
        if not method.startswith("maltml"):  # the baselines ignore families: every task gets its own phase
            phase = torch.rand(FAMS, n, 1, 1, generator=g) * math.pi
        A, x = amp(FAMS, n, gen=g), sample_x(FAMS, n, K + Q, gen=g)
        y = A * torch.sin(x + phase)
        fam = [p.expand(FAMS, *p.shape) for p in ps]
        if method == "joint":
            loss = mse(spread(fam, n), x, y).mean()
        elif method == "maml":
            th = spread(fam, n)
            loss = mse(grad_step(th, mse(th, x[:, :, :K], y[:, :, :K]), ALPHA, True),
                       x[:, :, K:], y[:, :, K:]).mean()
        else:
            fam = meta_update(fam, x[:, :L, :K], y[:, :L, :K], x[:, :L, K:], y[:, :L, K:], ALPHA,
                              BETA / L if method == "maltml_mean" else BETA)  # Eq. 2 sums over tasks; _mean averages
            th = spread(fam, GOALS)
            th = grad_step(th, mse(th, x[:, L:, :K], y[:, L:, :K]), GAMMA, True)
            loss = mse(th, x[:, L:, K:], y[:, L:, K:]).mean()
        opt.zero_grad()
        loss.backward()
        opt.step()
        if log and step % log == 0:
            print(step, round(loss.item(), 4), flush=True)
    return [p.detach() for p in ps]


# ---------------------------------------------------------------- evaluation

GRID = [1e-4, 3e-4, 1e-3, 3e-3, 1e-2, 3e-2]
BETA_GRID = [1e-5, 3e-5] + GRID
TEST_X = torch.linspace(-5, 5, 101)[:, None]


def detach(ps):
    return [p.detach().requires_grad_() for p in ps]


class Test:
    """n unseen families: L experience tasks with K+Q examples, 4 goal tasks with K examples."""

    def __init__(self, n, seed, example=False):
        g = torch.Generator().manual_seed(seed)
        self.n = n
        self.phase = torch.rand(n, 1, 1, 1, generator=g) * math.pi
        if example:  # the single test task of the paper's Figure 2, with n random draws of x
            self.phase[:] = 3.14
        self.xe = sample_x(n, L, K + Q, gen=g)
        self.ye = amp(n, L, gen=g) * torch.sin(self.xe + self.phase)
        self.A = amp(n, 4, gen=g)
        if example:
            self.A[:] = 2.93
        self.x = sample_x(n, 4, K, gen=g)
        self.y = self.A * torch.sin(self.x + self.phase)
        self.yt = self.A * torch.sin(TEST_X + self.phase)

    def experience(self, ps, alpha, beta, steps):
        """Meta-steps on the related tasks. alpha=0 is plain SGD on the pooled examples."""
        fam = detach([p.expand(self.n, *p.shape) for p in ps])
        for _ in range(steps):
            fam = detach(meta_update(fam, self.xe[:, :, :K], self.ye[:, :, :K],
                                     self.xe[:, :, K:], self.ye[:, :, K:], alpha, beta, False))
        return fam

    def curve(self, fam, gamma, steps=10, resid=None):
        """Error after 0..steps task updates, [n, steps+1]. If resid = (train, test) is given, the
        task is this learner's own starting prediction plus that error (the matched-headroom probe)."""
        th = detach(spread(fam, 4))
        y, yt = self.y, self.yt
        if resid is not None:
            with torch.no_grad():
                y, yt = net(th, self.x) + resid[0], net(th, TEST_X) + resid[1]
        out = []
        for s in range(steps + 1):
            with torch.no_grad():
                out.append(mse(th, TEST_X, yt).mean(1))
            if s < steps:
                th = detach(grad_step(th, mse(th, self.x, y), gamma, False))
        return torch.stack(out, 1)

    def resid(self, fam):
        th = spread(fam, 4)
        with torch.no_grad():
            return self.y - net(th, self.x), self.yt - net(th, TEST_X)


def ms(a):
    return [round(v, 4) for v in a.mean(0).tolist()]


def safe(v):
    return v if math.isfinite(v) else float("inf")


def evaluate(ps, method):
    val, test = Test(200, 991), Test(600, 992)
    fresh = lambda t: [p.expand(t.n, *p.shape) for p in ps]
    res = {}
    # settings: the paper's, and the best found on separate families for this method
    g0 = min(GRID, key=lambda g: safe(val.curve(fresh(val), g)[:, 10].mean().item()))
    opts = [(a, b, s) for a in ((0.0,) if method == "joint" else (0.0, ALPHA)) for b in BETA_GRID for s in (1, 5, 20)]
    best = (float("inf"),)
    for a, b, s in opts:
        fam = val.experience(ps, a, b, s)
        for g in GRID:
            best = min(best, (safe(val.curve(fam, g)[:, 10].mean().item()), a, b, s, g))
    res["settings"] = {"gamma_before": g0, "alpha": best[1], "beta": best[2], "meta_steps": best[3], "gamma_after": best[4]}
    for name, gb, (a, b, s), ga in (("paper", GAMMA, (ALPHA, BETA, 1), GAMMA),
                                    ("paper_mean", GAMMA, (ALPHA, BETA / L, 1), GAMMA),  # Eq. 2 read as a mean
                                    ("tuned", g0, best[1:4], best[4])):
        f0, f1 = fresh(test), test.experience(ps, a, b, s)
        before, after = test.curve(f0, gb), test.curve(f1, ga)
        r = {"before": ms(before), "after": ms(after), "after_se": (after.std(0) / test.n**0.5).tolist()}
        # editor comparison at one shared step size, on errors left by both targets
        for tname, tg in (("fresh", f0), ("experienced", f1)):
            rs = test.resid(tg)
            e0, e1 = test.curve(f0, ga, resid=rs), test.curve(f1, ga, resid=rs)
            d = (e0 - e1)
            r["probe_" + tname] = {"editor_fresh": ms(e0), "editor_experienced": ms(e1),
                                   "advantage": ms(d), "se": (d.std(0) / test.n**0.5).tolist()}
        res[name] = r
    ex = Test(600, 993, example=True)
    b = BETA if method == "maltml" else BETA / L
    ex0, ex1 = ex.curve(fresh(ex), GAMMA), ex.curve(ex.experience(ps, ALPHA, b, 1), GAMMA)
    res["paper_example"] = {k: [round(c[:, s].quantile(q).item(), 3) for q in (0.1, 0.5, 0.9)]
                            for c, n in ((ex0, "before"), (ex1, "after")) for s in (0, 10) for k in (f"{n}_{s}",)}
    # reference points: best possible prediction with zero examples of the goal task
    ph = torch.linspace(0, math.pi, 200)[:, None, None]
    mean_fn = (2.55 * torch.sin(TEST_X + ph)).mean(0)
    res["ref"] = {"zero_shot_no_family": (test.yt - mean_fn).square().mean().item(),
                  "zero_shot_family_known": (test.yt - 2.55 * torch.sin(TEST_X + test.phase)).square().mean().item()}
    return res


if __name__ == "__main__":
    torch.set_num_threads(1)
    if sys.argv[1] == "time":
        t = time.time()
        train(sys.argv[2], 0, 300)
        print(sys.argv[2], "seconds per 1000 steps:", round((time.time() - t) / 0.3, 2))
    elif sys.argv[1] == "eval":
        r = json.load(open(sys.argv[2]))
        r.update(evaluate(torch.load(sys.argv[2].replace(".json", ".pt"), weights_only=True), r["method"]))
        json.dump(r, open(sys.argv[2], "w"))
        print(r["method"], r["seed"], r["settings"])
    else:
        method, seed, steps, out = sys.argv[1], int(sys.argv[2]), int(sys.argv[3]), sys.argv[4]
        t = time.time()
        ps = train(method, seed, steps)
        secs = time.time() - t
        torch.save(ps, out.replace(".json", ".pt"))
        r = {"method": method, "seed": seed, "steps": steps, "train_seconds": secs, **evaluate(ps, method)}
        json.dump(r, open(out, "w"))
        print(method, seed, round(secs), "s", {k: (r[k]["before"][0], r[k]["before"][10], r[k]["after"][0],
                                                   r[k]["after"][10]) for k in ("paper", "tuned")}, flush=True)
