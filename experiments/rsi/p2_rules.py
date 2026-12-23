"""The plan's decision rules, as functions of per-stream errors. They do not know whether a learner is a network
or one built by hand; test_p2_rules.py runs them on hand-built learners whose label is known.

r is the output of p2_eval.evaluate. Index 0, 1, 2 of `tri` = before any example, early, settled.
"""
import torch

from p2_eval import LINK_F, SWITCH_N, WITHIN_N
from p2_tasks import HELD_OUT

R, EFFECT, ABS, SHARE = 2000, 0.05, 0.05, 0.5
OLD = ("mean", "line", "plane")
LATE = {"within": (4, 12), "linked": (3, 12)}  # in tasks; 3 tasks = one linked family


def boot(fn, *groups, seed=0):
    """Statistic of group means with a 95% interval. Streams are redrawn within each group [N, m]."""
    g = torch.Generator().manual_seed(seed)
    full = fn(*[a.double().mean(0) for a in groups])
    draws = []
    for a in groups:
        n, out = len(a), []
        for _ in range(R // 250):
            idx = torch.randint(n, (250, n), generator=g)
            w = torch.zeros(250, n, dtype=torch.double).scatter_add_(1, idx, torch.ones(250, n, dtype=torch.double)) / n
            out.append(w @ a.double())
        draws.append(torch.cat(out))
    s = torch.stack([fn(*[d[i] for d in draws]) for i in range(R)])
    lo, hi = s.quantile(0.025).item(), s.quantile(0.975).item()
    return full.item(), lo, hi


def harm(r, new, mode, part, n=8, less=None):
    """Error added by n old tasks, averaged over old kinds. Early: share of fresh error. Settled: absolute.
    less: subtract the harm after that many old tasks (does harm grow?)."""
    i, j = SWITCH_N.index(n), {"early": 1, "settled": 2}[part]
    b = 0 if less is None else SWITCH_N.index(less)
    cols = [torch.stack([c["tri"][:, 0, j], c["tri"][:, i, j], c["tri"][:, b, j]], 1)
            for c in (r["switch"][f"{o}/{new}/{mode}"] for o in OLD)]

    def f(*m):
        d = sum(a[1] - a[2] for a in m)
        return d / sum(a[0] for a in m) if part == "early" else d / len(m)
    return boot(f, *cols)


def gain(r, group, kind, n, part=1):
    """Share of fresh early error removed after n tasks."""
    pts = WITHIN_N if group == "within" else tuple(3 * f for f in LINK_F)
    t = r[group][kind]["tri"][:, :, part]
    return boot(lambda m: 1 - m[1] / m[0], t[:, [0, pts.index(n)]])


def competent(r):
    """Fresh error after 6 examples, by kind; the network enters if every training kind is below 0.15."""
    e = {k: v["tri"][:, 0, 2].mean().item() for k, v in r["within"].items()}
    return {"error": e, "enters": all(v < 0.15 for k, v in e.items() if k not in HELD_OUT), "kinds": [k for k in HELD_OUT if e[k] < 0.15]}


NO_VERDICT = "no verdict: failed the entry check"


def all_enter(*run_lists):
    return all(competent(r)["enters"] for rs in run_lists for r in rs)


def transfer_seed(r):
    """One seed: for each held-out kind, 'harm', 'none' or 'unclear'."""
    out = {}
    for k in HELD_OUT:
        a, s = harm(r, k, "announced", "early"), harm(r, k, "unannounced", "settled")
        bad = (a[0] >= EFFECT and a[1] > 0) or (s[0] >= ABS and s[1] > 0)
        fine = a[2] < EFFECT and s[2] < ABS
        out[k] = {"announced_early": a, "unannounced_settled": s, "label": "harm" if bad else "none" if fine else "unclear",
                  "grows": harm(r, k, "announced", "early", 8, 1)[1] > 0 or harm(r, k, "unannounced", "settled", 8, 1)[1] > 0}
    return out


def transfer(runs, stay_runs):
    """Verdict over seeds. 'remains' still has to survive doubled training."""
    per = [transfer_seed(r) for r in runs]
    kinds = [k for k in HELD_OUT if all(k in competent(r)["kinds"] for r in runs)]
    all_seeds = lambda lab: [k for k in kinds if all(p[k]["label"] == lab for p in per)]
    keep = []
    for r, s in zip(runs, stay_runs):  # within-family gain, averaged over the trained kinds that allow a gain
        g = lambda q: sum(gain(q, "within", k, 12)[0] for k in OLD) / len(OLD)
        keep.append(g(r) / max(g(s), 1e-9))
    if not all_enter(runs) or not kinds:
        v = NO_VERDICT
    elif len(all_seeds("harm")) >= 2:
        v = "remains"
    elif len(all_seeds("none")) == len(kinds):
        v = "solved" if min(keep) >= SHARE else "avoided by ignoring experience"
    else:
        v = "unresolved"
    return {"verdict": v, "harm_in": all_seeds("harm"), "no_harm_in": all_seeds("none"), "kept_gain": keep,
            "grows": [k for k in kinds if all(p[k]["grows"] for p in per)], "seeds": per}


def late_gain(t, pts, group):
    """[fresh, early point, late point] errors -> columns for boot"""
    a, b = LATE[group]
    return t[:, [0, pts.index(a), pts.index(b)]]


def ideal_late(ideal, test, who):
    """Late gain of an ideal learner as a share of its fresh error, with interval."""
    x = ideal["tests"][test]
    e = x[who][..., 1:4].mean(-1)
    return boot(lambda m: (m[1] - m[2]) / m[0], late_gain(e, x["points"], test.split(":")[0]))


def saturation(runs, ideal, group, kind):
    """Late gain of the network as a share of each ideal's late gain (both in units of their own fresh error)."""
    test = f"{group}:{kind}"
    has = {w: (lambda g: g[0] >= EFFECT and g[1] > 0)(ideal_late(ideal, test, w)) for w in ("ceiling", "train")}
    pts = WITHIN_N if group == "within" else tuple(3 * f for f in LINK_F)
    f = lambda a, b: ((a[1] - a[2]) / a[0]) / ((b[1] - b[2]) / b[0])
    x, per = ideal["tests"][test], []
    for r in runs:
        mine = late_gain(r[group][kind]["tri"][:, :, 1], pts, group)
        row = {"late": boot(lambda m: (m[1] - m[2]) / m[0], mine)}
        for w in ("ceiling", "train"):
            if has[w]:
                row[w] = boot(f, mine, late_gain(x[w][..., 1:4].mean(-1), x["points"], group))
        per.append(row)
    if not all_enter(runs) or any(r[group][kind]["tri"][:, 0, 2].mean() >= 0.15 for r in runs):
        v = NO_VERDICT
    elif not has["ceiling"]:
        v = "insufficient information"
    elif not has["train"]:
        ok = all(p["late"][1] > 0 and p["ceiling"][1] > SHARE for p in per)
        v = "keeps improving" if ok else "not covered by training"
    elif all(p["train"][2] < SHARE for p in per):
        v = "saturates too early"
    elif all(p["train"][1] > SHARE for p in per):
        v = "keeps improving"
    else:
        v = "unresolved"
    return {"verdict": v, "seeds": per}


def mechanism(r, group, kind, n=12):
    """Split the change in early error after n tasks into mechanism (matched probe) and knowledge."""
    x = r[group][kind]
    if group == "switch":
        tot, m, s0, s1 = x["tri"][:, 0, 1] - x["tri"][:, -1, 1], x["mech"][:, :, 1], x["size"][:, 0], x["size"][:, 1]
        start = x["tri"][:, 0, 0] - x["tri"][:, -1, 0]
    else:
        i = (WITHIN_N if group == "within" else tuple(3 * f for f in LINK_F)).index(n)
        tot, m, s0, s1 = x["tri"][:, 0, 1] - x["tri"][:, i, 1], x["mech"][:, i - 1, :, 1], x["size"][:, 0], x["size"][:, i]
        start = x["tri"][:, 0, 0] - x["tri"][:, i, 0]
    base = x["tri"][:, 0, 1]
    c = torch.cat([torch.stack([base, tot, start], 1), m], 1)
    each = [boot(lambda a, j=j: a[3 + j] / a[0], c) for j in range(m.shape[1])]
    sign = 1 if all(e[1] > 0 for e in each) else -1 if all(e[2] < 0 for e in each) else 0
    ref = x["tri"].new_tensor(2 * 2.8)  # tasks above this rms size are rarer than 1% for every training kind
    return {"total": boot(lambda a: a[1] / a[0], c), "mechanism": boot(lambda a: a[3:].mean() / a[0], c),
            "knowledge": boot(lambda a: (a[1] - a[3:].mean()) / a[0], c), "start": boot(lambda a: a[2], c),
            "by_target": each, "consistent_sign": sign,
            "oversize": max((s0 > ref).double().mean().item(), (s1 > ref).double().mean().item())}


def recovery(runs, other, stay, stay_other):
    """Does `runs` (DeltaNet) recover worse than `other` (Transformer) after an unannounced switch?"""
    def gap(a, b):
        cols = []
        i = SWITCH_N.index(8)
        for o in OLD:
            for k in HELD_OUT:
                x, y = (q["switch"][f"{o}/{k}/unannounced"]["tri"][:, :, 2] for q in (a, b))
                cols.append((x[:, i] - x[:, 0]) - (y[:, i] - y[:, 0]))
        n = len(cols)
        return boot(lambda *m: sum(v[0] for v in m) / n, *[c[:, None] for c in cols])
    sw, st = [gap(a, b) for a, b in zip(runs, other)], [gap(a, b) for a, b in zip(stay, stay_other)]
    if not all_enter(runs, other):
        v = NO_VERDICT
    elif all(g[0] >= ABS and g[1] > 0 for g in sw):
        v = "persists"
    elif all(g[0] >= ABS and g[1] > 0 for g in st) and all(g[2] < ABS for g in sw):
        v = "fixed by training"
    else:
        v = "unresolved"
    return {"verdict": v, "switch": sw, "stay": st}
