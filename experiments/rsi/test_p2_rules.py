"""The decision rules must give the right label to learners whose behaviour is fixed by hand."""
import os

import torch

import p2_eval as E
import p2_rules as Q
import p2_tasks as P

N = 1500


def kalman(Pm, t, w):
    """Errors after 0..6 examples for a learner that predicts with prior N(0, Pm)."""
    n, m, V, out = len(w), torch.zeros(len(w), 4, dtype=torch.double), Pm.double(), []
    for k in range(7):
        out.append((m - w).square().sum(1) / 4)
        if k < 6:
            x, y = t["xn"][:, k].double(), t["yn"][:, k].double()
            Vx = (V @ x[..., None])[..., 0]
            s = (x * Vx).sum(1) + 0.01
            m = m + Vx * ((y - (x * m).sum(1)) / s)[:, None]
            V = V - Vx[..., None] * Vx[:, None] / s[:, None, None]
    return torch.stack(out, 1).float()


def blend(a, w_hist):
    """Prior that puts weight a on the directions seen so far (from the true tasks) and 1 - a on 'anything'."""
    n = w_hist.shape[1]
    S = (w_hist.mT @ w_hist) / max(n, 1)
    S = 4 * S / S.diagonal(dim1=1, dim2=2).sum(1).clamp(min=1e-6)[:, None, None]
    return a * S + (1 - a) * torch.eye(4)


WEIGHT = {"good": lambda n: n / (n + 1.5), "sticky": lambda n: 0.999 if n else 0.0, "ignorer": lambda n: 0.0,
          "stopper": lambda n: {0: 0, 1: 0.3}.get(n, 0.45)}


def learner(name):
    f, out = WEIGHT[name], {"within": {}, "linked": {}, "switch": {}}
    cap = lambda n: min(n, 2) if name == "stopper" else n
    for k in P.TRAIN_KINDS + P.HELD_OUT:
        t = P.test_within(k, N)
        e = torch.stack([kalman(blend(f(n), t["w_hist"][:, :cap(n)]), t, t["w_new"]) for n in E.WITHIN_N], 1)
        out["within"][k] = {"tri": E.tri(e)}
    for o in Q.OLD:
        for k in P.HELD_OUT:
            t = P.test_switch(o, k, N)
            for mode in ("announced", "unannounced"):
                keep = name == "sticky"  # every other learner goes back to 'anything' at a switch
                e = torch.stack([kalman(blend(f(n) if keep else 0.0, t["w_hist"][:, :n]), t, t["w_new"]) for n in E.SWITCH_N], 1)
                out["switch"][f"{o}/{k}/{mode}"] = {"tri": E.tri(e)}
    return out


L = {k: learner(k) for k in WEIGHT}


def test_transfer_labels():
    v = lambda a: Q.transfer([L[a]] * 3, [L["good"]] * 3)
    assert v("good")["verdict"] == "solved"
    assert v("ignorer")["verdict"] == "avoided by ignoring experience"
    s = v("sticky")
    assert s["verdict"] == "remains" and len(s["harm_in"]) >= 2


def test_recovery_labels():
    g, s = [L["good"]] * 3, [L["sticky"]] * 3
    assert Q.recovery(s, g, s, g)["verdict"] == "persists"
    assert Q.recovery(g, g, s, g)["verdict"] == "fixed by training"


def test_saturation_labels():
    """The reference here is the 'good' learner itself, so the labels do not depend on the sampler."""
    for kind in ("plane", "two-lines"):
        e = L["good"]["within"][kind]["tri"]
        full = e[:, :, 1:2].expand(-1, -1, 7)
        ref = {"tests": {f"within:{kind}": {"points": E.WITHIN_N, "ceiling": full, "train": full}}}
        assert Q.ideal_late(ref, f"within:{kind}", "ceiling")[0] > 0.05
        v = lambda a: Q.saturation([L[a]] * 3, ref, "within", kind)["verdict"]
        assert v("good") == "keeps improving" and v("stopper") == "saturates too early" and v("ignorer") == "saturates too early"
        flat = full.clone()
        flat[:, 1:] = flat[:, :1]
        none = {"tests": {f"within:{kind}": {"points": E.WITHIN_N, "ceiling": flat, "train": flat}}}
        assert Q.saturation([L["good"]] * 3, none, "within", kind)["verdict"] == "insufficient information"
        part = {"tests": {f"within:{kind}": {"points": E.WITHIN_N, "ceiling": full, "train": flat}}}
        assert Q.saturation([L["ignorer"]] * 3, part, "within", kind)["verdict"] == "not covered by training"


def test_interval_covers_the_truth():
    g, hit = torch.Generator().manual_seed(0), 0
    for i in range(60):
        a = torch.randn(400, 2, generator=g) * 0.5 + torch.tensor([1.0, 0.8])
        _, lo, hi = Q.boot(lambda m: 1 - m[1] / m[0], a, seed=i)
        hit += lo < 0.2 < hi
    assert hit >= 51


def test_a_network_that_cannot_learn_one_task_gets_no_verdict():
    poor = {g: {k: {"tri": torch.ones_like(v["tri"])} for k, v in d.items()} for g, d in L["good"].items()}
    g, kind = [L["good"]] * 3, "plane"
    full = L["good"]["within"][kind]["tri"][:, :, 1:2].expand(-1, -1, 7)
    ref = {"tests": {f"within:{kind}": {"points": E.WITHIN_N, "ceiling": full, "train": full}}}
    one_bad = [L["good"], L["good"], poor]
    for runs in ([poor] * 3, one_bad):
        assert Q.transfer(runs, g)["verdict"] == Q.NO_VERDICT
        assert Q.saturation(runs, ref, "within", kind)["verdict"] == Q.NO_VERDICT
        assert Q.recovery(runs, g, g, g)["verdict"] == Q.NO_VERDICT
