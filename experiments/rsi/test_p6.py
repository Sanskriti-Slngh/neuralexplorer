"""Phase 6 validity tests (run before any Phase 6 training). Usage: .venv/bin/python test_p6.py [MODEL_WEIGHTS] -> results/rsi/p6/tests.txt

 1 independence   training-world seeds (p2_train: (seed+1)*1,000,003 + step*7919 + 500,000,000), validation (66,000,001) and
                  evaluation seeds (seed6: 2,000,000-2,089,999) are disjoint ranges; evaluation subspaces overlap training subspaces
                  only at chance (mean tr(P_e P_t) = r_e r_t / D), and none coincides with a training subspace.
 2 unseen         training streams call only the training classes (instrumented); held-out classes are disjoint from the training
                  classes, from every class trained in Phases 1-5 and from the untouched final kinds.
 3 pairing        cross streams are deterministic; target tasks and probe depend only on the target's world; the two prefixes share
                  inputs, families, weights and noise (y_diff recomputed in U2 matches); p6_cross passes the same target and probe
                  tensors to the learner in every condition (recorded).
 4 subspace       every class's values are unchanged when x moves orthogonally to U; and change when x moves inside U.
 5 scale          E[y^2] = 4 +- 10% for every class and r.
 6 references     agop with nothing seen = fresh exactly; oracle beats fresh at n = 10 on every class; capture(U) of the oracle metric = 1.
 7 capture        adapter capture = 1 for dW with rows in U, ~ r / D for random dW.
 8 flush          (needs MODEL_WEIGHTS) flushing the pending end-of-task write leaves every later prediction unchanged
                  (fsame48 == same48 exactly), so interventions are compared with an equivalent state.
"""
import os
import sys

import torch

import p4_tasks as T
import p6_cross as C
import p6_refs as R
import p6_tasks as W
from p2_tasks import D

OUT = os.path.normpath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "../../results/rsi/p6"))
L = []


def check(name, ok, detail=""):
    L.append(f"{'PASS' if ok else 'FAIL'}  {name}  {detail}")
    print(L[-1], flush=True)
    return ok


def t_independence():
    train_lo = min((s + 1) * 1_000_003 + 0 * 7919 + 500_000_000 for s in range(3))
    ev = [W.seed6("cross", k, "None") for k in W.HELD]
    check("1a seed ranges disjoint", train_lo > 2_090_000 and all(2_000_000 <= e < 2_090_000 for e in ev) and not (2_000_000 <= 66_000_001 < 2_090_000),
          f"training >= {train_lo}, evaluation {sorted(ev)}, validation 66000001")
    g = torch.Generator().manual_seed((0 + 1) * 1_000_003 + 17 * 7919 + 500_000_000)
    Ut, rt = W.draw_world(2000, g)
    Pt = W.proj(Ut)
    ov, mind = [], []
    for k in W.HELD:
        s = W.cross_streams(k, 300)
        Pe = W.proj(s["U"])
        tr = torch.einsum("aij,bji->ab", Pe, Pt)                        # [300, 2000]
        exp_ = s["r"][:, None].float() * rt[None].float() / D
        ov.append((tr - exp_).mean().item())
        d = torch.cdist(Pe.flatten(1), Pt.flatten(1))
        mind.append(d.min().item())
    check("1b evaluation subspaces overlap training ones only at chance", max(abs(v) for v in ov) < 0.02, f"mean excess overlap per class {[round(v, 4) for v in ov]}")
    check("1c no evaluation subspace equals a training subspace", min(mind) > 1e-3, f"min |P_e - P_t| {min(mind):.4f}")


def t_unseen():
    W.CALLS.clear()
    g = torch.Generator().manual_seed(1)
    for _ in range(20):
        W.batch_world(12, g, 480)
    called = set(W.CALLS)
    check("2a training streams use only training classes", called == set(W.TRAIN), f"called {sorted(called)}")
    phases = set(T.TRAIN) | {"mean", "line", "plane", "none", "subspace", "sine"}  # every class trained in Phases 1-5
    check("2b held-out disjoint from all trained classes", not (set(W.HELD) & phases), f"held {W.HELD}")
    check("2c held-out disjoint from the untouched final kinds", not (set(W.HELD) & set(T.FINAL)), f"final {T.FINAL}")


def t_pairing():
    a, b = W.cross_streams("bump", 40), W.cross_streams("bump", 40)
    same = all(torch.equal(a[k], b[k]) for k in a if torch.is_tensor(a[k]))
    check("3a cross streams deterministic", same)
    # both prefixes recomputed from the same inputs, families, weights and noise, differing only in the world
    from p2_tasks import NOISE
    ys, yd = [], []
    for f, (k, Sf, aa, w, eps) in enumerate(a["prefix"]):
        x = a["xp"][:, f * W.RUN:(f + 1) * W.RUN]
        ys.append(W.values(k, Sf, aa, w, x, a["U"], a["r"]) + NOISE * eps)
        yd.append(W.values(k, Sf, aa, w, x, a["U2"], a["r"]) + NOISE * eps)
    ok = torch.allclose(torch.cat(ys, 1), a["yp_same"], atol=1e-5) and torch.allclose(torch.cat(yd, 1), a["yp_diff"], atol=1e-5)
    check("3b the two prefixes differ only in the world (recomputed)", ok and not torch.allclose(a["yp_same"], a["yp_diff"]))
    yq = W.values("bump", a["S"], a["a1"], a["w1"], a["xq"][:, None], a["U"], a["r"])[:, 0]
    check("3c probe targets come from the target's world", torch.allclose(yq, a["yq"], atol=1e-5))
    rec = []

    class Stub:
        mode = "bankfix"
        A0 = torch.zeros(1, 1, 1, 1)
        B0 = torch.zeros(1, 1, 1, 1)

        def init_state(self, n):
            return {"A": torch.zeros(n, 1, 1, 1), "B": torch.zeros(n, 1, 1, 1), "mu": torch.zeros(n), "Sig": torch.zeros(n),
                    "n": torch.zeros(n), "age": torch.zeros(n), "logpi": torch.zeros(n), "on": torch.zeros(n)}

        def close(self, st):
            return {}

    def fake_read(m, st, x, y, ids, mark, use):
        return Stub().init_state(len(x)) if st is None else st

    def fake_learn(m, st, xn, yn, xq, yq, ids, mark, use):
        rec.append((xn, yn, xq, yq))
        return torch.zeros(len(xn), 11)

    r0, l0 = C.read, C.learn
    C.read, C.learn = fake_read, fake_learn
    try:
        W_ = W.cross_streams("quad", 20)
        t = dict(W_)
        out = {}
        C.targets(Stub(), None, t, 1.0, out, "a")
        C.targets(Stub(), C.prefix(Stub(), t, 48, "yp_same", 1.0), t, 1.0, out, "b")
        C.targets(Stub(), C.prefix(Stub(), t, 48, "yp_diff", 1.0), t, 1.0, out, "c")
    finally:
        C.read, C.learn = r0, l0
    ok = all(all(torch.equal(u, v) for u, v in zip(rec[0], r)) for r in rec)
    check("3d identical probe tensors in every condition", ok and len(rec) == 9, f"{len(rec)} probes recorded")


def t_subspace():
    g = torch.Generator().manual_seed(3)
    ok, det = True, []
    for k in W.TRAIN + W.HELD:
        U, r = W.draw_world(50, g)
        S = W.draw_family(k, 50, g)
        a, w = W.draw_tasks(k, S, 50, 1, g)
        x = torch.randn(50, 1, 20, D, generator=g)
        Pm = W.proj(U)
        v = torch.randn(50, 1, 20, D, generator=g)
        vo = v - W.project(v, Pm)                                           # orthogonal to U
        y0, y1 = W.values(k, S, a, w, x, U, r), W.values(k, S, a, w, x + vo, U, r)
        y2 = W.values(k, S, a, w, x + W.project(v, Pm), U, r)
        inv = (y0 - y1).abs().max().item()
        sens = (y0 - y2).abs().mean().item()
        ok &= inv < 1e-4 and sens > 0.05
        det.append(f"{k} {inv:.1e}/{sens:.2f}")
    check("4 values depend on x only through U (orthogonal change / inside change)", ok, " ".join(det))


def t_scale():
    # heavy-tailed classes (quad): one 50k-value estimate varies by about +-0.1, so average 4 independent 160k-value estimates
    g = torch.Generator().manual_seed(4)
    ok, det = True, []
    for k in W.TRAIN + W.HELD:
        for r in (1, 2):
            ms = []
            for _ in range(4):
                U, rr = W.draw_world(5000, g, r)
                S = W.draw_family(k, 5000, g)
                a, w = W.draw_tasks(k, S, 5000, 1, g)
                x = torch.randn(5000, 1, 32, D, generator=g)
                ms.append(W.values(k, S, a, w, x, U, rr).square().mean().item())
            m = sum(ms) / len(ms)
            ok &= abs(m - 4) < 0.4
            det.append(f"{k}/{r} {m:.2f}")
    check("5 E[y^2] = 4 +- 10%", ok, " ".join(det))


def t_refs():
    s = W.cross_streams("sine-two", 40)
    I = torch.eye(D).expand(40, D, D)
    fresh = R.probe_err(s["xn"], s["yn"], s["xq"], s["yq"], I)
    G0 = R.metric(torch.zeros(40, D, D))
    a0 = R.probe_err(s["xn"], s["yn"], s["xq"], s["yq"], G0)
    check("6a agop with nothing seen equals fresh", torch.equal(fresh, a0))
    det, ok = [], True
    for k in W.HELD:
        s = W.cross_streams(k, 60)
        I = torch.eye(D).expand(60, D, D)
        f = R.probe_err(s["xn"], s["yn"], s["xq"], s["yq"], I)[:, 10].mean().item()
        o = R.probe_err(s["xn"], s["yn"], s["xq"], s["yq"], W.proj(s["U"]) + 1e-4 * torch.eye(D))[:, 10].mean().item()
        ok &= o < f
        det.append(f"{k} {f:.3f}->{o:.3f}")
    check("6b oracle beats fresh at n = 10", ok, " ".join(det))
    c = R.capture(W.proj(s["U"]) + R.EPS * torch.eye(D), s["U"])
    check("6c capture of the oracle metric = 1", (c - 1).abs().max().item() < 1e-5)


def t_capture():
    class M:
        A0 = torch.zeros(4, 28, 2)
        B0 = torch.zeros(4, D, 2)
    g = torch.Generator().manual_seed(5)
    U, r = W.draw_world(500, g)
    A = torch.randn(500, 4, 28, 2, generator=g)
    Bin = U[:, None] @ torch.randn(500, 4, 2, 2, generator=g)              # columns of B inside U
    c_in, _ = C.capture(M(), {"A": A, "B": Bin}, U)
    c_rand, _ = C.capture(M(), {"A": A, "B": torch.randn(500, 4, D, 2, generator=g)}, U)
    exp_ = (r.float() / D).mean().item()
    check("7 adapter capture: 1 inside U, r/D at random", (c_in - 1).abs().max().item() < 1e-5 and abs(c_rand.mean().item() - exp_) < 0.03,
          f"inside {c_in.mean():.4f}, random {c_rand.mean():.3f} (expected {exp_:.3f})")


def t_flush(weights):
    from p4_train import build
    m = build("p4-bankAI-0").eval()
    m.load_state_dict(torch.load(weights, weights_only=True))
    with torch.no_grad():
        t = W.cross_streams("bump", 24)
        for use in (1.0, 0.0):
            out = {}
            s48 = C.prefix(m, t, 48, "yp_same", use)
            C.targets(m, s48, t, use, out, "u")
            C.targets(m, C.flush(m, s48), t, use, out, "f")
            d = max((out[f"u/n{n}"][0] - out[f"f/n{n}"][0]).abs().max().item() for n in C.NTS)
            check(f"8 flush leaves predictions unchanged (use={use})", d < 1e-5, f"max |diff| {d:.2e}")


if __name__ == "__main__":
    torch.set_num_threads(1)
    t_independence(), t_unseen(), t_pairing(), t_subspace(), t_scale(), t_refs(), t_capture()
    if len(sys.argv) > 1:
        t_flush(sys.argv[1])
    os.makedirs(OUT, exist_ok=True)
    open(f"{OUT}/tests.txt", "w").write("\n".join(L) + "\n")
    print("ALL PASS" if all(l.startswith("PASS") for l in L) else "SOME FAILED")
