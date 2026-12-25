"""Phase 10 tests (research/rsi_phase10_plan.md section 8.1). Run before any test-world output.
Usage: RSI_OUT=<p4 dir> .venv/bin/python test_p10.py   -> results/rsi/p10/tests.txt
"""
import json
import math

import torch

import p6_cross as C
import p6_refs as RF
import p6_tasks as W
import p7_model as Q7
import p8b_eval as E
import p8b_tasks as V
import p10_geom as G
import p10_worlds as WS

L = []


def check(name, ok, info=""):
    L.append(f"{'PASS' if ok else 'FAIL'}  {name}  {info}")
    print(L[-1], flush=True)
    return ok


def t1_patched_equal():
    ok = True
    for kind in ("quad", "bump", "abs", "sine-two", "relu"):
        W.CROSS_TAG = "p10-scratch"
        a = W.cross_streams(kind, 20)
        with WS.setting():
            b = W.cross_streams(kind, 20)
        ok &= all(torch.equal(a[k], b[k]) for k in a if torch.is_tensor(a[k]))
        a = V.cross_streams_var(kind, 20, tag="p10-scratch")
        with WS.setting():
            b = V.cross_streams_var(kind, 20, tag="p10-scratch")
        ok &= all(torch.equal(a[k], b[k]) for k in a if torch.is_tensor(a[k]))
    W.CROSS_TAG = "cross"
    check("1 patched generators reproduce the original fixed and variable streams exactly", ok)


def t2_bridge():
    """Section X (p9x_cross) GP results on cross-rep10 reproduced exactly from the same computation."""
    worst = 0.0
    for s in (0, 1, 2):
        st = torch.load(f"../../results/rsi/p9/cross/test_{s}.pt", weights_only=False)
        best = json.load(open(f"../../results/rsi/p9/cross/tune_{s}.json"))["best"]
        sd, _ = G.weights(s)
        m = Q7.build(f"p7-Q7-{s}").eval()
        m.load_state_dict(sd)
        e0 = m.log_eps.exp().item()
        W.CROSS_TAG = "cross-rep10"
        for cls in W.HELD:
            full = W.cross_streams(cls, 300)
            outs = {g: [] for g in ("Q7", "AGOP", "oracle")}
            for i in range(0, 300, C.CH):
                t = {k: (v[i:i + C.CH] if torch.is_tensor(v) else v) for k, v in full.items()}
                Macc = G.net_macc(m, t, 1.0)
                Mg = {"Q7": Macc, "AGOP": G.B1(t["xp"], t["yp_same"]), "oracle": t["U"] @ t["U"].mT}
                for geo in outs:
                    Mm = Mg[geo] / Mg[geo].flatten(1).norm(dim=1).clamp(min=1e-12)[:, None, None] * Macc.flatten(1).norm(dim=1)[:, None, None]
                    Q = G.Qeps(Mm, e0 * best[f"GP/{geo}"])
                    Gm = Q @ Q
                    Gm = Gm / torch.linalg.eigvalsh(Gm)[:, -1].clamp(min=1e-12)[:, None, None]
                    outs[geo].append(RF.probe_err(t["xn"], t["yn"], t["xq"], t["yq"], Gm))
            for geo in outs:
                worst = max(worst, (torch.cat(outs[geo]) - st[f"x:{cls}/GP/{geo}"]).abs().max().item())
    W.CROSS_TAG = "cross"
    check("2 bridge: section X GP x {Q7, AGOP, oracle} reproduced on cross-rep10 (all seeds, classes)", worst == 0.0, f"max |diff| {worst:.2e}")


def t3_transplant():
    ok, okb = True, True
    for s in (0, 1, 2):
        tr, ini = G.weights(s)
        a = G.transplant(tr, ini, 1, 1, 1)
        b = G.transplant(tr, ini, 0, 0, 0)
        ok &= all(torch.equal(a[k], tr[k]) for k in tr) and all(torch.equal(b[k], ini[k]) for k in ini)
        okb &= all(torch.equal(tr[k], ini[k]) for k in tr if k.startswith("bb."))
        c = G.transplant(tr, ini, 1, 0, 1)
        ok &= c["q_net.2.weight"].abs().sum().item() == 0 and torch.equal(c["log_eps"], tr["log_eps"])
        d = G.transplant(tr, ini, 1, 1, 0)
        ok &= abs(d["log_eps"].item() - 2.0) < 1e-6
    check("3a transplant corners: (T,T,T) = trained, (I,I,I) = init; knock-outs edit only their own parameters", ok)
    check("3b the frozen backbone is identical in trained and initial weights", okb)


def t4_knockout_effect():
    W.CROSS_TAG = "p10-scratch"
    t = W.cross_streams("quad", 20)
    V_ = G.net_variants(0, ["A1", "A3a", "A4a", "A7", "A2", "A6"])
    M = {}
    for nm, (sd, re) in V_.items():
        m = Q7.build("p7-Q7-0").eval()
        m.load_state_dict(sd)
        M[nm] = G.net_macc(m, t, 1.0, reset_every=re)
    W.CROSS_TAG = "cross"
    diff = {nm: (M[nm] - M["A1"]).abs().max().item() for nm in M if nm != "A1"}
    check("4 every intervention changes the written geometry (scratch data)", all(v > 1e-6 for v in diff.values()), str({k: f"{v:.3f}" for k, v in diff.items()}))


def t5_b3_reduces_to_b2():
    W.CROSS_TAG = "p10-scratch"
    t = W.cross_streams("bump", 20)
    W.CROSS_TAG = "cross"
    a = G.B3(t["xp"], t["yp_same"], 1e9, 1.0)
    b = G.B2(t["xp"], t["yp_same"], True)
    check("5 B3 with Q frozen at I (eps_h -> inf) equals B2 'ev'", torch.allclose(a, b, atol=1e-5), f"max |diff| {(a - b).abs().max():.2e}")


def all_seeds():
    """Every generator seed used by Phase 10 and by every earlier evaluation tag."""
    used = {}
    early = ["cross", "cross-rep7", "cross-rep7b", "cross-rep8", "cross-rep9", "cross-rep10"]
    for tg in early:
        for k in tuple(W.HELD) + tuple(W.TRAIN):
            used.setdefault(W.seed6(tg, k, "None"), []).append(("early", tg, k))
    for tg in ("var9", "var10", "var11", "var-dev"):
        for k in tuple(W.HELD) + tuple(W.TRAIN):
            used.setdefault(W.seed6(tg, k, "None"), []).append(("early", tg, k))
    sets = ["dev", "test", "var", "trainworld"] + [f"gen:{lev}" for lev in WS.AXES]
    for sn in sets:
        tag, var, use, classes, kw, r = WS.world_set(sn)
        for k in classes:
            for j in range(10):
                used.setdefault(WS.seed10(f"{tag}/s{j}", k, str(r)), []).append(("p10", sn, k, j))
    return used


def t6_schedules_and_independence():
    used = all_seeds()
    coll = {s: v for s, v in used.items() if len(v) > 1 and any(x[0] == "p10" for x in v)}
    ok_range = all(3_000_000_000 <= sd < 4_000_000_000 for sd, v in used.items() if v[0][0] == "p10")
    check("6a0 Phase 10 seeds lie in [3e9, 4e9), disjoint from seed6 and training seeds", ok_range)
    check("6a no generator-seed collision between any Phase 10 schedule and any other Phase 10 or earlier stream set", not coll,
          f"{len(coll)} collisions: {list(coll.values())[:4]}")
    tag, var, use, classes, kw, r = WS.world_set("test")
    ok = True
    for k in classes:
        s = WS.streams(k, 300, tag)
        seqs = {tuple(x[0] for x in pre) for pre in s["prefix"]}
        ok &= len(seqs) >= 8
    check("6b the 10 schedules of each test class differ (>= 8 distinct kind sequences of 10)", ok)


def t7_new_classes_and_axes():
    ok = True
    info = []
    with WS.setting():
        for k in WS.NEW:
            W.CROSS_TAG = "p10-scratch"
            s = W.cross_streams(k, 60)
            m2 = s["yt"].square().mean().item()
            ok &= bool(torch.isfinite(s["yt"]).all()) and 2.5 < m2 < 5.5
            info.append(f"{k} E[y^2]={m2:.2f}")
    for lev, (kw, r, cls) in WS.AXES.items():
        with WS.setting(**kw):
            W.CROSS_TAG = "p10-scratch"
            s = W.cross_streams(cls[0], 20, r=r)
            ok &= bool(torch.isfinite(s["yp_same"]).all()) and bool(torch.isfinite(s["yt"]).all())
            if "pmax" in kw:
                ok &= s["xp"].shape[1] == kw["pmax"]
            if "short" in kw:
                ok &= s["xp"].shape[2] == kw["short"]
            if r is not None:
                ok &= bool((s["r"] == r).all())
    W.CROSS_TAG = "cross"
    ok &= W.PMAX == 48 and W.RMAX == 2 and abs(W.NOISE - 0.1) < 1e-12 and WS.UNITS[0] == 3 and W.draw_family is WS.ORIG["draw_family"]
    try:
        WS.draw_family10("relu-tanh", 2, torch.Generator())
        conf = False
    except AssertionError:
        conf = True
    check("7 new classes finite and scaled (E[y^2] ~ 4); every axis level generates valid streams; settings restored; confirmation kinds refused",
          ok and conf, "; ".join(info))


if __name__ == "__main__":
    torch.set_num_threads(1)
    for f in (t1_patched_equal, t3_transplant, t4_knockout_effect, t5_b3_reduces_to_b2, t6_schedules_and_independence, t7_new_classes_and_axes, t2_bridge):
        f()
    import os
    os.makedirs(G.R10, exist_ok=True)
    open(f"{G.R10}/tests.txt", "w").write("\n".join(L) + "\n")
