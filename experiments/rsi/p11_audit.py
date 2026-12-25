"""Phase 11 preparation: independent reproduction of the audit findings on Phase 10 (evaluation only; existing checkpoints; Phase 10
test worlds p10-test and development worlds p10-dev). Enters no Phase 10 verdict; every contrast here is exploratory.
  A. readouts with the same downstream GP: native (each model's own Q = Q_eps(Macc) at its own history eps), shared square-root
     (s = 1/2) and shared linear (s = 1) at the shared eps = 1/64;
  B. A1 versus A5:IIT (trained network vs. the strong trained eps placed in an otherwise untrained network) per seed;
  C. the random-backbone control corrected: Phase 10's A6 replaced bb.*, L0 and log_lam but kept the slot prior factors Lj, which
     the pretrained file initialises (p4_model: Lj = L0 copies). A6full also replaces Lj; dev-tuned like every Phase 10 arm.
Usage: RSI_OUT=<p4 dir> .venv/bin/python p11_audit.py -> results/rsi/p11/audit.txt
"""
import json
import math
import os

import torch

import p6_refs as RF
import p6_tasks as W
import p7_model as Q7
import p10_down as DN
import p10_geom as G
import p10_report as RP
import p10_worlds as WS

R10, R11 = G.R10, os.path.normpath(os.path.join(G.R10, "../p11"))
L = []
say = lambda *a: (L.append(" ".join(str(x) for x in a)), print(L[-1], flush=True))


def random_backbone_full(ini, seed):
    torch.manual_seed(7000 + seed)
    rb = Q7.MultiQ("Q7", None).state_dict()
    out = {k: v.clone() for k, v in ini.items()}
    for k in rb:
        if k.startswith("bb.") or k in ("L0", "log_lam", "Lj"):
            out[k] = rb[k].clone()
    return out


def errs_for(set_name, M_of, eps, s, native=None):
    S, classes, kw = DN.load_streams(set_name)
    out = {}
    with WS.setting(**kw):
        for c in classes:
            out[c] = DN.err(M_of[c], S[c], eps, s, native=native)
    return out, S, classes


def mean110(E):
    return torch.stack([e[:, 1:11].mean() for e in E.values()]).mean().item()


def main():
    torch.set_num_threads(1)
    os.makedirs(R11, exist_ok=True)
    tj = json.load(open(f"{R10}/tuned.json"))
    say("PHASE 11 PREPARATION: reproduction of the audit findings (exploratory; Phase 10's registered verdict unchanged). e(1-10) on p10-test.")
    # ---------------- A: readouts
    say("\nA. Same downstream GP, different readouts of the SAME written geometries (seed 0 / 1 / 2):")
    for nm in ("A1", "A2"):
        rows = {"native": [], "shared sqrt (s=1/2, eps=1/64)": [], "shared linear (s=1, eps=1/64)": [], "Phase 10 dev-tuned (registered)": []}
        for seed in (0, 1, 2):
            g = torch.load(f"{R10}/geom/test/net_{seed}.pt", weights_only=False)
            M = {c: g[f"{nm}/{c}"] for c in W.HELD}
            sd = G.weights(seed)[0 if nm == "A1" else 1]
            eps_h = sd["log_eps"].exp().item()
            rows["native"].append(mean110(errs_for("test", M, eps_h, 1.0, native="Q7")[0]))
            rows["shared sqrt (s=1/2, eps=1/64)"].append(mean110(errs_for("test", M, 1 / 64, 0.5)[0]))
            rows["shared linear (s=1, eps=1/64)"].append(mean110(errs_for("test", M, 1 / 64, 1.0)[0]))
            rows["Phase 10 dev-tuned (registered)"].append(mean110(errs_for("test", M, *tj["down"][f"{nm}/{seed}"])[0]))
        for k, v in rows.items():
            say(f"   {nm} {k:34s} " + " / ".join(f"{x:.3f}" for x in v))
    # ---------------- B: A1 vs A5:IIT
    say("\nB. A1 - A5:IIT (Phase 10 errors, dev-tuned readouts; cluster bootstrap over schedules):")
    T = RP.Set("test")
    g = torch.Generator().manual_seed(1111)
    for seed in (0, 1, 2):
        c = T.contrast("A1", "A5:IIT", seed, RP.m110, g)
        say(f"   seed {seed}: improvement {-c[0]:.4f}  (A1 - A5:IIT = {RP.f3(c)})")
    # ---------------- C: corrected random backbone
    say("\nC. Random-backbone control corrected (bb.*, L0, log_lam AND Lj random). Phase 10 A6 kept the pretrained Lj.")
    for seed in (0, 1, 2):
        _, ini = G.weights(seed)
        same_Lj = torch.equal(G.random_backbone(ini, seed)["Lj"], ini["Lj"])
        sdf = random_backbone_full(ini, seed)
        m = Q7.build(f"p7-Q7-{seed}").eval()
        m.load_state_dict(sdf)
        Mg = {}
        for set_name in ("dev", "test"):
            tag, var, use, classes, kw, r = WS.world_set(set_name)
            Mg[set_name] = {}
            for c in classes:
                t = WS.streams_for(set_name, c)
                Mg[set_name][c] = torch.cat([G.net_macc(m, {k: (v[i:i + 150] if torch.is_tensor(v) else v) for k, v in t.items()}, use)
                                             for i in range(0, len(t["xn"]), 150)])
        S, classes, kw = DN.load_streams("dev")
        tab = DN.grid_table({"A6full": Mg["dev"]}, S, classes, kw)
        (e, s), dv = DN.best_of(tab["A6full"])
        E, St, cls = errs_for("test", Mg["test"], e, s)
        En, _, _ = errs_for("test", Mg["test"], sdf["log_eps"].exp().item(), 1.0, native="Q7")
        # contrasts with A2 (untrained, pretrained backbone) using the cluster bootstrap
        a2 = T.e("A2", seed, RP.m110)
        a6o = T.e("A6", seed, RP.m110)
        d = [a - b for a, b in zip(a2, [E[c][:, 1:11].mean(1) for c in cls])]
        cb = RP.cboot(d, T.sched, g)
        torch.save({"dev": Mg["dev"], "test": Mg["test"], "down": [e, s]}, f"{R11}/A6full_{seed}.pt")
        say(f"   seed {seed}: Phase 10 A6 kept pretrained Lj: {same_Lj}. A6full dev-tuned (eps {e:g}, s {s:g}) test e(1-10) {mean110(E):.3f}"
            f" (Phase 10 A6 {torch.stack([x.mean() for x in a6o]).mean():.3f}, A2 {torch.stack([x.mean() for x in a2]).mean():.3f}); native {mean110(En):.3f};"
            f" A2 - A6full {RP.f3(cb)} -> {RP.cat(*cb)}")
    open(f"{R11}/audit.txt", "w").write("\n".join(L) + "\n")


if __name__ == "__main__":
    main()
