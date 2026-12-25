"""Phase 10 downstream learner, tuning and evaluation (research/rsi_phase10_plan.md section 2).

The downstream GP (p6_refs.probe_err) gets G = Q^2 / lambda_max(Q^2), Q = Q_eps((M / |M|_F)^s); (eps, s) tuned per arm on development
worlds (p10-dev) minimising e(1-10) averaged over the held-out classes. Native maps (secondary): the network's own Q; AGOP's
G = M / lambda_max + 0.05 I; the shared-metric GP's fitted metric (eps = 0, s = 1).

Usage:
  .venv/bin/python p10_down.py tune                 -> results/rsi/p10/tuned.json   (reads geom/dev, geom/trainworld)
  .venv/bin/python p10_down.py eval SET             -> results/rsi/p10/errs/SET.pt  (reads geom/SET and tuned.json)
"""
import json
import math
import os
import sys

import torch

import p6_cross as C
import p6_refs as RF
import p6_tasks as W
import p10_geom as G
import p10_worlds as WS

R10 = G.R10
DOWN = [(e, s) for e in (1 / 64, 1 / 32, 1 / 16, 1 / 8, 1 / 4, 1 / 2, 1.0, 2.0, 4.0, 8.0) for s in (0.5, 1.0)]
FAMILIES = ("B1", "B2", "B3", "B4", "B5s", "B5o", "B5b")


def down_G(M, eps, s):
    Mh = G.unitF(G.matpow(M, s))
    Q = G.Qeps(Mh, eps)
    Gm = Q @ Q
    return Gm / torch.linalg.eigvalsh(Gm)[:, -1].clamp(min=1e-12)[:, None, None]


def err(M, t, eps, s, native=None):
    if native == "Q7":                                      # the network's own Q at its learned eps (M = Macc unscaled)
        Q = G.Qeps(M, eps)
        Gm = Q @ Q
        Gm = Gm / torch.linalg.eigvalsh(Gm)[:, -1].clamp(min=1e-12)[:, None, None]
    elif native == "agop":
        Gm = RF.metric(M)
    elif native == "metric":
        Gm = down_G(M, 0.0, 1.0)
    else:
        Gm = down_G(M, eps, s)
    return RF.probe_err(t["xn"], t["yn"], t["xq"], t["yq"], Gm)


def load_streams(set_name):
    tag, var, use, classes, kw, r = WS.world_set(set_name)
    N = WS.n_of(set_name)
    out = {}
    with WS.setting(**kw):
        for cls in classes:
            out[cls] = WS.streams_for(set_name, cls)
    return out, classes, kw


def e110(e):
    return e[:, 1:11].mean().item()


def e13(e):
    return e[:, 1:4].mean().item()


def grid_table(geos, S, classes, kw):
    """geos: name -> {cls: M [N, D, D]} -> table[name][(eps, s)] = (e110, e13) averaged over classes (mean of class means)."""
    tab = {}
    with WS.setting(**kw):
        for nm, Mc in geos.items():
            tab[nm] = {}
            for (e, s) in DOWN:
                r110, r13 = [], []
                for cls in classes:
                    ee = err(Mc[cls], S[cls], e, s)
                    r110.append(e110(ee)), r13.append(e13(ee))
                tab[nm][f"{e:g},{s:g}"] = (sum(r110) / len(r110), sum(r13) / len(r13))
    return tab


def best_of(tab_nm):
    k = min(tab_nm, key=lambda k: tab_nm[k][0])
    e, s = (float(x) for x in k.split(","))
    return [e, s], tab_nm[k][0]


def tune():
    S, classes, kw = load_streams("dev")
    learned = {}
    tuned = {"down": {}, "tables": {}, "dev_e110": {}}
    for seed in (0, 1, 2):
        g = torch.load(f"{R10}/geom/dev/net_{seed}.pt", weights_only=False)
        names = sorted({k.split("/")[0] for k in g if "/" in k and not k.startswith(("time", "meta"))})
        geos = {nm: {c: g[f"{nm}/{c}"] for c in classes} for nm in names}
        tab = grid_table(geos, S, classes, kw)
        for nm in names:
            tuned["down"][f"{nm}/{seed}"], tuned["dev_e110"][f"{nm}/{seed}"] = best_of(tab[nm])
            tuned["tables"][f"{nm}/{seed}"] = tab[nm]
        tr, _ = G.weights(seed)
        learned[seed] = tr["log_eps"].exp().item()
    # history eps*: A1 (learned), A4a (e^2), A4a@v
    tuned["eps_h_star"], tuned["eps_h_cands"] = {}, {}
    for seed in (0, 1, 2):
        cands = {learned[seed]: "A1", math.exp(2.0): "A4a"}
        cands.update({v: f"A4a@{v:g}" for v in G.EPS_H_GRID})
        sc = {v: tuned["dev_e110"][f"{nm}/{seed}"] for v, nm in cands.items()}
        v = min(sc, key=sc.get)
        tuned["eps_h_star"][str(seed)] = v
        tuned["eps_h_cands"][str(seed)] = {f"{k:g}": x for k, x in sc.items()}
        tuned["down"][f"A4a*/{seed}"] = tuned["down"][f"{cands[v]}/{seed}"]
    st = sorted(tuned["eps_h_star"].values())
    tuned["eps_h_fixed_retrain"] = st[1]                      # median of the three seeds (for A4b)
    # conventional, seed-free
    g = torch.load(f"{R10}/geom/dev/conv.pt", weights_only=False)
    names = sorted({k.split("/")[0] for k in g if "/" in k and not k.startswith(("time", "meta"))})
    geos = {nm: {c: g[f"{nm}/{c}"] for c in classes} for nm in names}
    geos["oracle"] = {c: S[c]["U"] @ S[c]["U"].mT for c in classes}
    tab = grid_table(geos, S, classes, kw)
    tuned["down"]["oracle"], tuned["dev_e110"]["oracle"] = best_of(tab["oracle"])
    for nm in names:
        tuned["down"][nm], tuned["dev_e110"][nm] = best_of(tab[nm])
        tuned["tables"][nm] = tab[nm]
    fam = lambda f: [nm for nm in names if nm.split(":")[0] == f]
    tuned["config"] = {f: min(fam(f), key=lambda nm: tuned["dev_e110"][nm]) for f in FAMILIES}
    # B3m: B3 configuration chosen on training-world streams (downstream tuned there for the selection only)
    S2, cl2, kw2 = load_streams("trainworld")
    g2 = torch.load(f"{R10}/geom/trainworld/conv.pt", weights_only=False)
    n2 = sorted({k.split("/")[0] for k in g2 if "/" in k and not k.startswith(("time", "meta"))})
    tab2 = grid_table({nm: {c: g2[f"{nm}/{c}"] for c in cl2} for nm in n2}, S2, cl2, kw2)
    tw = {nm: best_of(tab2[nm])[1] for nm in n2}
    tuned["config"]["B3m"] = min(tw, key=tw.get)
    tuned["trainworld_e110"] = tw
    one = {f: tuned["dev_e110"][tuned["config"][f]] for f in ("B1", "B2", "B3", "B3m", "B4", "B5s")}
    tuned["Bstar"] = min(one, key=one.get)
    multi = {f: tuned["dev_e110"][tuned["config"][f]] for f in ("B5o", "B5b")}
    tuned["Bstarstar"] = min(multi, key=multi.get)
    tuned["learned_eps"] = {str(k): v for k, v in learned.items()}
    os.makedirs(R10, exist_ok=True)
    json.dump(tuned, open(f"{R10}/tuned.json", "w"), indent=1)
    print(json.dumps({k: tuned[k] for k in ("eps_h_star", "eps_h_fixed_retrain", "config", "Bstar", "Bstarstar")}, indent=1))


def evaluate(set_name):
    tj = json.load(open(f"{R10}/tuned.json"))
    S, classes, kw = load_streams(set_name)
    res = {"meta": dict(set=set_name, classes=list(classes))}
    with WS.setting(**kw):
        for cls in classes:
            t = S[cls]
            res[f"sched/{cls}"] = t["sched"]
            res[f"identity/-/{cls}"] = err(torch.zeros(len(t["xn"]), W.D, W.D), t, 1.0, 1.0)
            res[f"oracle/-/{cls}"] = err(t["U"] @ t["U"].mT, t, *tj["down"]["oracle"])
            for seed in (0, 1, 2):
                g = torch.load(f"{R10}/geom/{set_name.replace(':', '_')}/net_{seed}.pt", weights_only=False)
                for k in g:
                    if k.startswith(("time", "meta")) or not k.endswith(f"/{cls}"):
                        continue
                    nm = k.split("/")[0]
                    base = nm.replace("@diff", "")
                    e, s = tj["down"][f"{base}/{seed}"]
                    res[f"{nm}/{seed}/{cls}"] = err(g[k], t, e, s)
                    if nm == "A1" and set_name == "test":
                        res[f"A1native/{seed}/{cls}"] = err(g[k], t, tj["learned_eps"][str(seed)], 1.0, native="Q7")
            gc = torch.load(f"{R10}/geom/{set_name.replace(':', '_')}/conv.pt", weights_only=False)
            for f, cfg in tj["config"].items():
                for suf in ("", "@diff"):
                    k = f"{cfg}{suf}/{cls}"
                    if k in gc:
                        e, s = tj["down"][cfg]
                        res[f"{f}{suf}/-/{cls}"] = err(gc[k], t, e, s)
                        if set_name == "test" and suf == "":
                            if f == "B1":
                                res[f"B1native/-/{cls}"] = err(gc[k], t, 0, 0, native="agop")
                            if f.startswith("B5"):
                                res[f"{f}native/-/{cls}"] = err(gc[k], t, 0, 0, native="metric")
            print(set_name, cls, flush=True)
    os.makedirs(f"{R10}/errs", exist_ok=True)
    torch.save(res, f"{R10}/errs/{set_name.replace(':', '_')}.pt")


if __name__ == "__main__":
    torch.set_num_threads(1)
    if sys.argv[1] == "tune":
        tune()
    else:
        evaluate(sys.argv[2])
