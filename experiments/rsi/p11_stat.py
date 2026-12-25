"""Phase 11 stationary block (secondary; research/rsi_phase11_plan.md section 6). Phase 10 primary cell (announced fixed-length streams,
first task of an unseen family after 48 same-world tasks) on fresh worlds p11-dev (150/class), p11-test and p11-conf (300/class).
Arms:
  cell:PRE  parameter transplant, P in {T, I} (prediction mechanism), R in {L, F} (rate network learned / fixed running mean),
            E in {e2, s (0.03), d (development-optimal fixed for this P, native readout), l (the trained value)}
  Q7, Q7init, and trained controls T-eps-dev, T-frozen-pred, T-rate, Count-stat, T-eps-weak, T-eps-strong (when trained)
Readouts: native, sqrt, lin (shared, eps 1/64), tuned (Phase 10 grid on p11-dev); plus the network's own learner (level II b).
Usage: .venv/bin/python p11_stat.py geom ARM SEED SET OUT.pt | tune | eval SET
"""
import json
import math
import os
import sys

import torch

import p6_cross as C
import p6_refs as RF
import p6_tasks as W
import p8b_eval as E
import p10_down as DN
import p10_geom as G
import p10_worlds as WS
import p11_model as M11
from p4_eval import learn

R11 = os.path.normpath(os.path.join(G.R10, "../p11"))
SETS = {"dev": ("p11-dev", 150), "test": ("p11-test", 300), "conf": ("p11-conf", 300)}
EPS_GRID = ("0.03", "0.1", "0.3", "1", "3", "e2")
CELLS = [f"cell:{P}{R}{E_}" for P in "TI" for R in "LF" for E_ in ("e2", "s", "d", "l")]
TRAINED = {"T-eps-dev": "eps=0.1", "T-frozen-pred": "frozenpred", "T-rate": "rate", "Count-stat": "count",
           "T-eps-weak": "eps=7.38905609893065", "T-eps-strong": "eps=0.03"}


def epsval(v):
    return math.exp(2.0) if v == "e2" else float(v)


def arm_state(arm, seed, tj=None):
    """-> (variant, state_dict)."""
    tr, ini = G.weights(seed)
    if arm == "Q7":
        return "full", tr
    if arm == "Q7init":
        return "full", ini
    if arm.startswith("epsgrid:"):                         # development search of the fixed eps per P setting: epsgrid:P:v
        _, P, v = arm.split(":")
        sd = G.transplant(tr, ini, P == "T", 1, 1)
        sd["log_eps"] = torch.tensor(math.log(epsval(v)))
        return "full", sd
    if arm.startswith("cell:"):
        P, R, E_ = arm[5], arm[6], arm[7:]
        sd = G.transplant(tr, ini, P == "T", R == "L", 1)
        if R == "F":
            sd["q_net.2.weight"] = torch.zeros_like(sd["q_net.2.weight"])
            sd["q_net.2.bias"] = torch.zeros_like(sd["q_net.2.bias"])
        if E_ != "l":
            v = {"e2": math.exp(2.0), "s": 0.03}.get(E_) or tj["eps_d"][P][str(seed)]
            sd["log_eps"] = torch.tensor(math.log(v))
        return "full", sd
    variant = TRAINED[arm]
    sd = torch.load(f"{R11}/train/{arm}_{seed}/step_005000.pt", weights_only=True)
    return variant, sd


def streams(set_name, cls):
    tag, N = SETS[set_name]
    return WS.streams(cls, N, tag)


@torch.no_grad()
def run_geom(arm, seed, set_name, out):
    tj = json.load(open(f"{R11}/stat_tuned.json")) if arm.startswith("cell:") and arm.endswith("d") else None
    variant, sd = arm_state(arm, seed, tj)
    m = M11.MultiQ11(variant).eval()
    m.load_state_dict(sd)
    res = {"meta": dict(arm=arm, seed=seed, set=set_name, eps=m.log_eps.exp().item())}
    for cls in W.HELD:
        full = streams(set_name, cls)
        Ms, own = [], []
        for i in range(0, len(full["xn"]), C.CH):
            t = {k: (v[i:i + C.CH] if torch.is_tensor(v) else v) for k, v in full.items()}
            Bt = len(t["xn"])
            t["marks"] = E.as_tensor_marks(t, Bt)
            st = C.flush(m, E.history(m, t, "yp_same", 1.0, torch.zeros(Bt, E.NPOS, dtype=torch.bool)))
            Ms.append(st["Macc"])
            if set_name != "dev":
                own.append(learn(m, st, t["xn"], t["yn"], t["xq"], t["yq"], t["ids"][:, -1], 1.0, 1.0))
        res[f"M/{cls}"] = torch.cat(Ms)
        if own:
            res[f"own/{cls}"] = torch.cat(own)
    os.makedirs(os.path.dirname(os.path.abspath(out)), exist_ok=True)
    torch.save(res, out + ".tmp")
    os.replace(out + ".tmp", out)


def native(M, eps):
    Q = G.Qeps(M, eps)
    Gm = Q @ Q
    return Gm / torch.linalg.eigvalsh(Gm)[:, -1].clamp(min=1e-12)[:, None, None]


def e110(t, Gm):
    return RF.probe_err(t["xn"], t["yn"], t["xq"], t["yq"], Gm)[:, 1:11].mean(1)


def gfile(set_name, arm, seed):
    return f"{R11}/stat/{set_name}/{arm.replace(':', '_')}_{seed}.pt"


def tune():
    """eps_d per P setting (native, dev) and the tuned readout per arm and seed (dev)."""
    path = f"{R11}/stat_tuned.json"
    tj = json.load(open(path)) if os.path.exists(path) else {}
    S = {c: streams("dev", c) for c in W.HELD}
    if "eps_d" not in tj:
        tj["eps_d"], tj["eps_d_scores"] = {"T": {}, "I": {}}, {}
        for P in "TI":
            for seed in (0, 1, 2):
                sc = {}
                for v in EPS_GRID:
                    g = torch.load(gfile("dev", f"epsgrid:{P}:{v}", seed), weights_only=False)
                    sc[v] = sum(e110(S[c], native(g[f"M/{c}"], epsval(v))).mean().item() for c in W.HELD) / 4
                b = min(sc, key=sc.get)
                tj["eps_d"][P][str(seed)] = epsval(b)
                tj["eps_d_scores"][f"{P}/{seed}"] = sc
        json.dump(tj, open(path, "w"), indent=1)
        open(f"{R11}/stat_tuned_a.done", "w").write("ok\n")
        return
    tj["tuned"] = {}
    for f in sorted(os.listdir(f"{R11}/stat/dev")):
        if f.startswith("epsgrid"):
            continue
        g = torch.load(f"{R11}/stat/dev/{f}", weights_only=False)
        key = f"{g['meta']['arm']}/{g['meta']['seed']}"
        best, bv = None, None
        for (e_, s_) in DN.DOWN:
            v = sum(e110(S[c], DN.down_G(g[f"M/{c}"], e_, s_)).mean().item() for c in W.HELD) / 4
            if bv is None or v < bv:
                best, bv = [e_, s_], v
        tj["tuned"][key] = best
    json.dump(tj, open(path, "w"), indent=1)
    open(f"{R11}/stat_tuned_b.done", "w").write("ok\n")


def evaluate(set_name):
    tj = json.load(open(f"{R11}/stat_tuned.json"))
    S = {c: streams(set_name, c) for c in W.HELD}
    out = {f"sched/{c}": S[c]["sched"] for c in W.HELD}
    for c in W.HELD:
        out[f"oracle/-/{c}"] = e110(S[c], DN.down_G(S[c]["U"] @ S[c]["U"].mT, 1 / 32, 1.0))
        out[f"identity/-/{c}"] = e110(S[c], DN.down_G(torch.zeros(len(S[c]["xn"]), W.D, W.D), 1.0, 1.0))
    for f in sorted(os.listdir(f"{R11}/stat/{set_name}")):
        g = torch.load(f"{R11}/stat/{set_name}/{f}", weights_only=False)
        arm, seed, eps = g["meta"]["arm"], g["meta"]["seed"], g["meta"]["eps"]
        te, ts = tj["tuned"][f"{arm}/{seed}"]
        for c in W.HELD:
            M = g[f"M/{c}"]
            out[f"{arm}|native/{seed}/{c}"] = e110(S[c], native(M, eps))
            out[f"{arm}|sqrt/{seed}/{c}"] = e110(S[c], DN.down_G(M, 1 / 64, 0.5))
            out[f"{arm}|lin/{seed}/{c}"] = e110(S[c], DN.down_G(M, 1 / 64, 1.0))
            out[f"{arm}|tuned/{seed}/{c}"] = e110(S[c], DN.down_G(M, te, ts))
            if f"own/{c}" in g:
                out[f"{arm}|own/{seed}/{c}"] = g[f"own/{c}"][:, 1:11].mean(1)
        print(set_name, arm, seed, flush=True)
    os.makedirs(f"{R11}/stat_errs", exist_ok=True)
    torch.save(out, f"{R11}/stat_errs/{set_name}.pt")


if __name__ == "__main__":
    torch.set_num_threads(1)
    a = sys.argv
    if a[1] == "geom":
        run_geom(a[2], int(a[3]), a[4], a[5])
    elif a[1] == "tune":
        tune()
    else:
        evaluate(a[2])
