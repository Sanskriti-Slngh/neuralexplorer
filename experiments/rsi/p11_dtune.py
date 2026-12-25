"""Phase 11 changing-environment development choices (research/rsi_phase11_plan.md sections 4-5), written to results/rsi/p11/drift_tuned.json.
  a: conventional configurations (30 per rule, chosen on p11-drift-tw by the native primary metric); r_table = E[r | task count] of intact
     Q7-drift on p11-drift-dev (pooled over environments and classes); eps_dev = development-optimal fixed history eps of Q7-drift (native).
  b: C* = best conventional rule on p11-drift-dev (native primary metric); tuned readout (eps, s) per arm and seed on p11-drift-dev.
Usage: .venv/bin/python p11_dtune.py a|b
"""
import json
import math
import os
import sys

import torch

import p10_down as DN
import p11_drift as DR

R11 = DR.R11
DEV_GRID = ("0.03", "0.1", "0.3", "1", "3", "e2")
DEV_ARMS = ["Q7-drift", "Count-drift", "Rate-drift", "Q7", "Q7-drift:rate"] + [f"Q7-drift:eps={v}" for v in DEV_GRID]
DEV_ARMS_B = ["Q7-drift:rmean", "Q7-drift:rshuffle"]
STREAMS = {}


def streams(set_name, env, cls):
    key = (set_name, env, cls)
    if key not in STREAMS:
        tag, N, _ = DR.SETS[set_name]
        STREAMS[key] = DR.drift_streams(cls, N, tag, env)
    return STREAMS[key]


def primary(errfun, set_name, envs=DR.CHANGING):
    """errfun(env, cls) -> errors [N, 18, 11]; mean e(1-10) over probes, classes (equal), environments (equal)."""
    _, _, classes = DR.SETS[set_name]
    return sum(sum(errfun(e, c)[..., 1:11].mean().item() for c in classes) / len(classes) for e in envs) / len(envs)


def net_file(set_name, arm, seed):
    return f"{R11}/drift/{set_name}/{arm.replace(':', '_')}_{seed}.pt"


def main(mode):
    path = f"{R11}/drift_tuned.json"
    tj = json.load(open(path)) if os.path.exists(path) else {}
    if mode == "a":
        tj["conv_config"], tj["conv_tw"] = {}, {}
        _, _, cls_tw = DR.SETS["tw"]
        for rule in DR.GRIDS:
            r = torch.load(f"{R11}/drift/tw/{rule}.pt", weights_only=False)
            cfgs = r["meta"]["configs"]
            sc = [sum(sum(r[f"score/{ci}/{e}/{c}"] for c in cls_tw) / len(cls_tw) for e in DR.CHANGING) / 3 for ci in range(len(cfgs))]
            best = min(range(len(cfgs)), key=lambda i: sc[i])
            tj["conv_config"][rule], tj["conv_tw"][rule] = cfgs[best], sc[best]
        tj["r_table"], tj["eps_dev"], tj["eps_dev_scores"] = {}, {}, {}
        for seed in (0, 1, 2):
            g = torch.load(net_file("dev", "Q7-drift", seed), weights_only=False)
            rs = torch.cat([g[k] for k in g if k.startswith("r/")])            # [*, 72]
            tj["r_table"][str(seed)] = rs.mean(0).tolist()
            sc = {}
            for v in DEV_GRID:
                gg = torch.load(net_file("dev", f"Q7-drift:eps={v}", seed), weights_only=False)
                eps = gg["meta"]["eps"]
                sc[v] = primary(lambda e, c: DR.probe_errs(streams("dev", e, c), gg[f"M/{e}/{c}"], lambda M: DR.G_native_net(M, eps)), "dev")
            best = min(sc, key=sc.get)
            tj["eps_dev"][str(seed)] = math.exp(2.0) if best == "e2" else float(best)
            tj["eps_dev_name"] = tj.get("eps_dev_name", {})
            tj["eps_dev_name"][str(seed)] = best
            tj["eps_dev_scores"][str(seed)] = sc
    else:
        tj["conv_dev"] = {}
        for rule in DR.GRIDS:
            r = torch.load(f"{R11}/drift/dev/{rule}.pt", weights_only=False)
            c = r["meta"]["configs"][0]
            tj["conv_dev"][rule] = primary(lambda e, cl: DR.probe_errs(streams("dev", e, cl), r[f"M/0/{e}/{cl}"], lambda M: DR.G_native_conv(M, c)), "dev")
        tj["Cstar"] = min(tj["conv_dev"], key=tj["conv_dev"].get)
        tj["tuned_readout"] = {}
        geos = {}
        for seed in (0, 1, 2):
            for arm in DEV_ARMS + DEV_ARMS_B:
                geos[f"{arm}/{seed}"] = torch.load(net_file("dev", arm, seed), weights_only=False)
        for rule in DR.GRIDS:
            geos[rule] = torch.load(f"{R11}/drift/dev/{rule}.pt", weights_only=False)
        for key, g in geos.items():
            mk = "M/0/{e}/{c}" if key in DR.GRIDS else "M/{e}/{c}"
            best, bv = None, None
            for (e_, s_) in DN.DOWN:
                v = primary(lambda e, c: DR.probe_errs(streams("dev", e, c), g[mk.format(e=e, c=c)], lambda M: DR.G_down(M, e_, s_)), "dev")
                if bv is None or v < bv:
                    best, bv = [e_, s_], v
            tj["tuned_readout"][key] = best
            print(key, best, round(bv, 4), flush=True)
    json.dump(tj, open(path, "w"), indent=1)
    open(f"{R11}/drift_tuned_{mode}.done", "w").write("ok\n")
    print(json.dumps({k: tj[k] for k in tj if k in ("conv_config", "eps_dev", "Cstar", "conv_dev")}, indent=1))


if __name__ == "__main__":
    torch.set_num_threads(1)
    main(sys.argv[1])
