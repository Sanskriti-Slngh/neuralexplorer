"""Phase 11 changing-environment errors (research/rsi_phase11_plan.md section 3): e(1-10) per probe for every arm and readout.
Readouts: native (each model's own Q at its own eps), sqrt / lin (shared, eps = 1/64, s = 1/2 / 1), tuned (per arm on p11-drift-dev).
Usage: .venv/bin/python p11_deval.py SET  -> results/rsi/p11/drift_errs/SET.pt
"""
import json
import os
import sys

import torch

import p11_drift as DR
import p11_dtune as TU

R11 = DR.R11
TEST_ARMS = ["Q7-drift", "Count-drift", "Rate-drift", "Q7", "Q7-drift:rate", "Q7-drift:eps=dev", "Q7-drift:eps=e2",
             "Q7-drift:rmean", "Q7-drift:rshuffle"]


def main(set_name):
    tj = json.load(open(f"{R11}/drift_tuned.json"))
    _, N, classes = DR.SETS[set_name]
    out = {"meta": dict(set=set_name, classes=list(classes))}
    for env in DR.ENVS:
        for cls in classes:
            s = TU.streams(set_name, env, cls)
            out[f"sched/{env}/{cls}"] = s["sched"]
            out[f"change/{env}/{cls}"] = s["change"]
            out[f"identity/-/{env}/{cls}"] = DR.probe_errs(s, torch.zeros(N, len(DR.PROBES), DR.D, DR.D), lambda M: DR.G_down(M, 1.0, 1.0))[..., 1:11].mean(-1)
            out[f"oracle/-/{env}/{cls}"] = DR.probe_errs(s, s["Up"] @ s["Up"].mT, lambda M: DR.G_down(M, 1 / 32, 1.0))[..., 1:11].mean(-1)
    for seed in (0, 1, 2):
        for arm in TEST_ARMS:
            g = torch.load(TU.net_file(set_name, arm, seed), weights_only=False)
            dev_arm = arm.replace("eps=dev", f"eps={tj['eps_dev_name'][str(seed)]}")
            te, ts = tj["tuned_readout"][f"{dev_arm}/{seed}"]
            eps = g["meta"]["eps"]
            for env in DR.ENVS:
                for cls in classes:
                    s = TU.streams(set_name, env, cls)
                    M = g[f"M/{env}/{cls}"]
                    for ro, f in (("native", lambda M_: DR.G_native_net(M_, eps)), ("sqrt", lambda M_: DR.G_down(M_, 1 / 64, 0.5)),
                                  ("lin", lambda M_: DR.G_down(M_, 1 / 64, 1.0)), ("tuned", lambda M_: DR.G_down(M_, te, ts))):
                        out[f"{arm}|{ro}/{seed}/{env}/{cls}"] = DR.probe_errs(s, M, f)[..., 1:11].mean(-1)
                    out[f"{arm}|own/{seed}/{env}/{cls}"] = g[f"own/{env}/{cls}"][..., 1:11].mean(-1)
                    out[f"{arm}|eta/{seed}/{env}/{cls}"] = g[f"eta/{env}/{cls}"]
                    out[f"{arm}|r/{seed}/{env}/{cls}"] = g[f"r/{env}/{cls}"]
            print(set_name, arm, seed, flush=True)
    for rule in DR.GRIDS:
        r = torch.load(f"{R11}/drift/{set_name}/{rule}.pt", weights_only=False)
        c = r["meta"]["configs"][0]
        te, ts = tj["tuned_readout"][rule]
        for env in DR.ENVS:
            for cls in classes:
                s = TU.streams(set_name, env, cls)
                M = r[f"M/0/{env}/{cls}"]
                for ro, f in (("native", lambda M_: DR.G_native_conv(M_, c)), ("sqrt", lambda M_: DR.G_down(M_, 1 / 64, 0.5)),
                              ("lin", lambda M_: DR.G_down(M_, 1 / 64, 1.0)), ("tuned", lambda M_: DR.G_down(M_, te, ts))):
                    out[f"{rule}|{ro}/-/{env}/{cls}"] = DR.probe_errs(s, M, f)[..., 1:11].mean(-1)
        print(set_name, rule, flush=True)
    os.makedirs(f"{R11}/drift_errs", exist_ok=True)
    torch.save(out, f"{R11}/drift_errs/{set_name}.pt")


if __name__ == "__main__":
    torch.set_num_threads(1)
    main(sys.argv[1])
