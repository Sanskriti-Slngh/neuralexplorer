"""Phase 9 Branch A evaluation (research/rsi_phase9_plan.md). Variable-length streams (p8b_tasks.cross_streams_var, family lengths 2-6
in the 48-task history), UNANNOUNCED throughout (no arm was ever given a family mark). Evaluation only.

Schedules (the bank A, B, mu, Sig, n, age, logpi reset before lifetime positions where R is true; Q, Macc, N, gate state carried):
  auto    no resets: the network's own lifetime (the autonomous condition for the gated arms)
  oracle  reset at every TRUE family start (history and target entry): the oracle boundary reset reference
  off     reset at every task: no bank at all
Interventions (whole lifetime, auto schedule): clamp c in {0, +8, -8} on the gate (model.clamp; see p9_model).
-> "p9:<cls>/<sched or clamp>/<P0|same48|diff48>/n<n_t>" [N, 11] (errors after 0..10 probe examples / D), n_t = 0, 4, 12;
   "gate:<cls>/auto/<P0|same48|diff48>/n<n_t>" [N, 11] fresh-path weight before each probe prediction (gated arms; U: the model's own);
   "lastkind:<cls>" kind index of the last history family (TRAIN order) for the related / different split on training-class targets.
Usage: RSI_OUT=<p4 dir> .venv/bin/python p9_eval.py ARCH WEIGHTS OUT.pt [N] [CLASSES|-] [VAR_TAG] [clamps:0|1]
"""
import os
import sys

import torch

import p6_cross as C
import p6_tasks as W
import p8b_eval as E
import p8b_tasks as V
import p9_model as M9
from p4_eval import tok

NTS = C.NTS


@torch.no_grad()
def gate_trace(m, st, t):
    """Fresh-path weight (gated) used for the probe's prediction after k = 0..10 of its examples, from the state st the probe
    starts from (unannounced, as learn's probe). k = 0: the task's begin state; k >= 1: the state after reading k examples."""
    xn, yn, ids = t["xn"], t["yn"], t["ids"][:, -1]
    Bt = len(xn)
    z = torch.zeros(Bt)
    if st is None:
        s0 = m.init_state(Bt)
        s0.update(m.begin(s0, z, z))
    else:
        s0 = dict(st, **m.close(st))
        s0.update(m.begin(s0, z, z))
    out = [torch.softmax(m.eff(s0), 1)[:, 0]]
    for k in range(1, xn.shape[1] + 1):
        d = tok(xn[:, :k], yn[:, :k], ids[:, None], 0.0, 0.0, 0.0)
        sk = m(d, d.new_zeros(Bt, k + 1, 1, d.shape[-1]), st)[1]
        out.append(torch.softmax(m.eff(sk), 1)[:, 0])
    return torch.stack(out, 1)


@torch.no_grad()
def evaluate(m, N, classes, tag, clamps=True):
    res = {}
    use = 0.0
    gated = isinstance(m, M9.MultiQG)
    for cls in classes:
        full = V.cross_streams_var(cls, N, tag=tag)
        fk = torch.tensor([W.TRAIN.index(k) for k in full["fam_kinds"]])
        res[f"lastkind:{cls}"] = fk[full["fam"][:, -1]]
        res[f"famlen:{cls}"] = full["fam_len"]
        out = {}
        for i in range(0, N, C.CH):
            t = {k: (v[i:i + C.CH] if torch.is_tensor(v) else v) for k, v in full.items()}
            Bt = len(t["xn"])
            z = torch.zeros(Bt, E.NPOS, dtype=torch.bool)
            RS = {"auto": z, "oracle": t["R_genuine"], "off": ~z}
            for c, R in RS.items():
                for h, yk in (("P0", None), ("same48", "yp_same"), ("diff48", "yp_diff")):
                    st = None if yk is None else E.history(m, t, yk, use, R)
                    E.targets(m, st, t, use, out, f"p9:{cls}/{c}/{h}", R)
                    if c == "auto" and gated and h != "diff48":
                        st0 = None if st is None else E.entry_state(m, st, R)
                        out.setdefault(f"gate:{cls}/auto/{h}/n0", []).append(gate_trace(m, st0, t))
            if clamps and gated:
                for cv in (0.0, 8.0, -8.0):
                    m.clamp = cv
                    for h, yk in (("P0", None), ("same48", "yp_same")):
                        st = None if yk is None else E.history(m, t, yk, use, z)
                        E.targets(m, st, t, use, out, f"p9:{cls}/clamp{cv:+.0f}/{h}", z)
                    m.clamp = None
        for k, v in out.items():
            res[k] = torch.cat(v)
        e = lambda k: res[k][:, 1:4].mean().item()
        print(cls, {f"{c}/{h}": round(e(f"p9:{cls}/{c}/{h}/n0"), 3) for c in RS for h in ("P0", "same48")}, flush=True)
    return res


if __name__ == "__main__":
    torch.set_num_threads(1)
    arch, weights, out = sys.argv[1:4]
    N = int(sys.argv[4]) if len(sys.argv) > 4 else 300
    classes = sys.argv[5].split(",") if len(sys.argv) > 5 and sys.argv[5] != "-" else list(W.HELD)
    tag = sys.argv[6] if len(sys.argv) > 6 else "var10"
    clamps = (sys.argv[7] != "0") if len(sys.argv) > 7 else True
    m = M9.build(arch).eval()
    m.load_state_dict(torch.load(weights, weights_only=True))
    res = evaluate(m, N, classes, tag, clamps)
    res["meta"] = dict(arch=arch, weights=weights, N=N, tag=tag, classes=classes, clamps=clamps)
    os.makedirs(os.path.dirname(os.path.abspath(out)), exist_ok=True)
    torch.save(res, out + ".tmp")
    os.replace(out + ".tmp", out)
    print("done", arch)
