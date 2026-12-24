"""Phase 7 paired cross evaluation: p6_cross unchanged (held-out classes, conditions, interventions, adapter capture), with p7 models,
plus an input-metric swap (swapQ: Q and Macc from the different-world state) and subspace capture of the written content
|Macc U|^2 / |Macc|^2 (primary; secondary: of Q) after the flushed 48-task prefix (same world vs U, different world vs U, different world vs its own U2).
Usage: RSI_OUT=<p4 dir> .venv/bin/python p7_cross.py ARCH WEIGHTS OUT.pt [N] [train]   ("train": target classes = training classes)
"""
import os
import sys

import torch

import p6_cross as C
import p6_tasks as W
import p7_model as Q7

C.build = Q7.build


@torch.no_grad()
def qcap(m, N, res):
    for cls in W.HELD:
        full = W.cross_streams(cls, N)
        for use in (1.0, 0.0):
            ann = "announced" if use else "unannounced"
            cs = {k: [] for k in ("same", "diff", "diffU2")}
            for i in range(0, N, C.CH):
                t = {k: (v[i:i + C.CH] if torch.is_tensor(v) else v) for k, v in full.items()}
                fs = C.flush(m, C.prefix(m, t, 48, "yp_same", use))
                fd = C.flush(m, C.prefix(m, t, 48, "yp_diff", use))
                cs["same"].append(Q7.q_capture(fs, t["U"])), cs["diff"].append(Q7.q_capture(fd, t["U"]))
                cs["diffU2"].append(Q7.q_capture(fd, t["U2"]))
                cs.setdefault("Qsame", []).append(Q7.q_capture(fs, t["U"], "Q")), cs.setdefault("Qdiff", []).append(Q7.q_capture(fd, t["U"], "Q"))
            for k, v in cs.items():
                res[f"qcap:{cls}/{ann}/{k}"] = torch.cat(v)
            print(cls, ann, "Q capture same/diff/diffU2", [round(res[f"qcap:{cls}/{ann}/{k}"].mean().item(), 3) for k in cs], flush=True)


if __name__ == "__main__":
    torch.set_num_threads(1)
    arch, weights, out = sys.argv[1], sys.argv[2], sys.argv[3]
    N = int(sys.argv[4]) if len(sys.argv) > 4 else 300
    if len(sys.argv) > 5 and sys.argv[5] == "train":
        W.HELD = W.TRAIN
    m = Q7.build(arch).eval()
    m.load_state_dict(torch.load(weights, weights_only=True))
    hasq = isinstance(m, Q7.MultiQ)
    if hasq:
        C.SWAPS["swapQ"] = ("Q", "Macc")
    res = C.evaluate(m, N)
    if hasq:
        qcap(m, N, res)
    res["meta"] = dict(arch=arch, weights=weights, N=N, held=W.HELD, pmax=W.PMAX, hasq=hasq)
    os.makedirs(os.path.dirname(out), exist_ok=True)
    torch.save(res, out + ".tmp")
    os.replace(out + ".tmp", out)
    print("done", arch)
