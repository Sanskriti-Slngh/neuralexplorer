"""Phase 9 exploratory test, specified in research/rsi_phase9_log.md (11:35) before running: the boundary-free rules "fresh path for
the first m examples of every task" (m = 2, 3; chosen on development worlds) on fresh worlds var11, N = 300 per held-out class,
U seeds 0-2, same-world 48-task history, unannounced. Compared with U auto, U oracle reset and AGOP (refs on var11).
Usage: RSI_OUT=<p4 dir> .venv/bin/python p9_policy_test.py -> results/rsi/p9/var11/policy_test.txt, policy_{s}.pt
"""
import os

import torch

import p6_cross as C
import p6_report as P6
import p6_tasks as W
import p8b_eval as E
import p8b_tasks as V
import p9_model as M9
from p9_diag_policy import set_policy

R9 = "../../results/rsi/p9"
OUT = f"{R9}/var11"
N, TAG = 300, "var11"
POL = {"auto": ("auto", None), "oracle": ("auto", None), "first2": ("first", 2), "first3": ("first", 3)}
e13 = lambda e: e[:, 1:4].mean(1)
e110 = lambda e: e[:, 1:11].mean(1)


def run(s):
    p = f"{OUT}/policy_{s}.pt"
    if os.path.exists(p):
        return torch.load(p, weights_only=False)
    m = M9.build(f"p9-U-{s}").eval()
    m.load_state_dict(torch.load(f"{R9}/train/U_{s}/step_005000.pt", weights_only=True))
    res = {}
    for name, pol in POL.items():
        set_policy(m, pol)
        for cls in W.HELD:
            full = V.cross_streams_var(cls, N, tag=TAG)
            out = {}
            for i in range(0, N, C.CH):
                t = {k: (v[i:i + C.CH] if torch.is_tensor(v) else v) for k, v in full.items()}
                z = torch.zeros(len(t["xn"]), E.NPOS, dtype=torch.bool)
                R = t["R_genuine"] if name == "oracle" else z
                with torch.no_grad():
                    st = E.history(m, t, "yp_same", 0.0, R)
                    E.targets(m, st, t, 0.0, out, f"{name}/{cls}", R)
            res.update({k: torch.cat(v) for k, v in out.items()})
        print(s, name, flush=True)
    set_policy(m, ("auto", None))
    torch.save(res, p)
    return res


def main():
    os.makedirs(OUT, exist_ok=True)
    ref = P6.load(f"{OUT}/refs.pt")
    X = lambda r, pol, n, met: torch.stack([met(r[f"{pol}/{k}/n{n}"]) for k in W.HELD])
    A = lambda key, met: torch.stack([met(ref[f"{k}/{key}"]) for k in W.HELD])
    L = ["Phase 9 exploratory test of boundary-free rules (specified in research/rsi_phase9_log.md 11:35 before running).",
         f"Fresh worlds {TAG}, N = {N} per held-out class, U networks, same-world 48-task history, unannounced. Mean [95% paired bootstrap]."]
    cells = [("first contact e(1-3)", 0, e13, "agop/same/P48/n0"), ("first contact e(1-10)", 0, e110, "agop/same/P48/n0"),
             ("n_t = 4 e(1-3)", 4, e13, "agop/same/P48/n4"), ("n_t = 12 e(1-3)", 12, e13, "agop/same/P48/n12")]
    for s in (0, 1, 2):
        r = run(s)
        g = torch.Generator().manual_seed(11000 + s)
        L.append(f"\n== U seed {s}")
        for nm, n, met, ak in cells:
            ab = " | ".join(f"{p} {X(r, p, n, met).mean():.3f}" for p in POL) + f" | AGOP {A(ak, met).mean():.3f}"
            L.append(f"  {nm:22s} {ab}")
            for p in ("first2", "first3"):
                d = [P6.f3(P6.boot(X(r, p, n, met) - X(r, q, n, met), g)) for q in ("auto", "oracle")]
                d.append(P6.f3(P6.boot(X(r, p, n, met) - A(ak, met), g)))
                L.append(f"     {p} - auto {d[0]} | - oracle {d[1]} | - AGOP {d[2]}")
    print("\n".join(L))
    open(f"{OUT}/policy_test.txt", "w").write("\n".join(L) + "\n")


if __name__ == "__main__":
    torch.set_num_threads(1)
    main()
