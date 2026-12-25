"""Phase 9 exploratory diagnostic (added after the Branch A result; evaluation only; development worlds var-dev; enters no verdict).
Question: how much could ANY boundary-free fresh-versus-bank policy gain? Policies use no boundary information, applied to every task
of the lifetime (history and targets), on the trained U networks (an intervention on the mixture weights only; no parameter change):
  auto       the network's own weights (no offset)
  const c    fresh-path log-odds offset c at every observation of every task
  first m    offset +8 (fresh) while fewer than m examples of the current task have been read, 0 afterwards
Reference: oracle = bank reset at every true family start (uses boundary information).
Cells: same-world 48-task history; first contact (n_t = 0) examples 1-3 and 1-10; within the family n_t = 4 and 12, examples 1-3.
Usage: RSI_OUT=<p4 dir> .venv/bin/python p9_diag_policy.py OUT.txt [N]
"""
import sys

import torch
import torch.nn.functional as F

import p6_cross as C
import p6_tasks as W
import p8b_eval as E
import p8b_tasks as V
import p9_model as M9

R9 = "../../results/rsi/p9"


def set_policy(m, pol):
    m.clamp = None
    if "eff" in m.__dict__:
        del m.eff
    if pol[0] == "const":
        m.clamp = pol[1]
    elif pol[0] == "first":
        mm = pol[1]

        def eff(st):
            ell = st["ell"]
            cnt = st.get("cnt", torch.zeros(ell.shape[0]))
            b = torch.where(cnt < mm, torch.full_like(cnt, 8.0), torch.zeros_like(cnt))
            return ell + F.pad(b[:, None], (0, ell.shape[1] - 1))
        m.eff = eff


def main():
    out, N = sys.argv[1], int(sys.argv[2]) if len(sys.argv) > 2 else 60
    POL = [("auto", None), ("oracle", None), ("const", 0.0), ("const", 2.0), ("const", 4.0), ("const", 8.0),
           ("first", 1), ("first", 2), ("first", 3)]
    L = [f"Phase 9 boundary-free policy bound (exploratory; development worlds var-dev; N = {N} per held-out class; U networks; unannounced).",
         "Same-world 48-task history. Columns: first contact e(1-3), e(1-10) | within family n_t = 4 e(1-3), n_t = 12 e(1-3)."]
    e13 = lambda x: x[:, 1:4].mean().item()
    e110 = lambda x: x[:, 1:11].mean().item()
    for s in (0, 1, 2):
        m = M9.build(f"p9-U-{s}").eval()
        m.load_state_dict(torch.load(f"{R9}/train/U_{s}/step_005000.pt", weights_only=True))
        L.append(f"\n== U seed {s}")
        for pol in POL:
            set_policy(m, pol if pol[0] != "oracle" else ("auto", None))
            res = {}
            for cls in W.HELD:
                full = V.cross_streams_var(cls, N, tag="var-dev")
                for i in range(0, N, C.CH):
                    t = {k: (v[i:i + C.CH] if torch.is_tensor(v) else v) for k, v in full.items()}
                    z = torch.zeros(len(t["xn"]), E.NPOS, dtype=torch.bool)
                    R = t["R_genuine"] if pol[0] == "oracle" else z
                    with torch.no_grad():
                        st = E.history(m, t, "yp_same", 0.0, R)
                        E.targets(m, st, t, 0.0, res, "p", R)
            r = {k: torch.cat(v) for k, v in res.items()}
            name = pol[0] if pol[1] is None else f"{pol[0]} {pol[1]:g}"
            L.append(f"  {name:10s} {e13(r['p/n0']):.3f} {e110(r['p/n0']):.3f} | {e13(r['p/n4']):.3f} {e13(r['p/n12']):.3f}")
            print(L[-1], flush=True)
        set_policy(m, ("auto", None))
    open(out, "w").write("\n".join(L) + "\n")


if __name__ == "__main__":
    torch.set_num_threads(1)
    main()
