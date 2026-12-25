"""Phase 9 explanatory diagnostic (added AFTER the Branch A result; evaluation only; development worlds var-dev, never a test set).
Question: why does the learned gate never open the fresh path on an unseen family? Records, at the probe of the first target task
after a 48-task same-world history (auto schedule, unannounced), before each prediction (k = 0..10 examples read):
  pre  = ell[fresh] - logsumexp(ell[slots])  the fresh path's log-odds against the bank BEFORE the gate (prior + evidence)
  gb   = the gate's offset b (LG: the learned output; U: 0)
  w    = the fresh path's weight after the gate (what the prediction uses)
and d w / d b = w (1 - w) at the mean, which bounds the gradient the gate receives through the mixture.
Usage: RSI_OUT=<p4 dir> .venv/bin/python p9_diag_gate.py OUT.txt [N]
"""
import sys

import torch

import p6_cross as C
import p6_tasks as W
import p8b_eval as E
import p8b_tasks as V
import p9_model as M9
from p4_eval import tok

R9 = "../../results/rsi/p9"


@torch.no_grad()
def trace(m, st, t):
    xn, yn, ids = t["xn"], t["yn"], t["ids"][:, -1]
    Bt = len(xn)
    z = torch.zeros(Bt)
    s0 = dict(st, **m.close(st))
    s0.update(m.begin(s0, z, z))
    rows = []
    for k in range(0, xn.shape[1] + 1):
        if k == 0:
            sk = s0
        else:
            d = tok(xn[:, :k], yn[:, :k], ids[:, None], 0.0, 0.0, 0.0)
            sk = m(d, d.new_zeros(Bt, k + 1, 1, d.shape[-1]), st)[1]
        ell = sk["ell"]
        pre = ell[:, 0] - torch.logsumexp(ell[:, 1:], 1)
        gb = sk.get("gb", z)
        w = torch.softmax(m.eff(sk), 1)[:, 0]
        rows.append(torch.stack([pre, gb, w, w * (1 - w)], 1))
    return torch.stack(rows, 1)  # [Bt, 11, 4]


def main():
    out, N = sys.argv[1], int(sys.argv[2]) if len(sys.argv) > 2 else 60
    L = ["Phase 9 gate diagnostic (added after the result; development worlds var-dev; N = %d per held-out class)" % N,
         "First target task after a 48-task same-world history, auto schedule, unannounced. Means over streams and classes.",
         "k = examples read: 0 1 2 3 5 10"]
    KS = (0, 1, 2, 3, 5, 10)
    for arch, s in [(a, s) for s in (0, 1, 2) for a in ("U", "LG")]:
        m = M9.build(f"p9-{arch}-{s}").eval()
        m.load_state_dict(torch.load(f"{R9}/train/{arch}_{s}/step_005000.pt", weights_only=True))
        acc = []
        for cls in W.HELD:
            full = V.cross_streams_var(cls, N, tag="var-dev")
            for i in range(0, N, C.CH):
                t = {k: (v[i:i + C.CH] if torch.is_tensor(v) else v) for k, v in full.items()}
                z = torch.zeros(len(t["xn"]), E.NPOS, dtype=torch.bool)
                st = E.history(m, t, "yp_same", 0.0, z)
                acc.append(trace(m, E.entry_state(m, st, z), t))
        a = torch.cat(acc)
        f = lambda j: " ".join(f"{a[:, k, j].mean():+.2f}" for k in KS)
        L.append(f"{arch}_{s}: pre-gate fresh log-odds {f(0)} | gate b {f(1)} | fresh weight {f(2)} | w(1-w) {f(3)}"
                 f" | median pre-gate at k=0 {a[:, 0, 0].median():+.1f}, 10th pct {a[:, 0, 0].quantile(0.1):+.1f}")
        print(L[-1], flush=True)
    open(out, "w").write("\n".join(L) + "\n")


if __name__ == "__main__":
    torch.set_num_threads(1)
    main()
