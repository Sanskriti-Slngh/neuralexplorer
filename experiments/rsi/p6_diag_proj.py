"""Phase 6 diagnostic (evaluation only, no training): ceiling for "a prior that acts on the input before the nonlinearity".
The target-task inputs (xt, xn, xq) are replaced by P x, with P = U Uᵀ of the target's own world. Targets depend on x only through
P x (validity test 2a), so labels are unchanged. P0 under projection = the trained learner given the true subspace for free.
The prefix is unchanged. Caveat: projected inputs have a smaller norm than the training inputs (distribution shift).
usage: p6_diag_proj.py ARCH WEIGHTS OUT.pt [N]
"""
import os, sys, torch
import p6_tasks as W
_cs = W.cross_streams


def cross_streams_proj(kind, N, r=None):
    s = _cs(kind, N, r)
    Pm = W.proj(s["U"])
    for k in ("xt", "xn", "xq"):
        s[k] = W.project(s[k], Pm)
    return s


W.cross_streams = cross_streams_proj

if __name__ == "__main__":
    import p6_cross as C
    torch.set_num_threads(1)
    arch, weights, out = sys.argv[1], sys.argv[2], sys.argv[3]
    N = int(sys.argv[4]) if len(sys.argv) > 4 else 300
    m = C.build(arch).eval()
    m.load_state_dict(torch.load(weights, weights_only=True))
    res = C.evaluate(m, N)
    res["meta"] = dict(arch=arch, weights=weights, N=N, held=W.HELD, diagnostic="target inputs projected onto U")
    os.makedirs(os.path.dirname(out), exist_ok=True)
    torch.save(res, out)
    print("done")
