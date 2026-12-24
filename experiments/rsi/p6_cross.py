"""Phase 6 paired cross-family evaluation in world streams, with adapter subspace capture and state swap / reset interventions.

Streams: p6_tasks.cross_streams (held-out classes quad, bump, abs, sine-two; one world per stream, r = 1 or 2). For every stream the
target tasks and probe observations are identical in every condition; the prefix (48 tasks of training classes, runs of 4) has
identical inputs, families, weights and noise in both worlds, and only its world differs.

Conditions (unflushed, the Phase 5 protocol):
  P0        fresh: no prefix
  same12    last 12 prefix tasks, world of the target
  same48    all 48 prefix tasks, world of the target
  diff48    all 48 prefix tasks, an independent world (same r)
Interventions after the 48-task prefix (no training). The pending end-of-task write is applied first ("flush"), so every intervention
is compared with the same flushed state without it:
  fsame48   flushed same-world state                fdiff48   flushed different-world state
  swapA     same-world state, adapters (A, B) from the different-world state   -> removes the world's representation only
  keepA     different-world state, adapters from the same-world state          -> keeps only the world's representation
  resetA    same-world state, adapters reset to their lifetime-start values
  swapMu    same-world state, slot means mu from the different-world state       -> removes accumulated function knowledge
  swapSig   same-world state, slot prior covariances Sig from the different world -> removes the learned learning-rule metric
  swapN     same-world state, counts, ages and sticky weights from the different world -> removes the learned rates / allocation
  (the lifetime state is exactly A, B, mu, Sig, n, age, logpi, N and the task id, so keepA = everything except the adapters swapped)
Then n_t = 0, 4 or 12 target tasks are read, then the probe (errors after 0..10 examples, / D).

Adapter subspace capture (after the flushed prefix): for each slot j, dW_j = A_j B_j^T - A0_j B0_j^T (change of the backbone's input
weights since the lifetime start). capture = sum_j |dW_j U|^2 / sum_j |dW_j|^2 (energy inside the target's subspace; isotropic
chance = r / D, 0.375 on average). Reported for the same-world prefix against U, the different-world prefix against U (control,
expected chance) and against its own world U2 (expected like same-world).

Output "cross:<cls>/<ann>/<cond>/n<n_t>" -> err [N, 11]; "cap:<cls>/<ann>/<same|diff|diffU2>" -> [N]; "dWnorm:..." -> [N].
Usage: RSI_OUT=<p4 dir> .venv/bin/python p6_cross.py ARCH WEIGHTS OUT.pt [N]
"""
import os
import sys

import torch

import p6_tasks as W
from p4_eval import learn, read
from p4_train import build

NTS, CH = (0, 4, 12), 150
LIFE_AB = ("A", "B")
SWAPS = {"swapMu": ("mu",), "swapSig": ("Sig",), "swapN": ("n", "age", "logpi")}


def flush(m, st):
    st = dict(st, **m.close(st))
    st["on"] = torch.zeros_like(st["on"])
    return st


def dW(m, st):
    A0, B0 = m.A0[None], m.B0[None]
    return st["A"] @ st["B"].mT - A0 @ B0.mT                            # [Bt, M, HID, D]


def capture(m, st, U):
    d = dW(m, st)
    tot = d.square().sum((1, 2, 3))
    inside = (d @ U[:, None]).square().sum((1, 2, 3))
    return inside / tot.clamp(min=1e-12), tot.sqrt()


def prefix(m, t, P, yk, use):
    st = None
    lo = W.PMAX - P
    for j in range(lo, W.PMAX):
        mark = 1.0 if j == lo else t["marks"][j]
        st = read(m, st, t["xp"][:, j], t[yk][:, j], t["ids"][:, j], mark * use, use)
    return st


def targets(m, st, t, use, out, key):
    """Read target tasks; record the probe at n_t in NTS."""
    for n_t in range(W.NMAX + 1):
        if n_t in NTS:
            mk = use if n_t == 0 else 0.0
            out.setdefault(f"{key}/n{n_t}", []).append(learn(m, st, t["xn"], t["yn"], t["xq"], t["yq"], t["ids"][:, -1], mk, use))
        if n_t < W.NMAX:
            mark = 1.0 if (n_t == 0 and st is None) else t["marks"][W.PMAX + n_t]
            st = read(m, st, t["xt"][:, n_t], t["yt"][:, n_t], t["ids"][:, W.PMAX + n_t], mark * use, use)


def mix(a, b, keys):
    """State a with the lifetime entries `keys` taken from b."""
    return dict(a, **{k: b[k] for k in keys})


@torch.no_grad()
def evaluate(m, N):
    res = {}
    has_adapter = m.mode in ("om", "bank", "bank1")
    for cls in W.HELD:
        full = W.cross_streams(cls, N)
        for use in (1.0, 0.0):
            ann = "announced" if use else "unannounced"
            out, caps = {}, {}
            for i in range(0, N, CH):
                t = {k: (v[i:i + CH] if torch.is_tensor(v) else v) for k, v in full.items()}
                pre = f"cross:{cls}/{ann}"
                targets(m, None, t, use, out, f"{pre}/P0")
                targets(m, prefix(m, t, 12, "yp_same", use), t, use, out, f"{pre}/same12")
                s48 = prefix(m, t, 48, "yp_same", use)
                d48 = prefix(m, t, 48, "yp_diff", use)
                targets(m, s48, t, use, out, f"{pre}/same48")
                targets(m, d48, t, use, out, f"{pre}/diff48")
                fs, fd = flush(m, s48), flush(m, d48)
                init = m.init_state(len(t["xn"]))
                for name, st in (("fsame48", fs), ("fdiff48", fd), ("swapA", mix(fs, fd, LIFE_AB)), ("keepA", mix(fd, fs, LIFE_AB)),
                                 ("resetA", mix(fs, init, LIFE_AB)), *[(k, mix(fs, fd, v)) for k, v in SWAPS.items()]):
                    targets(m, st, t, use, out, f"{pre}/{name}")
                for name, st, U in (("same", fs, t["U"]), ("diff", fd, t["U"]), ("diffU2", fd, t["U2"])):
                    c, nrm = capture(m, st, U)
                    caps.setdefault(f"cap:{cls}/{ann}/{name}", []).append(c)
                    caps.setdefault(f"dWnorm:{cls}/{ann}/{name}", []).append(nrm)
            for k, v in list(out.items()) + list(caps.items()):
                res[k] = torch.cat(v)
            e = lambda k: res[k][:, 1:4].mean().item()
            print(cls, ann, {c: round(e(f"cross:{cls}/{ann}/{c}/n0"), 3) for c in ("P0", "same12", "same48", "diff48", "swapA", "keepA", "resetA", "swapMu", "swapSig", "swapN")},
                  "cap same/diff/diffU2", [round(res[f"cap:{cls}/{ann}/{n}"].mean().item(), 3) for n in ("same", "diff", "diffU2")],
                  "adapter" if has_adapter else "no adapter writes", flush=True)
        res[f"r:{cls}"] = full["r"]
    return res


if __name__ == "__main__":
    torch.set_num_threads(1)
    arch, weights, out = sys.argv[1], sys.argv[2], sys.argv[3]
    N = int(sys.argv[4]) if len(sys.argv) > 4 else 300
    m = build(arch).eval()
    m.load_state_dict(torch.load(weights, weights_only=True))
    res = evaluate(m, N)
    res["meta"] = dict(arch=arch, weights=weights, N=N, NTS=NTS, held=W.HELD, pmax=W.PMAX)
    os.makedirs(os.path.dirname(out), exist_ok=True)
    torch.save(res, out + ".tmp")
    os.replace(out + ".tmp", out)
    print("done", arch)
