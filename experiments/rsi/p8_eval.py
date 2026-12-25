"""Phase 8 Option A (research/rsi_phase8_plan.md): evaluation only, existing Phase 7 checkpoints, three lifetime conditions.

  normal  the bank is active throughout (the Phase 7 evaluation: p6_cross.prefix / targets, unchanged code path)
  entry   the bank is active during the 48-task history and reset to its lifetime-initial values once, on entering the held-out
          family; Q, Macc and the task count N are carried; the bank is active again from then on
  off     the bank is reset to its lifetime-initial values at the start of every task of the whole lifetime (history and target
          family); Q, Macc and N are carried. The bank never carries anything, so Q is constructed without it.
"Bank" = the lifetime entries A, B, mu, Sig, n, age, logpi. No parameter is changed and no gradient step is taken.

For every condition c and history h in P0 (none), same48, diff48: the probe after n_t = 0, 4, 12 target-family tasks,
errors after 0..10 probe examples / D -> "p8:<cls>/<ann>/<c>/<h>/n<n_t>" [N, 11].
At n_t = 0 also fsame48, fdiff48 (flushed) and swapQ (Q, Macc from the different-world state) -> ".../<c>/swapQ/n0" etc.
Macc capture of the history's written content: "qcap:<cls>/<ann>/<c>/<same|diff>" [N] (c = normal covers entry: same history).

Usage: RSI_OUT=<p4 dir> RSI_CROSS_TAG=<tag> .venv/bin/python p8_eval.py ARCH WEIGHTS OUT.pt [N] [CLASSES comma-separated]
"""
import os
import sys

import torch

import p6_cross as C
import p6_tasks as W
import p7_model as Q7
from p4_eval import learn, read

BANK = ("A", "B", "mu", "Sig", "n", "age", "logpi")
NTS = C.NTS


def reset_bank(m, st):
    init = m.init_state(len(st["on"]))
    return dict(st, **{k: init[k] for k in BANK})


def prefix_off(m, t, P, yk, use, reset=True):
    """p6_cross.prefix with the bank reset before every task (reset=False: flush only, must reproduce p6_cross.prefix)."""
    st, lo = None, W.PMAX - P
    for j in range(lo, W.PMAX):
        mark = 1.0 if j == lo else t["marks"][j]
        if st is not None:
            st = C.flush(m, st)
            st = reset_bank(m, st) if reset else st
        st = read(m, st, t["xp"][:, j], t[yk][:, j], t["ids"][:, j], mark * use, use)
    return st


def targets_off(m, st, t, use, out, key, reset=True):
    """p6_cross.targets with the bank reset before every target task and before the probe."""
    fresh = st is None
    for n_t in range(W.NMAX + 1):
        if st is not None:
            st = C.flush(m, st)
            st = reset_bank(m, st) if reset else st
        if n_t in NTS:
            mk = use if n_t == 0 else 0.0
            out.setdefault(f"{key}/n{n_t}", []).append(learn(m, st, t["xn"], t["yn"], t["xq"], t["yq"], t["ids"][:, -1], mk, use))
        if n_t < W.NMAX:
            mark = 1.0 if (n_t == 0 and fresh) else t["marks"][W.PMAX + n_t]
            st = read(m, st, t["xt"][:, n_t], t["yt"][:, n_t], t["ids"][:, W.PMAX + n_t], mark * use, use)


@torch.no_grad()
def evaluate(m, N, classes=None):
    res = {}
    hasq = isinstance(m, Q7.MultiQ)
    for cls in (classes or W.HELD):
        full = W.cross_streams(cls, N)
        for use in (1.0, 0.0):
            ann = "announced" if use else "unannounced"
            out, caps = {}, {}
            pre = f"p8:{cls}/{ann}"
            for i in range(0, N, C.CH):
                t = {k: (v[i:i + C.CH] if torch.is_tensor(v) else v) for k, v in full.items()}
                probe0 = lambda st, key: out.setdefault(key, []).append(
                    learn(m, st, t["xn"], t["yn"], t["xq"], t["yq"], t["ids"][:, -1], use, use))
                # ---- histories: bank active (normal, entry) and bank off
                s48, d48 = C.prefix(m, t, 48, "yp_same", use), C.prefix(m, t, 48, "yp_diff", use)
                so48, do48 = prefix_off(m, t, 48, "yp_same", use), prefix_off(m, t, 48, "yp_diff", use)
                fs, fd = C.flush(m, s48), C.flush(m, d48)
                es, ed = reset_bank(m, fs), reset_bank(m, fd)                       # entry: bank reset once, Q carried
                os_, od = reset_bank(m, C.flush(m, so48)), reset_bank(m, C.flush(m, do48))
                # ---- normal
                C.targets(m, None, t, use, out, f"{pre}/normal/P0")
                C.targets(m, s48, t, use, out, f"{pre}/normal/same48")
                C.targets(m, d48, t, use, out, f"{pre}/normal/diff48")
                # ---- entry (no history: identical to normal P0 by definition, stored again so every condition is self-contained)
                C.targets(m, None, t, use, out, f"{pre}/entry/P0")
                C.targets(m, es, t, use, out, f"{pre}/entry/same48")
                C.targets(m, ed, t, use, out, f"{pre}/entry/diff48")
                # ---- off
                targets_off(m, None, t, use, out, f"{pre}/off/P0")
                targets_off(m, so48, t, use, out, f"{pre}/off/same48")
                targets_off(m, do48, t, use, out, f"{pre}/off/diff48")
                # ---- flushed states and the Q swap at n_t = 0
                for c, (a, b) in (("normal", (fs, fd)), ("entry", (es, ed)), ("off", (os_, od))):
                    probe0(a, f"{pre}/{c}/fsame48/n0"), probe0(b, f"{pre}/{c}/fdiff48/n0")
                    if hasq:
                        probe0(C.mix(a, b, ("Q", "Macc")), f"{pre}/{c}/swapQ/n0")
                if hasq:
                    for c, (a, b) in (("normal", (fs, fd)), ("off", (os_, od))):
                        caps.setdefault(f"qcap:{cls}/{ann}/{c}/same", []).append(Q7.q_capture(a, t["U"]))
                        caps.setdefault(f"qcap:{cls}/{ann}/{c}/diff", []).append(Q7.q_capture(b, t["U"]))
            for k, v in list(out.items()) + list(caps.items()):
                res[k] = torch.cat(v)
            e = lambda k: res[f"{pre}/{k}"][:, 1:4].mean().item()
            print(cls, ann, {f"{c}/{h}": round(e(f"{c}/{h}/n0"), 3) for c in ("normal", "entry", "off") for h in ("P0", "same48", "diff48")}, flush=True)
    return res


if __name__ == "__main__":
    torch.set_num_threads(1)
    arch, weights, out = sys.argv[1], sys.argv[2], sys.argv[3]
    N = int(sys.argv[4]) if len(sys.argv) > 4 else 300
    classes = sys.argv[5].split(",") if len(sys.argv) > 5 else None
    m = Q7.build(arch).eval()
    m.load_state_dict(torch.load(weights, weights_only=True))
    res = evaluate(m, N, classes)
    res["meta"] = dict(arch=arch, weights=weights, N=N, tag=W.CROSS_TAG, bank=BANK)
    os.makedirs(os.path.dirname(os.path.abspath(out)), exist_ok=True)
    torch.save(res, out + ".tmp")
    os.replace(out + ".tmp", out)
    print("done", arch)
