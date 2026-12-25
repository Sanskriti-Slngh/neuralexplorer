"""Phase 8b (research/rsi_phase8b_plan.md): evaluation only, existing Phase 7 checkpoints.

A single schedule-based harness: the bank (A, B, mu, Sig, n, age, logpi) is reset before lifetime position p in the streams where
R[:, p] is true (p = 0..47 history tasks, 48..59 target tasks; the probe after n_t target tasks shares position 48 + n_t, up to 60).
Q, Macc and N are always carried. No parameter changes, no gradient step.

MAIN (original streams, p6_tasks.cross_streams): conditions
  normal  R = 0                  entry  R = 1 at p = 48 only          off  R = 1 everywhere
  marked  R = the stream's own family-start marks x announcement (history family starts and the target entry); unannounced -> R = 0
-> "p8:<cls>/<ann>/<cond>/<P0|same48|diff48>/n<n_t>" [N, 11], flushed-state probes and swapQ at n0, Macc capture. Keys as p8_eval.
DIAG (variable family lengths, p8b_tasks.cross_streams_var): schedules none / genuine / periodic / random
-> "p8d:<cls>/<ann>/<sched>/<P0|same48|diff48>/n<n_t>" [N, 11].

Usage: RSI_OUT=<p4 dir> RSI_CROSS_TAG=<tag> .venv/bin/python p8b_eval.py main|diag ARCH WEIGHTS OUT.pt [N] [CLASSES] [VAR_TAG]
"""
import os
import sys

import torch

import p6_cross as C
import p6_tasks as W
import p7_model as Q7
import p8b_tasks as V
from p4_eval import learn, read

BANK = ("A", "B", "mu", "Sig", "n", "age", "logpi")
NTS = C.NTS
NPOS = W.PMAX + W.NMAX + 1     # reset positions 0..60 (the probe after the 12th target task is at 60)


def reset_mask(m, st, mask):
    if not bool(mask.any()):
        return st
    init = m.init_state(len(st["on"]))
    out = dict(st)
    for k in BANK:
        v = st[k]
        out[k] = torch.where(mask.view(-1, *[1] * (v.dim() - 1)), init[k], v)
    return out


def history(m, t, yk, use, R):
    """48-task history with resets R [Bt, 61] (positions 0..47 used). Returns the unflushed state after the last task."""
    st = None
    mk = t["marks"]
    for j in range(W.PMAX):
        if st is not None:
            st = reset_mask(m, C.flush(m, st), R[:, j])
        mark = torch.ones(len(R)) if j == 0 else mk[:, j]
        st = read(m, st, t["xp"][:, j], t[yk][:, j], t["ids"][:, j], (mark * use)[:, None], use)
    return st


def targets(m, st, t, use, out, key, R):
    """p6_cross.targets with resets R at positions 48..59 (before the probe at n_t and before target task n_t), p = 48 + n_t."""
    mk = t["marks"]
    for n_t in range(W.NMAX + 1):
        p = W.PMAX + n_t
        if st is not None:
            st = reset_mask(m, C.flush(m, st), R[:, p])
        if n_t in NTS:
            out.setdefault(f"{key}/n{n_t}", []).append(
                learn(m, st, t["xn"], t["yn"], t["xq"], t["yq"], t["ids"][:, -1], use if n_t == 0 else 0.0, use))
        if n_t < W.NMAX:
            mark = torch.ones(len(R)) if (n_t == 0 and st is None) else mk[:, p]
            st = read(m, st, t["xt"][:, n_t], t["yt"][:, n_t], t["ids"][:, p], (mark * use)[:, None], use)


def entry_state(m, st, R):
    """The state the probe at n_t = 0 starts from: flushed history, reset where R[:, 48]."""
    return reset_mask(m, C.flush(m, st), R[:, W.PMAX])


def as_tensor_marks(t, Bt):
    mk = t["marks"]
    mk = mk if torch.is_tensor(mk) else torch.tensor(mk, dtype=torch.float)[None].expand(Bt, -1).clone()
    return torch.cat([mk, torch.zeros(Bt, NPOS - mk.shape[1])], 1) if mk.shape[1] < NPOS else mk


@torch.no_grad()
def evaluate_main(m, N, classes=None):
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
                Bt = len(t["xn"])
                t["marks"] = as_tensor_marks(t, Bt)
                z = torch.zeros(Bt, NPOS, dtype=torch.bool)
                ent = z.clone(); ent[:, W.PMAX] = True
                mark_R = (t["marks"] * use).bool().clone(); mark_R[:, 0] = False
                RS = {"normal": z, "entry": ent, "off": ~z, "marked": mark_R}
                probe0 = lambda st, key: out.setdefault(key, []).append(
                    learn(m, st, t["xn"], t["yn"], t["xq"], t["yq"], t["ids"][:, -1], use, use))
                for c, R in RS.items():
                    hs, hd = history(m, t, "yp_same", use, R), history(m, t, "yp_diff", use, R)
                    targets(m, None, t, use, out, f"{pre}/{c}/P0", R)
                    targets(m, hs, t, use, out, f"{pre}/{c}/same48", R)
                    targets(m, hd, t, use, out, f"{pre}/{c}/diff48", R)
                    a, b = entry_state(m, hs, R), entry_state(m, hd, R)
                    probe0(a, f"{pre}/{c}/fsame48/n0"), probe0(b, f"{pre}/{c}/fdiff48/n0")
                    if hasq:
                        probe0(C.mix(a, b, ("Q", "Macc")), f"{pre}/{c}/swapQ/n0")
                        caps.setdefault(f"qcap:{cls}/{ann}/{c}/same", []).append(Q7.q_capture(a, t["U"]))
                        caps.setdefault(f"qcap:{cls}/{ann}/{c}/diff", []).append(Q7.q_capture(b, t["U"]))
            for k, v in list(out.items()) + list(caps.items()):
                res[k] = torch.cat(v)
            e = lambda k: res[f"{pre}/{k}"][:, 1:4].mean().item()
            print(cls, ann, {f"{c}/{h}": round(e(f"{c}/{h}/n0"), 3) for c in RS for h in ("P0", "same48")}, flush=True)
    return res


@torch.no_grad()
def evaluate_diag(m, N, classes=None, tag="var9"):
    res = {}
    for cls in (classes or W.HELD):
        full = V.cross_streams_var(cls, N, tag=tag)
        for k in ("R_genuine", "R_periodic", "R_random"):
            res[f"sched:{cls}/{k}"] = full[k]
        res[f"famlen:{cls}"] = full["fam_len"]
        for use in (1.0, 0.0):
            ann = "announced" if use else "unannounced"
            out = {}
            pre = f"p8d:{cls}/{ann}"
            for i in range(0, N, C.CH):
                t = {k: (v[i:i + C.CH] if torch.is_tensor(v) else v) for k, v in full.items()}
                Bt = len(t["xn"])
                RS = {"none": torch.zeros(Bt, NPOS, dtype=torch.bool), "genuine": t["R_genuine"], "periodic": t["R_periodic"], "random": t["R_random"]}
                for c, R in RS.items():
                    targets(m, None, t, use, out, f"{pre}/{c}/P0", R)
                    targets(m, history(m, t, "yp_same", use, R), t, use, out, f"{pre}/{c}/same48", R)
                    targets(m, history(m, t, "yp_diff", use, R), t, use, out, f"{pre}/{c}/diff48", R)
            for k, v in out.items():
                res[k] = torch.cat(v)
            e = lambda k: res[f"{pre}/{k}"][:, 1:4].mean().item()
            print(cls, ann, {f"{c}/{h}/n{n}": round(e(f"{c}/{h}/n{n}"), 3) for c in RS for h in ("same48",) for n in (0, 12)}, flush=True)
    return res


if __name__ == "__main__":
    torch.set_num_threads(1)
    mode, arch, weights, out = sys.argv[1:5]
    N = int(sys.argv[5]) if len(sys.argv) > 5 else 300
    classes = sys.argv[6].split(",") if len(sys.argv) > 6 and sys.argv[6] != "-" else None
    vtag = sys.argv[7] if len(sys.argv) > 7 else "var9"
    m = Q7.build(arch).eval()
    m.load_state_dict(torch.load(weights, weights_only=True))
    res = evaluate_main(m, N, classes) if mode == "main" else evaluate_diag(m, N, classes, vtag)
    res["meta"] = dict(mode=mode, arch=arch, weights=weights, N=N, tag=W.CROSS_TAG, var_tag=vtag if mode == "diag" else None, bank=BANK)
    os.makedirs(os.path.dirname(os.path.abspath(out)), exist_ok=True)
    torch.save(res, out + ".tmp")
    os.replace(out + ".tmp", out)
    print("done", mode, arch)
