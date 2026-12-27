"""Phase 4 evaluation of one model on fixed test sets (identical targets for every model).

Usage: RSI_OUT=<p4 dir> .venv/bin/python p4_eval.py ARCH WEIGHTS OUT.pt [dev|final] [N]
Records, per stream, the error after 0..10 examples of the probe task (16 query points, error / D):
  within:<kind>   after 0, 1, 2, 4, 8, 12 tasks of the family                      -> "err" [N, 6, 11]
                  matched probe (fresh vs experienced memory, same leftover error)  -> "probe" [N, 11] (experienced, shifted)
                  exact swap for split-memory models (knowledge K x strategy S)     -> "swap" {K/S: [N, 11]}
  switch:<old>/<new>/<announced|unannounced>  after 0 and 8 tasks of an old family -> "err" [N, 2, 11]
"dev" evaluates training and development kinds; "final" evaluates only the untouched final kinds (run once, at the very end).
"""
import os
import sys

import torch

import p4_tasks as T
from p2_tasks import D, ERR_NORM
from p2_tasks import tokens as tok
from p4_train import build

POINTS = (0, 1, 2, 4, 8, 12)
OLD = ("relu", "tree", "sine")
CH = 250


def read(m, st, x, y, ids, mark, use):
    d = tok(x, y, ids[:, None], mark, use, 0.0)
    return m(d, d.new_zeros(len(x), x.shape[1] + 1, 1, d.shape[-1]), st)[1]


def start(m, st, pts, ids, mark, use):
    q = tok(pts, None, ids[:, None], mark, use, 0.0)[:, None]
    return m(q.new_zeros(len(pts), 0, q.shape[-1]), q, st)[0][:, 0]


def learn(m, st, xn, yn, xq, yq, ids, mark, use, target=None):
    """Errors after 0..LONG examples on the query points. target = (state, mark): matched probe (shift y by the difference
    between this learner's and the target's starting predictions)."""
    if target is not None:
        pts = torch.cat([xn, xq], 1)
        sh = start(m, st, pts, ids, mark, use) - start(m, target[0], pts, ids, target[1], use)
        yn, yq = yn + sh[:, :xn.shape[1]], yq + sh[:, xn.shape[1]:]
    q = tok(xq, None, ids[:, None], mark, use, 0.0)[:, None].expand(-1, T.LONG + 1, -1, -1)
    p = m(tok(xn, yn, ids[:, None], mark, use, 0.0), q, st)[0]
    return (p - yq[:, None]).square().mean(2) / ERR_NORM


def history(m, t, n_keep, marks, use):
    n, out, st = len(t["x"]), {}, None
    for i in range(max(n_keep) + 1):
        if i in n_keep:
            out[i] = st
        if i < max(n_keep):
            st = read(m, st, t["x"][:, i], t["y"][:, i], t["ids"][:, i], marks[i] * use, use)
    return out


def swap_states(m, A, B):
    """Knowledge from A, strategy from B (both closed). Split (Phase 3 model): K = mu; S = (Sf, Ss, n, N).
    Multi: K = slot means; S = slots' adapters, covariances, counts, ages and sticky weights."""
    if hasattr(m, "rls"):
        z = torch.zeros(len(A["on"]))
        fa, fb = m.close(A, z), m.close(B, z)
        return dict(B, on=torch.zeros_like(B["on"]), mu=fa["mu"], Sf=fb["Sf"], Ss=fb["Ss"], n=fb["n"], N=fb["N"])
    fa, fb = m.close(A), m.close(B)
    life = dict(B, **fb)
    life["mu"] = fa["mu"]
    return dict(life, on=torch.zeros_like(B["on"]))


def slot_swap(m, exp, fresh, j):
    """Fresh strategy except slot j, which comes from the experienced lifetime; knowledge (slot means) experienced."""
    s = swap_states(m, exp, fresh)
    fe = m.close(exp)
    for k in ("A", "B", "Sig", "n", "age"):
        v = s[k].clone()
        v[:, j] = fe[k][:, j]
        s[k] = v
    return s


@torch.no_grad()
def evaluate(m, which, N, split_memory):
    res = {}
    kinds = T.TRAIN + T.DEV if which == "dev" else T.FINAL
    for kind in kinds:
        full = T.test_within(kind, N)
        parts = []
        for i in range(0, N, CH):
            t = {k: (v[i:i + CH] if torch.is_tensor(v) else v) for k, v in full.items() if k not in ("S", "a", "which")}
            n = len(t["x"])
            ids = t["ids"][:, T.N_HIST]
            marks = [1.0] + [0.0] * T.N_HIST
            st = history(m, t, set(POINTS), marks, 1.0)
            go = lambda s, mk, tg=None: learn(m, s, t["xn"], t["yn"], t["xq"], t["yq"], ids, mk, 1.0, tg)
            err = torch.stack([go(st[p], float(p == 0)) for p in POINTS], 1)
            # matched probe: the EXPERIENCED learner on a task shifted so it starts with the FRESH learner's leftover error
            out = {"err": err, "probe": go(st[12], 0.0, (st[0], 1.0))}
            if split_memory and st[12] is not None:
                fresh = m.init_state(n)
                if not hasattr(m, "rls"):
                    fresh.update(m.begin(fresh, torch.zeros(n), torch.zeros(n)))
                for kn, K in (("Kfresh", fresh), ("Kexp", st[12])):
                    for sn, S in (("Sfresh", fresh), ("Sexp", st[12])):
                        out[f"{kn}/{sn}"] = go(swap_states(m, K, S), 0.0)
                if hasattr(m, "M") and m.M > 1:  # one slot at a time: fresh bank plus experienced slot j, experienced knowledge
                    for j in range(m.M):
                        out[f"slot{j}"] = go(slot_swap(m, st[12], fresh, j), 0.0)
            parts.append(out)
        res[f"within:{kind}"] = {k: torch.cat([p[k] for p in parts]) for k in parts[0]}
        if which == "dev" and kind in T.DEV:
            for old in OLD:
                full_s = T.test_switch(old, kind, N)
                for use in (1.0, 0.0):
                    parts = []
                    for i in range(0, N, CH):
                        t = {k: (v[i:i + CH] if torch.is_tensor(v) else v) for k, v in full_s.items() if k not in ("S", "a", "which")}
                        st = history(m, t, {0, T.N_OLD}, [1.0] + [0.0] * T.N_OLD, use)
                        ids = t["ids"][:, T.N_OLD]
                        parts.append(torch.stack([learn(m, st[p], t["xn"], t["yn"], t["xq"], t["yq"], ids, use, use) for p in (0, T.N_OLD)], 1))
                    res[f"switch:{old}/{kind}/{'announced' if use else 'unannounced'}"] = {"err": torch.cat(parts)}
    return res


def main():
    torch.set_num_threads(1)
    arch, weights, out = sys.argv[1], sys.argv[2], sys.argv[3]
    which = sys.argv[4] if len(sys.argv) > 4 else "dev"
    N = int(sys.argv[5]) if len(sys.argv) > 5 else 1000
    m = build(arch).eval()
    if weights != "none":
        m.load_state_dict(torch.load(weights, weights_only=True))
    split_memory = arch.startswith(("p3-full", "p4-"))
    res = evaluate(m, which, N, split_memory)
    torch.save(res, out + ".tmp")
    os.replace(out + ".tmp", out)
    print("done", arch, which)


if __name__ == "__main__":
    main()
