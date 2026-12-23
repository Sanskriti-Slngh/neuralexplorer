"""Phase 5 Part 1: long-horizon evaluation of trained models (no training). Training and development kinds only.

Usage: RSI_OUT=<p4 dir> .venv/bin/python p5_eval.py ARCH WEIGHTS OUT.pt [N_WITHIN [N_OTHER [DIAG]]]  (DIAG: see diagnostics())
Records (error after 0..10 examples of a probe task on 16 query points, error / D, as p4_eval):
  within:<kind>     after n = 0, 1, 4, 8, 12, 25, 50, 100 tasks of one family (5 examples each)           "err" [N, 8, 11]
  switch:<old>/<new>/<announced|unannounced>   probe of a new family after n_old = 0, 4, 12, 50, 100 old tasks  "err" [N, 5, 11]
  life:<kind>/P<P>/n<n>   P tasks of switching training families, then n of the target family (lifetime vs exposure)
  zs:<kind>         zero-shot function drift: RMS change of the 0-example prediction for a new task of the family, against n = 0
  write:<kind>      Multi models: per task end, mean over streams of slot use, resets, adapter change in place and drift from the
                    initial slots (|.| / |W|), feature change on fixed inputs, and state ranges (N, counts, min eig of Sig, NaN)
Transformer (no "close"): up to 12 tasks it reads the whole history (its training length); beyond, only the last 12 tasks
("window"; ids reused beyond 23 tasks would merge tasks in its attention). Diagnostics "within_full:<kind>": the full context at
16 and 20 tasks (length extrapolation, distinct ids) and 25 and 50 tasks (reused ids: invalid by construction), flagged.
"""
import os
import sys

import torch
import torch.nn.functional as F

import p4_tasks as T
import p5_tasks as Q
from p2_tasks import D
from p4_eval import learn, read, start
from p4_train import build

POINTS = (0, 1, 4, 8, 12, 25, 50, 100)
N_OLD = (0, 4, 12, 50, 100)
WIN = 12
WITHIN = ("relu", "sine", "relu-wide", "sine-two", "tree", "mixture")
NEW = ("relu-wide", "sine-two", "tree-deep", "mixture")
LIFE = ("relu", "sine", "relu-wide", "sine-two")
CH = 250
torch.set_num_threads(1)


def multi(m):
    return hasattr(m, "close")


def sl(t, i, j):
    return {k: (v[i:j] if torch.is_tensor(v) else v) for k, v in t.items() if k not in ("S",)}


def states(m, t, points, marks, use, window=None, rec=None):
    """States after n tasks for every n in points. Multi: one sequential pass. Window w: each point rebuilt from its last w tasks
    (first task of the window marked as a family start). rec(i, st_in) is called after reading task i (Multi only)."""
    out = {}
    if window is None:
        st = None
        for i in range(max(points) + 1):
            if i in points:
                out[i] = st
            if i < max(points):
                st = read(m, st, t["x"][:, i], t["y"][:, i], t["ids"][:, i], marks[i] * use, use)
                if rec is not None:
                    rec(i, st)
        return out
    for n in points:
        st = None
        for i in range(max(0, n - window), n):
            mk = marks[i] if n <= window else (1.0 if i == n - window else marks[i])
            st = read(m, st, t["x"][:, i], t["y"][:, i], t["ids"][:, i], mk * use, use)
        out[n] = st
    return out


def hard_mask(m, st):
    r = torch.softmax(st["ell"], 1)
    a_thr = torch.zeros_like(r[:, 0])
    if m.mode.startswith("bank"):
        a_thr = m.alloc_net(m.ctx(st["n"].min(1).values, r[:, 0], st["N"])[:, None])[:, 0, 0]
    alloc = torch.sigmoid(12 * (r[:, 0] - 0.5) + a_thr)
    oldest = F.one_hot(st["age"].argmax(1), m.M).bool()
    h = alloc > 0.5 if m.fix_alloc else alloc > 0
    return oldest & h[:, None], alloc, r


class Recorder:
    """Per task end (Multi): the write that the next task starts from."""

    def __init__(self, m, n):
        g = torch.Generator().manual_seed(5)
        self.m, self.xfix = m, torch.randn(1, 128, D, generator=g).expand(n, -1, -1)
        self.Wn = m.bb.hid.weight.norm()
        A0, B0 = m.A0.detach(), m.B0.detach()
        self.AB0 = (A0 @ B0.mT)[None]
        self.f0 = m.phi(self.xfix, A0[None].expand(n, -1, -1, -1), B0[None].expand(n, -1, -1, -1))[..., D:]
        self.rows = []

    def __call__(self, i, st):
        m = self.m
        if st.get("on") is None or not (st["on"] > 0).any():
            return
        life = m.close(st)
        hard, alloc, r = hard_mask(m, st)
        AB_in, AB_out = st["A"] @ st["B"].mT, life["A"] @ life["B"].mT
        dW = (AB_out - AB_in).flatten(2).norm(dim=-1) / self.Wn                 # [n, M]
        drift = (AB_out - self.AB0).flatten(2).norm(dim=-1) / self.Wn
        f_in = m.phi(self.xfix, st["A"], st["B"])[..., D:]
        f_out = m.phi(self.xfix, life["A"], life["B"])[..., D:]
        rms = lambda a: a.square().mean((-1, -2)).sqrt()
        dfeat = rms(f_out - f_in) / rms(f_in)
        fdrift = rms(f_out - self.f0) / rms(self.f0)
        ev = torch.linalg.eigvalsh(life["Sig"]).min(-1).values                 # [n, M]
        inpl = (~hard).float()
        bad = torch.stack([torch.isnan(v).reshape(len(v), -1).any(1) for v in life.values() if torch.is_tensor(v) and v.is_floating_point()], 1).any(1)
        self.rows.append(dict(
            task=i, use_fresh=r[:, 0].mean(), use_slots=r[:, 1:].mean(0), reset=hard.any(1).float().mean(), alloc=alloc.median(),
            dW_inplace=(dW * inpl).sum() / inpl.sum().clamp(min=1), drift=drift.mean(), drift_max=drift.max(1).values.mean(),
            dfeat_inplace=(dfeat * inpl).sum() / inpl.sum().clamp(min=1), fdrift=fdrift.mean(), N=life["N"].mean(),
            n_max=life["n"].max(), sig_min_eig=ev.min(), nan=bad.float().mean()))

    def table(self):
        keys = [k for k in self.rows[0] if k != "task"]
        return {"task": torch.tensor([r["task"] for r in self.rows]),
                **{k: torch.stack([torch.as_tensor(r[k]).float() for r in self.rows]) for k in keys}}


def merge_rec(tabs, sizes):
    """Average per-chunk recorder tables (weighted by chunk size)."""
    w = torch.tensor(sizes, dtype=torch.float)
    out = {"task": tabs[0]["task"]}
    for k in tabs[0]:
        if k == "task":
            continue
        st = torch.stack([t[k] for t in tabs])
        if k in ("n_max",):
            out[k] = st.max(0).values
        elif k in ("sig_min_eig",):
            out[k] = st.min(0).values
        else:
            out[k] = (st * w.view(-1, *[1] * (st.dim() - 1))).sum(0) / w.sum()
    return out


@torch.no_grad()
def evaluate(m, Nw, No):
    res, mt = {}, multi(m)
    win = None if mt else WIN
    zpts = torch.randn(1, 64, D, generator=torch.Generator().manual_seed(9))
    for kind in WITHIN:
        full = Q.long_within(kind, Nw)
        marks = [1.0] + [0.0] * Q.N_LONG
        errs, zs, tabs, sizes, fulls = [], [], [], [], []
        for i in range(0, Nw, CH):
            t = sl(full, i, i + CH)
            n = len(t["x"])
            pid = t["ids"][:, -1]
            rec = Recorder(m, n) if mt else None
            st = states(m, t, POINTS, marks, 1.0, win, rec)
            go = lambda s, mk: learn(m, s, t["xn"], t["yn"], t["xq"], t["yq"], pid, mk, 1.0)
            errs.append(torch.stack([go(st[p], float(p == 0)) for p in POINTS], 1))
            pts = zpts.expand(n, -1, -1)
            z0 = start(m, st[0], pts, pid, 1.0, 1.0)
            zs.append(torch.stack([(start(m, st[p], pts, pid, float(p == 0), 1.0) - z0).square().mean(1).sqrt() for p in POINTS], 1))
            if mt:
                tabs.append(rec.table()), sizes.append(n)
            elif i == 0:  # Transformer full-context diagnostics on the first chunk only
                fp = (16, 20, 25, 50)
                stf = states(m, t, fp, marks, 1.0, None)
                fulls.append(torch.stack([go(stf[p], 0.0) for p in fp], 1))
        res[f"within:{kind}"] = {"err": torch.cat(errs), "points": POINTS}
        res[f"zs:{kind}"] = torch.cat(zs)
        if mt:
            res[f"write:{kind}"] = merge_rec(tabs, sizes)
        else:
            res[f"within_full:{kind}"] = {"err": fulls[0], "points": (16, 20, 25, 50),
                                         "note": "16, 20: length extrapolation (80-100 demos); 25, 50: reused ids (invalid)"}
        print(kind, "within", [round(v, 3) for v in res[f"within:{kind}"]["err"][..., 1:4].mean((0, 2)).tolist()], flush=True)
    for old in Q.OLD:
        full = Q.long_switch(old, No)
        probes = {new: Q.switch_probe(old, new, No) for new in NEW}
        for use in (1.0, 0.0):
            marks = [1.0] + [0.0] * Q.N_LONG
            parts = {new: [] for new in NEW}
            for i in range(0, No, CH):
                t = sl(full, i, i + CH)
                st = states(m, t, N_OLD, marks, use, win)
                pid = t["ids"][:, -1]
                for new in NEW:
                    p = sl(probes[new], i, i + CH)
                    parts[new].append(torch.stack([learn(m, st[k], p["xn"], p["yn"], p["xq"], p["yq"], pid, use, use) for k in N_OLD], 1))
            for new in NEW:
                res[f"switch:{old}/{new}/{'announced' if use else 'unannounced'}"] = {"err": torch.cat(parts[new]), "points": N_OLD}
        print(old, "switch done", flush=True)
    for kind in LIFE:
        for P in (0, 48):
            for n_t in (4, 12):
                full = Q.lifetime(kind, No, P, n_t)
                parts = []
                for i in range(0, No, CH):
                    t = sl(full, i, i + CH)
                    st = states(m, t, (P + n_t,), full["marks"], 1.0, win)
                    parts.append(learn(m, st[P + n_t], t["xn"], t["yn"], t["xq"], t["yq"], t["ids"][:, -1], 0.0, 1.0))
                res[f"life:{kind}/P{P}/n{n_t}"] = {"err": torch.cat(parts)}
        print(kind, "lifetime", {k: round(v["err"][:, 1:4].mean().item(), 3) for k, v in res.items() if k.startswith(f"life:{kind}/")}, flush=True)
    return res


def diagnostics():
    """Evaluation-time interventions for the decline diagnosis (environment variables; trained weights unchanged):
    P5_CAP=1           editor count inputs capped at their training range (N <= 12 tasks, slot counts <= 13)
    P5_FREEZE=adapter  from task P5_FREEZE_AT (25) on, end-of-task writes keep the adapters (A, B) unchanged
    P5_FREEZE=prior    ... keep the slot priors (mu, Sig) unchanged
    P5_FREEZE=alloc    ... no slot resets (a slot is replaced only on a clear new cluster, as fix A)
    P5_WSCALE=c        from task P5_WSCALE_AT (default 0) on, every end-of-task adapter write (dA, dB) is multiplied by c, by scaling
                       exp(feat_lr) for that call only; resets, priors and allocation are unchanged (drift intervention)"""
    import p4_model as PM
    cap, frz, at = os.environ.get("P5_CAP") == "1", os.environ.get("P5_FREEZE"), int(os.environ.get("P5_FREEZE_AT", 25))
    if cap:
        ctx0 = PM.Multi.ctx
        PM.Multi.ctx = lambda self, n, r, N: ctx0(self, n.clamp(max=13.0), r, N.clamp(max=12.0))
    if frz:
        close0 = PM.Multi.close

        def close(self, st):
            late = bool((st["N"] >= at).all())
            if frz == "alloc" and late:
                fa, self.fix_alloc = self.fix_alloc, True
                out = close0(self, st)
                self.fix_alloc = fa
                return out
            out = close0(self, st)
            if late and frz == "adapter":
                out = dict(out, A=st["A"], B=st["B"])
            if late and frz == "prior":
                out = dict(out, mu=st["mu"], Sig=st["Sig"])
            return out
        PM.Multi.close = close
    wsc, wat = os.environ.get("P5_WSCALE"), int(os.environ.get("P5_WSCALE_AT", 0))
    if wsc is not None:
        c = float(wsc)
        close1 = PM.Multi.close

        def close_w(self, st):
            if not bool((st["N"] >= wat).all()) or not hasattr(self, "feat_lr"):
                return close1(self, st)
            fl = self.feat_lr.data.clone()
            self.feat_lr.data = fl + torch.log(torch.tensor(max(c, 1e-12)))
            try:
                out = close1(self, st)
            finally:
                self.feat_lr.data = fl
            return out
        PM.Multi.close = close_w
    return dict(cap=cap, freeze=frz, freeze_at=at if frz else None, wscale=None if wsc is None else float(wsc), wscale_at=wat if wsc else None)


def main():
    arch, weights, out = sys.argv[1], sys.argv[2], sys.argv[3]
    if len(sys.argv) > 6:  # DIAG argument: cap | freeze:adapter | freeze:prior | freeze:alloc (same as the environment variables)
        for d in sys.argv[6].split(","):
            if d == "cap":
                os.environ["P5_CAP"] = "1"
            elif d.startswith("freeze:"):
                os.environ["P5_FREEZE"] = d.split(":", 1)[1]
            elif d.startswith("wscale:"):
                os.environ["P5_WSCALE"] = d.split(":", 1)[1]
            elif d.startswith("wat:"):
                os.environ["P5_WSCALE_AT"] = d.split(":", 1)[1]
    diag = diagnostics()
    Nw = int(sys.argv[4]) if len(sys.argv) > 4 else 500
    No = int(sys.argv[5]) if len(sys.argv) > 5 else 300
    m = build(arch).eval()
    m.load_state_dict(torch.load(weights, weights_only=True))
    res = evaluate(m, Nw, No)
    res["meta"] = dict(arch=arch, weights=weights, N_within=Nw, N_other=No, window=None if multi(m) else WIN, **diag)
    os.makedirs(os.path.dirname(out), exist_ok=True)
    torch.save(res, out + ".tmp")
    os.replace(out + ".tmp", out)
    print("done", arch)


if __name__ == "__main__":
    main()
