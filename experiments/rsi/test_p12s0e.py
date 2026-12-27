"""Tests for Phase 12 Stage 0-E (p12_s0e.py). Run: .venv/bin/python test_p12s0e.py"""
import torch

import p12_head as H
import p12_s0 as S
import p12_s0e as E

torch.set_num_threads(1)
ok = []


def check(name, cond, extra=""):
    ok.append(bool(cond))
    print(("PASS " if cond else "FAIL ") + name, extra, flush=True)


# splits
check("e0 split registered as p12-wr-s0", H.SPLITS["e0"] == "p12-wr-s0")
check("p12-conf-s1 never registered", S.STAGE1_CONF not in H.SPLITS.values())
sa, se = S.streamsx("quad", "a", "abrupt"), S.streamsx("quad", "e0", "abrupt")
check("e0 worlds differ from a", not torch.allclose(sa["xp"], se["xp"]))
check("e0 streamsx == streams (same draws)", torch.equal(se["xp"], H.streams("quad", "e0", "abrupt")["xp"]))

# 'learned' through E.EQ == Stage 0 S0Q, and wr:net == learned
m0, m = S.load_net(0), E.load_net(0)
for env in ("abrupt", "gradual", "rec3"):
    s = S.streamsx("bump", "b", env)
    M0, _, _ = S.traj0(m0, s, "learned")
    M1, W1, et = E.traj_e(m, s, "learned")
    M2, W2, _ = E.traj_e(m, s, "wr:net")
    check(f"EQ learned == S0Q learned ({env})", torch.equal(M0, M1))
    check(f"wr:net == learned ({env})", torch.equal(M1, M2) and torch.equal(W1, W2))
    Mr = E.acc_ns(W1, et)
    check(f"NS lineage reproduces the network's own M ({env})", (Mr - M1).abs().max() < 1e-5, f"max diff {(Mr - M1).abs().max():.2e}")

# examples per task at closes
s = S.streamsx("abs", "b", "abrupt")


class Spy(E.EQ):
    def write(self, st, Gnet, Mcur, first):
        self.cnts.append(st["cnt"].clone())
        return super().write(st, Gnet, Mcur, first)


ms = Spy("full").eval()
ms.load_state_dict(m.state_dict())
ms.cnts = []
E.traj_e(ms, s, "wr:wsec")
c = torch.stack(ms.cnts)
check("every write rule sees exactly 5 examples", bool((c == 5).all()), f"min {int(c.min())} max {int(c.max())}")

# causal rules: Poison; privileged rules: need stream info
for r in E.CAUSAL_RULES:
    check(f"wr:{r} is causal", E.wr_causal(f"wr:{r}"))
for r in E.PRIV_RULES:
    check(f"wr:{r} is privileged", not E.wr_causal(f"wr:{r}"))
    try:
        S.traj0(m, s, f"wr:{r}", info=S.Poison())
        check(f"wr:{r} fails with Poison", False)
    except S.LeakError:
        check(f"wr:{r} fails with Poison", True)
s2 = dict(s)
for kk in ("change", "seen", "wid", "k", "go", "Ut"):
    s2[kk] = s[kk][torch.randperm(len(s[kk]))]
for r in E.CAUSAL_RULES:
    Ma, Wa, _ = E.traj_e(m, s, f"wr:{r}")
    Mb, Wb, _ = E.traj_e(m, s2, f"wr:{r}")
    fin = torch.isfinite(Ma).all() and torch.isfinite(Wa).all()
    nrm = Wa.flatten(2).norm(dim=-1)
    check(f"wr:{r} identical with scrambled stream info, finite, unit-norm writes", torch.equal(Ma, Mb) and fin and bool(((nrm - 1).abs() < 1e-4).all()))
Mt, Wt, _ = E.traj_e(m, s, "wr:wtrue")
check("wtrue writes == T5 writes", (Wt - E.writers(s)["T5"]).abs().max() < 1e-5)

# decomposition and spectral helpers
s = S.streamsx("quad", "b", "gradual")
wr0 = E.writers(s)
X = S.oracle_mean(s, wr0["T64"])
Pn = E.p_now(s)
full = E.correct(X, Pn, "OMW", 0.05)
check("decomposition: all three corrections give the true projector", (full - Pn).abs().max() < 1e-4, f"{(full - Pn).abs().max():.1e}")
none = E.correct(X, Pn, "", 0.05)
check("decomposition: no correction = max-normalised geometry", (none - X / E.lmax(X)[..., None, None]).abs().max() < 1e-5)
for c in E.DEC_CELLS:
    ev = torch.linalg.eigvalsh(E.sym(E.correct(X, Pn, c, 0.05)))
    check(f"decomposition cell '{c}' PSD and finite", bool(torch.isfinite(ev).all()) and bool((ev > -1e-5).all()))
r = s["r"][:, None].expand(-1, X.shape[1])
kr = E.spectral(X, "kr", r)
check("known-rank projector has rank r", torch.equal(torch.linalg.matrix_rank(kr, hermitian=True), r))
eq = E.spectral(X, "eq0.2")
check("eq projector idempotent", (eq @ eq - eq).abs().max() < 1e-4)
er = E.est_rank(Pn + 1e-3 * torch.eye(4))
check("estimated rank of a noisy projector = true rank", torch.equal(er, r))
for env in ("stationary", "abrupt"):
    s = S.streamsx("sine-two", "b", env)
    Pq = S.oracle_mean(s, E.writers(s)["Pt"])
    ke = S.k_eff(s) >= 1
    diff = (E.G.unitF(Pq) - E.G.unitF(E.p_now(s))).flatten(2).norm(dim=-1)[ke].max()
    check(f"projector history (EQ) == current projector at k_eff >= 1 ({env})", diff < 1e-4, f"{diff:.1e}")
s = S.streamsx("sine-two", "b", "gradual")
Pq = S.oracle_mean(s, E.writers(s)["Pt"])
check("projector history (EQ) is outdated in gradual", (E.G.unitF(Pq) - E.G.unitF(E.p_now(s))).flatten(2).norm(dim=-1)[:, -1].mean() > 0.1)

# readouts run
s = S.streamsx("quad", "a", "abrupt")
Ms = S.oracle_mean(s, E.writers(s)["T64"])
v = E.eval_geom(s, Ms, ["d0.125:1", "er|e0.125", "th0.2|e0.5", "eq0.1|e2", "kr|e0.03125"], 0.3)
check("readouts finite", all(bool(torch.isfinite(x).all()) for x in v.values()))
print("ALL PASS" if all(ok) else f"{ok.count(False)} FAILED")
