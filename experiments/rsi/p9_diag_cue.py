"""Phase 9 exploratory diagnostic (added after the Branch A result; evaluation only; development worlds var-dev; enters no verdict).
Question: is there ANY causal signal in the existing networks that detects a harmful switch, i.e. one where the carried bank should
be dropped? The learned gate read the per-path likelihood ratio, which favours the bank on unseen families
(results/rsi/p9/diag_gate.txt). Hypothesis: the bank's slot paths are confident (small predictive variance, so a small log-variance
penalty) but wrong (large squared error), so an error-based cue would point the right way where the likelihood does not.

For each probe task, before each of its first k observations is used (causal), from the network's own state (U, ungated):
  llr   log N(y; fresh) - log sum_j w_j N(y; slot j)     (the likelihood cue the gate had)
  dse   log(e_fresh^2) - log(e_bank^2), e_bank the error of the bank's mixture prediction  (error cue; < 0 favours fresh)
  zb    sum_j w_j e_j^2 / s_j   the bank's calibration surprise (no comparison with fresh needed)
  dlv   log s_fresh - sum_j w_j log s_j   (how much less confident the fresh path is)
averaged over the first k observations. Groups (examples from the first probe task):
  H0  held-out kinds, first task of the unseen family after 48 same-world tasks (a harmful switch: reset lowers error ~0.16)
  H4  held-out kinds, probe after 4 tasks of the family (no switch)
  Td  training kinds as targets, first task, different kind from the last history family (harmful: reset lowers error ~0.19)
  Tr  training kinds as targets, first task, same kind as the last history family (related: the bank costs nothing)
AUC = P(cue in the harmful group > cue in the other group), sign chosen so that 1 = perfect detection by "more favours fresh".
Usage: RSI_OUT=<p4 dir> .venv/bin/python p9_diag_cue.py OUT.txt [N]
"""
import sys

import torch

import p6_cross as C
import p6_tasks as W
import p8b_eval as E
import p8b_tasks as V
import p9_model as M9
from p4_eval import read, tok

R9 = "../../results/rsi/p9"
KS = (1, 2, 3, 5, 10)


@torch.no_grad()
def obs_stats(m, st0, xn, yn, ids):
    """Per-observation e [Bt, K, P] and s [Bt, K, P] and bank weights [Bt, K, M], each computed from the state BEFORE the
    observation is read: k = 0 from the task's begin state, k >= 1 from the state after the network read the first k examples."""
    Bt, K = xn.shape[0], xn.shape[1]
    z = torch.zeros(Bt)
    sb = dict(st0, **m.close(st0))
    sb.update(m.begin(sb, z, z))
    lam = m.log_lam.exp()
    Es, Ss, Ws = [], [], []
    for k in range(K):
        if k == 0:
            sk = sb
        else:
            d = tok(xn[:, :k], yn[:, :k], ids[:, None], 0.0, 0.0, 0.0)
            sk = m(d, d.new_zeros(Bt, k + 1, 1, d.shape[-1]), st0)[1]
        d1 = tok(xn[:, k:k + 1], yn[:, k:k + 1], ids[:, None], 0.0, 0.0, 0.0)[:, 0]
        x, y = d1[:, M9.X], d1[:, M9.Y]
        f = m.phi(x[:, None], sk["Ab"], sk["Bb"], sk["Qt"])[:, :, 0]
        e = y[:, None] - m.base(f) - (sk["v"] * f).sum(-1)
        Pt = (sk["Pj"] @ f[..., None])[..., 0] - (sk["C"] @ (sk["C"].mT @ f[..., None]))[..., 0]
        s = lam + (f * Pt).sum(-1)
        Es.append(e), Ss.append(s), Ws.append(torch.softmax(sk["ell"][:, 1:], 1))
    return torch.stack(Es, 1), torch.stack(Ss, 1), torch.stack(Ws, 1)


def cues(e, s, w):
    ll = -0.5 * (e.square() / s + s.log())
    llr = ll[..., 0] - torch.logsumexp(w.log() + ll[..., 1:], -1)
    eb = (w * e[..., 1:]).sum(-1)
    dse = (e[..., 0].square() + 1e-6).log() - (eb.square() + 1e-6).log()
    zb = (w * e[..., 1:].square() / s[..., 1:]).sum(-1)
    dlv = s[..., 0].log() - (w * s[..., 1:].log()).sum(-1)
    run = lambda c: torch.stack([c[:, :k].mean(1) for k in KS], 1)       # mean over the first k observations
    return {"llr": run(llr), "dse": run(dse), "zb": run(zb), "dlv": run(dlv),
            "e2f": run(e[..., 0].square()), "e2b": run(eb.square())}


def auc(pos, neg):
    """P(pos > neg) (ties count half)."""
    d = pos[:, None] - neg[None, :]
    return ((d > 0).float().mean() + 0.5 * (d == 0).float().mean()).item()


def probe_states(m, t):
    """States from which the n_t = 0 and n_t = 4 probes start (same-world history, no resets, unannounced)."""
    z = torch.zeros(len(t["xn"]), E.NPOS, dtype=torch.bool)
    st = E.history(m, t, "yp_same", 0.0, z)
    s0 = E.entry_state(m, st, z)
    cur = st
    for n_t in range(4):
        p = W.PMAX + n_t
        cur = read(m, C.flush(m, cur), t["xt"][:, n_t], t["yt"][:, n_t], t["ids"][:, p], torch.zeros(len(z), 1), 0.0)
    s4 = C.flush(m, cur)
    return s0, s4


def main():
    out, N = sys.argv[1], int(sys.argv[2]) if len(sys.argv) > 2 else 60
    L = [f"Phase 9 switch-cue diagnostic (exploratory, added after the Branch A result; development worlds var-dev; N = {N} per class; "
         "network U, ungated, unannounced). Cue = mean over the first k observations of the first probe task. k = " + " ".join(map(str, KS))]
    for s in (0, 1, 2):
        m = M9.build(f"p9-U-{s}").eval()
        m.load_state_dict(torch.load(f"{R9}/train/U_{s}/step_005000.pt", weights_only=True))
        G = {g: [] for g in ("H0", "H4", "Td", "Tr")}
        for cls in list(W.HELD) + list(W.TRAIN):
            full = V.cross_streams_var(cls, N, tag="var-dev")
            fk = torch.tensor([W.TRAIN.index(k) for k in full["fam_kinds"]])
            last = fk[full["fam"][:, -1]]
            for i in range(0, N, C.CH):
                t = {k: (v[i:i + C.CH] if torch.is_tensor(v) else v) for k, v in full.items()}
                s0, s4 = probe_states(m, t)
                ids = t["ids"][:, -1]
                c0 = cues(*obs_stats(m, s0, t["xn"], t["yn"], ids))
                if cls in W.HELD:
                    G["H0"].append(c0)
                    G["H4"].append(cues(*obs_stats(m, s4, t["xn"], t["yn"], ids)))
                else:
                    rel = last[i:i + C.CH] == W.TRAIN.index(cls)
                    G["Td"].append({k: v[~rel] for k, v in c0.items()})
                    G["Tr"].append({k: v[rel] for k, v in c0.items()})
        G = {g: {k: torch.cat([d[k] for d in v]) for k in v[0]} for g, v in G.items()}
        L.append(f"\n== U seed {s}  (group sizes: " + ", ".join(f"{g} {len(v['llr'])}" for g, v in G.items()) + ")")
        L.append("  means over the first 10 observations: " + " | ".join(
            f"{g}: llr {v['llr'][:, -1].mean():+.2f}, dse {v['dse'][:, -1].mean():+.2f}, dlv {v['dlv'][:, -1].mean():+.2f}, "
            f"zb {v['zb'][:, -1].mean():.2f}, err^2 fresh {v['e2f'][:, -1].mean():.3f} bank {v['e2b'][:, -1].mean():.3f}"
            for g, v in G.items()))
        # direction: a harmful switch should look like "fresh is relatively better" -> higher llr, LOWER dse, higher zb
        sign = {"llr": 1, "dse": -1, "zb": 1, "dlv": 1}
        for a, b in (("H0", "H4"), ("Td", "Tr")):
            for c in ("llr", "dse", "zb"):
                L.append(f"  AUC {a} vs {b}, cue {c:3s}: " + " ".join(
                    f"k={k}: {auc(sign[c] * G[a][c][:, j], sign[c] * G[b][c][:, j]):.2f}" for j, k in enumerate(KS)))
        print("\n".join(L[-8:]), flush=True)
    open(out, "w").write("\n".join(L) + "\n")


if __name__ == "__main__":
    torch.set_num_threads(1)
    main()
