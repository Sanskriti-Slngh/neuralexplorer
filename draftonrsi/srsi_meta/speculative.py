"""Task 7S: speculative generator-verifier on top of the frozen H1 (TASK7S_DESIGN.md + 7S-B approval amendments).

Conventions (fixed):
    N = 8 candidates IN TOTAL, including no-update: c0 = no-update (dW = 0), c1 = H1's own edit, c2..c7 = 6 learned
        hypotheses (or, in the specialist diagnostic, 6 fixed external edits). Exhaustive evaluation = 8 checks.
    Predicted / measured improvement of candidate c:  I(c) = W(no-update) - W(c)  (wrong-loop area, loops 1-8; larger is
        better; I(c0) = 0 by definition).  Correctness change dA(c) = acc8(c) - acc8(c0); retention change dR likewise.
    Acceptance (actual measurements only; the verifier never replaces them), for a selected candidate k != c0:
        on the CHECK SET (the episode's last n_check support instances, never used by the trunk pass), loops 1-8:
          (a) efficiency:  W_check(c0) - W_check(k) >= delta                     (delta = 0.25 loops)
          (b) correctness: exact-correct count at loop 8 of k >= that of c0      (no check instance may be lost net)
        on the RETENTION PROBE (16 base-distribution instances of the verifier-training stream; never validation data):
          (c) retention:   exact-correct count at loop 8 of k >= that of c0 - 1  (at most one net loss of 16)
        if any fails, the episode keeps c0.  A policy that checks several candidates accepts the one with the largest
        measured check-set improvement among those passing (a)-(c).
    Oracle quantities (best candidate by FRESH-QUERY outcome) are reported only as upper bounds, never as a policy.
"""
from __future__ import annotations

import math

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from srsi_meta import flood_adapt as FA

N_CAND = 8


# ---------------------------------------------------------------- frozen H1 split into trunk and decoder
def h1_trunk(H, feats):
    """Exactly HyperLoRA.forward up to the shared latent state Z [n_mat, r, d_h] (tested equal)."""
    lat = [H.latents[l] + H.mat_emb[l] for l in range(H.n)]
    toks = [H.tokens(l, feats) for l in range(H.n)]
    for blk in H.cross:
        lat = [blk(lat[l], toks[l]) for l in range(H.n)]
    Z = torch.stack(lat)
    if H.sa is not None:
        x = H.sa_ln(Z.reshape(1, -1, Z.shape[-1]))
        Z = Z + H.sa(x, x, x, need_weights=False)[0].reshape(Z.shape)
    return Z


def h1_decode(H, Z):
    """Exactly the rest of HyperLoRA.forward: frozen pre-heads, L2 normalisation, heads, scalers -> {"A", "B"}."""
    A, B = [], []
    for l, (o, i) in enumerate(H.shapes):
        hz = H.pre[l](Z[l]); hz = hz / hz.norm(dim=-1, keepdim=True).clamp_min(1e-12)
        ab = hz @ H.heads[l].T
        A.append(H.s_A[l] * ab[:, :i] + H.bias_A[l])
        B.append((H.s_B[l] * ab[:, i:]).T)
    return {"A": A, "B": B}


class CandidateHeads(nn.Module):
    """6 learned hypotheses: Z_k = Z + off_k(Z + e_k), decoded through H1's FROZEN pre-heads and heads. Only off_k and
    e_k are trainable. init_scale sets the initial offset size (0 gives exactly H1 for every hypothesis)."""

    def __init__(self, H, n_hyp=N_CAND - 2, d_h=128, hidden=128, init_scale=0.02, seed=1):
        super().__init__()
        self._H = [H]                                                       # not registered: H1 stays outside this module
        for p in H.parameters():
            p.requires_grad_(False)
        g = torch.Generator().manual_seed(seed)
        self.e = nn.Parameter(torch.randn(n_hyp, d_h, generator=g) * 0.02)
        self.off = nn.ModuleList([nn.Sequential(nn.Linear(d_h, hidden), nn.GELU(), nn.Linear(hidden, d_h)) for _ in range(n_hyp)])
        with torch.no_grad():
            for m in self.off:
                m[2].weight.copy_(torch.randn(m[2].weight.shape, generator=g) * init_scale); m[2].bias.zero_()
        self.to(device=next(H.parameters()).device, dtype=next(H.parameters()).dtype)

    def forward(self, Z):
        return [Z + off(Z + self.e[k]) for k, off in enumerate(self.off)]


def candidate_set(H, heads, feats, space, tau=0.1, external=None):
    """[c0 None, c1 H1, c2..c7]: learned hypotheses (heads) or fixed external edits (list of 6 projected states)."""
    Z = h1_trunk(H, feats)
    c = [None, space.project(h1_decode(H, Z), tau)]
    if external is not None:
        c += list(external)
    else:
        c += [space.project(h1_decode(H, Zk), tau) for Zk in heads(Z)]
    assert len(c) == N_CAND
    return c, Z


# ---------------------------------------------------------------- verifier features and network
def taylor(space, G, st):
    """First-order change of the support multi-depth loss: <G_l, dW_l> per matrix (0 for no-update)."""
    if st is None:
        return torch.zeros(space.n, dtype=space.dtype, device=space.dev)
    return torch.stack([(g * d).sum() for g, d in zip(G, space.dense(st))])


def cand_features(space, G, st, h1_dense):
    """Per-candidate feature vector (detached): symlog Taylor terms (8) and their sum, Taylor normalised by ||G|| ||W||
    (8), relative edit norms (8), cosine to H1's edit (1), per-matrix mean |dW| / ||W|| (8), no-update flag (1)."""
    n = space.n
    if st is None:
        z = torch.zeros(n, dtype=space.dtype, device=space.dev)
        return torch.cat([z, z[:1], z, z, z[:1], z, torch.ones(1, dtype=space.dtype, device=space.dev)])
    t = taylor(space, G, st); D = space.dense(st)
    tn = torch.stack([t[l] / (G[l].norm() * space.wnorm[l] + 1e-30) for l in range(n)])
    rel = torch.stack([r for r in space.rel_norms(st)])
    a = torch.cat([x.reshape(-1) for x in D]); b = torch.cat([x.reshape(-1) for x in h1_dense])
    cos = F.cosine_similarity(a, b, 0).reshape(1)
    mabs = torch.stack([D[l].abs().mean() / space.wnorm[l] * D[l].numel() ** 0.5 for l in range(n)])
    sl = lambda x: torch.sign(x) * torch.log1p(x.abs() * 1e3)
    return torch.cat([sl(t), sl(t.sum()).reshape(1), tn * 1e2, rel * 10, cos, mabs * 10, torch.zeros(1, dtype=space.dtype, device=space.dev)]).detach()


class Verifier(nn.Module):
    """Shared input: pooled trunk latents (128) + symlog support context (2 * REP_DIM + 8). Per candidate: cand_features.
    One candidate-set self-attention layer (scores candidates relative to each other; permutation-equivariant).
    Outputs per candidate: mean and log-variance of I (= W_no-update - W_cand), dA, dR."""

    def __init__(self, d_shared=128 + 2 * FA.REP_DIM + 8, d_cand=35, d=64, heads=4):
        super().__init__()
        self.s = nn.Sequential(nn.Linear(d_shared, d), nn.GELU(), nn.Linear(d, d))
        self.c = nn.Sequential(nn.Linear(d_cand, d), nn.GELU(), nn.Linear(d, d))
        self.mix = nn.Sequential(nn.Linear(2 * d, d), nn.GELU())
        self.ln = nn.LayerNorm(d); self.att = nn.MultiheadAttention(d, heads, batch_first=True)
        self.out = nn.Sequential(nn.Linear(d, d), nn.GELU(), nn.Linear(d, 6))

    @staticmethod
    def shared_input(Z, context):
        c = torch.sign(context) * torch.log1p(context.abs())
        return torch.cat([Z.mean((0, 1)), c]).detach()

    def forward(self, shared, cand):
        """shared [B, d_shared], cand [B, N, d_cand] -> mu [B, N, 3], logvar [B, N, 3] (targets I, dA, dR)."""
        h = self.mix(torch.cat([self.s(shared)[:, None].expand(-1, cand.shape[1], -1), self.c(cand)], -1))
        x = self.ln(h); h = h + self.att(x, x, x, need_weights=False)[0]
        o = self.out(h)
        return o[..., :3], o[..., 3:].clamp(-8, 6)


def verifier_loss(mu, logvar, y, rank_w=1.0):
    """Gaussian NLL on (I, dA, dR) + within-episode pairwise logistic ranking on I (no-update included: I = 0)."""
    nll = 0.5 * (logvar + (y - mu) ** 2 / logvar.exp()).mean()
    I, Ih = y[..., 0], mu[..., 0]
    diff = (I[:, :, None] - I[:, None, :]).sign(); dh = Ih[:, :, None] - Ih[:, None, :]
    rank = F.softplus(-diff * dh)[diff != 0].mean() if (diff != 0).any() else torch.zeros((), device=mu.device)
    return nll + rank_w * rank, {"nll": float(nll.detach()), "rank": float(rank.detach())}


# ---------------------------------------------------------------- selection policies (from measured check outcomes)
def accept(meas, k, delta=0.25):
    """Acceptance checks (a)-(c) of the module docstring for candidate k against c0, on actual measurements."""
    if k == 0:
        return False
    return bool(meas["W_check"][0] - meas["W_check"][k] >= delta and meas["c8_check"][k] >= meas["c8_check"][0]
                and meas["c8_ret"][k] >= meas["c8_ret"][0] - 1)


def choose(meas, checked, delta=0.25):
    """Among the checked candidates (c0 is always checked too), accept the largest measured check-set improvement that
    passes the acceptance checks; else c0."""
    ok = [k for k in checked if k != 0 and accept(meas, k, delta)]
    return max(ok, key=lambda k: (meas["W_check"][0] - meas["W_check"][k], -k)) if ok else 0


def policies(meas, pred=None, rng=None, m=2, delta=0.25, beta=1.0):
    """Selected candidate and full-check count per policy. meas: per-candidate lists W_check, c8_check, c8_ret,
    W_one (one check instance), taylor (sum <G, dW>). pred: verifier mean / std of I and means of dA, dR."""
    N = len(meas["W_check"]); non0 = list(range(1, N)); out = {}
    out["no_update"] = (0, 0, 0)                                           # (selected, full checks, one-instance checks)
    out["H1_alone"] = (1, 0, 0)
    out["exhaustive"] = (choose(meas, non0, delta), N, 0)                   # 8 checks: all candidates incl. c0
    r = (rng or np.random.default_rng(0)).choice(non0, m, replace=False).tolist()
    out[f"random_{m}"] = (choose(meas, r, delta), m + 1, 0)
    tay = sorted(non0, key=lambda k: (meas["taylor"][k], k))[:m]             # most negative <G, dW> first
    out[f"taylor_{m}"] = (choose(meas, tay, delta), m + 1, 0)
    one = sorted(non0, key=lambda k: (-(meas["W_one"][0] - meas["W_one"][k]), k))[:m]
    out[f"one_instance_{m}"] = (choose(meas, one, delta), m + 1, N)          # N one-instance checks for the ranking
    if pred is not None:
        lcb = [pred["I_mu"][k] - beta * pred["I_sd"][k] for k in range(N)]
        top = sorted(non0, key=lambda k: (-lcb[k], k))[:m]
        out[f"verifier_{m}"] = (choose(meas, top, delta), m + 1, 0)
        best = top[0]
        out["verifier_only"] = (best if (lcb[best] >= delta and pred["dA_mu"][best] >= -0.01 and pred["dR_mu"][best] >= -0.02) else 0, 0, 0)
    return out


# ---------------------------------------------------------------- Task 7S full run: trainable per-hypothesis decoders
def _decode_with(dec, Z):
    """h1_decode with a hypothesis's own (trainable) pre-heads, heads and scalers."""
    A, B = [], []
    for l in range(Z.shape[0]):
        i = dec.bias_A[l].shape[1]
        hz = dec.pre[l](Z[l]); hz = hz / hz.norm(dim=-1, keepdim=True).clamp_min(1e-12)
        ab = hz @ dec.heads[l].T
        A.append(dec.s_A[l] * ab[:, :i] + dec.bias_A[l])
        B.append((dec.s_B[l] * ab[:, i:]).T)
    return {"A": A, "B": B}


class HypDecoders(nn.Module):
    """Six hypotheses c2..c7. Each has its OWN decoder (pre-heads, heads, s_A, s_B, bias_A), initialised as a copy of
    H1's, plus a lightweight conditioning path on features the support pass already produced (no extra support pass):
      x = [symlog support context (2 REP_DIM + 8); per matrix l: fixed random 8x8 sketch of G_l/||G_l|| and log||G_l||]
      FiLM on H1's latents:  Z_k[l] = Z[l] (1 + gamma_kl) + beta_kl rms(Z[l])     (gamma, beta = MLP_k(x); init small)
      gradient path:          B_kl <- B_kl - eta_kl (G_l A_kl^T) ||W_l|| / ||G_l A_kl^T A_kl||   (eta init 0)
    H1 (trunk and its own decoder) stays frozen and is not part of this module. With the FiLM output layer zeroed and
    eta = 0 every hypothesis equals H1 exactly (tested)."""

    def __init__(self, H, space, n_hyp=N_CAND - 2, d_c=128, sketch=8, film_init=0.02, seed=1):
        super().__init__()
        import copy
        self._H = [H]
        for p in H.parameters():
            p.requires_grad_(False)
        self.n_hyp, self.n, self.wnorm = n_hyp, space.n, list(space.wnorm)
        self.dec = nn.ModuleList()
        for k in range(n_hyp):
            m = nn.Module()
            m.pre, m.heads, m.bias_A = copy.deepcopy(H.pre), copy.deepcopy(H.heads), copy.deepcopy(H.bias_A)
            m.s_A, m.s_B = nn.Parameter(H.s_A.detach().clone()), nn.Parameter(H.s_B.detach().clone())
            for p in m.parameters():
                p.requires_grad_(True)
            self.dec.append(m)
        g = torch.Generator().manual_seed(seed)
        for l, (o, i) in enumerate(space.shapes):
            self.register_buffer(f"Ro{l}", torch.randn(o, sketch, generator=g) / math.sqrt(o))
            self.register_buffer(f"Ri{l}", torch.randn(i, sketch, generator=g) / math.sqrt(i))
        d_h = H.latents[0].shape[-1]; self.d_h = d_h
        d_in = 2 * FA.REP_DIM + 8 + space.n * (sketch * sketch + 1)
        self.cond = nn.ModuleList([nn.Sequential(nn.Linear(d_in, d_c), nn.GELU(), nn.Linear(d_c, space.n * 2 * d_h)) for _ in range(n_hyp)])
        with torch.no_grad():
            for c in self.cond:
                c[2].weight.copy_(torch.randn(c[2].weight.shape, generator=g) * film_init); c[2].bias.zero_()
        self.eta = nn.Parameter(torch.zeros(n_hyp, space.n))
        p0 = next(H.parameters()); self.to(device=p0.device, dtype=p0.dtype)

    def cond_input(self, feats):
        c = feats["context"]; parts = [torch.sign(c) * torch.log1p(c.abs())]
        for l, G in enumerate(feats["G"]):
            nG = G.norm().clamp_min(1e-30)
            parts += [(getattr(self, f"Ro{l}").T @ (G / nG) @ getattr(self, f"Ri{l}")).reshape(-1) * 8, (torch.log(nG) / 10).reshape(1)]
        return torch.cat(parts).detach()

    def forward(self, Z, feats, which=None):
        x = self.cond_input(feats); out = []
        rms = Z.pow(2).mean((1, 2), keepdim=True).sqrt().detach()                 # [n, 1, 1]
        for k in (range(self.n_hyp) if which is None else which):
            gb = self.cond[k](x).reshape(self.n, 2, 1, self.d_h)
            Zk = Z * (1 + gb[:, 0]) + gb[:, 1] * rms
            st = _decode_with(self.dec[k], Zk)
            B = []
            for l, (A_, B_) in enumerate(zip(st["A"], st["B"])):
                dB = feats["G"][l] @ A_.T                                          # dL/dB at the unedited network
                s = self.wnorm[l] / (dB @ A_).norm().clamp_min(1e-30)
                B.append(B_ - self.eta[k, l] * s * dB)
            out.append({"A": st["A"], "B": B})
        return out


def candidate_set_dec(H, hyp, feats, space, tau=0.1, which=None):
    """[c0 None, c1 H1 (frozen), c2..c7 trainable hypotheses] (projected); also returns the trunk latents."""
    with torch.no_grad():
        Z = h1_trunk(H, feats); h1 = space.project(h1_decode(H, Z), tau)
    return [None, h1] + [space.project(s, tau) for s in hyp(Z, feats, which)], Z


def slot_onehot(n=N_CAND, dtype=torch.float32):
    return torch.eye(n, dtype=dtype)
