"""Phase 13 profiling (research/rsi_phase13_plan.md, compute section). Run under cpu_cap.py, one process per D:
  RSI_D=<D> .venv/bin/python p13_profile.py OUT.json [--tf] [--rank4]
Micro-benchmarks of every pipeline component at dimension D with randomly initialised models (no training run, no result is
used scientifically): network training step (Phase 11 recipe: 12 streams x 480 examples), writer training step (Phase 12 recipe:
42 streams per step, backprop through the lifetime), one evaluation stratum (streams, trajectory, GP R* probe, own learner),
online RFM / R-evid trajectory, and optionally an in-context Transformer step and a rank-4 world smoke test.
"""
import json
import resource
import sys
import time

import torch
import torch.nn as nn

import p2_train as P
import p2_tasks as T2
import p10_worlds as V10
import p11_drift as DR
import p11_model
import p11_tasks as W11
import p12_head as H
import p12_lw as L
import p12_lwx as X
import p12_s0 as S
import p12_s0e as E

torch.set_num_threads(1)
D = T2.D
OUT = {"D": D, "ERR_NORM": T2.ERR_NORM}


def clock(fn, reps):
    fn()                                                                               # warm-up (not timed)
    t = time.process_time()
    for _ in range(reps):
        r = fn()
    return (time.process_time() - t) / reps, r


def rss_mb():
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 2 ** 20


def make_lw(writer=None):
    m = L.LW("full").eval()
    for p in m.parameters():
        p.requires_grad_(False)
    m.writer, m.ns, m.train_w = writer, None, False
    return m


def net_step():
    model = p11_model.build("p11-full-0")
    opt = torch.optim.Adam(model.parameters(), 0.003)
    g = torch.Generator().manual_seed(1)

    def step():
        loss = P.loss_of(model, W11.batch_drift(12, g, 480))
        opt.zero_grad()
        loss.backward()
        opt.step()
        return loss.item()
    sec, loss = clock(step, 3)
    OUT["net_train_step_s"], OUT["net_params"], OUT["net_loss_init"] = sec, sum(p.numel() for p in model.parameters()), loss


def writer_step():
    wr = L.DirWriter(0)
    m = make_lw(wr)
    opt = torch.optim.Adam(wr.parameters(), 0.002)

    def step():
        s = L.train_batch(0, 1)
        _, Ml = L.traj(m, s, "w", train=True)
        loss = L.lw_loss(Ml, s)
        opt.zero_grad()
        loss.backward()
        opt.step()
        return loss.item()
    sec, loss = clock(step, 2)
    OUT["writer_train_step_s"], OUT["writer_params"], OUT["writer_loss_init"] = sec, sum(p.numel() for p in wr.parameters()), loss


def eval_stratum():
    H.SPLITS["p13-prof"] = "p13-prof"
    t = time.process_time()
    s = H.streams(L.CLS[0], "p13-prof", L.ENVS[2])
    OUT["eval_streams_s"] = time.process_time() - t
    N = len(s["xp"])
    m = make_lw()
    plain = p11_model.MultiQ11("full").eval()
    eps = m.log_eps.exp().item()
    OUT["eval_traj_s"], Ms = clock(lambda: L.traj(m, s, "net")[0], 1)
    OUT["eval_gp_s"], _ = clock(lambda: X.gp_curve(s, Ms, eps), 1)
    with torch.no_grad():
        OUT["eval_own_s"], _ = clock(lambda: X.own_fresh(plain, s, Ms), 1)
    OUT["eval_streams_per_stratum"] = N
    cfg = DR.configs("R-evid", n=1)[0] if hasattr(DR, "configs") else None
    try:
        OUT["conv_revid_traj_s"], _ = clock(lambda: DR.conv_traj(s["xp"], s["yp"], "R-evid", cfg), 1)
    except Exception as ex:                                                            # report, do not fail the profile
        OUT["conv_revid_error"] = repr(ex)[:200]


class TinyICL(nn.Module):
    """Causal Transformer over a lifetime of (x, y) tokens; for cost measurement only."""
    def __init__(self, d_model, layers, heads=4):
        super().__init__()
        self.inp = nn.Linear(D + 3, d_model)
        self.pos = nn.Parameter(torch.zeros(1, 512, d_model))
        lay = nn.TransformerEncoderLayer(d_model, heads, 4 * d_model, dropout=0.0, batch_first=True, norm_first=True)
        self.enc = nn.TransformerEncoder(lay, layers)
        self.out = nn.Linear(d_model, 1)

    def forward(self, tok):
        n = tok.shape[1]
        mask = torch.triu(torch.full((n, n), float("-inf")), 1)
        return self.out(self.enc(self.inp(tok) + self.pos[:, :n], mask=mask))[..., 0]


def tf_step():
    n_tok = 72 * 5 + 10 + 16                                                           # lifetime examples + probe examples + queries
    for name, dm, ly in (("small", 64, 4), ("medium", 128, 6), ("large", 256, 8)):
        model = TinyICL(dm, ly)
        opt = torch.optim.Adam(model.parameters(), 3e-4)
        tok, tgt = torch.randn(12, n_tok, D + 3), torch.randn(12, n_tok)

        def step():
            loss = (model(tok) - tgt).square().mean()
            opt.zero_grad()
            loss.backward()
            opt.step()
            return loss.item()
        sec, _ = clock(step, 2)
        OUT[f"tf_{name}_step_s"], OUT[f"tf_{name}_params"] = sec, sum(p.numel() for p in model.parameters())


def rank4():
    H.SPLITS["p13-prof-r4"] = "p13-prof-r4"
    try:
        with V10.setting(rmax=4):
            t = time.process_time()
            s = H.streams(L.CLS[0], "p13-prof-r4", L.ENVS[2])
            OUT["rank4_streams_s"] = time.process_time() - t
            OUT["rank4_ranks_seen"] = sorted(set(s["r"].tolist()))
            OUT["rank4_y2"] = s["yp"].square().mean().item()
    except Exception as ex:
        OUT["rank4_error"] = repr(ex)[:300]


if __name__ == "__main__":
    out = sys.argv[1]
    t0 = time.process_time()
    for fn in (net_step, writer_step, eval_stratum):
        try:
            fn()
        except Exception as ex:
            OUT[f"{fn.__name__}_error"] = repr(ex)[:300]
        print(fn.__name__, {k: (round(v, 3) if isinstance(v, float) else v) for k, v in OUT.items()}, flush=True)
    if "--tf" in sys.argv:
        tf_step()
    if "--rank4" in sys.argv:
        rank4()
    OUT["max_rss_mb"], OUT["profile_cpu_s"] = rss_mb(), time.process_time() - t0
    json.dump(OUT, open(out, "w"), indent=1)
    print(json.dumps(OUT, indent=1))
