"""Phase 13 ICL-Transformer baseline (research/rsi_phase13_plan.md section 3). Implemented and smoke-tested only; not trained.

A causal Transformer reads the whole lifetime as a token stream and predicts every target from the past:
  token t = [x_t (D), y_{t-1}, has_prev_y, new_task, is_query]
so the model never sees y_t at position t (leak-free under the causal mask). Queries carry no labels; the first query token carries
the last probe example's label, later query tokens carry none.

Training (same training streams as the learned writer, p12_lw.streams_train1, 7 environments x PER_ENV lifetimes per step): each
step draws one probe index i and one n in 0..10 for the whole batch; sequence = history tasks before probe i (5 examples each),
then n probe examples, then the 16 queries. Loss = mean squared error over all labelled history/probe positions and the queries,
/ ERR_NORM. Evaluation: the identical probe protocol as the geometry arms: for each probe i and n = 0..10 the queries' NMSE ->
curve [N, 18, 11]. 'task' mode drops the history (per-task in-context learning only).
"""
import json
import os
import sys
import time

import torch
import torch.nn as nn

import p12_lw as L
from p2_tasks import ERR_NORM

D, PROBES = L.D, L.PROBES
SHORT = 5
SIZES = {"small": (64, 4), "medium": (128, 6), "large": (256, 8)}
DEV = torch.device(os.environ.get("RSI_DEVICE", "cpu"))


class ICL(nn.Module):
    def __init__(self, size, heads=4, max_len=512):
        super().__init__()
        dm, ly = SIZES[size]
        self.inp = nn.Linear(D + 4, dm)
        self.pos = nn.Parameter(torch.zeros(1, max_len, dm))
        lay = nn.TransformerEncoderLayer(dm, heads, 4 * dm, dropout=0.0, batch_first=True, norm_first=True)
        self.enc = nn.TransformerEncoder(lay, ly)
        self.out = nn.Linear(dm, 1)
        nn.init.normal_(self.pos, std=0.02)

    def forward(self, tok):
        n = tok.shape[1]
        mask = torch.triu(torch.full((n, n), float("-inf"), device=tok.device), 1)
        return self.out(self.enc(self.inp(tok) + self.pos[:, :n], mask=mask, is_causal=True))[..., 0]


def eval_view(s, i):
    """Probe i of an evaluation stream: history = tasks before the probe."""
    j = PROBES[i]
    return dict(xh=s["xp"][:, :j, :SHORT], yh=s["yp"][:, :j, :SHORT], xn=s["xn"][:, i], yn=s["yn"][:, i], xq=s["xq"][:, i], yq=s["yq"][:, i])


def train_view(s, j):
    """Training stream (p12_lw.streams_train1): task j plays the probe (its 5 observed + 5 extra examples, its 16 queries)."""
    return dict(xh=s["xp"][:, :j, :SHORT], yh=s["yp"][:, :j, :SHORT], xn=s["xe"][:, j], yn=s["ye"][:, j], xq=s["xq"][:, j], yq=s["yq"][:, j])


def build_seq(v, n, history=True):
    """view v -> tokens [N, T, D+4], targets [N, T], query slice."""
    N = v["xq"].shape[0]
    xs, ys, newt = [], [], []
    if history and v["xh"].shape[1] > 0:
        J = v["xh"].shape[1]
        xs.append(v["xh"].reshape(N, -1, D)), ys.append(v["yh"].reshape(N, -1))
        nt = torch.zeros(N, J, SHORT)
        nt[:, :, 0] = 1
        newt.append(nt.reshape(N, -1))
    xs.append(v["xn"][:, :n]), ys.append(v["yn"][:, :n])
    nt = torch.zeros(N, n)
    if n > 0:
        nt[:, 0] = 1
    newt.append(nt)
    xq, yq = v["xq"], v["yq"]
    x = torch.cat(xs + [xq], 1)
    y = torch.cat(ys + [yq], 1)
    nl = x.shape[1] - xq.shape[1]                                                 # labelled positions before the queries
    isq = torch.zeros(N, x.shape[1])
    isq[:, nl:] = 1
    nwt = torch.cat(newt + [torch.zeros(N, xq.shape[1])], 1)
    if n == 0:
        nwt[:, nl] = 1                                                            # the queries start the probe task
    yprev, has = torch.zeros(N, x.shape[1]), torch.zeros(N, x.shape[1])
    yprev[:, 1:nl + 1] = y[:, :nl]                                                # label of the previous labelled position
    has[:, 1:nl + 1] = 1
    tok = torch.cat([x, yprev[..., None], has[..., None], nwt[..., None], isq[..., None]], -1)
    return tok, y, slice(nl, x.shape[1])


def loss_step(model, s, g):
    j = int(torch.randint(1, s["xp"].shape[1] - 1, (1,), generator=g))
    n = int(torch.randint(11, (1,), generator=g))
    tok, y, qs = build_seq(train_view(s, j), n)
    pred = model(tok.to(DEV))
    return (pred - y.to(DEV)).square().mean() / ERR_NORM


@torch.no_grad()
def probe_curve(model, s, history=True):
    """NMSE of the 16 queries after n = 0..10 probe examples, for every probe -> [N, 18, 11]."""
    out = []
    for i in range(len(PROBES)):
        row = []
        for n in range(11):
            tok, y, qs = build_seq(eval_view(s, i), n, history)
            pred = model(tok.to(DEV)).cpu()
            row.append((pred[:, qs] - y[:, qs]).square().mean(1) / ERR_NORM)
        out.append(torch.stack(row, 1))
    return torch.stack(out, 1)


def train(seed, size, steps, out, lr=3e-4, log_every=100, ck_every=2500):
    torch.manual_seed(seed)
    os.makedirs(out, exist_ok=True)
    model = ICL(size).to(DEV)
    opt = torch.optim.AdamW(model.parameters(), lr, weight_decay=0.01)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda t: min(1, (t + 1) / 500) * 0.5 * (1 + torch.cos(torch.tensor(3.14159 * t / steps)).item()))
    first, log, t0 = 0, [], time.process_time()
    last = f"{out}/last.pt"
    if os.path.exists(last):
        st = torch.load(last, weights_only=False)
        model.load_state_dict(st["model"]), opt.load_state_dict(st["opt"]), sched.load_state_dict(st["sched"])
        first, log = st["step"], st["log"]
    g = torch.Generator()
    for step in range(first, steps):
        g.manual_seed((seed + 1) * 1_000_003 + step * 7919)
        s = L.train_batch(seed, step + 1)                                         # the writer's training streams (training tag)
        loss = loss_step(model, s, g)
        opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        sched.step()
        log.append([step + 1, loss.item()])
        if (step + 1) % log_every == 0:
            print(time.strftime("%H:%M"), "icl", size, seed, step + 1, f"loss {sum(l[1] for l in log[-log_every:]) / log_every:.4f}", flush=True)
        if (step + 1) % ck_every == 0 or step + 1 == steps:
            torch.save({"model": model.state_dict(), "opt": opt.state_dict(), "sched": sched.state_dict(), "step": step + 1, "log": log}, last + ".tmp")
            os.replace(last + ".tmp", last)
    json.dump(dict(seed=seed, size=size, steps=steps, lr=lr, cpu_s=time.process_time() - t0, device=str(DEV),
                   params=sum(p.numel() for p in model.parameters())), open(f"{out}/done.json", "w"))
    return model


if __name__ == "__main__":
    raise SystemExit("training requires approval; see research/rsi_phase13_plan.md (stage T16b)")
