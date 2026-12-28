"""Phase 13 ICL-Transformer baseline (research/rsi_phase13_plan.md section 3). Implemented and smoke-tested only; not trained.

A causal Transformer reads the whole lifetime as a token stream and predicts every target from the past:
  token t = [x_t (D), y_{t-1}, has_prev_y, new_task, is_query]
so the model never sees y_t at position t (leak-free under the causal mask). Queries carry no labels; the first query token carries
the last probe example's label, later query tokens carry none.

Training (same training streams as the learned writer, p12_lw.streams_train1, 7 environments x PER_ENV lifetimes per step): each
step draws one probe task j in 1..71 and one n in 0..10 for the whole batch; sequence = history tasks before j (5 examples each),
then n probe examples, then the 16 queries. Loss = mean squared error over all labelled history/probe positions and the queries,
/ ERR_NORM. Evaluation: the identical probe protocol as the geometry arms: for each probe i and n = 0..10 the queries' NMSE ->
curve [N, 18, 11]; icl_e gives e(1-10) and e(1-3) exactly as p12_s0.probe_e (means over n = 1..10 and 1..3). 'task' mode drops the
history (per-task in-context learning only).

Audit fixes (2026-12-28, research/rsi_phase13_r0_plan.md section 6; before any training):
- Positional coverage. Absolute token positions reached 386 at evaluation (probe 72: 72 history tasks) but at most 376 in training (j <= 70),
  so evaluation used untrained positions. Positions are now (recency, slot): recency = tasks before the probe task (0 = the probe task),
  clipped at RMAX_REC = 71, the largest training value; slot = example index within its task (queries: slot 10). Training j now covers
  1..71. At evaluation only the oldest history task of the last probe (recency 72) shares the recency-71 embedding.
- Probe protocol. The plan said 0-20 probe examples; the evaluation streams hold 10 per probe task (p4_tasks.LONG) and every geometry arm
  reports e(1-10), so the protocol is n = 0..10, with e(1-10) = mean over n = 1..10 (icl_e).
- Training exposure. MATCHED_STEPS = 2,000 steps of p12_lw.train_batch = the writer's 84,000 lifetimes (identical streams). Longer runs
  see new lifetimes the writer never saw and are reported as "more data than the writer" (done.json records lifetimes_seen).
- Supervision. Both see only labels from within the lifetime plus the noiseless query targets of the training worlds (the writer's
  lw_loss uses the same yq). The Transformer additionally gets next-label losses on history positions; that is information the
  writer also receives (as inputs), and it is reported as a difference in training signal, not hidden.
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
RMAX_REC, QSLOT, NSLOT = 71, 10, 11
MATCHED_STEPS = 2000
DEV = torch.device(os.environ.get("RSI_DEVICE", "cpu"))


class ICL(nn.Module):
    def __init__(self, size, heads=4):
        super().__init__()
        dm, ly = SIZES[size]
        self.inp = nn.Linear(D + 4, dm)
        self.rec = nn.Embedding(RMAX_REC + 1, dm)
        self.slot = nn.Embedding(NSLOT, dm)
        lay = nn.TransformerEncoderLayer(dm, heads, 4 * dm, dropout=0.0, batch_first=True, norm_first=True)
        self.enc = nn.TransformerEncoder(lay, ly)
        self.out = nn.Linear(dm, 1)
        nn.init.normal_(self.rec.weight, std=0.02), nn.init.normal_(self.slot.weight, std=0.02)

    def forward(self, tok, pos):
        rec, slot = pos
        n = tok.shape[1]
        mask = torch.triu(torch.full((n, n), float("-inf"), device=tok.device), 1)
        h = self.inp(tok) + self.rec(rec.clamp(max=RMAX_REC).to(tok.device)) + self.slot(slot.to(tok.device))
        return self.out(self.enc(h, mask=mask, is_causal=True))[..., 0]


def eval_view(s, i):
    """Probe i of an evaluation stream: history = tasks before the probe."""
    j = PROBES[i]
    return dict(xh=s["xp"][:, :j, :SHORT], yh=s["yp"][:, :j, :SHORT], xn=s["xn"][:, i], yn=s["yn"][:, i], xq=s["xq"][:, i], yq=s["yq"][:, i])


def train_view(s, j):
    """Training stream (p12_lw.streams_train1): task j plays the probe (its 5 observed + 5 extra examples, its 16 queries)."""
    return dict(xh=s["xp"][:, :j, :SHORT], yh=s["yp"][:, :j, :SHORT], xn=s["xe"][:, j], yn=s["ye"][:, j], xq=s["xq"][:, j], yq=s["yq"][:, j])


def build_seq(v, n, history=True):
    """view v -> tokens [N, T, D+4], targets [N, T], query slice, positions (recency [T], slot [T])."""
    N = v["xq"].shape[0]
    xs, ys, newt, recs, slots = [], [], [], [], []
    if history and v["xh"].shape[1] > 0:
        J = v["xh"].shape[1]
        xs.append(v["xh"].reshape(N, -1, D)), ys.append(v["yh"].reshape(N, -1))
        nt = torch.zeros(N, J, SHORT)
        nt[:, :, 0] = 1
        newt.append(nt.reshape(N, -1))
        recs.append((J - torch.arange(J))[:, None].expand(J, SHORT).reshape(-1))
        slots.append(torch.arange(SHORT).repeat(J))
    xs.append(v["xn"][:, :n]), ys.append(v["yn"][:, :n])
    recs.append(torch.zeros(n + v["xq"].shape[1], dtype=torch.long))
    slots.append(torch.cat([torch.arange(n), torch.full((v["xq"].shape[1],), QSLOT)]))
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
    return tok, y, slice(nl, x.shape[1]), (torch.cat(recs).long(), torch.cat(slots).long())


def loss_step(model, s, g):
    j = int(torch.randint(1, s["xp"].shape[1], (1,), generator=g))              # 1..71: every recency 0..71 is trained
    n = int(torch.randint(11, (1,), generator=g))
    tok, y, qs, pos = build_seq(train_view(s, j), n)
    pred = model(tok.to(DEV), pos)
    return (pred - y.to(DEV)).square().mean() / ERR_NORM


@torch.no_grad()
def probe_curve(model, s, history=True):
    """NMSE of the 16 queries after n = 0..10 probe examples, for every probe -> [N, 18, 11]."""
    out = []
    for i in range(len(PROBES)):
        row = []
        for n in range(11):
            tok, y, qs, pos = build_seq(eval_view(s, i), n, history)
            pred = model(tok.to(DEV), pos).cpu()
            row.append((pred[:, qs] - y[:, qs]).square().mean(1) / ERR_NORM)
        out.append(torch.stack(row, 1))
    return torch.stack(out, 1)


def icl_e(curve):
    """[N, 18, 11] -> [N, 18, 2]: e(1-10), e(1-3), exactly as p12_s0.probe_e."""
    return torch.stack([curve[..., 1:11].mean(-1), curve[..., 1:4].mean(-1)], -1)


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
    json.dump(dict(seed=seed, size=size, steps=steps, lifetimes_seen=steps * len(L.ENVS) * L.PER_ENV,
                   matched_to_writer=steps <= MATCHED_STEPS, lr=lr, cpu_s=time.process_time() - t0, device=str(DEV),
                   params=sum(p.numel() for p in model.parameters())), open(f"{out}/done.json", "w"))
    return model


if __name__ == "__main__":
    raise SystemExit("training requires approval; see research/rsi_phase13_plan.md (stage T16b)")
