"""Audit tests for the ICL Transformer (p13_icl.py; research/rsi_phase13_r0_plan.md section 6). No training. Run with RSI_D=16."""
import torch

import p12_lw as L
import p12_s0 as S
import p13_icl as I

ok_all = []


def ok(name, cond, extra=""):
    ok_all.append(bool(cond))
    print(("PASS " if cond else "FAIL ") + name + (f"  ({extra})" if extra else ""), flush=True)


s = L.eval_streams("quad", "a", "stationary")
s = {k: (v[:3] if hasattr(v, "shape") and v.dim() > 0 and v.shape[0] == 40 else v) for k, v in s.items()}
tb = {k: v[:3] for k, v in L.train_batch(0, 1).items()}

# coverage: every recency used at evaluation (after clipping) is reachable in training
ev_rec = set()
for i in range(len(I.PROBES)):
    for n in (0, 10):
        _, _, _, (rec, slot) = I.build_seq(I.eval_view(s, i), n)
        ev_rec |= set(rec.clamp(max=I.RMAX_REC).tolist())
tr_rec = set()
for j in range(1, tb["xp"].shape[1]):
    _, _, _, (rec, slot) = I.build_seq(I.train_view(tb, j), 10)
    tr_rec |= set(rec.tolist())
ok("positional coverage: evaluation recencies (clipped) are a subset of training recencies", ev_rec <= tr_rec, f"eval max {max(ev_rec)}, train max {max(tr_rec)}")
g = torch.Generator().manual_seed(0)
js = {int(torch.randint(1, tb["xp"].shape[1], (1,), generator=g)) for _ in range(3000)}
ok("training probe index covers 1..71", js == set(range(1, 72)), f"{min(js)}..{max(js)}")
tok, y, qs, (rec, slot) = I.build_seq(I.eval_view(s, len(I.PROBES) - 1), 10)
ok("last probe: 72 history tasks, sequence 386 tokens, only recency 72 clipped", tok.shape[1] == 386 and (rec > I.RMAX_REC).sum() == I.SHORT,
   f"len {tok.shape[1]}, clipped {(rec > I.RMAX_REC).sum().item()}")
ok("slots: history 0..4, probe examples 0..9, queries 10", set(slot.tolist()) == set(range(11)))

# leak-free tokens
nl = qs.start
ok("no label at its own position; label t-1 at position t", tok[:, 0, I.D + 1].sum() == 0 and torch.equal(tok[:, 1:nl + 1, I.D], y[:, :nl]))
ok("queries carry no labels after the first", tok[:, nl + 1:, I.D + 1].sum() == 0)

# probe protocol identical to the geometry arms
ok("10 probe examples per probe task (protocol n = 0..10)", s["xn"].shape[2] == 10)
cur = torch.rand(3, 18, 11)
ref = torch.stack([cur[..., 1:11].mean(-1), cur[..., 1:4].mean(-1)], -1)
ok("icl_e = probe_e convention (means over n = 1..10 and 1..3)", torch.equal(I.icl_e(cur), ref))
tok0, y0, qs0, _ = I.build_seq(I.eval_view(s, 2), 4)
ok("probe uses the first n examples and the same 16 queries as the GP readout",
   torch.equal(tok0[:, qs0.start - 4:qs0.start, :I.D], s["xn"][:, 2, :4]) and torch.equal(tok0[:, qs0, :I.D], s["xq"][:, 2]))

# model runs at every length; exposure constant
m = I.ICL("small")
out = m(tok, (rec, slot))
ok("model runs on the longest evaluation sequence", torch.isfinite(out).all() and out.shape == y.shape)
ok("matched exposure = the writer's lifetimes (2,000 steps x 42)", I.MATCHED_STEPS * len(L.ENVS) * L.PER_ENV == 84_000)

print(f"{sum(ok_all)} of {len(ok_all)} passed")
raise SystemExit(0 if all(ok_all) else 1)
