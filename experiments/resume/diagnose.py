"""Why do slots and serial_cs fail? Usage: python diagnose.py slots|serial|far|hold CKPT..."""
import sys, torch, data, models
from data import J
torch.manual_seed(0)
def load(name, f): n = models.build(name, 4); n.load_state_dict(torch.load(f, map_location='cpu')['net']); return n.eval()
@torch.no_grad()
def slots(f):
    net = load('slots', f); ids = torch.arange(data.IDS); A = torch.stack([net.a(net.eo.weight[o] + net.et(ids)).softmax(-1) for o in range(data.NHARD)]).mean(0)
    top = A.max(-1); home = top.indices; print(f"{f}\n  slots used by the 32 thread ids: {home.unique().numel()}  sizes {sorted(home.bincount().tolist(), reverse=True)[:6]}  mean top weight {top.values.mean():.3f}")
    b, _ = data.tests(1024, 4, 'cpu')['run/1']; ok = (net(b).argmax(-1) == b['state']).all(-1); h = home[b['tid']]; last = b['j'] == J - 1
    r, c = last.nonzero(as_tuple=True); shared = ((h[r] == h[r, c][:, None]) & (b['tid'][r] != b['tid'][r, c][:, None])).any(1)
    for s in (False, True):
        w = shared == s; print(f"  {'shares a slot' if s else 'has its own slot':17s} threads {w.sum().item():5d}  correct {100*ok[r, c][w].float().mean().item() if w.any() else float('nan'):.1f}%")
@torch.no_grad()
def serial(f):
    net = load('serial_cs', f); T = data.tests(128, 4, 'cpu'); print(f)
    def roll(b, loops):
        h = net.tok(b); r = net.rope(h.shape[1], net.h, h.device); out = {}
        isop = b['real'] & (b['op'] != data.START); rank = isop.cumsum(1)
        for t in range(1, loops + 1):
            h = net.core(h, r); ok = (net.read(h).argmax(-1) == b['state']).all(-1)
            if t in (1, 2, 4, 8, 15, 30, 45, 60, 90, 120): out[t] = (ok[isop & (rank <= t)].float().mean().item(), ok[isop & (rank == t)].float().mean().item() if (rank == t).any() and t <= rank.max() else float('nan'))
        return out
    for c in ('K/1', 'K/4', 'run/16', 'run/1', 'gap_hard/112'):
        print(f"  {c:7s} ops {int((T[c][0]['real'][0] & (T[c][0]['op'][0] != data.START)).sum()):3d} | loop: % of finished states correct (just-executed one)  " + '  '.join(f"{t}: {100*a:.0f} ({100*e:.0f})" for t, (a, e) in roll(T[c][0], 120).items()))
@torch.no_grad()
def far(f, n=512):
    """16-slot spacing at length 256 (beyond training): are the target's errors caused by other threads or by distance alone?"""
    name = 'loop' if 'loop' in f else 'tf'; net = load(name, f); g = torch.Generator().manual_seed(10_000); c = data.content(n, 16, 4, 'cpu', g, torch.zeros(n, 16, dtype=torch.bool))
    order = torch.arange(16).float().expand(n, 16); out = []
    for K in (1, 2, 8, 16):
        b = data.assemble(c, J * (torch.arange(16) < K).long().expand(n, 16), data.quantum_key(order, 1)); t = b['real'] & (b['k'] == 0)
        ok = torch.cat([(net({k: v[i:i + 128] for k, v in b.items()}).argmax(-1) == b['state'][i:i + 128]).all(-1) for i in range(0, n, 128)])
        out.append(f"K={K}: " + ' '.join(f"{100*ok[t & (b['j'] == j)].float().mean():.0f}" for j in (5, 7, 8, 9, 11, 13, 15)))
    print(f, '| target every 16th slot, accuracy after 5 7 8 9 11 13 15 operations |', '  '.join(out))
@torch.no_grad()
def hold(f, n=128):
    """Same 15 target operations and 120 loops: does a held state survive idle loops, and does it survive being resumed?"""
    net = load('serial_cs', f); T = data.tests(n, 4, 'cpu'); out = []
    for c in ('K/1', 'K/8', 'gap_hard/112'):
        b, _ = T[c]; h = net.tok(b); r = net.rope(h.shape[1], net.h, h.device)
        for _ in range(120): h = net.core(h, r)
        ok = (net.read(h).argmax(-1) == b['state']).all(-1); t = b['real'] & (b['k'] == 0)
        out.append(f"{c}: " + ' '.join(f"{100*ok[t & (b['j'] == j)].float().mean():.0f}" for j in (1, 4, 7, 8, 9, 12, 15)))
    print(f, '| target after 120 loops, accuracy at operation 1 4 7 8 9 12 15 |', '  '.join(out))
fn = dict(slots=slots, serial=serial, far=far, hold=hold)[sys.argv[1]]
for f in sys.argv[2:]: fn(f)
