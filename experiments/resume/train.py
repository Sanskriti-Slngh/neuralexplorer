import argparse, json, math, os, time, torch
import data, models
p = argparse.ArgumentParser(); p.add_argument('model'); p.add_argument('--m', type=int, default=4); p.add_argument('--seed', type=int, default=0)
p.add_argument('--steps', type=int, default=20000); p.add_argument('--bs', type=int, default=256); p.add_argument('--lr', type=float)
p.add_argument('--blocked', action='store_true'); p.add_argument('--out', default='out'); p.add_argument('--n', type=int, default=2048); p.add_argument('--tag', default='')
a = p.parse_args(); dev = 'cuda' if torch.cuda.is_available() else 'cpu'; torch.set_float32_matmul_precision('high')
name = f"{a.model}_m{a.m}_s{a.seed}{'_blocked' if a.blocked else ''}{a.tag}"; os.makedirs(a.out, exist_ok=True); ck = f'{a.out}/{name}.pt'; res = f'{a.out}/{name}.json'
if os.path.exists(res): print('already done', name); raise SystemExit
torch.manual_seed(a.seed); net = models.build(a.model, a.m).to(dev); lr = a.lr or (1e-3 if a.model in ('gru', 'slots', 'oracle') else 3e-4)
opt = torch.optim.AdamW(net.parameters(), lr=lr, weight_decay=0.01, betas=(0.9, 0.98)); gen = torch.Generator(device=dev); start = 0; hist = []
sched = lambda i: lr * min(1, (i + 1) / 500) * (0.02 + 0.98 * 0.5 * (1 + math.cos(math.pi * i / a.steps)))
amp = lambda: torch.autocast(dev, dtype=torch.bfloat16, enabled=dev == 'cuda' and a.model not in ('gru', 'slots', 'oracle'))
if os.path.exists(ck): s = torch.load(ck, map_location=dev); net.load_state_dict(s['net']); opt.load_state_dict(s['opt']); start = s['i']; hist = s['hist']; print('resumed at', start)

@torch.no_grad()
def evaluate(n, only=None, seed=10_000):
    net.eval(); out = {}
    for cond, (b, who) in data.tests(n, a.m, dev, seed).items():
        if only and cond not in only: continue
        preds = []
        for i in range(0, n, 512):
            with amp(): preds.append(net.predict({k: v[i:i + 512] for k, v in b.items()}).argmax(-1))
        ok = (torch.cat(preds) == b['state']).all(-1); w = b['real'] if who == 'all' else b['real'] & (b['k'] == 0)
        out[cond] = [round((ok & w & (b['j'] == j)).sum().item() / max(1, (w & (b['j'] == j)).sum().item()), 4) for j in range(1, data.J)]   # accuracy by depth
    net.train(); return out
PEEK = ('gap_filler/0', 'run/16', 'run/1', 'K/1'); t0 = time.time(); print(name, sum(q.numel() for q in net.parameters()), 'params', flush=True)
for i in range(start, a.steps):
    gen.manual_seed(a.seed * 10 ** 7 + i); b = data.train_batch(a.bs, a.m, dev, gen, blocked=a.blocked)
    for g in opt.param_groups: g['lr'] = sched(i)
    with amp(): loss = net.loss(b)
    opt.zero_grad(set_to_none=True); loss.backward(); gn = torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0); opt.step()
    if not math.isfinite(loss.item()): raise SystemExit(f'{name}: loss is not finite at step {i}')
    if (i + 1) % 2000 == 0 or i + 1 == a.steps:
        e = {k: v[-1] for k, v in evaluate(min(512, a.n), PEEK, seed=20_000).items()}; hist.append([i + 1, loss.item(), e])
        print(f'{i+1} loss {loss.item():.4f} gn {gn:.2f} {e} {time.time()-t0:.0f}s', flush=True)
        torch.save(dict(net=net.state_dict(), opt=opt.state_dict(), i=i + 1, hist=hist), ck + '.tmp'); os.replace(ck + '.tmp', ck)
r = evaluate(a.n); json.dump(dict(args=vars(a), hist=hist, depth_acc=r, final={k: v[-1] for k, v in r.items()}), open(res, 'w')); print('FINAL', {k: v[-1] for k, v in r.items()})
