"""Checks the benchmark against a plain Python simulation, then runs every model for one step."""
import torch, data, models
assert data.group_size([tuple(p) for p in data.TABLE[:data.NHARD].tolist()]) == 120, 'hard operations must generate S5'
def replay(b, n=40):
    for i in range(n):
        mem = {}
        for p in range(b['op'].shape[1]):
            if not b['real'][i, p]: assert b['op'][i, p] == data.FILL; continue
            t, o = b['tid'][i, p].item(), b['op'][i, p].item()
            if o == data.START: assert t not in mem; mem[t] = b['state'][i, p].tolist()
            else: mem[t] = [data.TABLE[o][x].item() for x in mem[t]]
            assert mem[t] == b['state'][i, p].tolist()
g = torch.Generator().manual_seed(1)
for bl in (False, True):
    b = data.train_batch(64, 4, 'cpu', g, blocked=bl); replay(b)
    sw = ((b['k'][:, 1:] != b['k'][:, :-1]) & b['real'][:, 1:] & b['real'][:, :-1]).sum(1).float(); print('blocked' if bl else 'mixed', 'switches mean/max', sw.mean().item(), sw.max().item(), 'real', b['real'].float().mean().item())
    if bl:
        for i in range(64):                                                          # no thread is ever interrupted
            for k in b['k'][i][b['real'][i]].unique(): pos = ((b['k'][i] == k) & b['real'][i]).nonzero()[:, 0]; assert (pos.diff() == 1).all()
T = data.tests(64, 4, 'cpu')
for c, (b, who) in T.items():
    replay(b, 10); n = b['op'].shape[1]; sw = (b['k'][0, 1:] != b['k'][0, :-1])[b['real'][0, 1:] & b['real'][0, :-1]].sum().item(); pos = ((b['k'][0] == 0) & b['real'][0]).nonzero()[:, 0]
    print(f"{c:16s} len {n} real {b['real'][0].sum().item():3d} switches {sw:3d} target at {pos[0].item()}..{pos[-1].item()} biggest step {pos.diff().max().item()}")
key = lambda b: sorted(zip(b['tid'][0].tolist(), b['j'][0].tolist(), b['op'][0].tolist()))
assert key(T['run/16'][0]) == key(T['run/1'][0]); tgt = lambda b: [(p, o) for p, (o, k, r) in enumerate(zip(b['op'][0].tolist(), b['k'][0].tolist(), b['real'][0].tolist())) if r and k == 0]
assert tgt(T['K/1'][0]) == tgt(T['K/8'][0]) == tgt(T['work/easy'][0])
for m in (1, 4):
    for n in ('tf', 'loop', 'scratch', 'serial', 'serial_cs', 'gru', 'slots', 'oracle'):
        net = models.build(n, m); b = data.train_batch(4, m, 'cpu', g); net.loss(b).backward(); net.eval()
        with torch.no_grad():                                                        # answers must not leak: corrupt all non-START states
            c = dict(b); c['state'] = torch.where((b['op'] == data.START)[..., None], b['state'], (b['state'] + 1) % 5); assert torch.allclose(net.predict(b), net.predict(c), atol=1e-4), n
        print(n, m, f"{sum(p.numel() for p in net.parameters())/1e6:.2f}M ok")
print('SMOKE OK')
