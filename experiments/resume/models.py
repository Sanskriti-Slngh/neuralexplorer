import math, torch, torch.nn as nn, torch.nn.functional as F
from data import NSYM, NOPS, IDS, START, FILL

class Block(nn.Module):
    def __init__(s, d, h):
        super().__init__(); s.h = h; s.n1 = nn.LayerNorm(d); s.n2 = nn.LayerNorm(d)
        s.qkv = nn.Linear(d, 3 * d, bias=False); s.o = nn.Linear(d, d, bias=False); s.mlp = nn.Sequential(nn.Linear(d, 4 * d), nn.GELU(), nn.Linear(4 * d, d))
    def forward(s, x, rope):
        B, L, d = x.shape; q, k, v = s.qkv(s.n1(x)).view(B, L, 3, s.h, d // s.h).permute(2, 0, 3, 1, 4)
        cos, sin = rope
        def rot(a): a1, a2 = a.chunk(2, -1); return torch.cat([a1 * cos - a2 * sin, a1 * sin + a2 * cos], -1).type_as(v)
        x = x + s.o(F.scaled_dot_product_attention(rot(q), rot(k), v, is_causal=True).transpose(1, 2).reshape(B, L, d))
        return x + s.mlp(s.n2(x))

class Base(nn.Module):
    def __init__(s, m, d):
        super().__init__(); s.m, s.d = m, d
        s.et = nn.Embedding(IDS, d); s.eo = nn.Embedding(NOPS, d); s.es = nn.Parameter(torch.randn(m, NSYM, d) / math.sqrt(m))
        s.out = nn.Sequential(nn.LayerNorm(d), nn.Linear(d, m * NSYM))
        for e in (s.et, s.eo): nn.init.normal_(e.weight, std=1.0)
    def sym(s, st): return sum(s.es[i][st[..., i]] for i in range(s.m))
    def tok(s, b):
        x = s.eo(b['op']) + s.et(b['tid']) * b['real'][..., None]
        return x + s.sym(b['state']) * (b['op'] == START)[..., None]               # only START tokens reveal a state
    def done(s, b, st): return s.eo.weight[START] + s.et(b['tid']) + s.sym(st)        # a finished step looks like a START token
    def read(s, h): return s.out(h).unflatten(-1, (s.m, NSYM))
    def ce(s, logits, b, w): 
        l = F.cross_entropy(logits.float().flatten(0, -2), b['state'].flatten(), reduction='none').view(b['state'].shape).mean(-1)
        return (l * w).sum() / w.sum().clamp(min=1)
    def rope(s, L, h, dev):
        n = s.d // h // 2; f = 1.0 / 10000 ** (torch.arange(n, device=dev) / n); a = torch.arange(L, device=dev)[:, None] * f
        return a.cos(), a.sin()

class TF(Base):
    """loops = 1: standard transformer. loops > 1: the same layers applied repeatedly with the input added back each time."""
    def __init__(s, m, d=256, h=8, layers=8, loops=1):
        super().__init__(m, d); s.h, s.loops = h, loops; s.blocks = nn.ModuleList(Block(d, h) for _ in range(layers))
    def core(s, x, rope):
        for b in s.blocks: x = b(x, rope)
        return x
    def forward(s, b):
        x = s.tok(b); r = s.rope(x.shape[1], s.h, x.device); h = torch.zeros_like(x)
        for _ in range(s.loops): h = s.core(h + x, r)
        return s.read(h)
    def loss(s, b): return s.ce(s(b), b, b['real'].float())
    predict = forward

class Scratch(TF):
    """After every operation the model writes the resulting state into its own context, and reads its own writes at test time."""
    def seq(s, b, st):
        w = torch.where(b['real'][..., None], s.done(b, st), s.tok(b)); return torch.stack([s.tok(b), w], 2).flatten(1, 2)
    def loss(s, b):
        x = s.seq(b, b['state']); return s.ce(s.read(s.core(x, s.rope(x.shape[1], s.h, x.device))[:, ::2]), b, b['real'].float())
    def predict(s, b):
        L = b['op'].shape[1]; st = torch.where((b['op'] == START)[..., None], b['state'], 0); logits = []
        for p in range(L):
            sub = {k: v[:, :p + 1] for k, v in b.items()}; x = s.seq(sub, st[:, :p + 1])[:, :-1]
            logits.append(s.read(s.core(x, s.rope(x.shape[1], s.h, x.device))[:, -1]))
            st[:, p] = torch.where((b['op'][:, p] == START)[:, None], st[:, p], logits[-1].argmax(-1))
        return torch.stack(logits, 1)

class Serial(TF):
    """One operation per loop, in sequence order, with no input re-injection. A thread's latest result and its pending operations
    must survive every loop spent on other threads. cs=True adds the wait/hold consistency objective with noise."""
    def __init__(s, m, cs, **k): super().__init__(m, **k); s.cs = cs
    def loss(s, b, steps=2):
        x0 = s.tok(b); isop = b['real'] & (b['op'] != START); rank = isop.cumsum(1); n = rank[:, -1:]
        q = (torch.rand_like(n.float()) * n).long().clamp(max=(n - 1).clamp(min=0)); done = s.done(b, b['state'])
        want = lambda t: torch.where((isop & (rank <= t))[..., None], done, x0)
        h = want(q); r = s.rope(h.shape[1], s.h, h.device); total = 0.
        dist = lambda a, t, w: ((((a - t) ** 2).sum(-1) / (t ** 2).sum(-1)) * w).sum() / w.sum().clamp(min=1)
        if s.cs:
            sig = 0.1 * torch.rand(h.shape[0], 1, 1, device=h.device) * h.detach().pow(2).mean((1, 2), keepdim=True).sqrt()
            h = h + sig * torch.randn_like(h) * ~(isop & (rank == q + 1))[..., None]
        for t in range(1, steps + 1):
            h = s.core(h, r); front = (isop & (rank == q + t)).float(); tgt = want(q + t).detach()
            total = total + s.ce(s.read(h), b, front) + dist(h.float(), tgt.float(), front)
            if s.cs: total = total + dist(h.float(), tgt.float(), 1 - front)
        return total / steps
    def predict(s, b):
        h = s.tok(b); r = s.rope(h.shape[1], s.h, h.device)
        for _ in range(int((b['real'] & (b['op'] != START)).sum(1).max())): h = s.core(h, r)
        return s.read(h)

class GRU(Base):
    def __init__(s, m, d=1024): super().__init__(m, d); s.g = nn.GRU(d, d, batch_first=True)
    def forward(s, b): return s.read(s.g(s.tok(b))[0])
    def loss(s, b): return s.ce(s(b), b, b['real'].float())
    predict = forward

class Slots(Base):
    """A GRU whose state lives in 33 slots. oracle: slot = thread id. Otherwise the address is a learned function of the token."""
    def __init__(s, m, oracle, d=256): super().__init__(m, d); s.oracle = oracle; s.g = nn.GRUCell(d, d); s.a = nn.Linear(d, IDS + 1)
    def forward(s, b):
        x = s.tok(b); B, L, d = x.shape; mem = x.new_zeros(B, IDS + 1, d); outs = []
        A = F.one_hot(torch.where(b['real'], b['tid'], IDS), IDS + 1).type_as(x) if s.oracle else s.a(x).softmax(-1)
        for p in range(L):
            a = A[:, p, :, None]; h = s.g(x[:, p], (a * mem).sum(1)); mem = mem + a * (h[:, None] - mem); outs.append(h)
        return s.read(torch.stack(outs, 1))
    def loss(s, b): return s.ce(s(b), b, b['real'].float())
    predict = forward

def build(name, m):
    return {'tf': lambda: TF(m), 'loop': lambda: TF(m, layers=2, loops=8), 'scratch': lambda: Scratch(m, layers=4),
            'serial': lambda: Serial(m, False, layers=4), 'serial_cs': lambda: Serial(m, True, layers=4),
            'gru': lambda: GRU(m), 'slots': lambda: Slots(m, False), 'oracle': lambda: Slots(m, True)}[name]()
