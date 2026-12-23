"""Interleaved state-tracking threads. A batch is a grid of (thread k, step j) cells placed in time by sorting a float key;
cells that are not used become filler. Step 0 is START (carries the initial symbols); steps 1.. are operations."""
import itertools, torch
NSYM, NHARD, NEASY, IDS, J = 5, 6, 2, 32, 16
START, FILL = NHARD + NEASY, NHARD + NEASY + 1
NOPS = FILL + 1

def op_table():
    g = torch.Generator().manual_seed(0)
    allp = [p for p in itertools.permutations(range(NSYM)) if p != tuple(range(NSYM))]
    hard = [allp[i] for i in torch.randperm(len(allp), generator=g)[:NHARD].tolist()]
    easy = [tuple((i + s) % NSYM for i in range(NSYM)) for s in (1, 2)]          # powers of one 5-cycle: these commute
    return torch.tensor(hard + easy)
TABLE = op_table()

def group_size(perms):
    seen = {tuple(range(NSYM))}; todo = list(seen)
    while todo:
        a = todo.pop()
        for p in perms:
            c = tuple(p[x] for x in a)
            if c not in seen: seen.add(c); todo.append(c)
    return len(seen)

def content(B, Kmax, m, dev, gen, easy=None):
    """Thread ids, operations, initial symbols and the state after every step, independent of any schedule."""
    tid = torch.rand(B, IDS, device=dev, generator=gen).argsort(1)[:, :Kmax]
    ops = torch.randint(0, NHARD, (B, Kmax, J), device=dev, generator=gen)
    eops = torch.randint(NHARD, NHARD + NEASY, (B, Kmax, J), device=dev, generator=gen)
    if easy is None: easy = torch.rand(B, Kmax, device=dev, generator=gen) < 0.25
    ops = torch.where(easy[..., None], eops, ops); ops[..., 0] = START
    init = torch.randint(0, NSYM, (B, Kmax, m), device=dev, generator=gen)
    tab = TABLE.to(dev); s = [init]
    for j in range(1, J): s.append(tab[ops[..., j, None].expand(-1, -1, m), s[-1]])
    return dict(tid=tid, ops=ops, state=torch.stack(s, 2))                        # state: B,Kmax,J,m

def assemble(c, T, key):
    """T[B,Kmax] = tokens used per thread (0 = unused); key[B,Kmax,J] = time of each cell."""
    B, Kmax, _, m = c['state'].shape; dev = key.device
    j = torch.arange(J, device=dev).expand(B, Kmax, J); k = torch.arange(Kmax, device=dev)[None, :, None].expand(B, Kmax, J)
    o = key.reshape(B, -1).argsort(dim=1, stable=True)
    take = lambda a: a.reshape(B, -1).gather(1, o)
    real = take(j < T[..., None])
    return dict(tid=take(c['tid'][..., None].expand(B, Kmax, J)).masked_fill(~real, 0), op=take(c['ops']).masked_fill(~real, FILL),
                state=c['state'].reshape(B, -1, m).gather(1, o[..., None].expand(-1, -1, m)), real=real, k=take(k), j=take(j))

def quantum_key(order, q):
    """Round robin in which each thread runs q steps per turn. q = 16 is one thread after another."""
    j = torch.arange(J, device=order.device)
    return ((j // q) * 1000. + (j % q))[None, None] + order[..., None] * 1000. / order.shape[1]

def train_batch(B, m, dev, gen, Kmax=8, blocked=False):
    r = lambda *s: torch.rand(*s, device=dev, generator=gen)
    c = content(B, Kmax, m, dev, gen)
    K = torch.randint(1, Kmax + 1, (B, 1), device=dev, generator=gen)
    T = torch.randint(2, J + 1, (B, Kmax), device=dev, generator=gen)
    T = torch.where(r(B, 1) < 0.5, torch.full_like(T, J), T) * (torch.arange(Kmax, device=dev)[None] < K)
    order = r(B, Kmax).argsort(1).float(); j = torch.arange(J, device=dev)[None, None]
    norm = lambda a: a / (a.flatten(1).amax(1)[:, None, None] + 1)
    if blocked: key = norm(quantum_key(order, 16))
    else:
        opts = [norm(quantum_key(order, q)) for q in (1, 2, 4, 8, 16)] + [r(B, Kmax, J).sort(-1).values]
        u = r(B, Kmax, 2).sort(-1).values; cut = torch.randint(1, J, (B, Kmax, 1), device=dev, generator=gen)
        opts += [torch.where(j < cut, u[..., :1], u[..., 1:]) + j * 1e-5] * 2      # one long gap per thread
        key = torch.stack(opts, 1)[torch.arange(B, device=dev), torch.randint(0, len(opts), (B,), device=dev, generator=gen)]
    clump = r(B, 4).gather(1, torch.randint(0, 4, (B, Kmax * J), device=dev, generator=gen)).view(B, Kmax, J)
    if blocked:                                                                     # filler only between threads
        clump = norm(quantum_key(order, 16)).gather(1, torch.randint(0, Kmax, (B, Kmax, 1), device=dev, generator=gen).expand(-1, -1, J))[..., :1].expand(-1, -1, J) - 1e-4
        fk = clump
    else: fk = torch.where(r(B, 1, 1) < 0.5, r(B, Kmax, J), clump)
    return assemble(c, T, torch.where(j < T[..., None], key, fk))

def tests(B, m, dev, seed=10_000):
    """name -> (batch, threads to score). Conditions within a family share the same content."""
    fresh = lambda Kmax, easy=None: content(B, Kmax, m, dev, torch.Generator(device=dev).manual_seed(seed), easy)
    no = lambda Kmax: torch.zeros(B, Kmax, dtype=torch.bool, device=dev)
    order = lambda Kmax: torch.arange(Kmax, device=dev).float().expand(B, Kmax)
    full = lambda Kmax, K: J * (torch.arange(Kmax, device=dev) < K).long().expand(B, Kmax)
    out = {}; h = fresh(8, no(8))
    for q in (16, 8, 4, 2, 1): out[f'run/{q}'] = (assemble(h, full(8, 8), quantum_key(order(8), q)), 'all')
    for K in (1, 2, 4, 8): out[f'K/{K}'] = (assemble(h, full(8, K), quantum_key(order(8), 1)), 'target')
    ez = no(8).clone(); ez[:, 1:] = True; e = fresh(8, ez)
    for name, c, K in (('filler', h, 1), ('easy', e, 8), ('hard', h, 8)): out[f'work/{name}'] = (assemble(c, full(8, K), quantum_key(order(8), 1)), 'target')
    j = torch.arange(J, device=dev)[None, None].expand(B, 8, J).float()
    for kind in ('hard', 'filler'):
        for t in (0, 2, 4, 8, 16):                                                  # 7 other threads x t tokens inside the gap
            T = full(8, 8).clone(); T[:, 1:] = t if kind == 'hard' else 0
            key = torch.where(j < t, 100 + j + order(8)[..., None] / 8, j - 1000.)    # unused cells go before the target starts
            key = key.clone(); key[:, 0] = torch.where(j[:, 0] < 8, j[:, 0], 1000 + j[:, 0])
            out[f'gap_{kind}/{7*t}'] = (assemble(h, T, key), 'target')
    x = fresh(16, no(16))
    for q in (16, 1): out[f'extra_run/{q}'] = (assemble(x, full(16, 16), quantum_key(order(16), q)), 'all')
    return out
