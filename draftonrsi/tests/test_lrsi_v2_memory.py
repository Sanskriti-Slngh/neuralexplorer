"""Experiments 4 / 5b: memory read tests (CPU, tiny configuration, synthetic stores)."""
import numpy as np, pytest, torch
from srsi_lrsi import v2 as V, exp45 as X
from srsi_lrsi.fast_state import augmentations
from srsi_lrsi.synthetic import make_stores
from srsi_lrsi.trm_lite import TRMLite
torch.set_num_threads(2)
TINY = dict(d=32, heads=2, H_cycles=2, L_cycles=2, enc_layers=1, batch31=1, max_batch=6, n_max=3, warmup=1, max_ctx=3, lr=1e-2)

@pytest.fixture(scope="module")
def tasks(tmp_path_factory):
    syn = make_stores(tmp_path_factory.mktemp("mem"))
    return V.load_arcmini(syn / "arcmini", "base")

def tr(tasks, out, **k):
    return V.V2Trainer(V.V2Config(**{**TINY, **k}), tasks, out)

def test_zero_init_memory_changes_nothing_at_start(tasks, tmp_path):
    a = tr(tasks, tmp_path / "a", memory="none"); b = tr(tasks, tmp_path / "b", memory="demos")
    t = tasks[0]; augs = augmentations(2, 0)
    ra = X.gen_eval(a.model, a.enc, None, "none", t.pairs[:-1], t.pairs[-1][0], augs, t.bucket, "cpu")
    rb = X.gen_eval(b.model, b.enc, b.mem, "demos", t.pairs[:-1], t.pairs[-1][0], augs, t.bucket, "cpu")
    assert ra["grids"] == rb["grids"] and np.array_equal(ra["pred"], rb["pred"]) and np.allclose(ra["q"], rb["q"], atol=1e-6)
    ma = a.train_step(); mb = b.train_step()
    assert abs(ma["loss"] - mb["loss"]) < 1e-6                                  # identical first loss
    for _ in range(3):
        mb = b.train_step()
    assert mb["grad_norm_memory"] > 0 and b.mem.out.weight.abs().sum() > 0      # the memory read learns

def _add(b, kind, t, demos):
    ctx = V._enc_ctx(demos, augmentations(1, 0)[0], t.bucket)
    x = torch.tensor(V.encode_grid(t.pairs[-1][0], t.bucket))[None]
    with torch.no_grad():
        return V.memory_add(b.model, b.enc, b.mem, kind, x, ctx, torch.ones(1, ctx.shape[1], dtype=torch.bool), t.bucket)

def test_query_memory_ignores_demonstrations(tasks, tmp_path):
    b = tr(tasks, tmp_path / "q", memory="query")
    torch.nn.init.normal_(b.mem.out.weight, 0, 0.1)
    t, u = tasks[0], tasks[5]
    a1, a2 = _add(b, "query", t, t.pairs[:-1]), _add(b, "query", t, u.pairs[:-1])
    assert a1.abs().sum() > 0 and torch.equal(a1, a2)                     # depends on the query only

def test_demo_memory_uses_the_memory_demonstrations(tasks, tmp_path):
    b = tr(tasks, tmp_path / "d", memory="demos")
    torch.nn.init.normal_(b.mem.out.weight, 0, 0.5)
    t, u = tasks[0], tasks[5]
    a1, a2 = _add(b, "demos", t, t.pairs[:-1]), _add(b, "demos", t, u.pairs[:-1])
    assert a1.abs().sum() > 0 and not torch.allclose(a1, a2)              # depends on the memory's demonstrations

def test_load_a_memoryless_checkpoint_into_a_memory_trainer_and_resume_exactly(tasks, tmp_path):
    a = tr(tasks, tmp_path / "a", memory="none")
    for _ in range(2):
        a.train_step()
    a.save("base.pt")
    b = tr(tasks, tmp_path / "b", memory="demos"); b.load(tmp_path / "a" / "base.pt")
    assert float(b.mem.out.weight.detach().abs().sum()) == 0 and "mem" in b.ema
    for _ in range(2):
        b.train_step()
    b.save("mid.pt")
    for _ in range(2):
        b.train_step()
    c = tr(tasks, tmp_path / "c", memory="demos"); c.load(tmp_path / "b" / "mid.pt")
    for _ in range(2):
        c.train_step()
    for (k, x), (_, y) in zip(b.mem.state_dict().items(), c.mem.state_dict().items()):
        assert torch.equal(x, y), k
    b.export(tmp_path / "e.pt"); m, e, mem, kind, ck = V.load_v2_mem(tmp_path / "e.pt")
    assert kind == "demos" and mem is not None

def test_shuffled_outputs_is_a_derangement():
    d = [(np.full((2, 2), i, np.int8), np.full((2, 2), i + 5, np.int8)) for i in range(3)]
    s = X.shuffled_outputs(d)
    assert all(not np.array_equal(y, d[i][1]) for i, (_, y) in enumerate(s)) and [x for x, _ in s] == [x for x, _ in d]
