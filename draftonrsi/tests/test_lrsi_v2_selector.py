"""Selector unit tests (CPU, synthetic records): features use no target; the set model is permutation-equivariant and respects
padding; the decision modes behave as specified."""
import numpy as np, torch
from srsi_lrsi import selector as SEL

def rec(N=8, seed=0):
    r = np.random.default_rng(seed)
    grids = ["2x2:1234", "2x2:1111", "1x3:123"]
    pred = np.stack([r.integers(-1, 3, N), r.integers(0, 3, N)]).astype(np.int16)
    return {"grids": grids, "pred": pred, "q": r.normal(0, 2, (2, N)).astype(np.float32), "zH": r.normal(0, 1, (2, N, 256)).astype(np.float16),
            "tv": r.normal(0, 1, (N, 256)).astype(np.float16), "d8": r.integers(0, 8, N).astype(np.int8)}

DEMOS = [(np.array([[1, 2], [3, 4]], np.int8), np.array([[1, 2], [3, 4]], np.int8)), (np.array([[2, 2], [3, 1]], np.int8), np.array([[2, 2], [3, 1]], np.int8))]
Q = np.array([[1, 1], [1, 1]], np.int8)

def test_features_shapes_and_winner():
    f = SEL.features(rec(), DEMOS, Q, 8)
    C = len(f["gids"])
    assert f["B"].shape == (C, 2) and f["F"].shape == (C, SEL.N_F) and f["T"].shape == (C, SEL.N_T) and f["R"].shape == (C, 512)
    assert f["F"][f["win"], 6] == 1.0 and f["B"][:, 1].argmax() == f["win"]

def test_set_model_is_permutation_equivariant_and_ignores_padding():
    items = [SEL.features(rec(seed=s), DEMOS, Q, 8) for s in range(3)]
    for it in items:
        it["label"] = np.zeros(len(it["gids"]), np.float32); it["label"][0] = 1
    m = SEL.SetSelector(seed=0); m.eval()
    b = SEL.collate(items)
    s1, g1 = m(b)
    it = items[0]; perm = np.arange(len(it["gids"]))[::-1].copy()
    p = {k: (v[perm] if isinstance(v, np.ndarray) and v.ndim >= 1 and len(v) == len(it["gids"]) else v) for k, v in it.items()}
    p["gids"] = [it["gids"][i] for i in perm]; p["win"] = int(np.where(perm == it["win"])[0][0])
    s2, g2 = m(SEL.collate([p] + items[1:]))
    n = len(perm)
    assert torch.allclose(s1[0, :n][perm], s2[0, :n], atol=1e-5) and torch.allclose(g1[0], g2[0], atol=1e-5)
    b2 = SEL.collate(items, cmax=40); s3, g3 = m(b2)
    assert torch.allclose(g1, g3, atol=1e-5)

def test_decision_modes():
    items = [SEL.features(rec(seed=s), DEMOS, Q, 8) for s in range(4)]
    b = SEL.collate(items); m = SEL.SetSelector(seed=1)
    keep, _ = SEL.decide([m], b, "both", tau=1.01)                  # gate never fires: the q-weighted winner is kept
    assert torch.equal(keep, b["win"])
    over, _ = SEL.decide([m], b, "both", tau=-0.01)                  # gate always fires: never the winner (when there is a choice)
    multi = b["mask"].sum(1) > 1
    assert (over[multi] != b["win"][multi]).all()
    r, _ = SEL.decide([m], b, "rank")
    assert (b["mask"][torch.arange(len(r)), r]).all()
