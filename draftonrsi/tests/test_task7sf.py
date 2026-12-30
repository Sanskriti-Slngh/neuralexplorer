"""Task 7S full run: trainable per-hypothesis decoders (H1 frozen and unchanged; identity at zero conditioning;
gradient flow; support dependence through the conditioning path; candidate accounting)."""
import torch

from scripts import task7poc as PC
from srsi_meta import speculative as SP
from tests.test_task7s import _setup


def _hyp(dtype=torch.float64, zero=True):
    m, sp, H, f = _setup(dtype)
    hyp = SP.HypDecoders(H, sp)
    if zero:
        with torch.no_grad():
            for c in hyp.cond:
                c[2].weight.zero_()
    return m, sp, H, f, hyp


def test_zero_conditioning_reproduces_h1_exactly():
    m, sp, H, f, hyp = _hyp()
    c, Z = SP.candidate_set_dec(H, hyp, f, sp, 0.1)
    assert len(c) == SP.N_CAND == 8 and c[0] is None
    for ck in c[2:]:
        for k in ("A", "B"):
            for a, b in zip(ck[k], c[1][k]):
                assert torch.allclose(a, b, rtol=1e-12, atol=1e-14)


def test_h1_frozen_unchanged_and_only_hypotheses_get_gradient():
    m, sp, H, f, hyp = _hyp(torch.float32, zero=False)
    before = {k: v.clone() for k, v in H.state_dict().items()}
    opt = torch.optim.Adam(hyp.parameters(), lr=1e-2)
    c, Z = SP.candidate_set_dec(H, hyp, f, sp, 0.1)
    loss = sum(sum(x.pow(2).sum() for x in s["B"]) for s in c[2:]) + sum(sum(x.pow(2).sum() for x in s["A"]) for s in c[2:])
    loss.backward()
    assert all(p.grad is None for p in H.parameters())
    assert hyp.eta.grad is not None and all(cc[2].weight.grad is not None for cc in hyp.cond)
    assert all(d.heads[0].grad is not None for d in hyp.dec)
    opt.step()
    for k, v in H.state_dict().items():
        assert torch.equal(v, before[k]), k
    assert not any(n.startswith("_H") for n, _ in hyp.named_parameters())


def test_hypotheses_depend_on_support_through_the_conditioning_path():
    m, sp, H, f, hyp = _hyp(torch.float64, zero=True)
    with torch.no_grad():
        hyp.eta.fill_(0.05)
    from srsi_meta import hyperlora as HL
    ep2 = PC.stream_uncached(1, 2, frozenset())
    f2 = HL.support_features(m, sp, ep2["support"][:12], torch.device("cpu"))
    a, _ = SP.candidate_set_dec(H, hyp, f, sp, 0.1); b, _ = SP.candidate_set_dec(H, hyp, f2, sp, 0.1)
    d = sum(float((x - y).norm()) for x, y in zip(sp.dense(a[2]), sp.dense(b[2])))
    assert d > 1e-6                                                          # gradient path is support-dependent
    x1, x2 = hyp.cond_input(f), hyp.cond_input(f2)
    assert x1.shape == x2.shape == (2 * 144 + 8 + 8 * 65,) and not torch.equal(x1, x2)


def test_subset_of_hypotheses_and_distinct_initialisation():
    m, sp, H, f, hyp = _hyp(torch.float32, zero=False)
    with torch.no_grad():
        Z = SP.h1_trunk(H, f)
        sub = hyp(Z, f, which=[0, 3]); allh = hyp(Z, f)
    assert len(sub) == 2 and torch.equal(sub[1]["B"][0], allh[3]["B"][0])
    assert not torch.equal(allh[0]["B"][0], allh[1]["B"][0])               # distinct small random FiLM initialisations
