import json
from collections import defaultdict
from pathlib import Path

import numpy as np
import pytest

from srsi_data import selection as S
from srsi_data import tgi
from srsi_data import privileged
from srsi_data.evaluator import start_evaluator
from srsi_data.loader import ARCData, Episode, PAD, UNSEAL_PHRASE, V1_ROOT
from srsi_data.prepare import build_generator, pair_hash

ROOT = Path(__file__).resolve().parent.parent


@pytest.fixture(scope="module")
def d():
    return ARCData(V1_ROOT)


@pytest.fixture(scope="module")
def meta(d):
    return {s: d.research_metadata(s) for s in d.splits}


def test_counts_and_partitions(d):
    m = d.manifest
    assert m["totals"]["episodes"] == m["totals"]["target"] == 19400
    for split, (cat, n, gens) in S.SPLITS.items():
        info = m["splits"][split]
        assert info["category"] == cat and info["n_episodes"] == n * len(gens)
        assert all(g["shortfall"] == 0 for g in info["generators"])
    assert m["splits"]["foundational"]["partitions"] == {"train": 7000, "heldout_instances": 800, "lifetime_prefix": 200}
    assert m["splits"]["lifetime"]["partitions"] == {"adapt": 900, "eval": 600}
    assert m["upstream"]["commit"] == tgi.PINNED_COMMIT


def test_upstream_pin():
    head = (tgi.TGI_ROOT / ".git" / "HEAD").read_text().strip()
    if head.startswith("ref:"):
        head = (tgi.TGI_ROOT / ".git" / head.split()[1]).read_text().strip()
    assert head == tgi.PINNED_COMMIT


def test_grid_validity_and_size_policy(d, meta):
    for split in d.splits:
        cat = d.manifest["splits"][split]["category"]
        t = privileged.load_targets(d, split, unseal=UNSEAL_PHRASE, purpose="test")
        for e in d.episodes(split):
            grids = [g for p in e.demos for g in p] + list(e.queries) + list(t[e.uid])
            assert all(g.ndim == 2 and g.size > 0 and g.min() >= 0 and g.max() <= 9 for g in grids)
            assert max(max(g.shape) for g in grids) <= S.MAX_SIDE[cat]


def test_family_disjoint_and_transfer_is_arc2_only(meta):
    fam = defaultdict(set)
    for split, rows in meta.items():
        for r in rows.values():
            fam[r["family"]].add(split)
    assert all(len(v) == 1 for v in fam.values())
    ref = json.loads((ROOT / "data" / "reference" / "arc_task_ids.json").read_text())
    arc1 = set(ref["arc_agi_1"]["tasks"])
    for r in meta["transfer"].values():
        assert r["gen_id"].split("/")[-1][4:].split("_")[0] not in arc1


def test_episode_is_model_visible_only(d):
    assert set(Episode.__dataclass_fields__) == {"uid", "demos", "queries"}
    e = d.episodes("lifetime", "eval")[0]
    with pytest.raises(ValueError):
        e.queries[0][0, 0] = 1  # read-only
    gens = [g.split("/")[-1] for _, _, _, g, _ in S.all_selected()]
    for split in d.splits:
        z = np.load(d.root / "public" / f"{split}.npz", allow_pickle=False)
        assert not {"query_out", "gen_id", "family", "seed", "taskvars"} & set(z.files)
        assert not any(g in u or g[4:] in u for u in z["uid"][:200] for g in gens)
    st = (d.root / "streams.json").read_text()
    assert not any(g[4:] in st for g in gens)


def test_padding_masks_roundtrip(d):
    eps = d.episodes("foundational", "train")[:50]
    b = d.padded(eps, canvas=10)
    for i, e in enumerate(eps):
        for j, (a, o) in enumerate(e.demos):
            h, w = b["demo_in_shape"][i, j]
            assert (h, w) == a.shape and np.array_equal(b["demo_in"][i, j, :h, :w], a)
            assert b["demo_in_mask"][i, j].sum() == a.size and (b["demo_in"][i, j][~b["demo_in_mask"][i, j]] == PAD).all()
            assert np.array_equal(b["demo_out"][i, j, :o.shape[0], :o.shape[1]], o)
        assert b["demo_slot"][i].sum() == len(e.demos) and b["query_slot"][i].sum() == len(e.queries)
    assert not any("target" in k or "query_out" in k for k in b)
    with pytest.raises(ValueError):
        d.padded(d.episodes("transfer")[:200], canvas=10)


def test_target_guards(d):
    assert len(d.training_targets("foundational", "train")) == 7000
    for split, part in [("foundational", "heldout_instances"), ("foundational", "lifetime_prefix"),
                        ("advanced", "heldout_instances"), ("validation", "eval"), ("lifetime", "adapt"), ("lifetime", "eval")]:
        with pytest.raises(PermissionError):
            d.training_targets(split, part)
    with pytest.raises(PermissionError):
        start_evaluator(d.root, "transfer")
    with pytest.raises(PermissionError):
        start_evaluator(d.root, "transfer", unseal="please")


def test_evaluator_predict_then_reveal(d):
    learner, control = start_evaluator(d.root, "lifetime")
    try:
        ad = d.uids("lifetime", "adapt")[0]
        ev = d.uids("lifetime", "eval")[0]
        e = d.episodes("lifetime", uids=[ad])[0]
        r = learner.submit(ad, list(e.queries))            # copy-input prediction
        assert r["correct"] == [False] and "targets" in r  # adaptation: feedback after scoring
        r2 = learner.submit(ev, [np.zeros((1, 1), np.int8)])
        assert "targets" not in r2                         # v1 evaluation: score only
        with pytest.raises(PermissionError):
            learner.submit(ev, [np.zeros((1, 1), np.int8)])  # no resubmission
    finally:
        control.shutdown()


def test_streams_matched_and_disjoint(d, meta):
    st = d.streams()["lifetimes"]
    prefix_ok = set(d.uids("foundational", "lifetime_prefix")) | set(d.uids("advanced", "lifetime_prefix"))
    for split, lives in st.items():
        assert len(lives) == S.N_LIFETIMES[split]
        used = set()
        for L in lives:
            b, i, ev = L["adapt"]["blocked"], L["adapt"]["interleaved"], L["eval"]
            assert sorted(b) == sorted(i) and b != i
            assert len(b) == 30 * 3 or split == "validation"
            # within-family order identical in both orders
            for g in {meta[split][u]["gen_id"] for u in b}:
                assert [u for u in b if meta[split][u]["gen_id"] == g] == [u for u in i if meta[split][u]["gen_id"] == g]
            assert all(meta[split][u]["partition"] == "adapt" for u in b)
            assert all(meta[split][u]["partition"] == "eval" for u in ev)
            assert {meta[split][u]["gen_id"] for u in ev} == {meta[split][u]["gen_id"] for u in b}
            assert set(L["prefix"]) <= prefix_ok and len(L["prefix"]) == S.PREFIX_PER_LIFETIME
            cur = set(b) | set(ev)
            assert not cur & used
            used |= cur
        assert len(used) == d.manifest["splits"][split]["n_episodes"]


def test_regenerate_from_seed(d, meta):
    for split in d.splits:
        t = privileged.load_targets(d, split, unseal=UNSEAL_PHRASE, purpose="test")
        for u in sorted(meta[split])[:5]:
            m = meta[split][u]
            _, tr, te = tgi.generate_raw(m["gen_id"], m["seed"])
            e = d.episodes(split, uids=[u])[0]
            assert all(np.array_equal(a, x) and np.array_equal(b, y) for (a, b), (x, y) in zip(tr, e.demos))
            assert all(np.array_equal(q, x) and np.array_equal(y, z) for (q, y), x, z in zip(te, e.queries, t[u]))


def test_build_generator_deterministic():
    job = ("advanced", "ARC-AGI-1", "ARC-AGI-1/Train/task0520fde7", 20, 30)
    a, b = build_generator(job), build_generator(job)
    assert [e["ep_hash"] for e in a["episodes"]] == [e["ep_hash"] for e in b["episodes"]]


def test_no_instance_memorisation_within_generator(d, meta):
    for split in d.splits:
        t = privileged.load_targets(d, split, unseal=UNSEAL_PHRASE, purpose="test")
        pairs_by_gen = defaultdict(lambda: defaultdict(set))
        q_by_gen = defaultdict(list)
        for e in d.episodes(split):
            g = meta[split][e.uid]["gen_id"]
            for a, b in e.demos:
                pairs_by_gen[g][pair_hash(a, b)].add(e.uid)
            for q, y in zip(e.queries, t[e.uid]):
                h = pair_hash(q, y)
                pairs_by_gen[g][h].add(e.uid); q_by_gen[g].append(h)
        for g, hs in q_by_gen.items():
            assert all(len(pairs_by_gen[g][h]) == 1 for h in hs)


def test_manifest_hashes(d):
    d.verify_hashes()
    assert "sealed/transfer_targets.npz" in d.manifest["file_sha256"]
    assert all("seeds" not in g for g in d.manifest["splits"]["transfer"]["generators"])
