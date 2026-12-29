import json
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import pytest

from srsi_data import selection_v2 as C
from srsi_data import tgi
from srsi_data import privileged
from srsi_data.evaluator import start_evaluator
from srsi_data.loader import ARCData, Episode, PAD, UNSEAL_PHRASE, V1_ROOT, V2_ROOT
from srsi_data.prepare import build_generator, pair_hash

ROOT = Path(__file__).resolve().parent.parent


@pytest.fixture(scope="module")
def d():
    return ARCData(V2_ROOT)


@pytest.fixture(scope="module")
def meta(d):
    return {s: d.research_metadata(s) for s in d.splits}


def test_counts_partitions_and_categories(d, meta):
    m = d.manifest
    assert m["dataset"] == "srsi-arctgi-v2"
    assert m["totals"]["episodes"] == m["totals"]["target"] == 45000
    for split, (cat, n, gens) in C.SPLITS.items():
        info = m["splits"][split]
        assert info["category"] == cat and info["n_episodes"] == n * len(gens)
        assert all(g["shortfall"] == 0 for g in info["generators"])
        assert {r["category"] for r in meta[split].values()} == {cat}
    # no ARC-AGI-1 in any pre-/meta-training or development partition
    for split in ("base", "metatrain", "devval"):
        assert d.manifest["splits"][split]["category"] == "ARC-Mini"
    assert m["splits"]["rsi"]["partitions"] == {"adapt": 2000, "update_val": 800, "eval": 1200}
    assert m["splits"]["base"]["partitions"] == {"train": 21000, "heldout_instances": 2400, "lifetime_prefix": 600}


def test_grid_policy(d):
    for split in d.splits:
        cat = d.manifest["splits"][split]["category"]
        t = privileged.load_targets(d, split, unseal=UNSEAL_PHRASE, purpose="test")
        for e in d.episodes(split):
            grids = [g for p in e.demos for g in p] + list(e.queries) + list(t[e.uid])
            assert all(g.ndim == 2 and g.size and g.min() >= 0 and g.max() <= 9 for g in grids)
            assert max(max(g.shape) for g in grids) <= C.MAX_SIDE[cat]


def test_families_disjoint_and_final_is_arc2_only(meta):
    fam = defaultdict(set)
    for split, rows in meta.items():
        for r in rows.values():
            fam[r["family"]].add(split)
    assert all(len(v) == 1 for v in fam.values())
    arc1 = set(json.loads((ROOT / "data/reference/arc_task_ids.json").read_text())["arc_agi_1"]["tasks"])
    assert all(r["gen_id"].split("/")[-1][4:] not in arc1 for r in meta["final_transfer"].values())


def test_public_files_are_model_visible_only(d):
    assert set(Episode.__dataclass_fields__) == {"uid", "demos", "queries"}
    stems = [g.split("/")[-1][4:] for _, _, _, g, _ in C.all_selected()]
    for split in d.splits:
        z = np.load(d.root / "public" / f"{split}.npz", allow_pickle=False)
        assert not {"query_out", "gen_id", "family", "seed", "taskvars"} & set(z.files)
        assert not any(s in u for u in z["uid"][:300] for s in stems)
    for name in ("streams.json",):
        txt = (d.root / name).read_text()
        assert not any(s in txt for s in stems)
    assert not (d.root / "targets" / "final_transfer.npz").exists()
    assert (d.root / "sealed" / "final_transfer_targets.npz").exists()


def test_target_guards(d):
    assert len(d.training_targets("base", "train")) == 21000
    assert len(d.training_targets("metatrain", "train")) == 10500
    for split, part in [("base", "heldout_instances"), ("base", "lifetime_prefix"), ("devval", "eval"),
                        ("rsi", "adapt"), ("rsi", "update_val"), ("rsi", "eval"), ("inter_transfer", "eval")]:
        with pytest.raises(PermissionError):
            d.training_targets(split, part)
    with pytest.raises(PermissionError):
        start_evaluator(d.root, "final_transfer")
    with pytest.raises(PermissionError):
        privileged.load_targets(d, "rsi")                  # no purpose -> refused
    with pytest.raises(PermissionError):
        privileged.load_targets(d, "final_transfer", purpose="test")  # sealed without phrase


def test_evaluator_feedback_and_separation(d):
    import srsi_data.loader as L
    assert not hasattr(L, "Oracle") and not hasattr(d, "oracle") and not hasattr(d, "_targets")
    learner, control = start_evaluator(d.root, "rsi")
    try:
        assert [m for m in dir(learner) if not m.startswith("_")] == ["submit"]
        assert not hasattr(learner, "log") and not hasattr(learner, "__dict__")
        ad, uv, ev = (d.uids("rsi", p)[0] for p in ("adapt", "update_val", "eval"))
        e = {x.uid: x for x in d.episodes("rsi", uids=[ad, uv, ev])}
        r = learner.submit(ad, list(e[ad].queries)); assert set(r) == {"correct", "targets"}
        r = learner.submit(uv, list(e[uv].queries)); assert set(r) == {"correct"}
        r = learner.submit(ev, list(e[ev].queries)); assert r == {"recorded": True}
        r = learner.submit(d.uids("rsi", "eval")[1], {"loops=1": [np.zeros((1, 1))], "loops=16": [np.zeros((1, 1))]})
        assert r == {"recorded": True}
        with pytest.raises(PermissionError):
            learner.submit(ev, list(e[ev].queries))       # no resubmission
        with pytest.raises(PermissionError):
            control.report()                              # no scores before close
        control.close()
        rep = control.report()
        assert {v["partition"] for v in rep.values()} == {"adapt", "update_val", "eval"}
        assert set(rep[d.uids("rsi", "eval")[1]]["correct"]) == {"loops=1", "loops=16"}
        m = rep[d.uids("rsi", "eval")[1]]["metrics"]["loops=1"][0]
        # base metrics + the execution metrics added after the Task 5B review (None without a canvas)
        from srsi_data.metrics import EXEC_METRICS, METRICS
        assert set(m) == set(METRICS) | set(EXEC_METRICS) and 0 <= m["cell_pred"] <= 1
        assert all(m[k] is None for k in EXEC_METRICS)
        with pytest.raises(Exception):
            learner.submit(d.uids("rsi", "eval")[2], [np.zeros((1, 1))])  # channel closed
    finally:
        control.shutdown()
    learner, control = start_evaluator(d.root, "base")
    try:
        u = d.uids("base", "heldout_instances")[0]
        assert learner.submit(u, list(d.episodes("base", uids=[u])[0].queries)) == {"recorded": True}
    finally:
        control.shutdown()


def test_streams(d, meta):
    st = d.streams()["lifetimes"]
    prefix_ok = set(d.uids("base", "lifetime_prefix")) | set(d.uids("metatrain", "lifetime_prefix"))
    for split, lives in st.items():
        assert len(lives) == C.N_LIFETIMES[split]
        ngen = len(C.SPLITS[split][2])
        used = set()
        for L in lives:
            b, i, uv, ev = L["adapt"]["blocked"], L["adapt"]["interleaved"], L["update_val"], L["eval"]
            assert sorted(b) == sorted(i) and b != i
            assert (len(b), len(uv), len(ev)) == (25 * ngen, 10 * ngen, 15 * ngen)
            for g in {meta[split][u]["gen_id"] for u in b}:
                assert [u for u in b if meta[split][u]["gen_id"] == g] == [u for u in i if meta[split][u]["gen_id"] == g]
            assert {meta[split][u]["partition"] for u in b} == {"adapt"}
            assert {meta[split][u]["partition"] for u in uv} == {"update_val"}
            assert {meta[split][u]["partition"] for u in ev} == {"eval"}
            fams = {meta[split][u]["gen_id"] for u in b}
            assert {meta[split][u]["gen_id"] for u in uv} == fams == {meta[split][u]["gen_id"] for u in ev}
            assert set(L["prefix"]) <= prefix_ok
            cur = set(b) | set(uv) | set(ev)
            assert not cur & used
            used |= cur
        assert len(used) == d.manifest["splits"][split]["n_episodes"]


def test_matched_size_subsets(d, meta):
    z = json.loads((d.root / "eval_subsets.json").read_text())
    allm = {u: r for rows in meta.values() for u, r in rows.items()}
    def bin_of(side):
        return next(f"{lo}-{hi}" for lo, hi in C.SIZE_BINS if lo <= side <= hi)
    assert z["matched_cross_category"], "expected at least one matched cross-category bin"
    for b, v in z["matched_cross_category"].items():
        assert len(v["uids"]) >= 2
        for cat, us in v["uids"].items():
            assert len(us) == v["n_per_category"] == len(set(us))
            for u in us:
                r = allm[u]
                assert r["category"] == cat and r["partition"] in C.EVAL_PARTITIONS
                assert bin_of(r["difficulty"]["visible_max_side"]) == b
    for s, bins in z["matched_within_split_across_families"].items():
        for b, v in bins.items():
            assert {len(u) for u in v["uids"].values()} == {v["n_per_family"]}
    # within-family variation is preserved: most families span several size bins or tertiles
    spans = [len({r["difficulty"]["size_tertile_in_gen"] for r in rows.values() if r["gen_id"] == g})
             for s, rows in meta.items() for g, _ in C.SPLITS[s][2]]
    assert sum(x == 3 for x in spans) >= 0.9 * len(spans)


def test_transfer_classes(d):
    z = json.loads((d.root / "eval_subsets.json").read_text())["transfer_classes"]
    for s in C.TRANSFER_SPLITS:
        for g, tags in C.SPLITS[s][2]:
            c = z[g]
            assert c["class"] in ("near", "far") and c["primary_primitive"] == tags[0]
            assert (c["class"] == "near") == bool(c["shares_primary_with"])


def test_regenerate_from_seed_and_v1_provenance(d, meta):
    v1 = ARCData(V1_ROOT)
    v1t = {s: privileged.load_targets(v1, s, unseal=UNSEAL_PHRASE, purpose="test") for s in v1.splits}
    v1meta = {u: (s, r) for s in v1.splits for u, r in v1.research_metadata(s).items()}
    for split in d.splits:
        t = privileged.load_targets(d, split, unseal=UNSEAL_PHRASE, purpose="test")
        for u in sorted(meta[split])[:4]:
            m = meta[split][u]
            _, tr, te = tgi.generate_raw(m["gen_id"], m["seed"])
            e = d.episodes(split, uids=[u])[0]
            assert all(np.array_equal(a, x) and np.array_equal(b, y) for (a, b), (x, y) in zip(tr, e.demos))
            assert all(np.array_equal(q, x) and np.array_equal(y, z) for (q, y), x, z in zip(te, e.queries, t[u]))
        linked = [r for r in meta[split].values() if r["v1_uid"]][:3]
        for r in linked:
            s1, r1 = v1meta[r["v1_uid"]]
            assert (r1["gen_id"], r1["seed"]) == (r["gen_id"], r["seed"])
            assert all(np.array_equal(a, b) for a, b in zip(v1t[s1][r["v1_uid"]], t[r["uid"]]))
    assert sum(g["episodes_identical_to_v1"] for v in d.manifest["splits"].values() for g in v["generators"]) == 14400


def test_no_instance_memorisation_within_generator(d, meta):
    for split in d.splits:
        t = privileged.load_targets(d, split, unseal=UNSEAL_PHRASE, purpose="test")
        owners = defaultdict(lambda: defaultdict(set)); qs = defaultdict(list)
        for e in d.episodes(split):
            g = meta[split][e.uid]["gen_id"]
            for a, b in e.demos:
                owners[g][pair_hash(a, b)].add(e.uid)
            for q, y in zip(e.queries, t[e.uid]):
                h = pair_hash(q, y); owners[g][h].add(e.uid); qs[g].append(h)
        for g, hs in qs.items():
            assert all(len(owners[g][h]) == 1 for h in hs)


def test_v1_preserved():
    v1 = ARCData(V1_ROOT)  # verifies all v1 file hashes against its manifest
    assert v1.manifest["dataset"] == "srsi-arctgi-v1" and v1.manifest["totals"]["episodes"] == 19400


def test_build_deterministic_v2_seed_namespace():
    job = ("rsi", "ARC-AGI-1", "ARC-AGI-1/Train/task0520fde7", 20, 30, None, C.SEED_NAMESPACE)
    a, b = build_generator(job), build_generator(job)
    assert [e["ep_hash"] for e in a["episodes"]] == [e["ep_hash"] for e in b["episodes"]]
