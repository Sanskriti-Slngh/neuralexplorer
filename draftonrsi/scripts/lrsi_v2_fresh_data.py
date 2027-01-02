"""Fresh ARC-Mini v3 instances of the 23 familiar-rule (base) families, from the dataset's own generator
(draftonrsi_arc/draftonrsi/srsi_arcmini, imported read-only), with the dataset's recorded exclusions re-applied.
  base_fresh      : 23 x 60 = 1,380, keys ("base_fresh", i)      -- single-use independent evaluation set
  selector_train  : 23 x N,          keys ("selector_train", i)  -- fresh selector-training partition (never seen by the backbone)
Before writing: (1) determinism check -- regenerating the first base_val episodes with their original keys must reproduce the
stored hashes exactly (same generator, same exclusions); (2) de-duplication of every new episode against base, base_val and
each other by content hash and by exact (query, target) grids. Writes data/arcmini_v3_fresh/{visible,privileged}/*.jsonl.gz and
a manifest with sha256s."""
import ast, gzip, hashlib, json, sys
from pathlib import Path
ARC = Path(__file__).resolve().parents[3] / "draftonrsi_arc" / "draftonrsi"
sys.path.insert(0, str(ARC))
from srsi_arcmini import families as F  # noqa: E402
from srsi_arcmini.build import read_jsonl_gz, write_jsonl_gz  # noqa: E402
from srsi_arcmini.episodes import content_hash, make_episode  # noqa: E402
ROOT = Path(__file__).resolve().parents[1]
SRC = ARC / "data" / "arcmini_v3"; OUT = ROOT / "data" / "arcmini_v3_fresh"
N_TRAIN = int(sys.argv[1]) if len(sys.argv) > 1 else 150

def main():
    man = json.loads((SRC / "manifest.json").read_text())
    for fam, items in man["exclusions"].items():           # the recorded (key, task) exclusions of the v3 build
        for s in items:
            key, _task = ast.literal_eval(s); F.FAMILIES[fam].EXCLUDE.add(key)
    fams = [f for (f, st), p in F.PARTITION.items() if p == "base"]
    bv_vis = read_jsonl_gz(SRC / "visible" / "base_val.jsonl.gz"); bv_priv = {r["uid"]: r for r in read_jsonl_gz(SRC / "privileged" / "base_val.jsonl.gz")}
    checked = 0
    for f in fams:                                          # determinism: first 3 base_val episodes of each family
        rows = [v for v in bv_vis if bv_priv[v["uid"]]["family"] == f][:3]
        i = 0; k = 0
        while k < len(rows) and i < 60:
            r = make_episode(f, "base", ("base_val", i)); i += 1
            if r is None:
                continue
            assert content_hash(r[0]) == content_hash(rows[k]), f"generator/exclusions do not reproduce base_val ({f})"
            k += 1; checked += 1
    seen_h, seen_qt = set(), set()
    for part in ("base", "base_val"):
        vis = read_jsonl_gz(SRC / "visible" / f"{part}.jsonl.gz"); priv = {r["uid"]: r for r in read_jsonl_gz(SRC / "privileged" / f"{part}.jsonl.gz")}
        for v in vis:
            seen_h.add(content_hash(v)); seen_qt.add(json.dumps([v["query"], priv[v["uid"]]["target"]]))
    out = {"manifest": {"generator": "srsi-arcmini-v3 make_episode (draftonrsi_arc, read-only)", "exclusions": man["exclusions"],
                        "determinism_check_episodes": checked, "files": {}, "counts": {}, "dropped_duplicates": {}}}
    parts = [("base_fresh", 60, fams), ("selector_train", N_TRAIN, fams)]
    if len(sys.argv) > 2 and sys.argv[2] == "exp45":                    # experiments 4-5: a new single-use set + unfamiliar-rule draws
        meta_fams = sorted({f for (f, st), p in F.PARTITION.items() if p == "metatrain"})
        parts = [("base_fresh2", 60, fams), ("metatrain_fresh", 100, meta_fams)]
        for fp in ("base_fresh", "selector_train"):                    # earlier fresh partitions are excluded too
            vis0 = read_jsonl_gz(OUT / "visible" / f"{fp}.jsonl.gz"); priv0 = {r["uid"]: r for r in read_jsonl_gz(OUT / "privileged" / f"{fp}.jsonl.gz")}
            for v in vis0:
                seen_h.add(content_hash(v)); seen_qt.add(json.dumps([v["query"], priv0[v["uid"]]["target"]]))
        mv = read_jsonl_gz(SRC / "visible" / "metatrain.jsonl.gz"); mp = {r["uid"]: r for r in read_jsonl_gz(SRC / "privileged" / "metatrain.jsonl.gz")}
        for v in mv:
            seen_h.add(content_hash(v)); seen_qt.add(json.dumps([v["query"], mp[v["uid"]]["target"]]))
        man_path = OUT / "manifest_exp45.json"
    else:
        man_path = OUT / "manifest.json"
    for part, n, famlist in parts:
        vis, priv, dup = [], [], 0
        for f in famlist:
            got, i = 0, 0
            while got < n:
                r = make_episode(f, "base", (part, i)); i += 1
                if r is None:
                    continue
                h = content_hash(r[0]); qt = json.dumps([r[0]["query"], r[1]["target"]])
                if h in seen_h or qt in seen_qt:
                    dup += 1; continue
                seen_h.add(h); seen_qt.add(qt); vis.append(r[0]); priv.append(r[1]); got += 1
        out["manifest"]["files"][f"visible/{part}.jsonl.gz"] = write_jsonl_gz(OUT / "visible" / f"{part}.jsonl.gz", vis)
        out["manifest"]["files"][f"privileged/{part}.jsonl.gz"] = write_jsonl_gz(OUT / "privileged" / f"{part}.jsonl.gz", priv)
        out["manifest"]["counts"][part] = len(vis); out["manifest"]["dropped_duplicates"][part] = dup
    man_path.write_text(json.dumps(out["manifest"], indent=1))
    print(json.dumps(out["manifest"], indent=1))

if __name__ == "__main__":
    main()
