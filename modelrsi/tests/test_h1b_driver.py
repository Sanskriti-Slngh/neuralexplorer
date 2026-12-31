"""H1b-headroom driver: cells, quantiles, blinded spread, MDE and the decision rule. CPU only (synthetic cell rows)."""
import json
import math
import os
import random
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "../scripts"))
import h1b_headroom as H  # noqa: E402


def test_cells_are_valid_and_controls_differ_only_where_stated():
    assert set(H.CELLS) >= {a for p in H.Q6 for a in p}
    assert H.CELLS["W-placebo"][0] == H.CELLS["W"][0] and H.CELLS["M-placebo"][0] == H.CELLS["M"][0] and H.CELLS["WG"][0] == H.CELLS["WM"][0]
    assert H.CELLS["CR"][0] == H.CELLS["R"][0] and H.CELLS["Base"][0]["weights"]["train"] is False


def test_quantiles():
    for p, df, ref in [(.975, 7, 2.3646), (.995, 13, 3.0123), (.8, 7, 0.8960)]:
        assert abs(H.t_q(p, df) - ref) < 1e-3
    assert abs(H.chi2_q(.2, 25) - 18.940) < 0.05


def test_mde_shrinks_with_streams_and_grows_with_comparisons():
    assert H.mde(.05, 14, 6) < H.mde(.05, 8, 6) and H.mde(.05, 8, 6) > H.mde(.05, 8, 1)
    assert math.isclose(H.mde(.05, 8, 6), (H.t_q(1 - .05 / 12, 7) + H.t_q(.8, 7)) * .05 / math.sqrt(8))


def _rows(sd, shift):
    rng, rows = random.Random(0), []
    for u in H.CAL_UNITS:
        for c in [*H.CELLS, "V"]:
            bc = [{"kind": k, "learning": 0.3 + shift.get(c, 0) + rng.gauss(0, sd)} for k in ("kit", "ops", "pipe")]
            rows.append({"cell": c, "unit": u, "gpu_s": 100.0, "by_concept": bc, "cost_train": 1.0, "cost_inference": 1.0})
    return rows


def test_blinded_spread_ignores_the_mean_difference(tmp_path):
    R = {(r["cell"], r["unit"]): r for r in _rows(0.05, {})}
    R2 = {(r["cell"], r["unit"]): r for r in _rows(0.05, {"WG": 0.4, "CR": -0.3})}
    assert math.isclose(H.blinded_sd(R, H.Q6)[0], H.blinded_sd(R2, H.Q6)[0])      # shifting a cell's mean changes nothing reported
    assert H.blinded_sd(R, H.Q6)[1] == len(H.Q6) * 5


def test_report_gives_cost_power_and_decision_without_means(tmp_path, monkeypatch):
    monkeypatch.setattr(H, "ROOT", str(tmp_path)); monkeypatch.setattr(H, "CAL", str(tmp_path / "cal"))
    os.makedirs(tmp_path / "cal")
    per = {k: {"final-accuracy headroom": k != "kit"} for k in ("ops", "seq", "digits", "pipe", "graph", "kit")}
    json.dump({"criteria": {"D1": [["graph"], True], "D3": [["digits"], False]}, "left out of later decisions": ["digits"], "per kind": per}, open(tmp_path / "env.json", "w"))
    monkeypatch.setattr(H, "ENV_REPORT", str(tmp_path / "env.json"))
    assert H.kinds() == ("ops", "seq", "pipe", "graph", "kit")            # D3 failed: digits left out; D1 passed: graph kept
    assert H.ceiling_kinds() == {"kit"}
    with open(tmp_path / "cal" / "cells.jsonl", "w") as f:
        for r in _rows(0.01, {"WG": 0.2}):
            f.write(json.dumps(r) + "\n")
    with open(tmp_path / "gpu_ledger.jsonl", "w") as f:
        f.write(json.dumps({"stage": "calibration/x", "s": 3600.0}) + "\n")
    H.report()
    out = json.load(open(tmp_path / "cal" / "report.json"))
    assert out["complete"] and out["estimated_total_gpu_s"]["8"] == 3600 + 6 * 18 * 100 and out["estimated_total_gpu_s"]["14"] == 3600 + 12 * 1800
    assert out["decision"] == "8 streams suffice" and out["power"]["upper80"]["sd_concept"] > out["power"]["point"]["sd_concept"]
    assert out["power_without_ceiling_kinds"]["left_out"] == ["kit"] and set(out["per_kind_sd_concept"]) == {"kit", "ops", "pipe"}
    assert "0.2" not in json.dumps(out["power"]) and not any("mean" in k for k in json.dumps(out))   # blinded: no effect estimate
