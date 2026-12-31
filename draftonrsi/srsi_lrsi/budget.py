"""S0 Mac compute ledger: a hard cap on measured runs (3,600 Mac-s), AC power required, append-only."""
from __future__ import annotations

import json
import os
import subprocess
import sys
import time
from pathlib import Path

LEDGER = Path(__file__).resolve().parents[1] / "runs_lrsi" / "s0" / "mac_ledger.jsonl"
CAP_S = 3600.0


class OverBudget(RuntimeError):
    pass


def spent(path=LEDGER):
    p = Path(path)
    return sum(json.loads(l)["s"] for l in p.read_text().splitlines() if l.strip()) if p.exists() else 0.0


def check(need, path=LEDGER, cap=CAP_S):
    s = spent(path)
    if s + need > cap:
        raise OverBudget(f"S0 Mac ledger: spent {s:.0f} s + {need:.0f} s > cap {cap:.0f} s")
    if sys.platform == "darwin":
        batt = subprocess.run(["pmset", "-g", "batt"], capture_output=True, text=True).stdout
        if "AC Power" not in batt:
            # one-time user exceptions only: LRSI_BATTERY_APPROVED=1, recorded in the ledger with the battery state
            if os.environ.get("LRSI_BATTERY_APPROVED") != "1":
                raise RuntimeError("not on AC power")
            charge("battery_exception", 0.0, path=path, battery=batt.strip().splitlines()[-1].strip(), note="user-approved run on battery")
    return s


def charge(stage, seconds, path=LEDGER, **meta):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with open(path, "a") as f:
        f.write(json.dumps({"t": time.strftime("%Y-%m-%dT%H:%M:%S"), "stage": stage, "s": round(seconds, 1), **meta}) + "\n")
