"""Task 6C-T power-state guard (one-time battery exception, user approval of 2026-12-29).

    check TAG     record the power state to runs6ct/power_log.jsonl; exit 3 if a pause condition holds
                  (battery < 50 % while on battery, Low Power Mode on, or any recorded thermal / performance / CPU-power warning)
    sample SECS   append a record every SECS seconds until killed (background record during training and latency stages)
No process is ever terminated by this script; a pause means the runner stops before the next stage (checkpoints are kept).
"""
import json
import re
import subprocess
import sys
import time
from pathlib import Path

LOG = Path(__file__).resolve().parent.parent / "runs6ct" / "power_log.jsonl"


def state():
    b = subprocess.run(["pmset", "-g", "batt"], capture_output=True, text=True).stdout
    t = subprocess.run(["pmset", "-g", "therm"], capture_output=True, text=True).stdout
    p = subprocess.run(["pmset", "-g"], capture_output=True, text=True).stdout
    pct = re.search(r"(\d+)%", b)
    lpm = re.search(r"lowpowermode\s+(\d)", p)
    warn = [ln.strip() for ln in t.splitlines() if ln.strip() and "No " not in ln]
    return {"time": time.strftime("%Y-%m-%dT%H:%M:%S"), "source": "battery" if "Battery Power" in b else "ac",
            "battery_pct": int(pct.group(1)) if pct else None, "low_power_mode": int(lpm.group(1)) if lpm else None,
            "thermal_or_performance_warnings": warn, "batt_raw": b.strip().splitlines()[-1] if b.strip() else ""}


def pause_reasons(s):
    r = []
    if s["source"] == "battery" and s["battery_pct"] is not None and s["battery_pct"] < 50:
        r.append("battery below 50%")
    if s["low_power_mode"]:
        r.append("Low Power Mode active")
    if s["thermal_or_performance_warnings"]:
        r.append("thermal/performance warning: " + "; ".join(s["thermal_or_performance_warnings"]))
    return r


def record(tag):
    s = state(); s["tag"] = tag; s["pause_reasons"] = pause_reasons(s)
    with LOG.open("a") as f:
        f.write(json.dumps(s) + "\n")
    return s


if __name__ == "__main__":
    if sys.argv[1] == "check":
        s = record(sys.argv[2]); print(json.dumps(s))
        sys.exit(3 if s["pause_reasons"] else 0)
    while True:
        record("sample"); time.sleep(float(sys.argv[2]))
