"""Compute ledgers (append-only JSONL): the S0 Mac ledger (hard cap 3,600 Mac-s, AC power required) and the GPU ledger.

`guarded` is the budget guard for every measured stage (S1 fix): it refuses to start if the CUMULATIVE ledger total plus the
stage's reserve exceeds the cap; it writes an OPEN entry before the stage runs and closes it with the measured seconds in a
`finally` (so a crashed or interrupted stage is charged, with its status); SIGTERM is turned into a normal exit so the charge is
still written. An open entry that is never closed (hard kill, lost instance) counts at its full reserve in `spent`.
"""
from __future__ import annotations

import contextlib
import json
import math
import os
import signal
import subprocess
import sys
import threading
import time
from pathlib import Path

LEDGER = Path(__file__).resolve().parents[1] / "runs_lrsi" / "s0" / "mac_ledger.jsonl"
CAP_S = 3600.0


class OverBudget(RuntimeError):
    pass


def _rows(path):
    p = Path(path)
    return [json.loads(l) for l in p.read_text().splitlines() if l.strip()] if p.exists() else []


def spent(path=LEDGER):
    """Cumulative seconds charged, plus the full reserve of every open entry that was never closed."""
    rows = _rows(path)
    closed = {r["closes"] for r in rows if "closes" in r}
    return sum(r.get("s", 0.0) for r in rows) + sum(r["reserve"] for r in rows if "open" in r and r["open"] not in closed)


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


@contextlib.contextmanager
def guarded(stage, path, cap=None, reserve=0.0, power_check=False, **meta):
    """Budget guard for one measured stage; yields a dict whose items are added to the closing entry."""
    cap = math.inf if cap is None else float(cap)
    s = spent(path)
    if s + reserve > cap:
        raise OverBudget(f"ledger {path}: spent {s:.0f} s + reserve {reserve:.0f} s > cap {cap:.0f} s")
    if power_check:
        check(reserve, path=path, cap=cap)                                   # AC power (Mac), with the logged exception only
    rid = f"{stage}@{time.time_ns()}"
    charge(stage + "_start", 0.0, path=path, open=rid, reserve=round(float(reserve), 1), **meta)
    extra, status, t0 = {}, "ok", time.time()
    prev = None
    if threading.current_thread() is threading.main_thread():
        prev = signal.getsignal(signal.SIGTERM)
        signal.signal(signal.SIGTERM, lambda *_: (_ for _ in ()).throw(SystemExit(143)))
    try:
        yield extra
    except BaseException as e:                                                # crash, SystemExit, KeyboardInterrupt, SIGTERM
        status = f"crashed: {type(e).__name__}: {e}"[:300]
        raise
    finally:
        if prev is not None:
            signal.signal(signal.SIGTERM, prev)
        charge(stage, time.time() - t0, path=path, closes=rid, status=status, **extra)
