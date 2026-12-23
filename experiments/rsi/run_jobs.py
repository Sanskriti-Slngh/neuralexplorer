"""Run a list of small training jobs in parallel, one thread each.

Usage: .venv/bin/python run_jobs.py JOBLIST PARALLEL
One job per line: "sine METHOD SEED STEPS" or "icl ARCH MODE SEED STEPS". Lines starting with # are ignored.
Finished jobs are skipped, so the list can be re-run after an interruption. On battery below
MIN_BATTERY percent no new job starts; those jobs are reported as paused.
"""
import os
import re
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.normpath(os.path.join(HERE, "../../results/rsi"))
MIN_BATTERY = 8


def battery_low():
    try:
        s = subprocess.run(["pmset", "-g", "batt"], capture_output=True, text=True).stdout
    except FileNotFoundError:
        return False
    m = re.search(r"(\d+)%", s)
    return "Battery Power" in s and m is not None and int(m.group(1)) < MIN_BATTERY


def run(job):
    script, *args = job.split()
    name = "_".join([script, *args])
    out, log = f"{OUT}/{name}.json", f"{OUT}/logs/{name}.log"
    if os.path.exists(out):
        return f"have {name}"
    if battery_low():
        return f"PAUSED (battery below {MIN_BATTERY}%) {name}"
    with open(log, "w") as f:
        code = subprocess.run([sys.executable, f"{HERE}/{script}.py", *args, out], stdout=f, stderr=f,
                              env={**os.environ, "OMP_NUM_THREADS": "1"}).returncode
    tail = open(log).read().strip().splitlines()[-1:]
    return f"{'ok' if code == 0 else 'FAILED'} {name}: {tail[0] if tail else ''}"


if __name__ == "__main__":
    os.makedirs(OUT + "/logs", exist_ok=True)
    jobs = [l.strip() for l in open(sys.argv[1]) if l.strip() and l[0] != "#"]
    t = time.time()
    with ThreadPoolExecutor(int(sys.argv[2])) as pool:
        for msg in pool.map(run, jobs):
            print(msg, flush=True)
    print(f"finished list in {time.time() - t:.0f} s")
