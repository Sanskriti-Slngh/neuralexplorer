#!/bin/zsh
# Task 6C-T runner: each stage is preceded and followed by a power-state check (scripts/task6ct_power.py);
# the runner stops before the next stage if a pause condition holds. Usage: scripts/task6ct_run.sh STAGE [ARG] ...
# where each argument is one stage, e.g.  "pilot G1" "pilot metasgd" select
cd "$(dirname "$0")/.." || exit 1
PY=.venv/bin/python
for st in "$@"; do
  $PY scripts/task6ct_power.py check "before:$st" > /dev/null || { echo "PAUSE before $st"; tail -1 runs6ct/power_log.jsonl; exit 3; }
  echo "=== $st"
  $PY -W ignore scripts/task6ct.py ${=st} || { echo "STAGE FAILED: $st"; exit 1; }
  $PY scripts/task6ct_power.py check "after:$st" > /dev/null || { echo "PAUSE after $st"; tail -1 runs6ct/power_log.jsonl; exit 3; }
done
echo "runner done"
