#!/bin/zsh
# Task 10 Amendment 7: E1-E4 + E6 only (order fixed; kernel-enforced 1,700 CPU-s ledger runs10/pg_ledger.json).
cd "$(dirname "$0")/.." || exit 1
PY=/Users/sanskritisingh/experiments/exp2/draftonrsi/.venv/bin/python
run() { echo "== $*" >> runs10/process_time.log; tag=$(echo "$*" | tr ' ,' '__'); { /usr/bin/time -p $PY scripts/task10_run.py "$@" > runs10/log_$tag.txt 2> runs10/err_$tag.txt ; } 2>> runs10/process_time.log; rc=$?; echo "$* rc=$rc $(tail -1 runs10/log_$tag.txt)"; return $rc; }
run PG PG 0,1,2,3,4 || exit 1
run PG PG_cm 0,1,2,3,4 || exit 1
for arm in PG_fe PG_rand PG_fixed PG_multi; do run PG $arm 0,1,2 || exit 1; done
run final2 || exit 1
run analyze_pg || exit 1
echo PG_CHAIN_DONE
