#!/bin/zsh
# Task 10 Amendment 5: discovery stages only (order fixed). Recursion and certification are not here and are refused by the driver.
cd "$(dirname "$0")/.." || exit 1
PY=/Users/sanskritisingh/experiments/exp2/draftonrsi/.venv/bin/python
run() { echo "== $*" >> runs10/process_time.log; tag=$(echo "$*" | tr ' ,' '__'); { /usr/bin/time -p $PY scripts/task10_run.py "$@" > runs10/log_$tag.txt 2> runs10/err_$tag.txt ; } 2>> runs10/process_time.log; rc=$?; echo "$* rc=$rc $(tail -1 runs10/log_$tag.txt)"; return $rc; }
for arm in E B A A_prime D_rr D_best E_cm; do run O $arm 0,1,2,3,4 || exit 1; done
run xsearch 0,1 || exit 1
for arm in E E_fe D_rr E_cm; do run O $arm 0,1,2 ols || exit 1; done
for ed in weights learning execution tools workspace; do run ablate $ed 0,1,2 || exit 1; done
for arm in C E_fe E_rand E_score E_shuf; do run O $arm 0,1,2 || exit 1; done
run final || exit 1
run analyze || exit 1
echo DISCOVERY_CHAIN_DONE
