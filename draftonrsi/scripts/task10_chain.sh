#!/bin/zsh
# Task 10: everything after a PASSED B1 (Amendment 3 section 6). Stops at the first failing stage. Certification is NOT here.
cd "$(dirname "$0")/.." || exit 1
PY=/Users/sanskritisingh/experiments/exp2/draftonrsi/.venv/bin/python
run() { echo "== $*" >> runs10/process_time.log; tag=$(echo "$*" | tr ' ,' '__'); { /usr/bin/time -p $PY scripts/task10_run.py "$@" > runs10/log_$tag.txt 2> runs10/err_$tag.txt ; } 2>> runs10/process_time.log; rc=$?; echo "$* rc=$rc"; return $rc; }
for arm in A A_prime B E D_rr D_best E_cm; do run O $arm 0,1,2,3,4 || exit 1; done
for arm in C E_rand E_score E_shuf E_fe; do run O $arm 0,1,2 || exit 1; done
for arm in E E_fe D_rr E_cm; do run O $arm 0,1,2 ols || exit 1; done
for ed in weights learning execution tools workspace; do run ablate $ed 0,1,2 || exit 1; done
run xsearch 0,1 || exit 1
run F F0 0,1,2,3,4 || exit 1
run F F1 0,1,2,3,4 || exit 1
run Fmeasure 0,1,2,3,4 || exit 1
run final || exit 1
run analyze || exit 1
echo CHAIN_DONE
