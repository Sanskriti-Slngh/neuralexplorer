#!/bin/zsh
# Task 8 overnight sequence: 3 seeds x {interleaved, blocked}, L = 800; each lifetime is resumable and budget-guarded.
cd /Users/sanskritisingh/experiments/exp2/draftonrsi
for seed in 0 1 2; do
  for order in interleaved blocked; do
    .venv/bin/python scripts/task8.py lifetime --seed $seed --order $order --L 800 >> runs8/overnight.log 2>&1
    rc=$?
    echo "$(date) seed=$seed order=$order rc=$rc" >> runs8/overnight.log
    if [ $rc -ne 0 ]; then echo "STOPPING on rc=$rc" >> runs8/overnight.log; exit $rc; fi
  done
done
echo "$(date) ALL DONE" >> runs8/overnight.log
