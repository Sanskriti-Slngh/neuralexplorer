#!/bin/sh
# Restart the Phase 9 evaluation queue until every output exists (the runner exits when all remaining jobs wait on unfinished trainings).
cd "$(dirname "$0")"
OUT=/Users/sanskritisingh/experiments/exp2/results/rsi/p4
missing() { grep -v '^#' p9_jobs_eval.txt | cut -d'|' -f1 | while read m; do [ -e "$OUT/$m" ] || echo "$m"; done | grep -c . ; }
while [ "$(missing)" -gt 0 ]; do
  RSI_SHARED=1 RSI_OUT=$OUT caffeinate -dims .venv/bin/python p2_run.py p9_jobs_eval.txt 4 | grep -v "^have \|blocked:\|finished list"
  [ "$(missing)" -gt 0 ] && sleep 120
done
echo "all Phase 9 evaluation outputs exist $(date +%H:%M)"
