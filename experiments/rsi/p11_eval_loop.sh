#!/bin/sh
# Restart the Phase 11 evaluation queue until every output exists (the runner exits when all remaining jobs wait on unfinished trainings).
cd "$(dirname "$0")"
OUT=/Users/sanskritisingh/experiments/exp2/results/rsi/p4
LIST=${1:-p11_jobs_drift.txt}
MAXJ=${2:-3}
missing() { grep -v '^#' $LIST | cut -d'|' -f1 | while read m; do [ -e "$OUT/$m" ] || echo "$m"; done | grep -c . ; }
while [ "$(missing)" -gt 0 ]; do
  RSI_SHARED=1 RSI_OUT=$OUT caffeinate -dims .venv/bin/python p2_run.py $LIST $MAXJ | grep --line-buffered -v "^have \|blocked:\|finished list"
  [ "$(missing)" -gt 0 ] && sleep 120
done
echo "all outputs of $LIST exist $(date +%H:%M)"
