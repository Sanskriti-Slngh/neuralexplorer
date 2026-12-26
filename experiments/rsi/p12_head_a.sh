#!/bin/sh
# Phase 12 headroom study, split a (selection): three low-priority workers. Outputs are skipped when present, so this can be rerun.
cd "$(dirname "$0")"
PY="nice -n 10 caffeinate -dims .venv/bin/python p12_head.py"
$PY info a; $PY info b; $PY conv a; $PY conv b
( $PY run 0 a base; $PY run 0 a oracle; $PY run 0 a causal@0/3 ) &
( $PY run 1 a learned; $PY run 1 a base; $PY run 1 a oracle; $PY run 0 a causal@1/3 ) &
( $PY run 2 a learned; $PY run 2 a base; $PY run 2 a oracle; $PY run 0 a causal@2/3 ) &
wait
echo "split a finished $(date +%H:%M)"
