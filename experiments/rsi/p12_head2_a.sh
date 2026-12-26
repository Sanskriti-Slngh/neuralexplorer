#!/bin/sh
# Phase 12 addendum 2, split a: piecewise-oracle coordinate descent (seed 0, 6 environments) and the memory-preserving recall grid
cd "$(dirname "$0")"
PY="nice -n 10 caffeinate -dims .venv/bin/python p12_head2.py"
RC="precall:0.2:0.6:0:a,precall:0.2:0.6:0:i,precall:0.2:0.6:0.05:a,precall:0.2:0.6:0.05:i,precall:0.2:0.6:0.1:a,precall:0.2:0.6:0.1:i,precall:0.2:0.6:0.2:a,precall:0.2:0.6:0.2:i,precall:0.2:0.6:0.3:a,precall:0.2:0.6:0.3:i,precall:0.2:0.6:1:a,precall:0.2:0.6:1:i,precall:0.3:0.6:0:a,precall:0.3:0.6:0:i,precall:0.3:0.6:0.05:a,precall:0.3:0.6:0.05:i,precall:0.3:0.6:0.1:a,precall:0.3:0.6:0.1:i,precall:0.3:0.6:0.2:a,precall:0.3:0.6:0.2:i,precall:0.3:0.6:0.3:a,precall:0.3:0.6:0.3:i,precall:0.3:0.6:1:a,precall:0.3:0.6:1:i,lrecall2:i:0,lrecall2:i:0.1,lrecall2:i:net,lrecall2:a:0,lrecall2:a:0.1,lrecall2:a:net"
( for e in gradual abrupt recurring; do $PY cd 0 $e; done; $PY run 0 a returning $RC ) &
( for e in svs svs-rec rec3; do $PY cd 0 $e; done; $PY run 1 a returning $RC; $PY run 2 a returning $RC ) &
wait
echo "addendum-2 split a finished $(date +%H:%M)"
