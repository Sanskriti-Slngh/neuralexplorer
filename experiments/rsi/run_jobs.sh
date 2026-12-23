#!/bin/zsh
# Usage: run_jobs.sh JOBLIST PARALLEL. One job per line: "sine METHOD SEED STEPS" or "icl ARCH MODE SEED STEPS".
# Finished jobs are skipped, so the list can be re-run after an interruption.
cd ${0:A:h}; OUT=${OUT:-../../results/rsi}; mkdir -p $OUT/logs
export OUT OMP_NUM_THREADS=1
grep -v '^#' $1 | xargs -P $2 -L 1 zsh -c '
  name=${(j:_:)@}; [[ -s $OUT/$name.json ]] && exit 0
  if .venv/bin/python $1.py ${@:2} $OUT/$name.json > $OUT/logs/$name.log 2>&1; then tail -1 $OUT/logs/$name.log
  else echo "FAILED $name"; tail -3 $OUT/logs/$name.log; fi' job
