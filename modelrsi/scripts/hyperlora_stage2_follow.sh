#!/bin/bash
# Stage 2 re-ordered after launch (the user's choice, 2026-12-31): the run was about 1.6x slower than the timing run, so the arms
# that fit under the $1.20 ceiling were re-prioritised. This waits for the running persist process (PID $1), then runs, one at a
# time: reset, AdamW (equal steps), normalised gradient, and AdamW-13 (equal compute) only if time remains. The original
# watchdog (kill + self-stop at LIMIT) keeps running unchanged.
set -u
source /venv/main/bin/activate
export HF_HOME=/root/hf PYTHONPATH=.
cd /root/modelrsi
OUT=/root/results/modelrsi/hyperlora/stage2
TRAIN=$(seq -s " " 300 315)
COMMON="--train-units $TRAIN --eval-units 300 301 --score-every 4 --cap-s 3000"
PY=$1
while kill -0 $PY 2>/dev/null; do sleep 5; done
echo "persist process $PY ended $(date); continuing in the re-ordered sequence: reset, adamw, normgrad, adamw13" | tee -a $OUT/pipeline.log
run() {
  name=$1; shift
  echo "=== $name $(date)" | tee -a $OUT/pipeline.log
  python scripts/hyperlora_run.py "$@" --out $OUT/$name --ledger $OUT/ledger_$name.jsonl $COMMON > $OUT/$name.log 2>&1
  echo "exit $? $(date)" | tee -a $OUT/pipeline.log
}
run reset --arm gen --state reset --window 8
run adamw --arm adamw
run normgrad --arm normgrad
run adamw13 --arm adamw --updates 13
echo "=== done $(date)" | tee -a $OUT/pipeline.log
