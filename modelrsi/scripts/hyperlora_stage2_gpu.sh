#!/bin/bash
# HyperLoRA Stage 2, Option B, on the rented GPU: one process at a time, with a hard spending stop.
# Stream: training phase gen_zoo units 300-315 (48 concepts, 1,152 passes; accuracy scored at every 4th training concept);
#         eval phase gen_select units 300-301 (the 6 held-out concepts of Stage 1; full scoring, generator frozen).
# Arms, in priority order: persist, reset (same network, inputs and 8-pass non-overlapping objective), AdamW-13 (equal measured
# training compute), AdamW (equal steps), normalised gradient (equal steps).
# LIMIT (seconds, set by the launcher from the remaining $1.20 ceiling): when reached, all runs are killed and the instance stops
# ITSELF, so billing ends even if the Mac is not watching. The disk (results, boundary checkpoints) survives a stop.
set -u
source /venv/main/bin/activate
export HF_HOME=/root/hf PYTHONPATH=.
cd /root/modelrsi
OUT=/root/results/modelrsi/hyperlora/stage2
LIMIT=${LIMIT:?set LIMIT}
mkdir -p $OUT
TRAIN=$(seq -s " " 300 315)
COMMON="--train-units $TRAIN --eval-units 300 301 --score-every 4 --cap-s 3000"
echo "=== stage2 start $(date) LIMIT=$LIMIT s" | tee -a $OUT/pipeline.log
( sleep $LIMIT; echo "=== CEILING: $LIMIT s reached $(date): killing runs, stopping the instance" | tee -a $OUT/pipeline.log
  pkill -f hyperlora_run.py; sleep 15; vastai stop instance $CONTAINER_ID --api-key $CONTAINER_API_KEY >> $OUT/pipeline.log 2>&1 ) &
WD=$!
run() {
  name=$1; shift
  echo "=== $name $(date)" | tee -a $OUT/pipeline.log
  python scripts/hyperlora_run.py "$@" --out $OUT/$name --ledger $OUT/ledger_$name.jsonl $COMMON > $OUT/$name.log 2>&1
  echo "exit $? $(date)" | tee -a $OUT/pipeline.log
}
run persist --arm gen --state persist --window 8
run reset --arm gen --state reset --window 8
run adamw13 --arm adamw --updates 13
run adamw --arm adamw
run normgrad --arm normgrad
kill $WD 2>/dev/null
echo "=== done $(date)" | tee -a $OUT/pipeline.log
