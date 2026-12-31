#!/bin/bash
# HyperLoRA Stage 1 on the rented GPU (run on the instance from /root/modelrsi).
#   1. isolated timing: the gen arm alone on one concept (clean per-pass runtime and memory)
#   2. the five arms (gen, const, adamw, noedit, adamw2x) concurrently on the same stream; a hard wall limit kills anything still running
#   3. the Mac then pulls the results and stops the instance (vastai stop instance, run on the instance)
# Stream: train phase gen_zoo units 300-303 (12 concepts, 288 passes), eval phase gen_select units 300-301 (6 concepts, 144 passes).
set -u
source /venv/main/bin/activate
export HF_HOME=/root/hf PYTHONPATH=.
cd /root/modelrsi
OUT=/root/results/modelrsi/hyperlora/stage1
LIMIT=${LIMIT:-1500}
mkdir -p $OUT
echo "=== timing $(date)" | tee -a $OUT/pipeline.log
python scripts/hyperlora_run.py --arm gen --out $OUT/timing_gen --train-units 300 --eval-units --max-concepts 1 --cap-s 300 > $OUT/timing_gen.log 2>&1
tail -2 $OUT/timing_gen.log | tee -a $OUT/pipeline.log
echo "=== arms $(date)" | tee -a $OUT/pipeline.log
pids=()
for arm in gen const adamw noedit; do
  python scripts/hyperlora_run.py --arm $arm --out $OUT/$arm --ledger $OUT/ledger_$arm.jsonl --cap-s $LIMIT > $OUT/$arm.log 2>&1 &
  pids+=($!)
done
# AdamW-2x: 12 updates per chunk, the same learner forward+backward count as the generator's training passes (equal compute)
python scripts/hyperlora_run.py --arm adamw --updates 12 --out $OUT/adamw2x --ledger $OUT/ledger_adamw2x.jsonl --cap-s $LIMIT > $OUT/adamw2x.log 2>&1 &
pids+=($!)
( sleep $LIMIT; echo "=== wall limit hit $(date)" | tee -a $OUT/pipeline.log; kill ${pids[@]} 2>/dev/null ) &
watchdog=$!
for p in ${pids[@]}; do wait $p; echo "pid $p exit $?" | tee -a $OUT/pipeline.log; done
kill $watchdog 2>/dev/null
nvidia-smi --query-gpu=memory.used --format=csv >> $OUT/pipeline.log
echo "=== done $(date)" | tee -a $OUT/pipeline.log
