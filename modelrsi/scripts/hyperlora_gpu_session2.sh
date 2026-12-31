#!/bin/bash
# GPU session 2 (run on the instance): one process at a time (the concurrent-process CUDA faults of session 1 are avoided).
#   1. Stage 1 completion with the EXACT Stage 1 code (commit 25ca447, unpacked at /root/modelrsi_stage1): gen, then const,
#      full stream (12 train + 6 eval concepts), same settings as stage1/. The crashed runs stay as recorded.
#   2. Stage 2 timing (current code): isolated short runs to measure per-pass cost. Not results: timing only.
set -u
source /venv/main/bin/activate
export HF_HOME=/root/hf PYTHONPATH=.
S1=/root/results/modelrsi/hyperlora/stage1
T2=/root/results/modelrsi/hyperlora/stage2_timing
mkdir -p $T2
cd /root/modelrsi_stage1
for arm in gen const; do
  echo "=== stage1 $arm $(date)" | tee -a $S1/pipeline_seq.log
  python scripts/hyperlora_run.py --arm $arm --out $S1/${arm}_seq --ledger $S1/ledger_${arm}_seq.jsonl --cap-s 900 > $S1/${arm}_seq.log 2>&1
  echo "exit $? $(date)" | tee -a $S1/pipeline_seq.log
done
cd /root/modelrsi
# non-overlapping 8-pass windows (stride = window); overlapping windows are not validated
for spec in "persist gen 8 8 2" "reset gen 8 8 2" "none normgrad 1 1 1" "none adamw 1 1 1"; do
  set -- $spec
  echo "=== stage2 timing $1 $2 $(date)" | tee -a $T2/pipeline.log
  python scripts/hyperlora_run.py --arm $2 --state $1 --window $3 --stride $4 --out $T2/$1_$2 --train-units 300 --eval-units --max-concepts $5 --cap-s 300 > $T2/$1_$2.log 2>&1
  echo "exit $? $(date)" | tee -a $T2/pipeline.log
  tail -1 $T2/$1_$2.log | tee -a $T2/pipeline.log
done
echo "=== span probe (SVD, with the QR version alongside) $(date)" | tee -a $T2/pipeline.log
mkdir -p /root/results/modelrsi/hyperlora/span_probe
python scripts/hyperlora_span_probe.py /root/results/modelrsi/hyperlora/span_probe/adamw_span_svd_cuda.json > /root/results/modelrsi/hyperlora/span_probe/svd_cuda.log 2>&1
tail -1 /root/results/modelrsi/hyperlora/span_probe/svd_cuda.log | tee -a $T2/pipeline.log
echo "=== done $(date)" | tee -a $T2/pipeline.log
