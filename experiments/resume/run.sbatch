#!/bin/bash
# sbatch run.sbatch JOBS.txt   Each line is the arguments of one train.py run; all lines share one GPU. Finished runs are skipped on requeue.
#SBATCH -J resume
#SBATCH -p mit_preemptable
#SBATCH --gres=gpu:1
#SBATCH -c 8
#SBATCH --mem=48G
#SBATCH -t 06:00:00
#SBATCH --requeue
#SBATCH --open-mode=append
#SBATCH -o logs/%x-%j.out
set -uo pipefail
export PATH=$HOME/orcd/pool/exp2/env/bin:$PATH OMP_NUM_THREADS=1 PYTHONUNBUFFERED=1
echo "host $(hostname) start $(date -Is)"; nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
pids=(); names=(); fail=0
while IFS= read -r line; do [ -z "$line" ] && continue; n=$(echo "$line" | tr -d '-' | tr ' ' '_'); python train.py $line > "logs/run_$n.log" 2>&1 & pids+=($!); names+=("$n"); done < "$1"
for i in "${!pids[@]}"; do wait "${pids[$i]}" || { echo "FAILED ${names[$i]}"; tail -5 "logs/run_${names[$i]}.log"; fail=1; }; done
echo "end $(date -Is) fail=$fail"; exit $fail
