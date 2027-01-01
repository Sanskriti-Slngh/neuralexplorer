#!/bin/bash
# S1 GPU session (RTX 4090), run ON THE INSTANCE from /root/lrsi after the Mac-side sync (see reports/LOOPED_RSI_S1_PLAN.md §8).
#   STAGE=pretrain : S1b, 40k steps, resumable, hard wall cap PRE_S, ledger cap
#   STAGE=gateb    : S1c, Gate B predict (audited) + score, primary protocol; SECONDARY=1 adds the all-demonstrations arm
# Nothing here touches the sealed confirmation store (it is not synced to the instance).
# Fail fast (S1 fix): any failing command, including one piped into tee, stops the session, so a failed test run blocks
# pretraining and a failed or incomplete prediction run blocks scoring. Every stage is charged against the CUMULATIVE GPU ledger
# cap CAP_S through srsi_lrsi.budget.guarded (crashed stages included). VENV/ROOT are overridable for the launch-script test.
set -euo pipefail
source "${VENV:-/venv/main}/bin/activate"
cd "${ROOT:-/root/lrsi}"
export PYTHONPATH=.
L=runs_lrsi/s1/gpu_ledger.jsonl
mkdir -p runs_lrsi/s1
case "${STAGE:?set STAGE=pretrain|gateb}" in
  pretrain)
    python -c "from srsi_lrsi.ingest_arcagi1 import verify; verify(); print('ARC-AGI-1 stores verified (sealed store not present, not read)')" || exit 1
    python -m pytest tests/test_lrsi_s1.py -q -p no:cacheprovider 2>&1 | tail -1     # pipefail: a failing test stops the session
    python scripts/lrsi_s1_pretrain.py --out runs_lrsi/s1/pretrain --device cuda --bf16 --steps 40000 \
        --seconds "${PRE_S:?}" --ckpt-every 2000 --log-every 200 --arcmini-root data/arcmini_v3 \
        --ledger $L --cap-s "${CAP_S:?}" --resume --export runs_lrsi/s1/base.pt 2>&1 | tee -a runs_lrsi/s1/pretrain.log ;;
  gateb)
    test -f runs_lrsi/s1/base.pt || { echo "no exported base"; exit 1; }
    python scripts/lrsi_s1_gateb.py predict --base runs_lrsi/s1/base.pt --out runs_lrsi/s1/gateb --device cuda --bf16 --K 100 \
        --seconds "${GB_S:-3400}" --audit --ledger $L --cap-s "${CAP_S:?}" 2>&1 | tee -a runs_lrsi/s1/gateb.log
    python scripts/lrsi_s1_gateb.py score --base runs_lrsi/s1/base.pt --out runs_lrsi/s1/gateb --ledger $L --cap-s "${CAP_S:?}" 2>&1 | tee -a runs_lrsi/s1/gateb.log
    if [ "${SECONDARY:-0}" = "1" ]; then
      python scripts/lrsi_s1_gateb.py predict --base runs_lrsi/s1/base.pt --out runs_lrsi/s1/gateb --protocol all --device cuda --bf16 --K 100 --seconds "${GB_S:-3400}" --audit --ledger $L --cap-s "${CAP_S:?}" 2>&1 | tee -a runs_lrsi/s1/gateb.log
      python scripts/lrsi_s1_gateb.py score --base runs_lrsi/s1/base.pt --out runs_lrsi/s1/gateb --protocol all --ledger $L --cap-s "${CAP_S:?}" 2>&1 | tee -a runs_lrsi/s1/gateb.log
    fi ;;
esac
