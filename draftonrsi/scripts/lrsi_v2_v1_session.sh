#!/bin/bash
# V1 GPU session (RTX 4090), run ON THE INSTANCE from /root/lrsi (reports/LOOPED_RSI_V2_V1_PREREG.md). Fail-fast.
#   STAGE=profile : v2 tests, then the throughput/memory profile (writes runs_lrsi/v2/v1/profile.json)
#   STAGE=continue: the V1 continuation (reports/LOOPED_RSI_V2_V1C_PREREG.md)
#   STAGE=train   : V1 training with BATCH, STEPS, SECONDS, PROBE_EVERY, N_PROBE from the profile (set by the operator)
set -euo pipefail
source "${VENV:-/venv/main}/bin/activate"
cd "${ROOT:-/root/lrsi}"
export PYTHONPATH=.
L=runs_lrsi/v2/gpu_ledger.jsonl; O=runs_lrsi/v2/v1; CAP=2700
mkdir -p $O
case "${STAGE:?set STAGE=profile|train}" in
  profile)
    python -m pytest tests/test_lrsi_v2.py -q -p no:cacheprovider 2>&1 | tail -1
    python scripts/lrsi_v2_profile.py --out $O --device cuda --arcmini-root data/arcmini_v3 --init-path runs_lrsi/s1/base.pt \
        --ledger $L --cap-s $CAP 2>&1 | tee -a $O/profile.log ;;
  train)
    python scripts/lrsi_v2_train.py --out $O --data arcmini --init s1 --init-path runs_lrsi/s1/base.pt --device cuda --bf16 true \
        --batch31 "${BATCH:?}" --max-batch "${BATCH:?}" --steps "${STEPS:?}" --seconds "${SECONDS_CAP:?}" \
        --probe-every "${PROBE_EVERY:?}" --ckpt-every "${PROBE_EVERY:?}" --n-probe "${N_PROBE:-64}" --final-n-probe 64 --final-reserve-s 220 --pilot-passes 1.0 \
        --pilot-seconds "${PILOT_S:?}" --log-every 100 --arcmini-root data/arcmini_v3 \
        --ledger $L --cap-s $CAP --export $O/base_v2.pt 2>&1 | tee -a $O/train.log ;;
  continue)
    python scripts/lrsi_v2_train.py --out $O --data arcmini --init s1 --init-path runs_lrsi/s1/base.pt --device cuda --bf16 true \
        --batch31 256 --max-batch 256 --steps 100000 --seconds 5300 --final-reserve-s 220 --resume --probe-at-start \
        --probe-every 4000 --ckpt-every 4000 --n-probe 64 --final-n-probe 64 --gate continuation --cont-min-passes 3.0 --cont-floor 0.20 \
        --target-passes 5.0 --log-every 100 --arcmini-root data/arcmini_v3 \
        --ledger $L --cap-s 7064 --export $O/base_v2_c.pt 2>&1 | tee -a $O/train_c.log ;;
esac
