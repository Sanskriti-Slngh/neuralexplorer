#!/bin/bash
# Experiments 4 / 5 / 5b GPU session (RTX 4090), run ON THE INSTANCE from /root/lrsi. Fail-fast. Order: tests, arm 4, arm 5
# (with the equal-exposure snapshot at arm 4's final examples drawn), arm 5b. Equal GPU wall time per arm (ARM_S seconds).
set -euo pipefail
source "${VENV:-/venv/main}/bin/activate"
cd "${ROOT:-/root/lrsi}"
export PYTHONPATH=.
L=runs_lrsi/v2/gpu_ledger.jsonl; CAP="${CAP_S:?}"; S="${ARM_S:?}"
python -m pytest tests/test_lrsi_v2_memory.py tests/test_lrsi_v2.py -q -p no:cacheprovider 2>&1 | tail -1
python scripts/lrsi_v2_exp45_train.py --arm 4 --seconds "$S" --arcmini-root data/arcmini_v3 --ledger $L --cap-s $CAP 2>&1 | tee -a runs_lrsi/v2/exp45/arm4.log
N4=$(python -c "import json;print(json.load(open('runs_lrsi/v2/exp45/arm_4/train_info.json'))['final_drawn'])")
python scripts/lrsi_v2_exp45_train.py --arm 5 --seconds "$S" --snapshot-at "$N4" --arcmini-root data/arcmini_v3 --ledger $L --cap-s $CAP 2>&1 | tee -a runs_lrsi/v2/exp45/arm5.log
python scripts/lrsi_v2_exp45_train.py --arm 5b --seconds "$S" --arcmini-root data/arcmini_v3 --ledger $L --cap-s $CAP 2>&1 | tee -a runs_lrsi/v2/exp45/arm5b.log
echo "EXP45 SESSION DONE"
