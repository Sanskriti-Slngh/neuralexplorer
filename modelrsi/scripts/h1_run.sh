#!/bin/bash
# H1 after profiling: learning rate -> preregistered choice -> in-context reference -> streams
set -eo pipefail
cd "$(dirname "$0")/.."; export PYTHONPATH=. PYTHONUNBUFFERED=1
P=.venv/bin/python
$P scripts/h1.py lr --seeds 0
R=$($P scripts/h1_select.py); echo "== $R"
if [[ $R == extend* ]]; then $P scripts/h1.py lr --seeds 0 --lrs ${R#extend }; R=$($P scripts/h1_select.py); echo "== $R"; fi
$P scripts/h1.py icl --seeds 0
$P scripts/h1.py stream --seeds 0 1 3 --lr ${R#chosen }
echo "== H1 complete"
