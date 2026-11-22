#!/bin/bash
set -eu
cd "$(dirname "$0")"
export PYTHONPATH=. OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 OMP_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
py=${DPO_PYTHON:-python3}
if [[ "${1:-}" == "--rebuild" ]]; then "$py" data.py; fi
for step in funnel alignment heldout panels equal_yield verify; do "$py" "$step.py"; done
