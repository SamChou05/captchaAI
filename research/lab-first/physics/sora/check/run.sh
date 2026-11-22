#!/bin/bash
# Run in a scratch copy with evidence.npz. Optional rebuild uses the parent cache.
set -eu
cd "$(dirname "$0")"
export PYTHONPATH=. OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 OMP_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
py=${RATINGS_PYTHON:-python3}
if [[ "${1:-}" == "--rebuild" ]]; then "$py" priors.py; fi
for step in agreement utility conditional choose; do "$py" "$step.py"; done
